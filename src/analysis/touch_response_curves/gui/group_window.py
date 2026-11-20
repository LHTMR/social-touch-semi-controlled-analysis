"""PyQt5 window of the group receptive field viewer.

Left: the box grid. Right: the selected group's map beside the reference map, with the text under them. Maps load on
demand. Outcomes of finished groups not yet in the run's CSV are read in a background thread when a grid is coloured
by one of them. A file that cannot be read is shown as an error with its message, never as a blank or a substitute.
"""
from __future__ import annotations

import html
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import QEvent, QSize, Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from analysis.touch_response_curves.gui.group_data import (
    CM_PENDING,
    LEVELS,
    N_TOUCHES,
    OUTCOME_NAMES,
    OUTCOMES,
    PAIRS,
    FixedPerimeters,
    GridModel,
    Group,
    GroupState,
    GroupStore,
    MapReadError,
    MapRecord,
    OutcomeRecord,
    UnitContext,
    check_in_view,
)
from analysis.touch_response_curves.gui.group_drawing import (
    ColourScale,
    Panel,
    draw_grid,
    draw_panels,
    grid_cell_table,
    map_percentile_limits,
    move_selection,
)

SCALE_OWN = "Each map its own (1st–99.5th pct)"
SCALE_REF = "Fixed: reference map's 1st–99.5th pct"
SCALE_TYPED = "Fixed: typed range (Hz)"
PAIR_TEXT = {p: p.replace("x", " × ") for p in PAIRS}
NOT_COMPUTED_TEXT = ("A group the run cannot map also looks like this until this neuron × contact type is finished, "
                     "because the run records the reason only then.")


class OutcomeWorker(QThread):
    """Reads the outcomes of finished groups in the background."""
    progressed = pyqtSignal(int, int)
    done = pyqtSignal(dict)
    crashed = pyqtSignal(str)

    def __init__(self, store: GroupStore, groups: List[Group], ctx: UnitContext, parent=None) -> None:
        super().__init__(parent)
        self._store, self._groups, self._ctx = store, groups, ctx

    def run(self) -> None:
        try:
            errors = self._store.derive_many(self._groups, self._ctx, self.progressed.emit, self.isInterruptionRequested)
        except Exception:  # noqa: BLE001  (a thread cannot raise into the GUI: shown in red by the window)
            self.crashed.emit(traceback.format_exc())
            return
        self.done.emit(errors)


class GroupRfViewer(QMainWindow):
    def __init__(self, store: GroupStore) -> None:
        super().__init__()
        self.store = store
        self.cfg = store.config
        self.setWindowTitle("Group receptive fields: core, mid and foot perimeters")
        self.resize(*self.cfg.window_size)
        self.model: Optional[GridModel] = None
        self.selected_cell: Optional[Tuple[int, int]] = None
        self.selected_group: Optional[Group] = None
        self.panel_kind = "info"
        self.map_axes: Tuple[object, object] = (None, None)
        self._unreadable: Dict[str, str] = {}
        self._worker: Optional[OutcomeWorker] = None
        self._updating = False
        self._build()
        self._on_unit_changed()
        QApplication.instance().installEventFilter(self)

    # ------------------------------------------------------------------ construction
    def _build(self) -> None:
        units = self.store.units()
        self.cb_neuron = QComboBox()
        self.cb_neuron.addItems(sorted({u[0] for u in units}))
        self.cb_contact = QComboBox()
        self.cb_contact.addItems(sorted({u[1] for u in units}, reverse=True))  # stroke first, then tap
        self.cb_pair = QComboBox()
        for p in PAIRS:
            self.cb_pair.addItem(PAIR_TEXT[p], p)
        self.cb_value = QComboBox()
        self.cb_value.addItem("number of touches", N_TOUCHES)
        for name, _, unit in OUTCOMES:
            self.cb_value.addItem(f"{name} ({unit})", name)
        self.bt_refresh = QPushButton("Refresh (F5)")
        self.bt_refresh.setShortcut("F5")
        self.lb_progress = QLabel()
        self.lb_error = QLabel()
        self.lb_error.setStyleSheet("color: #c00000; font-weight: bold;")
        self.lb_error.setWordWrap(True)
        self.lb_error.setTextInteractionFlags(Qt.TextSelectableByMouse)

        top = QHBoxLayout()
        for text, w in (("neuron", self.cb_neuron), ("contact type", self.cb_contact), ("grid", self.cb_pair),
                        ("cell colour", self.cb_value)):
            top.addWidget(QLabel(text))
            top.addWidget(w)
        top.addWidget(self.bt_refresh)
        top.addWidget(self.lb_progress, 1)

        self.fig_grid = Figure(figsize=(6, 7), dpi=100)
        self.canvas_grid = FigureCanvasQTAgg(self.fig_grid)
        self.fig_map = Figure(figsize=(9, 5), dpi=100)
        self.canvas_map = FigureCanvasQTAgg(self.fig_map)

        self.cb_scale = QComboBox()
        self.cb_scale.addItems([SCALE_OWN, SCALE_REF, SCALE_TYPED])
        self.sp_min, self.sp_max = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, v in zip((self.sp_min, self.sp_max), self.cfg.manual_scale_hz):
            sp.setRange(-1e4, 1e4)
            sp.setDecimals(1)
            sp.setValue(v)
            sp.setEnabled(False)
        self.ck_fixed = QCheckBox("Reference: neuron's fixed perimeters, new solid, old dashed")
        map_bar = QHBoxLayout()
        map_bar.addWidget(QLabel("map colour scale"))
        map_bar.addWidget(self.cb_scale)
        map_bar.addWidget(self.sp_min)
        map_bar.addWidget(self.sp_max)
        map_bar.addStretch(1)
        map_bar.addWidget(self.ck_fixed)

        self.toolbar_map = NavigationToolbar2QT(self.canvas_map, self)
        self.toolbar_map.setIconSize(QSize(16, 16))
        self.text = QTextBrowser()
        self.text.setFocusPolicy(Qt.NoFocus)
        self.text.document().setDefaultStyleSheet("p, td, th { font-size: 9pt; }")
        right_top = QWidget()
        rt = QVBoxLayout(right_top)
        rt.setContentsMargins(0, 0, 0, 0)
        rt.addLayout(map_bar)
        rt.addWidget(self.canvas_map, 1)
        rt.addWidget(self.toolbar_map)
        right = QSplitter(Qt.Vertical)
        right.addWidget(right_top)
        right.addWidget(self.text)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([660, 280])
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.canvas_grid)
        split.addWidget(right)
        # A canvas asks for little room, so its share has to be enforced or the grid is cropped.
        self.canvas_grid.setMinimumWidth(560)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        split.setSizes([600, 1100])

        root = QWidget()
        lay = QVBoxLayout(root)
        lay.addLayout(top)
        if self.cfg.note:
            self.lb_note = QLabel(self.cfg.note)
            self.lb_note.setWordWrap(True)
            self.lb_note.setStyleSheet("font-weight: bold;")
            lay.addWidget(self.lb_note)
        lay.addWidget(self.lb_error)
        lay.addWidget(split, 1)
        self.setCentralWidget(root)

        self.cb_neuron.currentIndexChanged.connect(self._on_unit_changed)
        self.cb_contact.currentIndexChanged.connect(self._on_unit_changed)
        self.cb_pair.currentIndexChanged.connect(self._on_pair_changed)
        self.cb_value.currentIndexChanged.connect(self._on_value_changed)
        self.cb_scale.currentIndexChanged.connect(self._on_scale_changed)
        self.sp_min.valueChanged.connect(self._show_selected)
        self.sp_max.valueChanged.connect(self._show_selected)
        self.ck_fixed.toggled.connect(self._show_selected)
        self.bt_refresh.clicked.connect(self.refresh)
        self.canvas_grid.mpl_connect("button_press_event", self._on_grid_click)

    # ------------------------------------------------------------------ choosing what to show
    @property
    def unit(self) -> Tuple[str, str]:
        return self.cb_neuron.currentText(), self.cb_contact.currentText()

    @property
    def value_name(self) -> str:
        return self.cb_value.currentData()

    def set_unit(self, neuron: str, contact: str, pair: str) -> None:
        """Choose neuron, contact type and grid in one step (used by the tests and the screenshots)."""
        self._updating = True
        self.cb_neuron.setCurrentText(neuron)
        self.cb_contact.setCurrentText(contact)
        self.cb_pair.setCurrentIndex(self.cb_pair.findData(pair))
        self._updating = False
        self._on_unit_changed()

    def set_value(self, name: str) -> None:
        self.cb_value.setCurrentIndex(self.cb_value.findData(name))

    def _on_unit_changed(self, *_a) -> None:
        if self._updating:
            return
        self._stop_worker()
        self._unreadable = {}
        self.selected_cell, self.selected_group = None, None
        self._rebuild_grid()
        self._show_selected()
        self._start_worker_if_needed()

    def _on_pair_changed(self, *_a) -> None:
        if self._updating:
            return
        keep = self.selected_group
        self._rebuild_grid()
        cell = self.model.cell_of_group(keep) if keep is not None else None
        self.selected_cell = cell
        self.selected_group = keep if cell is not None else None
        move_selection(self._sel_rects, cell)
        self.canvas_grid.draw_idle()
        self._show_selected()

    def _on_value_changed(self, *_a) -> None:
        self._rebuild_grid()
        move_selection(self._sel_rects, self.selected_cell)
        self.canvas_grid.draw_idle()
        self._start_worker_if_needed()

    def _on_scale_changed(self, *_a) -> None:
        typed = self.cb_scale.currentText() == SCALE_TYPED
        self.sp_min.setEnabled(typed)
        self.sp_max.setEnabled(typed)
        self._show_selected()

    def refresh(self) -> None:
        """Pick up the groups the run finished since the last scan."""
        self._stop_worker()
        self._unreadable = {}
        self.store.refresh()
        self.lb_error.clear()
        keep = self.selected_cell
        self._rebuild_grid()
        self.selected_cell = keep
        move_selection(self._sel_rects, keep)
        self.canvas_grid.draw_idle()
        self._show_selected()
        self._start_worker_if_needed()

    # ------------------------------------------------------------------ background outcomes
    def _start_worker_if_needed(self) -> None:
        if self.value_name == N_TOUCHES or self._worker is not None:
            return
        groups = self.store.groups_to_derive(self.unit)
        if not groups:
            return
        try:
            ctx = self.store.unit_context(*self.unit)
        except MapReadError as e:
            self.lb_error.setText(f"Outcomes cannot be read: {e}")
            return
        self._worker = OutcomeWorker(self.store, groups, ctx, self)
        self._worker.progressed.connect(self._on_worker_progress)
        self._worker.done.connect(self._on_worker_done)
        self._worker.crashed.connect(self._on_worker_crash)
        self._worker.start()

    def _stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait()
            self._worker.progressed.disconnect()
            self._worker.done.disconnect()
            self._worker.crashed.disconnect()
            self._worker = None

    def wait_for_outcomes(self) -> None:
        """Block until the background read ended and its result reached the window (used by tests and screenshots)."""
        while self._worker is not None:
            self._worker.wait(50)
            QApplication.processEvents()

    def _on_worker_progress(self, k: int, n: int) -> None:
        if k == n or k % 25 == 0:
            self.lb_progress.setText(f"reading outcomes of finished groups: {k} of {n}")

    def _on_worker_done(self, errors: dict) -> None:
        self._worker = None
        self._unreadable.update(errors)
        if errors:
            first = next(iter(errors.values()))
            self.lb_error.setText(f"{len(errors)} finished groups could not be read and are marked in magenta "
                                  f"(a map being written reads like this: press Refresh). First: {first}")
        self._rebuild_grid()
        move_selection(self._sel_rects, self.selected_cell)
        self.canvas_grid.draw_idle()

    def _on_worker_crash(self, tb: str) -> None:
        self._worker = None
        self.lb_error.setText(f"Reading the outcomes stopped on an error:\n{tb}")

    # ------------------------------------------------------------------ grid
    def _value_label(self) -> str:
        if self.value_name == N_TOUCHES:
            return "number of touches (log scale)"
        unit = next(u for n, _, u in OUTCOMES if n == self.value_name)
        return f"{self.value_name} ({unit})"

    def _rebuild_grid(self) -> None:
        neuron, contact = self.unit
        self.model = self.store.grid(neuron, contact, self.cb_pair.currentData())
        table = grid_cell_table(self.store, self.model, self.value_name, self._unreadable)
        self.grid_table = table
        self.grid_ax, self._sel_rects = draw_grid(self.fig_grid, self.model, table, self.value_name, self._value_label(),
                                                  self.cfg.grid_colormap)
        self.canvas_grid.draw_idle()
        self._show_progress()

    def _show_progress(self) -> None:
        here, everywhere = self.store.counts(self.unit), self.store.counts()
        n_here, n_all = sum(here.values()), sum(everywhere.values())
        done_here = n_here - here[GroupState.NOT_COMPUTED]
        done_all = n_all - everywhere[GroupState.NOT_COMPUTED]
        self.lb_progress.setText(f"finished: {done_here} of {n_here} groups of this neuron × contact type, "
                                 f"{done_all} of {n_all} overall; failed here {here[GroupState.FAILED]}")

    def _on_grid_click(self, event) -> None:
        if event.inaxes is not self.grid_ax or event.xdata is None:
            return
        self.select_cell(int(round(event.xdata)), int(round(event.ydata)))

    def select_cell(self, i: int, j: int) -> bool:
        """Select a box. An empty box is not selectable: returns False and changes nothing."""
        group = self.model.cells.get((i, j))
        if group is None:
            return False
        self.selected_cell, self.selected_group = (i, j), group
        move_selection(self._sel_rects, (i, j))
        self.canvas_grid.draw_idle()
        self._show_selected()
        return True

    def move_selection_by(self, dx: int, dy: int) -> None:
        """Next box with touches in that direction; empty boxes in between are stepped over."""
        if self.selected_cell is None:
            if self.model.cells:
                best = max(self.model.cells, key=lambda c: (self.model.cells[c].n_touches, c))
                self.select_cell(*best)
            return
        i, j = self.selected_cell
        while True:
            i, j = i + dx, j + dy
            if not (0 <= i < self.model.x.n and 0 <= j < self.model.y.n):
                return
            if (i, j) in self.model.cells:
                self.select_cell(i, j)
                return

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt name)
        """Arrow keys move between boxes wherever the keyboard focus is, except in the number fields."""
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            if isinstance(obj, QWidget) and obj.window() is self and not isinstance(obj, QAbstractSpinBox) \
                    and not (obj.parent() is not None and isinstance(obj.parent(), QAbstractSpinBox)):
                dx, dy = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}[event.key()]
                self.move_selection_by(dx, dy)
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        self._stop_worker()
        QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)

    # ------------------------------------------------------------------ map panels
    def _scale(self, ctx: Optional[UnitContext]) -> ColourScale:
        mode = self.cb_scale.currentText()
        if mode == SCALE_OWN:
            return ColourScale("own", None, "IFF (Hz), this map's 1st–99.5th pct")
        if mode == SCALE_REF:
            if ctx is None:
                return ColourScale("own", None, "IFF (Hz)")  # no map can be drawn without the reference grid anyway
            return ColourScale("fixed", map_percentile_limits(ctx.reference),
                               "IFF (Hz), fixed: reference map's 1st–99.5th pct")
        lo, hi = self.sp_min.value(), self.sp_max.value()
        if hi <= lo:
            raise ValueError(f"typed colour range {lo} to {hi}: the maximum must be above the minimum")
        return ColourScale("fixed", (lo, hi), "IFF (Hz), fixed: typed range")

    def _group_panel(self, ctx: Optional[UnitContext]) -> Panel:
        g = self.selected_group
        if g is None:
            return Panel("selected group", message="Click a box in the grid", message_kind="info")
        label = self.model.label(*self.selected_cell)
        title = f"{label} (n = {g.n_touches} {'touch' if g.n_touches == 1 else 'touches'})"
        state = self.store.state(g)
        if ctx is None:
            return Panel(title, message="The grid of this neuron × contact type could not be read: see the text below.",
                         message_kind="error")
        if state is GroupState.NOT_COMPUTED:
            return Panel(title, message="not computed yet", message_kind="not_computed")
        if state is GroupState.FAILED:
            return Panel(title, message="MAP FAILED: no map\n" + self.store.outcomes_ready(g).reason, message_kind="failed")
        if state is GroupState.INCONSISTENT:
            return Panel(title, message="INCONSISTENT\n" + self.store.inconsistency(g), message_kind="error")
        try:
            rec = self.store.load_map(g)
            check_in_view(rec, ctx.geometry, label)
            map_percentile_limits(rec)
        except (MapReadError, ValueError) as e:
            return Panel(title, message=f"MAP CANNOT BE SHOWN\n{e}", message_kind="error")
        return Panel(title, record=rec)

    def _reference_panel(self, ctx: Optional[UnitContext], error: Optional[str]) -> Panel:
        neuron, contact = self.unit
        if ctx is None:
            return Panel(f"{neuron} {contact}: reference", message=f"REFERENCE CANNOT BE SHOWN\n{error}", message_kind="error")
        title = f"{neuron} {contact}: all-touch reference, valid touches (n = {ctx.reference.n})"
        if self.ck_fixed.isChecked():
            title = (f"{neuron}: fixed perimeters (tap + stroke touches) on the\n"
                     f"{contact} reference map (valid touches, n = {ctx.reference.n})")
        return Panel(title, record=ctx.reference)

    def _show_selected(self, *_a) -> None:
        ctx, error = None, None
        try:
            ctx = self.store.unit_context(*self.unit)
        except MapReadError as e:
            error = str(e)
        try:
            scale = self._scale(ctx)
        except ValueError as e:
            self.lb_error.setText(str(e))
            return
        group_panel, ref_panel = self._group_panel(ctx), self._reference_panel(ctx, error)
        self.panel_kind = "map" if group_panel.record is not None else group_panel.message_kind
        self.map_axes = draw_panels(self.fig_map, group_panel, ref_panel, ctx.geometry if ctx else None, scale,
                                    self.cfg.map_colormap, self.cfg.perimeter_colours,
                                    ctx.fixed if ctx is not None and self.ck_fixed.isChecked() else None)
        self.canvas_map.draw_idle()
        self.text.setHtml(self._info_html(ctx, error))

    # ------------------------------------------------------------------ text under the map
    def _info_html(self, ctx: Optional[UnitContext], unit_error: Optional[str]) -> str:
        head = f"<p style='color:#c00000'><b>{html.escape(unit_error)}</b></p>" if unit_error else ""
        g = self.selected_group
        left = (self._group_html(g, ctx) if g is not None
                else "<p>No box selected. Click a coloured box; arrow keys then move between boxes.</p>")
        if ctx is None or not self.ck_fixed.isChecked():
            return head + left
        # side by side: the text pane is not tall enough for both one under the other
        return (head + f"<table cellpadding='6'><tr><td valign='top'>{left}</td>"
                f"<td valign='top'>{fixed_perimeters_html(ctx.fixed)}</td></tr></table>")

    def _group_html(self, g: Group, ctx: Optional[UnitContext]) -> str:
        i, j = self.selected_cell
        m = self.model
        label = m.label(i, j)
        r_x, r_y = m.x.box_range(i), m.y.box_range(j)
        others = [x for x in g.labels if x != label]
        med = self.store.medians(g)
        state = self.store.state(g)
        lines = [f"<b>Box {label}</b>: {html.escape(m.x.label)} {r_x[0]:.4g} to {r_x[1]:.4g} {m.x.unit}, "
                 f"{html.escape(m.y.label)} {r_y[0]:.4g} to {r_y[1]:.4g} {m.y.unit}",
                 f"<b>Touches: {g.n_touches}</b>. Other boxes holding exactly the same touches: <b>{len(others)}</b>"
                 + (f" ({html.escape(', '.join(others))})" if others else ""),
                 f"Medians: velocity {med['velocity']:.4g} mm/s, {html.escape(self.cfg.depth_label)} {med['depth']:.4g} mm, "
                 f"area {med['area']:.4g} mm²"]
        rec, read_error = None, None
        if ctx is not None:
            try:
                rec = self.store.outcomes(g, ctx) if state is not GroupState.INCONSISTENT else None
            except MapReadError as e:
                read_error = str(e)
        lines.append(_status_line(self.store, g, state, rec, read_error))
        body = "<br>".join(lines)
        return f"<p>{body}</p>" + _outcome_table(rec, state)


def _status_line(store: GroupStore, g: Group, state: GroupState, rec: Optional[OutcomeRecord],
                 read_error: Optional[str]) -> str:
    red = "<span style='color:#c00000'><b>{}</b></span>"
    if read_error:
        return "Status: " + red.format("file cannot be read: " + html.escape(read_error))
    if state is GroupState.NOT_COMPUTED:
        return "Status: <b>not computed yet</b>. " + html.escape(NOT_COMPUTED_TEXT)
    if state is GroupState.INCONSISTENT:
        return "Status: " + red.format("inconsistent: " + html.escape(store.inconsistency(g)))
    if state is GroupState.FAILED:
        return "Status: " + red.format("failed") + ". Reason: " + red.format(html.escape(rec.reason))
    text = f"Status: <b>{html.escape(rec.status)}</b>"
    if rec.reason:
        text += ". Reason: " + red.format(html.escape(rec.reason))
    return text + f". Outcomes from: {html.escape(rec.source)}"


def _outcome_table(rec: Optional[OutcomeRecord], state: GroupState) -> str:
    rows = []
    for name, label, unit in OUTCOMES:
        if rec is None:
            value = "not computed yet" if state is GroupState.NOT_COMPUTED else "not available"
        elif np.isfinite(rec.values[name]):
            value = f"{rec.values[name]:.4g}"
        elif rec.statuses[name] == CM_PENDING:
            value = "not computed yet"
        else:
            value = f"undefined: {html.escape(rec.statuses[name])}"
        rows.append(f"<tr><td>{name}</td><td>{html.escape(label)}</td><td align='right'><b>{value}</b></td>"
                    f"<td>{unit}</td></tr>")
    return "<table cellspacing='0' cellpadding='1' border='1'>" + "".join(rows) + "</table>"


def fixed_perimeters_html(fixed: FixedPerimeters) -> str:
    """Areas and Dice of the change table; read_fixed_perimeters has checked them against the stored masks."""
    c = fixed.change
    names = [("core", "core"), ("mid", "mid"), ("foot", "foot"),
             ("ring_mid", "mid band (mid minus core)"), ("ring_foot", "foot band (foot minus mid)")]
    rows = "".join(f"<tr><td>{label}</td><td align='right'>{c[f'{n}_area_old_mm2']:.1f}</td>"
                   f"<td align='right'>{c[f'{n}_area_new_mm2']:.1f}</td><td align='right'>{c[f'{n}_dice']:.3f}</td></tr>"
                   for n, label in names)
    notes = []
    for name, masks in (("new", fixed.new), ("old", fixed.old)):
        for a, b, band in (("core", "mid", "mid"), ("mid", "foot", "foot")):
            if np.array_equal(masks[a], masks[b]):
                notes.append(f"{name} {a} equals {name} {b}, so the {name} {band} band is empty "
                             f"(the two lines coincide and both colours are drawn).")
    same = [L for L in LEVELS if np.array_equal(fixed.new[L], fixed.old[L])]
    if same:
        notes.append(f"Old and new are identical for: {', '.join(same)} (the dashed line runs on the solid one).")
    note = "".join(f"<br><b>{html.escape(n)}</b>" for n in notes)
    return (f"<p><b>Fixed perimeters of {html.escape(fixed.neuron)}</b>: tap and stroke touches pooled, not this contact "
            f"type's own perimeters. Drawn from the stored masks.{note}</p>"
            "<table cellspacing='0' cellpadding='1' border='1'>"
            "<tr><th></th><th>old area (mm²)</th><th>new area (mm²)</th><th>Dice old vs new</th></tr>"
            f"{rows}</table>")


__all__ = ["GroupRfViewer", "MapRecord", "OUTCOME_NAMES"]
