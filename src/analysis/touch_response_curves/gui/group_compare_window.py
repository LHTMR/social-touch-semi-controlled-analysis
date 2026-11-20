"""PyQt5 window comparing two group runs side by side: each pane has its own box grid and map.

Clicking a box selects its group in that pane and, in the other pane, the group sharing the most of its touches. The
text says how many are shared and which groups hold the rest, because a box of one run is not a box of the other.
Grids share their colour scale and maps theirs. The single-run viewer, group_window.py, is not changed by any of this.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from analysis.touch_response_curves.gui.group_compare import (
    CompareConfig,
    CompareSide,
    GroupLink,
    check_same_surface,
    check_stores_comparable,
    difference_map,
    link_group,
    link_sentences,
    pooled_limits,
)
from analysis.touch_response_curves.gui.group_data import (
    N_TOUCHES,
    OUTCOMES,
    PAIRS,
    AxisSpec,
    GridModel,
    Group,
    GroupState,
    GroupStore,
    MapReadError,
    MapRecord,
    UnitContext,
    check_in_view,
)
from analysis.touch_response_curves.gui.group_drawing import (
    ColourScale,
    GridCellTable,
    Panel,
    draw_grid,
    draw_panels,
    grid_cell_table,
    map_percentile_limits,
    move_selection,
)

SCALE_BOTH = "Fixed: both maps pooled, 1st–99.5th pct"
SCALE_REF = "Fixed: reference map's 1st–99.5th pct"
SCALE_TYPED = "Fixed: typed range (Hz)"
CLICKED_COLOUR = "#ff0000"
LINKED_COLOUR = "#00a2ff"
PAIR_TEXT = {p: p.replace("x", " × ") for p in PAIRS}
OUTCOME_TEXT = {name: (label, unit) for name, label, unit in OUTCOMES}


@dataclass
class Pane:
    side: CompareSide
    store: GroupStore
    fig: Figure
    canvas: FigureCanvasQTAgg
    model: Optional[GridModel] = None
    table: Optional[GridCellTable] = None
    ax: object = None
    rects: Tuple[object, object] = field(default=(None, None))
    cell: Optional[Tuple[int, int]] = None
    group: Optional[Group] = None


class GroupCompareViewer(QMainWindow):
    def __init__(self, config: CompareConfig, left: GroupStore, rights: Dict[str, GroupStore]) -> None:
        super().__init__()
        self.cfg = config
        self.display = config.left.config
        self.rights = rights
        for side in config.right:
            r = side.config
            if (r.map_colormap, r.grid_colormap, r.perimeter_colours, r.method_name) != (
                    self.display.map_colormap, self.display.grid_colormap, self.display.perimeter_colours,
                    self.display.method_name):
                raise ValueError(f"{side.label}: colour maps or method differ from {config.left.label}")
            check_stores_comparable(left, rights[side.label], config.changed_axis, config.shared_axes)
        self.link: Optional[GroupLink] = None
        self.clicked_index: Optional[int] = None
        self.map_axes: Tuple[object, object] = (None, None)
        self.diff_values: Optional[np.ndarray] = None
        self.map_scale: Optional[ColourScale] = None
        self.setWindowTitle(f"Group receptive fields side by side: {config.left.label} and {config.right[0].label}")
        self.resize(*self.display.window_size)
        self.panes = [self._pane(config.left, left), self._pane(config.right[0], rights[config.right[0].label])]
        self._build()
        self._on_unit_changed()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _pane(side: CompareSide, store: GroupStore) -> Pane:
        fig = Figure(figsize=(6, 5), dpi=100)
        return Pane(side, store, fig, FigureCanvasQTAgg(fig))

    def _build(self) -> None:
        units = self.panes[0].store.units()
        self.cb_neuron, self.cb_contact, self.cb_pair, self.cb_value = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        self.cb_right, self.cb_scale = QComboBox(), QComboBox()
        self.cb_neuron.addItems(sorted({u[0] for u in units}))
        self.cb_contact.addItems(sorted({u[1] for u in units}, reverse=True))
        for p in PAIRS:
            self.cb_pair.addItem(PAIR_TEXT[p], p)
        for name in self.cfg.cell_values:
            self.cb_value.addItem("number of touches" if name == N_TOUCHES else f"{name} ({OUTCOME_TEXT[name][1]})", name)
        self.cb_right.addItems([s.label for s in self.cfg.right])
        self.cb_scale.addItems([SCALE_BOTH, SCALE_REF, SCALE_TYPED])
        self.sp_min, self.sp_max = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, v in zip((self.sp_min, self.sp_max), self.display.manual_scale_hz):
            sp.setRange(-1e4, 1e4)
            sp.setDecimals(1)
            sp.setValue(v)
            sp.setEnabled(False)
        self.ck_difference = QCheckBox("difference map")
        self.ck_difference.setChecked(True)
        top = QHBoxLayout()
        for text, w in (("neuron", self.cb_neuron), ("contact type", self.cb_contact), ("grid", self.cb_pair),
                        ("cell colour", self.cb_value), ("right pane", self.cb_right), ("map colour", self.cb_scale)):
            top.addWidget(QLabel(text))
            top.addWidget(w)
        top.addWidget(self.sp_min)
        top.addWidget(self.sp_max)
        top.addWidget(self.ck_difference)
        top.addStretch(1)

        self.lb_note = QLabel(self.cfg.note)
        self.lb_note.setWordWrap(True)
        self.lb_note.setStyleSheet("font-weight: bold;")
        self.lb_same = QLabel()
        self.lb_same.setWordWrap(True)
        self.lb_error = QLabel()
        self.lb_error.setWordWrap(True)
        self.lb_error.setStyleSheet("color: #c00000; font-weight: bold;")

        self.fig_map = Figure(figsize=(11, 4.5), dpi=100)
        self.canvas_map = FigureCanvasQTAgg(self.fig_map)
        self.fig_diff = Figure(figsize=(5.5, 4.5), dpi=100)
        self.canvas_diff = FigureCanvasQTAgg(self.fig_diff)
        self.toolbar_map = NavigationToolbar2QT(self.canvas_map, self)
        self.toolbar_map.setIconSize(QSize(16, 16))
        self.text = QTextBrowser()
        self.text.document().setDefaultStyleSheet("p, td, th { font-size: 9pt; }")

        grids = QSplitter(Qt.Horizontal)
        grids.addWidget(self.panes[0].canvas)
        grids.addWidget(self.panes[1].canvas)
        grids.addWidget(self.text)
        map_box = QWidget()
        lay_map = QVBoxLayout(map_box)
        lay_map.setContentsMargins(0, 0, 0, 0)
        lay_map.addWidget(self.canvas_map, 1)
        lay_map.addWidget(self.toolbar_map)
        maps = QSplitter(Qt.Horizontal)
        maps.addWidget(map_box)
        maps.addWidget(self.canvas_diff)
        width = self.display.window_size[0]
        grids.setSizes([width // 3] * 3)
        maps.setSizes([2 * width // 3, width // 3])
        split = QSplitter(Qt.Vertical)
        split.addWidget(grids)
        split.addWidget(maps)
        split.setSizes([400, 480])
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.addLayout(top)
        lay.addWidget(self.lb_note)
        lay.addWidget(self.lb_same)
        lay.addWidget(self.lb_error)
        lay.addWidget(split, 1)
        self.setCentralWidget(root)

        self.cb_neuron.currentIndexChanged.connect(self._on_unit_changed)
        self.cb_contact.currentIndexChanged.connect(self._on_unit_changed)
        self.cb_pair.currentIndexChanged.connect(self._on_unit_changed)
        self.cb_value.currentIndexChanged.connect(self._on_value_changed)
        self.cb_right.currentIndexChanged.connect(self._on_right_changed)
        self.cb_scale.currentIndexChanged.connect(self._on_scale_changed)
        self.sp_min.valueChanged.connect(self._show_selected)
        self.sp_max.valueChanged.connect(self._show_selected)
        self.ck_difference.toggled.connect(self._show_selected)
        for index, pane in enumerate(self.panes):
            pane.canvas.mpl_connect("button_press_event", lambda event, k=index: self._on_grid_click(k, event))

    # ------------------------------------------------------------------ choosing
    @property
    def unit(self) -> Tuple[str, str]:
        return self.cb_neuron.currentText(), self.cb_contact.currentText()

    @property
    def pair(self) -> str:
        return self.cb_pair.currentData()

    @property
    def value_name(self) -> str:
        return self.cb_value.currentData()

    def _clear_selection(self) -> None:
        self.link, self.clicked_index = None, None
        for pane in self.panes:
            pane.cell, pane.group = None, None

    def _on_unit_changed(self, *_a) -> None:
        self._clear_selection()
        self._rebuild_grids()
        self._show_selected()

    def _on_value_changed(self, *_a) -> None:
        self._rebuild_grids()
        self._mark_selection()

    def _on_right_changed(self, *_a) -> None:
        """A new right run regroups the touches: a box clicked on the left is linked again, one clicked on the right is gone."""
        side = next(s for s in self.cfg.right if s.label == self.cb_right.currentText())
        keep = self.panes[0].cell if self.clicked_index == 0 else None
        self.panes[1] = Pane(side, self.rights[side.label], self.panes[1].fig, self.panes[1].canvas)
        self.setWindowTitle(f"Group receptive fields side by side: {self.cfg.left.label} and {side.label}")
        self._clear_selection()
        self._rebuild_grids()
        if keep is None or not self.select_cell(0, *keep):
            self._show_selected()

    def _on_scale_changed(self, *_a) -> None:
        typed = self.cb_scale.currentText() == SCALE_TYPED
        self.sp_min.setEnabled(typed)
        self.sp_max.setEnabled(typed)
        self._show_selected()

    # ------------------------------------------------------------------ grids
    def _axis_text(self, pane: Pane, spec: AxisSpec) -> str:
        return pane.side.axis_label if spec.name == self.cfg.changed_axis else spec.name

    def _shared_norm(self) -> Normalize:
        finite = np.concatenate([p.table.values[np.isfinite(p.table.values)] for p in self.panes])
        if finite.size == 0:
            raise ValueError(f"{self.unit} {self.pair}: no value to colour in either grid")
        if self.value_name == N_TOUCHES:
            return LogNorm(vmin=1, vmax=max(2.0, float(finite.max())))
        lo, hi = np.percentile(finite, [1, 99])
        return Normalize(float(lo), float(hi if hi > lo else lo + 1))

    def _rebuild_grids(self) -> None:
        neuron, contact = self.unit
        for pane in self.panes:
            pane.model = pane.store.grid(neuron, contact, self.pair)
            pane.table = grid_cell_table(pane.store, pane.model, self.value_name, {})
        self.grid_norm = self._shared_norm()
        label = "number of touches (log scale)" if self.value_name == N_TOUCHES else self.cb_value.currentText()
        for pane in self.panes:
            pane.ax, pane.rects = draw_grid(pane.fig, pane.model, pane.table, self.value_name, label,
                                            self.display.grid_colormap)
            pane.ax.images[0].set_norm(self.grid_norm)
            axes_grid, axes_bar = pane.fig.axes[:2]
            axes_grid.set_position([0.13, 0.31, 0.68, 0.59])
            axes_bar.set_position([0.84, 0.31, 0.025, 0.59])
            m = pane.model
            pane.ax.set_xlabel(f"{self._axis_text(pane, m.x)} ({m.x.unit}), box centre", fontsize=9)
            pane.ax.set_ylabel(f"{self._axis_text(pane, m.y)} ({m.y.unit}), box centre", fontsize=9)
            pane.ax.set_title(f"{pane.side.label}: {neuron} × {contact}\ncolour = {label}", fontsize=10)
            pane.canvas.draw_idle()
        self._state_what_is_shared()

    def _mark_selection(self) -> None:
        for index, pane in enumerate(self.panes):
            move_selection(pane.rects, pane.cell)
            pane.rects[0].set_edgecolor(CLICKED_COLOUR if index == self.clicked_index else LINKED_COLOUR)
            pane.canvas.draw_idle()

    def _on_grid_click(self, index: int, event) -> None:
        if event.inaxes is not self.panes[index].ax or event.xdata is None:
            return
        self.select_cell(index, int(round(event.xdata)), int(round(event.ydata)))

    def select_cell(self, index: int, i: int, j: int) -> bool:
        """Select a box of one pane and link the other. An empty box is not selectable: returns False, changes nothing."""
        pane, other = self.panes[index], self.panes[1 - index]
        group = pane.model.cells.get((i, j))
        if group is None:
            return False
        self.clicked_index = index
        pane.cell, pane.group = (i, j), group
        self.link = link_group(group, other.store.unit_groups[self.unit], self.pair)
        other.group = self.link.partner
        other.cell = other.model.cell_of_group(self.link.partner) if self.link.partner is not None else None
        self._mark_selection()
        self._show_selected()
        return True

    # ------------------------------------------------------------------ maps
    def _contexts(self) -> Tuple[UnitContext, UnitContext]:
        a, b = (p.store.unit_context(*self.unit) for p in self.panes)
        check_same_surface(a, b)
        return a, b

    def _title(self, index: int) -> str:
        pane = self.panes[index]
        if pane.group is None:
            return pane.side.label
        box = pane.model.label(*pane.cell)
        n = pane.group.n_touches
        if index == self.clicked_index:
            return f"{pane.side.label}, clicked\n{box} (n = {n})"
        return (f"{pane.side.label}, sharing most\n{box} (n = {n}, "
                f"shared {len(self.link.shared)} of {self.link.clicked.n_touches})")

    def _record(self, pane: Pane, ctx: UnitContext) -> MapRecord:
        state = pane.store.state(pane.group)
        if state is not GroupState.COMPUTED:
            raise MapReadError(f"{pane.group.key}: state {state.value}")
        rec = pane.store.load_map(pane.group)
        check_in_view(rec, ctx.geometry, pane.group.key)
        map_percentile_limits(rec)
        return rec

    def _scale(self, ctx: UnitContext, records: List[MapRecord]) -> ColourScale:
        mode = self.cb_scale.currentText()
        if mode == SCALE_BOTH and records:
            return ColourScale("fixed", pooled_limits(records), "IFF (Hz), same scale on both maps: pooled 1st–99.5th pct")
        if mode == SCALE_TYPED:
            lo, hi = self.sp_min.value(), self.sp_max.value()
            if hi <= lo:
                raise ValueError(f"typed colour range {lo} to {hi}: the maximum must be above the minimum")
            return ColourScale("fixed", (lo, hi), "IFF (Hz), same scale on both maps: typed range")
        return ColourScale("fixed", map_percentile_limits(ctx.reference),
                           "IFF (Hz), same scale on both maps: reference's 1st–99.5th pct")

    def _show_selected(self, *_a) -> None:
        self.lb_error.clear()
        contexts = self._contexts()
        ctx = contexts[0]
        panels, records = [], []
        for index, pane in enumerate(self.panes):
            if pane.group is None:
                message = "Click a box in either grid" if self.link is None else "No group in this grid holds a clicked touch"
                panels.append(Panel(self._title(index), message=message, message_kind="info"))
                continue
            try:
                rec = self._record(pane, contexts[index])
            except (MapReadError, ValueError) as e:
                panels.append(Panel(self._title(index), message=f"MAP CANNOT BE SHOWN\n{e}", message_kind="error"))
                continue
            panels.append(Panel(self._title(index), record=rec))
            records.append(rec)
        try:
            scale = self._scale(ctx, records)
        except ValueError as e:
            self.lb_error.setText(str(e))
            return
        self.map_scale = scale
        self.map_axes = draw_panels(self.fig_map, panels[0], panels[1], ctx.geometry, scale, self.display.map_colormap,
                                    self.display.perimeter_colours, None)
        for k, x0 in enumerate((0.06, 0.55)):  # room under the two lines of the title and over the legend
            self.fig_map.axes[2 * k].set_position([x0, 0.27, 0.43, 0.6])
            self.fig_map.axes[2 * k + 1].set_position([x0 + 0.04, 0.17, 0.35, 0.02])
        self.canvas_map.draw_idle()
        self._draw_difference(panels, ctx)
        self._state_what_is_shared()
        self.text.setHtml(self._info_html())

    def _draw_difference(self, panels: List[Panel], ctx: UnitContext) -> None:
        self.fig_diff.clf()
        self.diff_values = None
        self.canvas_diff.setVisible(self.ck_difference.isChecked())
        if not self.ck_difference.isChecked():
            return
        ax = self.fig_diff.add_axes([0.12, 0.25, 0.8, 0.62])
        ax.set_title("Difference: left minus right (Hz)\nsame surface grid, different touch lists", fontsize=10)
        if panels[0].record is None or panels[1].record is None:
            self._difference_message(ax, "Needs a map in both panes")
            return
        d = difference_map(panels[0].record, panels[1].record)
        self.diff_values = d
        finite = d[np.isfinite(d)]
        limit = float(np.percentile(np.abs(finite), 99.5)) if finite.size else 0.0
        if limit == 0:
            self._difference_message(ax, "The two maps are equal where both have data" if finite.size
                                     else "No cell has data in both maps")
            return
        cmap = matplotlib.colormaps[self.cfg.difference_colormap].copy()
        cmap.set_bad("0.86")
        geo = ctx.geometry
        ax.set_facecolor("0.86")
        im = ax.imshow(d.T, origin="lower", extent=geo.extent_mm, cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_xlim(*geo.xlim)
        ax.set_ylim(*geo.ylim)
        ax.set_xlabel("u (mm)", fontsize=9)
        ax.tick_params(labelsize=8)
        cax = self.fig_diff.add_axes([0.2, 0.15, 0.64, 0.02])
        cb = self.fig_diff.colorbar(im, cax=cax, orientation="horizontal", extend="both")
        cb.ax.tick_params(labelsize=8)
        cb.set_label("left minus right, IFF (Hz), limits ±99.5th pct of |difference|\ngrey: not in both maps", fontsize=8)
        self.canvas_diff.draw_idle()

    def _difference_message(self, ax, text: str) -> None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=10)
        self.canvas_diff.draw_idle()

    # ------------------------------------------------------------------ text
    def _state_what_is_shared(self) -> None:
        shared = " and ".join(self.cfg.shared_axes)
        norm = self.grid_norm
        limits = (f"{self.map_scale.limits[0]:.3g} to {self.map_scale.limits[1]:.3g} Hz" if self.map_scale is not None
                  else "not drawn yet")
        changed = ", ".join(f"{p.side.axis_label} {self._changed_range(p)}" for p in self.panes)
        self.lb_same.setText(f"Same on both panes: {shared} boxes (checked when loaded), surface grid, grid colour "
                             f"{norm.vmin:.3g} to {norm.vmax:.3g}, map colour {limits}. Not the same: {changed}.")

    def _changed_range(self, pane: Pane) -> str:
        grid = pane.store.grid(*self.unit, next(p for p in PAIRS if self.cfg.changed_axis in p.split("x")))
        axis = grid.x if grid.x.name == self.cfg.changed_axis else grid.y
        return f"{axis.centre(0):.3g} to {axis.centre(axis.n - 1):.3g} {axis.unit}"

    def _group_lines(self, pane: Pane, group: Group) -> str:
        med = pane.store.medians(group)
        return (f"velocity {med['velocity']:.4g} mm/s, {html.escape(pane.side.axis_label)} "
                f"{med[self.cfg.changed_axis]:.4g} mm, area {med['area']:.4g} mm²")

    def _box_of(self, pane: Pane, group: Group) -> str:
        return pane.model.label(*pane.model.cell_of_group(group))

    def _info_html(self) -> str:
        if self.link is None:
            return ("<p>Click a coloured box in either grid. Its map opens in that pane, and the group of the other pane "
                    "sharing the most of its touches opens on the other side.</p>")
        clicked, other = self.panes[self.clicked_index], self.panes[1 - self.clicked_index]
        holders = [h for h, _ in self.link.rest] + ([self.link.partner] if self.link.partner is not None else [])
        box_of = {g.key: self._box_of(other, g) for g in holders}
        sentences = link_sentences(self.link, other.side.label, box_of)
        out = [f"<p><b>Clicked: {html.escape(clicked.side.label)}, box {clicked.model.label(*clicked.cell)}, "
               f"{clicked.group.n_touches} touches.</b><br>Medians: {self._group_lines(clicked, clicked.group)}.</p>",
               "<p>" + "<br>".join(html.escape(s) for s in sentences) + "</p>"]
        if self.link.partner is not None:
            out.append(f"<p>Medians, group sharing most: {self._group_lines(other, self.link.partner)}.<br>"
                       f"Touches shared: {', '.join(map(str, self.link.shared))}.</p>")
        out.append(self._outcome_table())
        return "".join(out)

    def _outcome_table(self) -> str:
        rows = [f"<tr><th></th><th>{html.escape(self.panes[0].side.label)}</th>"
                f"<th>{html.escape(self.panes[1].side.label)}</th></tr>"]
        for name in self.cfg.cell_values:
            if name == N_TOUCHES:
                continue
            cells = []
            for pane in self.panes:
                rec = pane.store.outcomes_ready(pane.group) if pane.group is not None else None
                value = rec.values[name] if rec is not None else float("nan")
                cells.append(f"{value:.4g}" if np.isfinite(value) else "none")
            label, unit = OUTCOME_TEXT[name]
            rows.append(f"<tr><td>{html.escape(label)} ({unit})</td><td align='right'>{cells[0]}</td>"
                        f"<td align='right'>{cells[1]}</td></tr>")
        return "<table cellspacing='0' cellpadding='2' border='1'>" + "".join(rows) + "</table>"
