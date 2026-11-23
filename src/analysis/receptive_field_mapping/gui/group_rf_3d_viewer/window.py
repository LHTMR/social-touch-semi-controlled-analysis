"""Qt window of the 3-D groups-of-5 viewer.

Left: neuron x contact type, group table, filters. Centre: the group on the 3-D skin (tab) or flat with a swipe divider (tab), numbers below.
Right: the neuron's reference, camera linked to the centre view. A neuron x contact type is built in a background thread (about a minute, then cached on disk).
The plotter comes from a factory so that tests can use an off-screen plotter without an on-screen interactor.
"""
from __future__ import annotations

import html
import logging
import traceback
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QRadioButton, QSplitter,
                             QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import ZONES, ViewerConfig
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import (HALF_STATUS_WORDS, STATUS_OK, GroupRec, UnitBundle, ViewerStore, status_words)
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.flat_view import FlatSwipe
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.scene import (MAP_GROUP_0, MAP_GROUP_25, MAP_TWO_OF_FIVE, GroupScene, ReferenceScene)

log = logging.getLogger(__name__)

FILTERS = ("all groups", "changed between 0 % and 25 %", "blank at 0 %", "blank at 25 %")
COLUMNS = ("group", "small-contact single touches", "velocity (mm/s)", "depth (mm)", "area (mm²)", "status at 0 %", "status at 25 %", "changed")
NOTE = ("In the pipeline the group map is the same at 0 % and at 25 %: only the reference (its map, start point, core, mid and foot) changes, "
        "and with it the group's start point and outline. The 2-of-5 layer shows what a rule on the group maps would do; it is not in the pipeline.")
SHORT_STATUS = {"ok": "outline ok", "no_value_inside_reference": "blank: no point of the group inside the reference foot", "outline_failed": "outline could not be grown",
                "no_reference_outline": "no reference outline"}


class PlotterHost:
    """A pyvista plotter and the Qt widget that shows it."""
    plotter: pv.Plotter
    widget: QWidget

    def on_interaction(self, callback: Callable[[], None]) -> None:
        raise NotImplementedError


class QtHost(PlotterHost):
    def __init__(self, parent: QWidget) -> None:
        from pyvistaqt import QtInteractor
        self.plotter = QtInteractor(parent)
        self.widget = self.plotter.interactor

    def on_interaction(self, callback: Callable[[], None]) -> None:
        self.plotter.iren.add_observer("InteractionEvent", lambda *_: callback())


class OffscreenHost(PlotterHost):
    """Test host: an off-screen plotter, an empty widget, no interaction."""

    def __init__(self, parent: QWidget) -> None:
        self.plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
        self.widget = QWidget(parent)

    def on_interaction(self, callback: Callable[[], None]) -> None:
        return None


class JobWorker(QThread):
    """Runs one job (a unit build or a preview) off the GUI thread; the result or the full traceback comes back as a signal."""
    progressed = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    crashed = pyqtSignal(str)

    def __init__(self, fn: Callable[[Callable[[int, int, str], None]], object], parent=None) -> None:
        super().__init__(parent)
        self.fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self.fn(lambda d, n, t: self.progressed.emit(d, n, t)))
        except Exception:
            self.crashed.emit(traceback.format_exc())


def _fmt(x: float | None, nd: int = 1) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


class GroupRf3DWindow(QMainWindow):
    def __init__(self, store: ViewerStore, host_factory: Callable[[QWidget], PlotterHost] = QtHost) -> None:
        super().__init__()
        self.store, self.cfg = store, store.cfg
        self.setWindowTitle("Groups of 5 single touches: receptive field without (0 %) and with (25 %) the coverage rule")
        self.bundle: UnitBundle | None = None
        self.worker: JobWorker | None = None       # the running job (None: idle)
        self.job: tuple | None = None               # ('unit', unit) or ('preview', unit, group_id)
        self._queued_unit: str | None = None        # the latest unit asked for while a job runs
        self._queued_preview: tuple[str, int] | None = None
        self._progress_text = ""
        self._rows: list[int] = []

        # left
        self.unit_combo = QComboBox()
        self.unit_combo.addItem("choose a neuron × contact type")
        for u in store.units:
            self.unit_combo.addItem(u, u)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(FILTERS))
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.status_label = QLabel("Choose a neuron × contact type. The first time takes about a minute and is then cached.")
        self.status_label.setWordWrap(True)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Neuron × contact type"))
        ll.addWidget(self.unit_combo)
        ll.addWidget(QLabel("Show"))
        ll.addWidget(self.filter_combo)
        ll.addWidget(self.table, 1)
        ll.addWidget(self.status_label)

        # centre
        self.centre_host, self.ref_host = host_factory(self), host_factory(self)
        self.group_scene = GroupScene(self.centre_host.plotter, self.cfg.drawing)
        self.ref_scene = ReferenceScene(self.ref_host.plotter, self.cfg.drawing)
        self.flat = FlatSwipe(self.cfg.drawing)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.centre_host.widget, "3-D skin")
        self.tabs.addTab(self.flat, "Flat 2-D, swipe")
        note = QLabel(NOTE)
        note.setWordWrap(True)
        self.map_radios = {MAP_GROUP_0: QRadioButton("Group map, 0 % (pipeline)"), MAP_GROUP_25: QRadioButton("Group map, 25 % (pipeline: identical to 0 %)"),
                           MAP_TWO_OF_FIVE: QRadioButton("Group map with the 2-of-5 rule (preview, not in the pipeline)")}
        self.map_radios[MAP_GROUP_0].setChecked(True)
        self.layer_boxes = {"out0": QCheckBox("outlines at 0 % (core, mid, foot)"), "out25": QCheckBox("outlines at 25 % (core, mid, foot)"),
                            "start0": QCheckBox("group start point at 0 %"), "start25": QCheckBox("group start point at 25 %"),
                            "pressed": QCheckBox("group's pressed area"), "ref_foot0": QCheckBox("reference foot at 0 %"),
                            "ref_foot25": QCheckBox("reference foot at 25 %")}
        for k, box in self.layer_boxes.items():
            box.setChecked(self.group_scene.layers[k])
            box.toggled.connect(lambda on, k=k: self.set_layer(k, on))
        for k, rb in self.map_radios.items():
            rb.toggled.connect(lambda on, k=k: on and self.set_map_choice(k))
        controls = QGroupBox("Layers")
        cl = QHBoxLayout(controls)
        c1, c2 = QVBoxLayout(), QVBoxLayout()
        for rb in self.map_radios.values():
            c1.addWidget(rb)
        for i, box in enumerate(self.layer_boxes.values()):
            (c1 if i < 2 else c2).addWidget(box)
        cl.addLayout(c1)
        cl.addLayout(c2)
        self.numbers = QTextBrowser()
        self.numbers.setMinimumHeight(190)
        centre = QWidget()
        cv = QVBoxLayout(centre)
        cv.addWidget(note)
        cv.addWidget(self.tabs, 1)
        cv.addWidget(controls)
        cv.addWidget(self.numbers)

        # right
        self.ref_variant = QComboBox()
        self.ref_variant.addItems(["without the coverage rule (0 %)", "with the coverage rule (25 %)"])
        self.ref_half = QComboBox()
        self.ref_half.addItems(["small-contact map", "large-contact map"])
        self.ref_text = QLabel("")
        self.ref_text.setWordWrap(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(QLabel("Reference of the neuron × contact type (camera linked to the centre view)"))
        rl.addWidget(self.ref_variant)
        rl.addWidget(self.ref_half)
        rl.addWidget(self.ref_host.widget, 1)
        rl.addWidget(self.ref_text)

        split = QSplitter()
        for w in (left, centre, right):
            split.addWidget(w)
        split.setSizes([430, 760, 480])
        self.setCentralWidget(split)

        # camera link: one camera object for both scenes, a redraw of the other view after each interaction
        self.ref_host.plotter.camera = self.centre_host.plotter.camera
        self.centre_host.on_interaction(self.ref_scene.render)
        self.ref_host.on_interaction(self.group_scene.render)

        self.refresh_unit_marks()
        self.unit_combo.currentIndexChanged.connect(self._unit_chosen)
        self.filter_combo.currentIndexChanged.connect(self.apply_filter)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.ref_variant.currentIndexChanged.connect(self._ref_changed)
        self.ref_half.currentIndexChanged.connect(self._ref_changed)

    def keyPressEvent(self, event) -> None:
        """Up/Down step through the visible groups when the focused widget does not use the key itself (the table steps natively)."""
        if event.key() in (Qt.Key_Down, Qt.Key_Up):
            self.step(1 if event.key() == Qt.Key_Down else -1)
            event.accept()
            return
        super().keyPressEvent(event)

    # -- unit
    def _unit_chosen(self, index: int) -> None:
        unit = self.unit_combo.itemData(index)
        if unit is not None:
            self.load_unit(unit, background=True)

    def refresh_unit_marks(self) -> None:
        """Mark every unit in the selector: ready (cached), not built, building, queued."""
        running = self.job[1] if self.job is not None and self.job[0] == "unit" else None
        for i in range(1, self.unit_combo.count()):
            u = self.unit_combo.itemData(i)
            mark = "building" if u == running else "queued" if u == self._queued_unit else "ready" if self.store.is_cached(u) else "not built"
            self.unit_combo.setItemText(i, f"{u}   [{mark}]")

    def load_unit(self, unit: str, background: bool) -> None:
        if unit not in self.store.units:
            raise ValueError(f"unknown unit {unit!r}")
        if not background:
            self.set_bundle(self.store.get(unit))
            return
        if self.worker is not None:
            self._queued_unit = unit                 # latest request wins; it starts when the running job ends
            self._show_state()
            self.refresh_unit_marks()
            return
        self._start(("unit", unit), lambda progress: self.store.get(unit, progress))

    # -- jobs
    def _start(self, job: tuple, fn) -> None:
        self.job = job
        self._progress_text = ""
        self.worker = JobWorker(fn, self)
        self.worker.progressed.connect(self._progress)
        self.worker.done.connect(self._job_done)
        self.worker.crashed.connect(self._job_crashed)
        self.worker.start()
        self._show_state()
        self.refresh_unit_marks()

    def _progress(self, done: int, total: int, text: str) -> None:
        job = self.job
        self._progress_text = f"building {job[1]}: {done} of {total} groups" if job is not None and job[0] == "unit" and total > 1 else text
        self._show_state()

    def _show_state(self) -> None:
        if self.worker is None:
            return
        job = self.job
        head = self._progress_text or (f"building {job[1]} ..." if job[0] == "unit" else f"computing the 2-of-5 preview of group {job[2]} ...")
        queued = [f"unit {self._queued_unit}"] if self._queued_unit else []
        if self._queued_preview:
            queued.append(f"2-of-5 preview of group {self._queued_preview[1]}")
        self.status_label.setText(head + (f"   |   queued: {', '.join(queued)}" if queued else ""))

    def _finish_job(self) -> tuple | None:
        job, w = self.job, self.worker
        self.worker, self.job = None, None
        if w is not None:
            w.wait()
        return job

    def _job_done(self, result) -> None:
        job = self._finish_job()
        if job[0] == "unit":
            if self._queued_unit is None or self._queued_unit == job[1]:
                self._queued_unit = None
                self.set_bundle(result)
        else:
            self._preview_ready(job[1], job[2], result)
        self.refresh_unit_marks()
        self._next_job()

    def _job_crashed(self, text: str) -> None:
        job = self._finish_job()
        log.error("job %s failed:\n%s", job, text)
        what = f"building {job[1]}" if job[0] == "unit" else f"the 2-of-5 preview of group {job[2]}"
        self.status_label.setText(f"ERROR while {what}: {text.strip().splitlines()[-1]}")
        self.numbers.setPlainText(f"ERROR while {what}\n\n{text}")
        self.refresh_unit_marks()
        self._next_job()

    def _next_job(self) -> None:
        if self._queued_unit is not None:
            unit, self._queued_unit = self._queued_unit, None
            self._start(("unit", unit), lambda progress: self.store.get(unit, progress))
        elif self._queued_preview is not None:
            unit, gid = self._queued_preview
            self._queued_preview = None
            if self.bundle is not None and self.bundle.unit == unit:
                self.ensure_preview()

    # -- the 2-of-5 preview, computed lazily per group
    def ensure_preview(self) -> None:
        if self.bundle is None or self.group_scene.map_choice != MAP_TWO_OF_FIVE:
            return
        gid = self.current_group_id()
        if gid is None:
            return
        g = self.bundle.group(gid)
        hit = self.store.cached_preview(self.bundle.unit, g)
        if hit is not None:
            self._preview_ready(self.bundle.unit, gid, hit)
        elif self.worker is not None:
            self._queued_preview = (self.bundle.unit, gid)
            self._show_state()
        else:
            unit = self.bundle.unit
            self._start(("preview", unit, gid), lambda progress: self.store.two_of_five(unit, g))

    def compute_preview_now(self, group_id: int) -> None:
        """Synchronous variant for tests and scripts."""
        g = self.bundle.group(group_id)
        self._preview_ready(self.bundle.unit, group_id, self.store.two_of_five(self.bundle.unit, g))

    def _preview_ready(self, unit: str, group_id: int, preview: np.ndarray) -> None:
        if self.bundle is None or self.bundle.unit != unit or self.current_group_id() != group_id:
            return
        self.group_scene.set_preview(group_id, preview)
        self.group_scene.render()
        self.flat.set_data(self.bundle, self.bundle.group(group_id), preview)
        self.status_label.setText(f"{unit}: 2-of-5 preview of group {group_id} ready.")

    def set_bundle(self, bundle: UnitBundle) -> None:
        self.bundle = bundle
        self.group_scene.set_unit(bundle)
        self.ref_scene.set_unit(bundle)
        self._fit_camera()
        self._fill_table()
        self.status_label.setText(f"{bundle.unit}: {len(bundle.groups)} groups; 25 % source: {bundle.source_25}. Up/Down arrow keys step through the groups.")
        self._ref_text()
        self.apply_filter()
        self.refresh_unit_marks()
        if bundle.groups:
            self.select_group(bundle.groups[0].group_id)

    def _fit_camera(self) -> None:
        """Look at the pressed region from the outside of the skin; both scenes share this camera."""
        b, m = self.bundle, self.group_scene.mapper
        field = np.zeros_like(b.groups[0].pressed)
        for g in b.groups:
            field |= g.pressed
        for ref in (b.ref0, b.ref25):
            for h in (ref.small, ref.large):
                if h.z is not None:
                    field |= np.isfinite(h.z)
        sel = np.nan_to_num(m.paint(field.astype(float))) > 0.5
        if not sel.any():
            raise ValueError(f"{b.unit}: no skin vertex lies in the region that has values")
        P, N = b.mesh.V[sel], m.normals[sel]
        focal = P.mean(0)
        normal = N.mean(0)
        normal /= np.linalg.norm(normal)
        span = float(np.ptp(P, axis=0).max())
        w, vec = np.linalg.eigh(np.cov((b.mesh.V - b.mesh.V.mean(0)).T))
        axis = vec[:, -1] - normal * float(vec[:, -1] @ normal)
        axis /= np.linalg.norm(axis)
        cam = self.centre_host.plotter.camera
        cam.focal_point = tuple(focal)
        cam.position = tuple(focal + normal * span * 2.2)
        cam.up = tuple(axis)
        self.centre_host.plotter.reset_camera_clipping_range()
        self.ref_host.plotter.reset_camera_clipping_range()

    # -- table
    def _fill_table(self) -> None:
        b = self.bundle
        self.table.blockSignals(True)
        self.table.setRowCount(len(b.groups))
        for r, g in enumerate(b.groups):
            cells = [str(g.group_id), str(g.n_small), f"{g.velocity_mm_s:.0f}", f"{g.depth_mm:.1f}", f"{g.area_mm2:.0f}", SHORT_STATUS[g.out0.status],
                     SHORT_STATUS[g.out25.status], "changed" if g.changed else ""]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, g.group_id)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def apply_filter(self, *_) -> None:
        if self.bundle is None:
            return
        mode = self.filter_combo.currentText()
        for r, g in enumerate(self.bundle.groups):
            show = {FILTERS[0]: True, FILTERS[1]: g.changed, FILTERS[2]: g.out0.status == "no_value_inside_reference",
                    FILTERS[3]: g.out25.status == "no_value_inside_reference"}[mode]
            self.table.setRowHidden(r, not show)
        cur = self.current_group_id()
        if cur is not None and self.table.isRowHidden(self._row_of(cur)):
            self.table.clearSelection()

    def visible_group_ids(self) -> list[int]:
        return [self.bundle.groups[r].group_id for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]

    def _row_of(self, group_id: int) -> int:
        for r, g in enumerate(self.bundle.groups):
            if g.group_id == group_id:
                return r
        raise KeyError(group_id)

    def current_group_id(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return None if not rows else self.bundle.groups[rows[0].row()].group_id

    def select_group(self, group_id: int) -> None:
        self.table.selectRow(self._row_of(group_id))
        self.table.scrollToItem(self.table.item(self._row_of(group_id), 0))

    def step(self, delta: int) -> None:
        if self.bundle is None:
            return
        ids = self.visible_group_ids()
        if not ids:
            return
        cur = self.current_group_id()
        i = ids.index(cur) + delta if cur in ids else (0 if delta > 0 else len(ids) - 1)
        self.select_group(ids[min(max(i, 0), len(ids) - 1)])

    def _row_selected(self) -> None:
        gid = self.current_group_id()
        if self.bundle is None or gid is None:
            return
        g = self.bundle.group(gid)
        self.group_scene.show_group(gid)
        self.group_scene.render()
        self.flat.set_data(self.bundle, g, self.store.cached_preview(self.bundle.unit, g))
        self.numbers.setHtml(self._numbers_html(g))
        self.ensure_preview()

    # -- controls
    def set_layer(self, layer: str, on: bool) -> None:
        self.group_scene.set_layer(layer, on)
        self.group_scene.render()

    def set_map_choice(self, choice: str) -> None:
        self.group_scene.set_map_choice(choice)
        self.group_scene.render()
        self.ensure_preview()

    def _ref_changed(self, *_) -> None:
        if self.bundle is None:
            return
        self.ref_scene.show("0" if self.ref_variant.currentIndex() == 0 else "25", "small" if self.ref_half.currentIndex() == 0 else "large")
        self.ref_scene.render()
        self._ref_text()

    def _ref_text(self) -> None:
        b = self.bundle
        parts = []
        for tag, ref in (("0 %", b.ref0), ("25 %", b.ref25)):
            for name in ("small", "large"):
                h = ref.half(name)
                areas = None
                if h.masks is not None:
                    areas = ", ".join(f"{z} {float(h.masks[z].sum() * np.prod(b.cell_mm)):.0f}" for z in ZONES)
                parts.append(f"{name}-contact at {tag}: {HALF_STATUS_WORDS[h.status]}, {h.n} single touches" + (f", areas (mm²): {areas}" if areas else f" ({h.reason})"))
        self.ref_text.setText("Colour: mean firing, one range for 0 % and 25 % of the same half. Core solid, mid dashed, foot dotted; the sphere is where the outline starts.\n"
                              + "\n".join(parts))

    def _numbers_html(self, g: GroupRec) -> str:
        b = self.bundle
        have25 = g.zone25 is not None

        rows = []
        rows.append(("status", html.escape(status_words(g.out0.status)), html.escape(status_words(g.out25.status))))
        rows.append(("distance start of the group to start of the reference (mm)", _fmt(b.start_distance_mm(g, "0")), _fmt(b.start_distance_mm(g, "25"))))
        a0, a25 = b.zone_areas_mm2(g.out0), b.zone_areas_mm2(g.out25)
        for z in ZONES:
            rows.append((f"{z} area (mm²)", _fmt(None if a0 is None else a0[z], 0), _fmt(None if a25 is None else a25[z], 0)))
        for z in ZONES:
            rows.append((f"mean firing in {z} (Hz)", _fmt(None if g.zone0 is None else g.zone0[z]),
                         _fmt(g.zone25[z]) if have25 else "not in a run (computed in the viewer)"))
        body = "".join(f"<tr><td>{n}</td><td>{x}</td><td>{y}</td></tr>" for n, x, y in rows)
        head = (f"<b>{html.escape(b.unit)}, group {g.group_id}</b>: 5 single touches ({g.n_small} small-contact), velocity {g.velocity_mm_s:.0f} mm/s, "
                f"depth {g.depth_mm:.1f} mm, area {g.area_mm2:.0f} mm². {'Changed between 0 % and 25 %.' if g.changed else 'No change between 0 % and 25 %.'}")
        return (f"{head}<table border='1' cellspacing='0' cellpadding='3'><tr><th></th><th>without the coverage rule (0 %)</th>"
                f"<th>with the coverage rule ({b.coverage_percent} %)</th></tr>{body}</table>")
