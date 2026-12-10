"""Flat 2-D swipe tab: two layers on the same grid and colour range, split by a draggable divider (left of it layer A, right of it layer B).

Layers: the group map with its outline at 0 % or at 25 %, the 2-of-5 preview map, and the neuron's reference (small or large half) at 0 % or 25 %.
The colour range is the one of the two chosen layers together. A matplotlib figure inside Qt; no 3-D here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import ZONES, Drawing
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import GroupRec, UnitBundle

ZONE_LINESTYLE = {"core": "-", "mid": "--", "foot": ":"}
CROP_MARGIN_MM = 6.0


@dataclass(frozen=True)
class FlatLayer:
    label: str
    z: np.ndarray | None
    masks: Mapping[str, np.ndarray] | None
    start: tuple[int, int] | None
    colour: str


def layers_for(bundle: UnitBundle, g: GroupRec | None, d: Drawing, preview: np.ndarray | None = None) -> dict[str, FlatLayer]:
    out: dict[str, FlatLayer] = {}
    if g is not None:
        out["Group map, outline at 0 %"] = FlatLayer("Group map, outline at 0 %", g.z, g.out0.masks, g.out0.seed, d.colour_0)
        out["Group map, outline at 25 %"] = FlatLayer("Group map, outline at 25 %", g.z, g.out25.masks, g.out25.seed, d.colour_25)
        if preview is not None:      # listed once the preview of this group exists (switch the 2-of-5 layer on in the 3-D tab to compute it)
            out["Group map with the 2-of-5 rule (preview, not in the pipeline), outline at 25 %"] = FlatLayer(
                "Group map with the 2-of-5 rule (preview, not in the pipeline), outline at 25 %", preview, g.out25.masks, g.out25.seed, d.colour_25)
    for half in ("small", "large"):
        for tag, ref, colour in (("0", bundle.ref0, d.colour_0), ("25", bundle.ref25, d.colour_25)):
            h = ref.half(half)
            out[f"Reference {half}-contact map, {tag} %"] = FlatLayer(f"Reference {half}-contact map, {tag} %", h.z, h.masks, h.start, colour)
    return out


class FlatSwipe(QWidget):
    def __init__(self, drawing: Drawing, parent=None) -> None:
        super().__init__(parent)
        self.drawing = drawing
        self.bundle: UnitBundle | None = None
        self.group: GroupRec | None = None
        self.layers: dict[str, FlatLayer] = {}
        self.fig = Figure(figsize=(6, 5))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.left, self.right = QComboBox(), QComboBox()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        top = QHBoxLayout()
        for text, w in (("Left of the divider:", self.left), ("right of the divider:", self.right)):
            top.addWidget(QLabel(text))
            top.addWidget(w, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.slider)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.note)
        for w in (self.left, self.right):
            w.currentIndexChanged.connect(self.redraw)
        self.slider.valueChanged.connect(self.redraw)
        self.n_artists = 0

    def set_data(self, bundle: UnitBundle, g: GroupRec | None, preview: np.ndarray | None = None) -> None:
        keep = (self.left.currentText(), self.right.currentText())
        self.bundle, self.group = bundle, g
        self.layers = layers_for(bundle, g, self.drawing, preview)
        for w, k in zip((self.left, self.right), keep):
            w.blockSignals(True)
            w.clear()
            w.addItems(list(self.layers))
            if k in self.layers:
                w.setCurrentText(k)
            w.blockSignals(False)
        if not keep[0]:
            self.left.setCurrentText("Reference small-contact map, 0 %")
            self.right.setCurrentText("Reference small-contact map, 25 %")
        self.redraw()

    def divider_u_mm(self) -> float:
        u = self.bundle.u_mm
        return float(u[0] + (u[-1] - u[0]) * self.slider.value() / self.slider.maximum())

    def redraw(self, *_) -> None:
        if self.bundle is None:
            return
        b = self.bundle
        la, lb = self.layers[self.left.currentText()], self.layers[self.right.currentText()]
        ax = self.ax
        ax.clear()
        zs = [l.z for l in (la, lb) if l.z is not None]
        if not zs:
            raise ValueError("neither chosen layer has a map")
        fin = [np.isfinite(z) for z in zs]
        vals = np.concatenate([z[f] for z, f in zip(zs, fin)])
        lo, hi = float(vals.min()), float(vals.max())
        ii, jj = np.nonzero(np.any(fin, axis=0))
        box = (b.u_mm[ii.min()] - CROP_MARGIN_MM, b.u_mm[ii.max()] + CROP_MARGIN_MM, b.v_mm[jj.min()] - CROP_MARGIN_MM, b.v_mm[jj.max()] + CROP_MARGIN_MM)
        du, dv = float(b.u_mm[1] - b.u_mm[0]), float(b.v_mm[1] - b.v_mm[0])
        extent = [b.u_mm[0] - du / 2, b.u_mm[-1] + du / 2, b.v_mm[0] - dv / 2, b.v_mm[-1] + dv / 2]
        d = self.divider_u_mm()
        left_clip = Rectangle((box[0], box[2]), d - box[0], box[3] - box[2], transform=ax.transData)
        right_clip = Rectangle((d, box[2]), box[1] - d, box[3] - box[2], transform=ax.transData)
        n = 0
        for layer, clip in ((la, left_clip), (lb, right_clip)):
            if layer.z is not None:
                im = ax.imshow(layer.z.T, origin="lower", extent=extent, cmap=self.drawing.colormap, vmin=lo, vmax=hi, interpolation="nearest")
                im.set_clip_path(clip)
                n += 1
            if layer.masks is not None:
                for z in ZONES:
                    cs = ax.contour(b.u_mm, b.v_mm, layer.masks[z].T.astype(float), levels=[0.5], colors=layer.colour, linestyles=ZONE_LINESTYLE[z], linewidths=1.6)
                    cs.set_clip_path(clip)
                    n += 1
            if layer.start is not None:
                mk = ax.plot(b.u_mm[layer.start[0]], b.v_mm[layer.start[1]], marker="X", ms=10, color=layer.colour, mec="black")[0]
                mk.set_clip_path(clip)
                n += 1
        ax.axvline(d, color="black", lw=1.2)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect("equal")
        ax.set_xlabel("mm along the forearm surface (u)", fontsize=8)
        ax.set_ylabel("mm (v)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title(f"left: {la.label}\nright: {lb.label}\ncolour range {lo:.1f} to {hi:.1f} Hz for both", fontsize=8)
        self.note.setText("Outlines: solid = core, dashed = mid, dotted = foot. X = where the outline starts. White = without the coverage rule, orange = with it.")
        self.n_artists = n
        self.canvas.draw_idle()
