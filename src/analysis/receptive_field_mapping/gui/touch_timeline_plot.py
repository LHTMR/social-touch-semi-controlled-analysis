"""Time-series row of the Touch Playback Explorer: contact depth (left axis, mm) and IFF (right axis, Hz) of the current single touch.

x = ms from the first contact frame over the trimmed contact window. Depth is plotted at the Kinect frames, IFF at every 1 kHz row (see
``data.touch_playback_info.timeline_series``); nothing is resampled. The red line marks the displayed frame and is the only artist redrawn per
frame (blitting), so playback does not trigger a full replot.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from analysis.receptive_field_mapping.data.touch_playback_data import TouchEvent
from analysis.receptive_field_mapping.data.touch_playback_info import timeline_series

DEPTH_COLOR = "#1f77b4"
IFF_COLOR = "#2ca02c"
FRAME_LINE_COLOR = "red"
DEPTH_AXIS_LABEL = "Penetration depth (mm)"
IFF_AXIS_LABEL = "IFF (Hz)"
X_AXIS_LABEL = "Time from first contact frame (ms)"


MARGIN_FRACTION = 0.05


def axis_limits(values: np.ndarray, *, zero_ymax: float = 1.0) -> tuple:
    """y-limits of one axis: the range of *values* (the single touch's own data over its trimmed window) plus a 5 % margin on each side.

    Explicit ranges where the data span no range: no samples -> (0, zero_ymax); all samples 0 -> (0, zero_ymax); any other constant c -> c - 1 .. c + 1.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (0.0, zero_ymax)
    lo, hi = float(v.min()), float(v.max())
    if hi == lo:
        return (0.0, zero_ymax) if lo == 0.0 else (lo - 1.0, lo + 1.0)
    m = MARGIN_FRACTION * (hi - lo)
    return (lo - m, hi + m)


class TouchTimelinePlot(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 2))
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self.figure.subplots_adjust(left=0.06, right=0.94, bottom=0.3, top=0.95)
        self.ax_depth = self.figure.add_subplot(111)
        self.ax_iff = self.ax_depth.twinx()
        self.ax_depth.set_xlabel(X_AXIS_LABEL)
        self.ax_depth.set_ylabel(DEPTH_AXIS_LABEL, color=DEPTH_COLOR)
        self.ax_iff.set_ylabel(IFF_AXIS_LABEL, color=IFF_COLOR)
        self.ax_depth.tick_params(axis="y", colors=DEPTH_COLOR)
        self.ax_iff.tick_params(axis="y", colors=IFF_COLOR)
        (self.depth_line,) = self.ax_depth.plot([], [], "-o", color=DEPTH_COLOR, ms=3, lw=1.2, label="Contact depth (Kinect frames)")
        (self.iff_line,) = self.ax_iff.plot([], [], "-", color=IFF_COLOR, lw=1.0, label="IFF (1 kHz)")
        self.frame_line = self.ax_iff.axvline(0, color=FRAME_LINE_COLOR, lw=1.2, animated=True)
        self.legend = self.ax_iff.legend(handles=[self.depth_line, self.iff_line], loc="upper right", fontsize=8, framealpha=0.85)
        self._background = None
        self.x_range = (0.0, 1.0)
        self.frame_x = 0.0
        self.canvas.mpl_connect("draw_event", self._on_draw)

    def _on_draw(self, _event) -> None:
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.ax_iff.draw_artist(self.frame_line)

    def set_touch(self, touch: Optional[TouchEvent]) -> None:
        """Replot for *touch* (the trimmed single touch), or blank when None (no contact frame)."""
        if touch is None:
            for line in (self.depth_line, self.iff_line):
                line.set_data([], [])
            self.x_range = (0.0, 1.0)
        else:
            td, depth, ti, iff = timeline_series(touch)
            self.depth_line.set_data(td, depth)
            self.iff_line.set_data(ti, iff)
            self.x_range = (0.0, float(max(len(touch.frame_iff) - 1, 1)))
        self.ax_depth.set_xlim(*self.x_range)
        # y-limits of both axes follow this single touch's own data; fixed while it plays (only the red line moves).
        self.ax_depth.set_ylim(*axis_limits(self.depth_line.get_ydata()))
        self.ax_iff.set_ylim(*axis_limits(self.iff_line.get_ydata()))
        self.frame_x = 0.0
        self.frame_line.set_xdata([0.0, 0.0])
        self.canvas.draw()

    def set_frame(self, frame_idx: int) -> None:
        """Move the red line to *frame_idx* (ms from the first contact frame); only that artist is redrawn."""
        self.frame_x = float(frame_idx)
        self.frame_line.set_xdata([self.frame_x, self.frame_x])
        if self._background is None:
            self.canvas.draw()
            return
        self.canvas.restore_region(self._background)
        self.ax_iff.draw_artist(self.frame_line)
        self.canvas.blit(self.figure.bbox)
