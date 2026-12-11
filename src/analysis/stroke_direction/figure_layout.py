"""Layout helpers shared by the two figures: trimmed distal/proximal arrow spine, collision check of the registered artists, and the geometry of the ink-aligned significance labels."""
from __future__ import annotations

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
from matplotlib.textpath import TextPath

MINUS = "−"


def fmt_tick(t: float) -> str:
    s = f"{abs(t):g}"
    return MINUS + s if t < 0 else ("+" + s if t > 0 else "0")


def significance_label(p: float) -> str:
    """Level of a Holm-corrected p: *** < 0.001, ** < 0.01, * < 0.05, ns; NaN (neuron not tested) = 'n<10'."""
    if not np.isfinite(p):
        return "n<10"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def text_ink_center_pt(text: str, size_pt: float) -> float:
    """Vertical centre of the ink of a text label above its baseline, points (from the glyph outline, not the text box)."""
    e = TextPath((0, 0), text, size=size_pt, prop=FontProperties()).get_extents()
    return float((e.y0 + e.y1) / 2)


def star_offsets_pt(k: int, spacing_pt: float) -> list[float]:
    """Horizontal offsets of k asterisks centred on the label position, points."""
    return [(j - (k - 1) / 2) * spacing_pt for j in range(k)]


class Registry:
    """Artists whose bounding boxes must not overlap each other, a tick label or another panel."""

    def __init__(self):
        self.items = []

    def add(self, kind, artist, ax):
        self.items.append((kind, artist, ax))

    def check(self, fig) -> int:
        """Raise if any registered artist (labels, legends, arrow-end words and heads, titles, bars) overlaps another one, a visible tick or axis label, or a panel other than its own.
        Returns the number of artists checked."""
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        items = [(k, a, ax) for k, a, ax in self.items if a.axes is None or a.axes.figure is fig]
        seen = {id(a) for _, a, _ in items}
        for ax in fig.axes:
            lg = ax.get_legend()
            if lg is not None and id(lg) not in seen:
                items.append(("legend", lg, ax))
        boxes = [(k, a, ax, a.get_window_extent(r)) for k, a, ax in items]
        obstacles = []
        for ax in fig.axes:
            obstacles += [t for t in ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label, ax.title] if t.get_visible() and t.get_text()]
        for i, (k, a, ax, b) in enumerate(boxes):
            for j in range(i + 1, len(boxes)):
                if b.overlaps(boxes[j][3]):
                    raise ValueError(f"{k} overlaps {boxes[j][0]} ({getattr(a, 'get_text', lambda: '')()!r} / {getattr(boxes[j][1], 'get_text', lambda: '')()!r})")
            for t in obstacles:
                if b.overlaps(t.get_window_extent(r)):
                    raise ValueError(f"{k} {getattr(a, 'get_text', lambda: '')()!r} overlaps the text {t.get_text()!r}")
            for o in fig.axes:
                if o.get_visible() and o.axison and o is not ax and b.overlaps(o.get_window_extent(r)):
                    raise ValueError(f"{k} overlaps another panel")
        n = len(boxes)
        self.items.clear()
        return n


def hide_frame(ax) -> None:
    """Hide the top and right spines (matplotlib draws them by default; they appear as a black line along the top and the right of the plot)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def trim_axes(ax, yticks, reg: Registry, off=8, fs=9, xbounds=None, word_gap=9, size_pt=8, extension=0.0):
    """y spine = the double-headed distal/proximal arrow: spine trimmed to the tick range with an arrowhead at each end, 'distal' beyond the top end and 'proximal' beyond the bottom end,
    light-grey dashed lines at the non-zero ticks across the plot width (the arrow ends `extension` beyond the outermost ticks), y and x spines moved outward so they do not meet at the corner, x spine trimmed to xbounds."""
    fig = ax.figure
    ax.set_yticks(yticks)
    ax.set_yticklabels([fmt_tick(t) for t in yticks])
    ymin, ymax = min(yticks) - extension, max(yticks) + extension       # the arrow runs `extension` beyond the outermost tick
    hide_frame(ax)
    for t in yticks:
        if t != 0:
            ax.axhline(t, color="0.82", lw=0.8, ls="--", zorder=0)
    ax.spines["left"].set_position(("outward", off))
    ax.spines["left"].set_bounds(ymin, ymax)
    ax.spines["bottom"].set_position(("outward", off))
    if xbounds is None:
        x0, x1 = ax.get_xlim()
        xt = [t for t in ax.get_xticks() if x0 <= t <= x1]
        xbounds = (min(xt), max(xt))
    ax.spines["bottom"].set_bounds(*xbounds)
    tr = blended_transform_factory(ax.transAxes + ScaledTranslation(-off / 72, 0, fig.dpi_scale_trans), ax.transData)
    h1, = ax.plot([0], [ymax], marker="^", ms=size_pt, color="k", ls="", clip_on=False, transform=tr, zorder=6)
    h2, = ax.plot([0], [ymin], marker="v", ms=size_pt, color="k", ls="", clip_on=False, transform=tr, zorder=6)
    t1 = ax.annotate("distal", xy=(0, ymax), xycoords=tr, xytext=(0, word_gap), textcoords="offset points", ha="center", va="bottom", fontsize=fs, annotation_clip=False)
    t2 = ax.annotate("proximal", xy=(0, ymin), xycoords=tr, xytext=(0, -word_gap), textcoords="offset points", ha="center", va="top", fontsize=fs, annotation_clip=False)
    for kind, art in (("head", h1), ("head", h2), ("word", t1), ("word", t2)):
        reg.add(kind, art, ax)
