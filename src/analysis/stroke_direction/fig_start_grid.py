"""Figure 3: one panel per neuron, every analysed stroke as a triangle at (stroke start position, hotspot position), both in mm along the arm from the neuron's average hotspot (positive toward
the wrist). Distal-going = filled triangle pointing up, proximal-going = hollow triangle pointing down. Dotted diagonal: hotspot at the stroke start; thick dashed lines: the average hotspot."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .config import Neurons  # noqa: E402
from .figure_layout import Registry, trim_axes  # noqa: E402


def render_start_grid(strokes: pd.DataFrame, neurons: Neurons, cfg: dict, path: Path) -> pd.DataFrame:
    """Draw figure 3 into `path`. Returns, per neuron, how many points lie beyond the trimmed y spine and the x spine (they are still drawn)."""
    fg, gr = cfg["figure"], cfg["figure"]["grid"]
    pcol, dcol = fg["proximal_color"], fg["distal_color"]
    order = list(neurons.ids)
    ncol = 4
    nrow = -(-(len(order) + 1) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=tuple(gr["figsize_in"]))
    axs = axs.ravel()
    reg = Registry()
    for i, n in enumerate(order):
        ax = axs[i]
        q = strokes[strokes.neuron == n]
        for g, mk, col, filled in (("proximal", fg["proximal_marker"], pcol, False), ("distal", fg["distal_marker"], dcol, True)):
            s = q[q.direction == g]
            ax.scatter(s.start_along, s.hot_along, s=gr["marker_size"], marker=mk, facecolors=col if filled else "none", edgecolors=col, alpha=gr["marker_alpha"], lw=0.8)
        ax.axhline(0, color="k", lw=1.8, ls="--")
        ax.axvline(0, color="k", lw=1.8, ls="--")
        ax.annotate("", xy=(0.80, 0.06), xytext=(0.20, 0.06), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.2))
        tdx = ax.text(0.83, 0.06, "distal", transform=ax.transAxes, ha="left", va="center", fontsize=8)
        tpx = ax.text(0.17, 0.06, "proximal", transform=ax.transAxes, ha="right", va="center", fontsize=8)
        reg.add("x cue word", tdx, ax)
        reg.add("x cue word", tpx, ax)
        lo, hi = gr["diagonal_mm"]
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=1, ls=":")
        ax.set_title(neurons.label[n], color=neurons.color[n], fontweight="bold")
        if i % ncol == 0:
            ax.set_ylabel("hotspot (mm from average)")
        if i >= len(order) - ncol:
            ax.set_xlabel("stroke start (mm from average)")
    for ax in axs[len(order) + 1:]:
        ax.axis("off")
    ax = axs[len(order)]
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker=fg["proximal_marker"], color=pcol, mfc="white", ls="", ms=8, label="proximal"), Line2D([], [], marker=fg["distal_marker"], color=dcol, ls="", ms=8, label="distal"),
                       Line2D([], [], color="k", lw=1.8, ls="--", label="average hotspot"), Line2D([], [], color="0.4", ls=":", label="hotspot = start")], loc="center", frameon=False, fontsize=13)
    for i, n in enumerate(order):
        trim_axes(axs[i], gr["ticks_mm"], reg, fs=8)
    fig.tight_layout()
    reg.check(fig)
    rows = []
    for i, n in enumerate(order):
        q = strokes[strokes.neuron == n]
        x0, x1 = axs[i].spines["bottom"].get_bounds()
        y0, y1 = min(gr["ticks_mm"]), max(gr["ticks_mm"])
        rows.append(dict(neuron=neurons.label[n], n_points=len(q), y_beyond_spine=int(((q.hot_along < y0) | (q.hot_along > y1)).sum()), x_beyond_spine=int(((q.start_along < x0) | (q.start_along > x1)).sum())))
    fig.savefig(path, dpi=gr["dpi"])
    plt.close(fig)
    return pd.DataFrame(rows)
