"""Figure 1: per neuron, the hotspot position of proximal-going and distal-going strokes along the arm (mm from the neuron's average hotspot, positive toward the wrist).

Per neuron one pair: half violin of the single-stroke positions | proximal triangle (hollow, pointing down) | distal triangle (filled, pointing up) | half violin; triangle = mean, error bar =
95 % interval of the mean (not the spread). One row of significance labels above the data (Holm-corrected label-shuffle test of distal versus proximal), ink-aligned: asterisks are geometric
markers centred on the row, text labels are shifted so the ink centre sits on the row. No x axis: a bar and the name in the neuron-type colour under each pair, every other neuron on a grey band.
The y spine is the trimmed distal/proximal double arrow with dashed lines at the non-zero ticks."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from .config import Neurons  # noqa: E402
from .figure_layout import Registry, significance_label, star_offsets_pt, text_ink_center_pt, trim_axes  # noqa: E402


def half_violin(ax, vals, base, side, color, vis, width, alpha):
    """Half violin of the single-stroke positions (Scott bandwidth) drawn over the data range only and clipped to the visible range `vis`; the peak of the density over the whole data range
    has the same width for every violin. side = -1 to the left of `base`, +1 to the right. Returns the share of strokes outside `vis`."""
    v = np.asarray(vals, float)
    kde = gaussian_kde(v, bw_method="scott")
    peak = kde(np.linspace(v.min(), v.max(), 400)).max()
    lo, hi = max(v.min(), vis[0]), min(v.max(), vis[1])
    y = np.linspace(lo, hi, 200)
    ax.fill_betweenx(y, base, base + side * width * kde(y) / peak, facecolor=color, alpha=alpha, edgecolor=color, linewidth=0.8, zorder=1)
    return float(np.mean((v < vis[0]) | (v > vis[1])))


def measure_label_ink(fig, ax, labels, row_y, dpi, zone_pt=9.0):
    """Vertical centre of the dark ink of every significance label on a high-resolution render, points above (+) the row line. `labels` = {neuron: x position}."""
    old = fig.get_dpi()
    fig.set_dpi(dpi)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    H = img.shape[0]
    ppp = dpi / 72.0
    cen = {}
    for n, x in labels.items():
        xd, yd = ax.transData.transform((x, row_y))
        x0, x1 = int(xd - 16 * ppp), int(xd + 16 * ppp)
        y0, y1 = int(H - yd - zone_pt * ppp), int(H - yd + zone_pt * ppp)
        rows = np.where((img[y0:y1, x0:x1].max(axis=2) < 100).any(axis=1))[0]
        if len(rows) == 0:
            raise ValueError(f"no ink found for the significance label of {n}")
        cen[n] = ((H - yd) - (y0 + (rows.min() + rows.max() + 1) / 2)) / ppp
    fig.set_dpi(old)
    return cen


def render_summary(groups: pd.DataFrame, diff: pd.DataFrame, strokes: pd.DataFrame, neurons: Neurons, cfg: dict, path: Path) -> dict:
    """Draw figure 1 into `path`. groups = groups_table, diff = direction_difference_table, strokes = analysed strokes. Returns {'outside': DataFrame share of strokes outside the visible
    range per neuron and direction, 'label_ink_centres_pt': {...}, 'label_spread_pt': float, 'artists_checked': int}. Raises if the layout check or the label alignment fails."""
    fg = cfg["figure"]
    order = list(neurons.ids)
    pcol, dcol = fg["proximal_color"], fg["distal_color"]
    vis = tuple(fg["visible_range_mm"])
    u = (vis[1] - vis[0]) / 20.0                                  # one drawing unit
    dx = fg["pair_distance_pt"] / 2 / fg["points_per_x_unit"]     # half distance between the proximal and distal centre lines, x units
    pxu = fg["points_per_x_unit"]
    reg = Registry()
    fig, ax = plt.subplots(figsize=tuple(fg["figsize_in"]))
    dd = diff.set_index("neuron")
    outside = []
    for i, n in enumerate(order):
        for g, mk, col, filled, off in (("proximal", fg["proximal_marker"], pcol, False, -dx), ("distal", fg["distal_marker"], dcol, True, dx)):
            r = groups[(groups.neuron == n) & (groups.group == g)].iloc[0]
            ax.errorbar([i + off], [r.shift_mean], yerr=[[r.shift_mean - r.shift_lo], [r.shift_hi - r.shift_mean]], fmt=mk, color=col, mfc=col if filled else "white", mec=col,
                        ms=fg["marker_size_pt"], capsize=3, lw=1.3, zorder=3 if filled else 4)
            v = strokes[(strokes.neuron == n) & (strokes.direction == g)].hot_along.to_numpy()
            frac = half_violin(ax, v, i + off, -1 if g == "proximal" else 1, col, vis, fg["violin_peak_width"], fg["violin_alpha"])
            outside.append(dict(neuron=neurons.label[n], direction=g, n=len(v), pct_outside=100 * frac, visible_lo=vis[0], visible_hi=vis[1]))
    ax.axhline(0, color=fg["zero_line"]["color"], lw=fg["zero_line"]["lw"], ls="--", zorder=1)
    ax.set_ylabel("hotspot (mm from average)")
    # one row of significance labels above the data and above every error bar
    row_y = max(vis[1], float(groups[groups.group != "both"].shift_hi.max())) + 0.3 * u
    fs = fg["label_font_pt"]
    label_x = {}
    for i, n in enumerate(order):
        lab = significance_label(dd.loc[n, "p_perm_holm"])
        if lab in ("ns", "n<10"):
            art = ax.annotate(lab, xy=(i, row_y), xytext=(0, -text_ink_center_pt(lab, fs)), textcoords="offset points", ha="center", va="baseline", fontsize=fs, zorder=5, annotation_clip=False)
        else:
            art, = ax.plot([i + o / pxu for o in star_offsets_pt(len(lab), fg["star_spacing_pt"])], [row_y] * len(lab), ls="", marker=(6, 2, 0), ms=fg["star_height_pt"],
                           mew=fg["star_line_width"], color="k", zorder=5, clip_on=False)
        label_x[neurons.label[n]] = i
        reg.add("significance label", art, ax)
    # neuron bars and names under the pairs, grey band behind every other neuron
    by = vis[0] - 1.0 * u
    for i, n in enumerate(order):
        col = neurons.color[n]
        bar, = ax.plot([i - dx - fg["violin_peak_width"], i + dx + fg["violin_peak_width"]], [by, by], color=col, lw=5, solid_capstyle="butt", zorder=4)
        idt = ax.text(i, by - 0.35 * u, neurons.label[n], ha="center", va="top", fontsize=fs, fontweight="bold", color=col, zorder=4)
        reg.add("neuron bar", bar, ax)
        reg.add("neuron name", idt, ax)
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color=fg["band_color"], lw=0, zorder=-5)
    ax.set_ylim(by - 2.9 * u, row_y + 2.0 * u)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ext = fg["arrow_extension_mm"]
    if max(abs(t) for t in fg["arrow_ticks_mm"]) + ext > vis[1] or ext < 0:
        raise ValueError("the arrow must end inside the visible range")
    trim_axes(ax, fg["arrow_ticks_mm"], reg, xbounds=(-0.4, len(order) - 0.6), extension=ext)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax.xaxis.set_visible(False)
    h = [Line2D([], [], marker=fg["proximal_marker"], color=pcol, mfc="white", ls="", ms=8, label="proximal"), Line2D([], [], marker=fg["distal_marker"], color=dcol, ls="", ms=8, label="distal"),
         Line2D([], [], color=fg["zero_line"]["color"], ls="--", lw=fg["zero_line"]["lw"], label="average hotspot")]
    lg1 = ax.legend(handles=h, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handletextpad=0.4, columnspacing=1.2)
    ax.add_artist(lg1)
    types = list(neurons.type_order)
    missing = [t for t in types if t not in cfg["type_colors"]]
    if missing or set(types) != set(neurons.type.values()):
        raise ValueError(f"neuron types without a colour or missing in the legend: {missing}")
    ax.legend(handles=[Line2D([], [], color=cfg["type_colors"][t], lw=5, solid_capstyle="butt", label=t) for t in types], ncol=len(types), loc="lower right", bbox_to_anchor=(1.0, 1.0),
              frameon=False, handlelength=1.2, handletextpad=0.4, columnspacing=1.0)
    reg.add("legend", lg1, ax)
    fig.tight_layout()
    fig.canvas.draw()
    measured = 2 * dx * (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]) * 72 / fig.dpi
    if abs(measured - fg["pair_distance_pt"]) > 0.15:
        raise ValueError(f"pair distance is {measured:.2f} pt, configured {fg['pair_distance_pt']} pt: points_per_x_unit does not match the layout")
    cen = measure_label_ink(fig, ax, label_x, row_y, fg["label_check_dpi"])
    spread = max(cen.values()) - min(cen.values())
    if spread > fg["label_alignment_tolerance_pt"]:
        raise ValueError(f"significance label ink centres spread over {spread:.2f} pt")
    n_chk = reg.check(fig)
    fig.savefig(path, dpi=fg["dpi"], bbox_inches="tight")
    plt.close(fig)
    return dict(outside=pd.DataFrame(outside), label_ink_centres_pt=cen, label_spread_pt=float(spread), artists_checked=n_chk, pair_distance_pt=float(measured))
