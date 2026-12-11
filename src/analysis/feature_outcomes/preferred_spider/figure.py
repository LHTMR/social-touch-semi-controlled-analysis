"""The final preferred-versus-not-preferred spider figure (planned main figure of the groups-of-5 paper). Decisions and reasons: docs/figures/preferred_vs_unpreferred_spider.md.

Fixed design (no style options): one outcome (mean peak IFF, the instantaneous firing frequency); 174 mm wide at 300 dpi; Arial; values 6 pt, IFF values and legend
7 pt, everything else 8 pt, panel letters 9 pt; no transparency; no sentences on the canvas. Row 1 stroke, row 2 tap, columns N1..N11 (name in the neuron-type
colour). One spider per neuron x contact type with the axes velocity (up), depth (lower left), area (lower right, logarithmic), each from the unit's own minimum
(inner triangle) to its own maximum. Preferred mean triangle dark red with filled dots, not preferred dark blue with open dots, overlaid. Black value columns
without brackets, NOT PREFERRED at the left and PREFERRED at the right, each tied to an edge of its triangle by a thin line in the triangle's colour. Two IFF bars
per spider (not preferred on top). Units with fewer groups than ``few_groups_below`` keep their colours and carry a grey 45 degree hatch inside the spider's outer
triangle. A light grey band stands behind N2, N4, ..., N10.
Every check raises: width, font floor, texts inside the canvas and not on each other, no vertex or edge under a value column, no leader line through a value column,
leader end margin, hatch not under a number.
"""
from __future__ import annotations

import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle

from analysis.feature_outcomes.preferred_spider import geometry as geo
from analysis.feature_outcomes.preferred_spider.combination import CONTACTS, FEATS, FSHORT
from analysis.feature_outcomes.preferred_spider.config import SpiderConfig

TYPE_COLOUR = {"SAI": "#E69F00", "SAII": "#56B4E9", "CT": "#009E73", "Field": "#0072B2", "HFA": "#D55E00"}
COL = {"preferred": "#B2182B", "not_preferred": "#253494"}   # dark red, dark indigo blue; neither is a neuron-type colour
WORD = {"preferred": "Preferred", "not_preferred": "Not preferred"}
AXC = "#8a8a8a"
BAND = "#F2F2F2"
HATCH = dict(color="#B4B4B4", lw=0.5, step=1.0)
VEC_NAMES = ("velocity (mm/s)", "depth (mm)", "area (mm²)")   # rows of a value column = order of FEATS
MIN_FONT = 6
FS_VEC, FS_IFF, PITCH, LIFT, R = 6, 7, 2.3, 4.2, 7.9
INK = 0.75  # digits have no descender: their ink is about three quarters of the font's line box
LEFT, RIGHT = "not_preferred", "preferred"
LABELS = [f"N{i}" for i in range(1, 12)]


# ------------------------------------------------------------------------------------------------------------------------------ text helpers
def fmt(i: int, v: float) -> str:
    if i == 1:
        return f"{v:.1f}"
    if i == 2 and round(v) >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{v:.0f}"


def text_w(fig, ax, s: str, fs: float) -> float:
    t = ax.text(0, 0, s, fontsize=fs)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


def is_number(s: str) -> bool:
    return bool(s) and all(ch in "0123456789." for ch in s)


def check_texts(fig, ax, tag: str) -> None:
    """Every text inside the canvas and not on another text (the line box of pure numbers is reduced to the height of the digits)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        b = t.get_window_extent(rend)
        cut = (1 - INK) / 2 * b.height if is_number(t.get_text()) else 0.0
        items.append((t.get_text(), b.x0, b.y0 + cut, b.x1, b.y1 - cut))
    for s, x0, y0, x1, y1 in items:
        if x0 < fb.x0 - 0.5 or x1 > fb.x1 + 0.5 or y0 < fb.y0 - 0.5 or y1 > fb.y1 + 0.5:
            raise ValueError(f"{tag}: text '{s}' leaves the canvas")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if min(a[3], b[3]) - max(a[1], b[1]) > 0.5 and min(a[4], b[4]) - max(a[2], b[2]) > 0.5:
                raise ValueError(f"{tag}: texts overlap: '{a[0]}' and '{b[0]}'")


# ------------------------------------------------------------------------------------------------------------------------------ drawing helpers
def draw_axes(ax, cx, cy, Rr, colour: str) -> None:
    ax.plot(*geo.closed(geo.tri(cx, cy, Rr, [geo.HOLE] * 3)).T, color=colour, lw=0.5, zorder=1, solid_joinstyle="miter")
    for i in range(3):
        a, b = geo.axis_point(cx, cy, Rr, i, 0), geo.axis_point(cx, cy, Rr, i, 1)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=0.5, zorder=1)
        n = geo.unit_vec(np.rad2deg(geo.ANG[i]) + 90)
        ax.plot([b[0] - 0.6 * n[0], b[0] + 0.6 * n[0]], [b[1] - 0.6 * n[1], b[1] + 0.6 * n[1]], color=colour, lw=0.5, zorder=1)


def draw_vector(ax, x0, y0, wv, texts, colour, fs, pitch, align: str = "center"):
    """Column of values stacked without brackets. Returns its box (mm)."""
    h = pitch * len(texts)
    for j, s in enumerate(texts):
        xt = {"center": x0 + wv / 2, "left": x0 + 0.8}[align]
        ax.text(xt, y0 + pitch * (j + 0.5), s, fontsize=fs, color=colour, ha=align, va="center", zorder=9)
    return (x0, y0 - 0.1, x0 + wv, y0 + h + 0.1)


def hatch_polygon(ax, poly: np.ndarray, color: str, lw: float, step: float) -> None:
    """Real 45 degree lines (no transparency) clipped to a polygon."""
    clip = Polygon(poly, closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    x0, y0, x1, y1 = poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()
    for c in np.arange(x0 - (y1 - y0), x1 + step, step):
        (ln,) = ax.plot([c, c + (y1 - y0)], [y1, y0], color=color, lw=lw, zorder=0.5, solid_capstyle="butt")
        ln.set_clip_path(clip)


def mark_few(ax, cx, cy, boxes, tag: str) -> None:
    """Hatch inside the spider's outer triangle only, so that every number stays on a plain surface (checked)."""
    outer = geo.tri(cx, cy, R, [1] * 3)
    for b in boxes:
        if any(geo.seg_hits_box(outer[j], outer[(j + 1) % 3], b) for j in range(3)):
            raise ValueError(f"{tag}: a value column is not on plain white")
    hatch_polygon(ax, outer, **HATCH)


def draw_pair(ax, pts, boxes, anchors, tag: str, stats: dict) -> None:
    """Triangles and leader lines (in the triangle's colour) with the checks."""
    for key, other in ((RIGHT, LEFT), (LEFT, RIGHT)):
        score, a, p, k = geo.leader(anchors[key], pts[key], pts[other])
        if not geo.edge_margin_ok(pts[key], k, p):
            raise ValueError(f"{tag}: the leader line of the {key} column ends too close to a vertex")
        for b in boxes.values():
            if geo.seg_hits_box(a, p, b):
                raise ValueError(f"{tag}: the leader line of the {key} column passes through a value column")
            for j in range(3):
                if geo.seg_hits_box(pts[key][j], pts[key][(j + 1) % 3], (b[0] - 0.3, b[1] - 0.3, b[2] + 0.3, b[3] + 0.3)):
                    raise ValueError(f"{tag}: an edge of the {key} triangle passes through a value column")
        ax.plot([a[0], p[0]], [a[1], p[1]], color=COL[key], lw=0.5, zorder=7, solid_capstyle="round")
        stats["leaders"] += 1
        stats["crossing"] += score[0] > 0
    ax.plot(*geo.closed(pts[LEFT]).T, color=COL[LEFT], lw=1.2, zorder=3, solid_joinstyle="miter")
    ax.plot(*geo.closed(pts[RIGHT]).T, color=COL[RIGHT], lw=1.2, zorder=4, solid_joinstyle="miter")
    ax.plot(pts[LEFT][:, 0], pts[LEFT][:, 1], linestyle="none", marker="o", markersize=2.8, markerfacecolor="white", markeredgecolor=COL[LEFT], markeredgewidth=0.8, zorder=5)
    ax.plot(pts[RIGHT][:, 0], pts[RIGHT][:, 1], linestyle="none", marker="o", markersize=2.4, markeredgewidth=0, color=COL[RIGHT], zorder=6)


def bar_max(T: pd.DataFrame, contact: str) -> float:
    """Common bar scale of a contact row: the largest preferred IFF rounded up to 10 Hz (50 Hz above 100 Hz)."""
    m = float(T[T.contact == contact].iff_preferred.max())
    step = 50.0 if m > 100 else 10.0
    return float(np.ceil(m / step) * step)


def relative_positions(r: pd.Series, key: str) -> np.ndarray:
    out = np.array([geo.relative_position(f == FEATS[2], r[f"{FSHORT[f]}_{key}"], r[f"{FSHORT[f]}_all_lo"], r[f"{FSHORT[f]}_all_hi"]) for f in FEATS])
    if (out < -1e-9).any() or (out > 1 + 1e-9).any():
        raise ValueError(f"{r.unit} {key}: relative position outside 0..1: {out}")
    return np.clip(out, 0, 1)


# ------------------------------------------------------------------------------------------------------------------------------ the figure
def render(T: pd.DataFrame, cfg: SpiderConfig, out: Path) -> dict:
    """Draw the figure of table T (combination.build_table) to out (PNG). Returns the statistics of the drawing."""
    if len(T) != 2 * len(LABELS) or set(T.label) != set(LABELS) or T.duplicated(["label", "contact"]).any():
        raise ValueError("the table must hold one row per neuron N1..N11 and contact type")
    if set(T.contact) != set(CONTACTS):
        raise ValueError("the table must hold the contact types stroke and tap")
    W, DPI = cfg.width_mm, cfg.dpi
    LW = 4.6
    cw = (W - LW - 0.2) / 11
    vec_h = 3 * PITCH
    bar_p = 2.5
    top_h, head_h, leg_h = 4.6, 4.4, 17.5
    row_h = 0.5 + LIFT + 0.6 + 1.5 * R + 1.2 + 2 * bar_p + 0.4 + 1.6
    H = top_h + head_h + 2 * row_h + leg_h
    stats = dict(leaders=0, crossing=0, few_units=[])
    with plt.rc_context({"font.family": "Arial"}):
        matplotlib.font_manager.findfont("Arial", fallback_to_default=False)
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        ax.text(1.0, 2.5, f"{cfg.outcome_title} (Hz)", fontsize=8, fontweight="bold", ha="left", va="center")
        if geo.contrast("#000000", BAND) < 7 or min(geo.contrast(c, BAND) for c in COL.values()) < 4.5:
            raise ValueError("band colour too dark for the values")
        for k in range(1, 11, 2):  # N2, N4, ... N10: header, stroke row and tap row
            ax.add_patch(Rectangle((LW + k * cw, top_h), cw, head_h + 2 * row_h - 0.6, facecolor=BAND, edgecolor="none", zorder=0))
        type_of = T.drop_duplicates("label").set_index("label").neuron_type
        if not set(type_of) <= set(TYPE_COLOUR):
            raise ValueError(f"unexpected neuron types {sorted(set(type_of))}")
        for k, lab in enumerate(LABELS):  # the name itself in the neuron-type colour
            ax.text(LW + (k + 0.5) * cw, top_h + 2.2, lab, fontsize=8, fontweight="bold", color=TYPE_COLOUR[type_of[lab]], ha="center", va="center")
        wv = max(text_w(fig, ax, s, FS_VEC) for s in ("000", "00.0", "0.0k")) + 0.3
        if 2 * wv + 0.8 > cw:
            raise ValueError("two value columns do not fit in a neuron column")
        for bi, contact in enumerate(CONTACTS):
            t = T[T.contact == contact].set_index("label")
            y0 = top_h + head_h + bi * row_h
            ax.text(0.8, y0 + 1.6, "ab"[bi], fontsize=9, fontweight="bold", ha="left", va="center")
            ax.text(2.4, y0 + row_h / 2 + 1.5, contact.capitalize(), fontsize=8, rotation=90, ha="center", va="center")
            bmax = bar_max(T, contact)
            for k, lab in enumerate(LABELS):
                x0 = LW + k * cw
                cx = x0 + cw / 2
                yv = y0 + 0.5
                cy = yv + LIFT + 0.6 + R
                y_bar = cy + 0.5 * R + 1.2
                r = t.loc[lab]
                tag = f"{lab} {contact}"
                draw_axes(ax, cx, cy, R, AXC)
                lo, hi = float(r.area_all_lo), float(r.area_all_hi)
                n = geo.unit_vec(float(np.rad2deg(geo.ANG[2])) + 90)
                for val in geo.log_ticks(lo, hi)[1]:
                    p = geo.axis_point(cx, cy, R, 2, geo.relative_position(True, val, lo, hi))
                    ax.plot([p[0], p[0] + 0.5 * n[0]], [p[1], p[1] + 0.5 * n[1]], color=AXC, lw=0.4, zorder=1)
                pts = {key: np.array([geo.axis_point(cx, cy, R, i, q) for i, q in enumerate(relative_positions(r, key))]) for key in (RIGHT, LEFT)}
                boxes, anchors = {}, {}
                for key, xv, inner in ((LEFT, x0 + 0.2, 1), (RIGHT, x0 + cw - 0.2 - wv, -1)):
                    vals = [fmt(i, float(r[f"{FSHORT[FEATS[i]]}_{key}"])) for i in range(3)]
                    b = boxes[key] = draw_vector(ax, xv, yv, wv, vals, "#000000", FS_VEC, PITCH)
                    xin = b[2] if inner == 1 else b[0]
                    anchors[key] = [np.array([b[0] + f * wv, b[3] + 0.35]) for f in (0.5, 0.25, 0.75)] + [np.array([xin + inner * 0.35, b[3] - 0.25 * vec_h])]
                for b in boxes.values():
                    for q in np.r_[pts[RIGHT], pts[LEFT]]:
                        if b[0] - 0.5 < q[0] < b[2] + 0.5 and b[1] - 0.5 < q[1] < b[3] + 0.5:
                            raise ValueError(f"{tag}: a triangle vertex lies under a value column")
                draw_pair(ax, pts, boxes, anchors, tag, stats)
                if r.n_finite < cfg.few_groups_below:
                    mark_few(ax, cx, cy, list(boxes.values()), tag)
                    stats["few_units"].append(str(r.unit))
                bx0 = x0 + 1.0
                bmaxw = cw - 2.0 - text_w(fig, ax, "000", FS_IFF) - 0.9
                ax.plot([bx0, bx0], [y_bar, y_bar + 2 * bar_p + 0.2], color="#444444", lw=0.5, zorder=3)
                for j, key in enumerate((LEFT, RIGHT)):
                    iff = float(r[f"iff_{key}"])
                    yb = y_bar + 0.2 + bar_p * j
                    ax.add_patch(Rectangle((bx0, yb + 0.3), bmaxw * iff / bmax, bar_p - 0.8, facecolor=COL[key], edgecolor="none", zorder=2))
                    ax.text(bx0 + bmaxw * iff / bmax + 0.6, yb + bar_p / 2 - 0.1, f"{iff:.0f}", fontsize=FS_IFF, color=COL[key], ha="left", va="center")
        if sorted(stats["few_units"]) != sorted(cfg.expected_few_group_units):
            raise ValueError(f"units with fewer than {cfg.few_groups_below} groups: {sorted(stats['few_units'])}, expected {sorted(cfg.expected_few_group_units)}")

        # ---- legend: neuron types, example spider with the two value columns (row names and units), bars, hatch
        yl = H - leg_h + 1.5
        types = list(dict.fromkeys(type_of[LABELS]))  # in the order of N1..N11, only the types present
        if len(types) > 5:
            raise ValueError(f"unexpected neuron types {types}")
        for j, nt in enumerate(types):
            yy = yl + 1.6 + 2.8 * j
            ax.add_patch(Rectangle((LW + 1.0, yy - 1.0), 2.0, 2.0, facecolor=TYPE_COLOUR[nt], edgecolor="none"))
            ax.text(LW + 4.0, yy, nt, fontsize=7, ha="left", va="center")
        Rk, cxk = 6.0, 66.0
        cyk = yl + 3.4 + Rk
        draw_axes(ax, cxk, cyk, Rk, "#555555")
        tip = [geo.axis_point(cxk, cyk, Rk, i, 1) for i in range(3)]
        ax.text(cxk, tip[0][1] - 0.7, "Velocity", fontsize=7, ha="center", va="bottom")
        ax.text(tip[1][0], tip[1][1] + 0.9, "Depth", fontsize=7, ha="center", va="top")
        ax.text(tip[2][0], tip[2][1] + 0.9, "Area", fontsize=7, ha="center", va="top")
        ex = {RIGHT: np.array([geo.axis_point(cxk, cyk, Rk, i, q) for i, q in enumerate((0.85, 0.55, 0.8))]),
              LEFT: np.array([geo.axis_point(cxk, cyk, Rk, i, q) for i, q in enumerate((0.3, 0.9, 0.25))])}
        wn = text_w(fig, ax, VEC_NAMES[0], 7) + 1.8
        yvk = yl + 4.2
        kb = {LEFT: draw_vector(ax, cxk - 13.0 - wn, yvk, wn, VEC_NAMES, "#000000", 7, 3.0, align="left"),
              RIGHT: draw_vector(ax, cxk + 13.0, yvk, wn, VEC_NAMES, "#000000", 7, 3.0, align="left")}
        for key in (LEFT, RIGHT):
            ax.text(kb[key][0] + wn / 2, yvk - 1.9, WORD[key], fontsize=7, fontweight="bold", color=COL[key], ha="center", va="center")
        ka = {LEFT: [np.array([kb[LEFT][2] + 0.4, yvk + f * 9.0]) for f in (0.5, 0.8, 0.2)], RIGHT: [np.array([kb[RIGHT][0] - 0.4, yvk + f * 9.0]) for f in (0.5, 0.8, 0.2)]}
        draw_pair(ax, ex, kb, ka, "legend", dict(leaders=0, crossing=0))
        xb = 122.0
        bar_leg = {RIGHT: ("IFF (Hz), preferred", 1.0), LEFT: ("IFF (Hz), not preferred", 0.45)}
        for j, key in enumerate((LEFT, RIGHT)):
            word, frac = bar_leg[key]
            yy = yl + 4.6 + 3.4 * j
            ax.add_patch(Rectangle((xb, yy), 9.0 * frac, 2.1, facecolor=COL[key], edgecolor="none"))
            ax.text(xb + 10.2, yy + 1.05, word, fontsize=7, color=COL[key], ha="left", va="center")
        ax.plot([xb, xb], [yl + 4.3, yl + 4.6 + 3.4 + 2.4], color="#444444", lw=0.5)
        yy = yl + 4.6 + 6.8 + 1.4
        hatch_polygon(ax, np.array([[xb + 4.5, yy - 2.0], [xb + 0.8, yy + 1.4], [xb + 8.2, yy + 1.4]]), **HATCH)
        ax.text(xb + 10.2, yy, f"< {cfg.few_groups_below} groups", fontsize=7, ha="left", va="center")

        check_texts(fig, ax, out.name)
        sizes = sorted({float(t.get_fontsize()) for t in ax.texts})
        if sizes[0] < MIN_FONT:
            raise ValueError(f"font size {sizes[0]} below {MIN_FONT} pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=DPI)
        plt.close(fig)
    w_px, h_px = struct.unpack(">II", out.read_bytes()[16:24])
    if abs(w_px - W / 25.4 * DPI) > 1.0:
        raise ValueError(f"{out.name}: width {w_px} px is not {W} mm at {DPI} dpi")
    stats.update(height_mm=h_px / DPI * 25.4, fonts=sizes)
    return stats


CAPTION = (
    "Fig. n. Combinations of velocity, depth and area with the highest and the lowest {oc}. "
    "(a) Stroke and (b) tap. Columns are the neurons N1 to N11, with the name in the colour of the neuron type (key at the bottom left). Every other column has a light grey band, which only guides the eye. "
    "In each spider the red triangle with filled dots is the preferred combination, "
    "taken from the {share} of groups of 5 single touches with the highest {oc} (at least {min_groups} groups). The blue triangle with open dots is the not preferred combination, taken from the {share} of groups with the lowest {oc} (at least {min_groups} groups). "
    "The three axes are velocity (up), depth (lower left) and area (lower right), as in the key at the bottom. Each axis runs from the lowest value (inner triangle) to the highest value (tip) of all groups of that neuron and contact type, "
    "so the two triangles of a spider share one scale and different spiders do not. The area axis is logarithmic, and its small ticks are at round values of area. "
    "Each vertex is the mean over the selected groups of the group velocity, group depth or group area (area as geometric mean). The three numbers at the upper left of a spider give these means for the not preferred combination, "
    "from top to bottom velocity (mm/s), depth (mm) and area (mm², k for thousand). The three numbers at the upper right give the same for the preferred combination. "
    "A thin line in the colour of the triangle joins each set of three numbers to an edge of its triangle. "
    "The two bars under a spider give the mean of the {oc} over the selected groups, not preferred above preferred, with the value in Hz at the bar end. Bar lengths share one scale within a row. "
    "Each group value is a mean over 5 single touches, so the bars do not show the highest or lowest value of one single touch. "
    "Units with fewer than {few} groups are marked by diagonal grey lines inside the outer triangle of the spider. "
    "CT, C-tactile afferent. HFA, hair follicle afferent. IFF, instantaneous firing frequency. SAI, slowly adapting type I afferent. SAII, slowly adapting type II afferent.")


def caption_text(cfg: SpiderConfig) -> str:
    phrase = cfg.outcome_title[0].lower() + cfg.outcome_title[1:]   # 'Mean peak IFF' -> 'mean peak IFF'
    return CAPTION.format(oc=phrase, share=f"{round(cfg.share * 100):d} %", min_groups=cfg.min_groups, few=cfg.few_groups_below)
