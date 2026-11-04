"""Draw the box grid and the receptive field panels on matplotlib figures. No Qt and no file access here.

The map look follows the earlier cell viewer (moving_window_cell_rf/code/cellrf_common.draw_rf): inferno on a grey
background, perimeters as the iso-0.5 lines of the stored masks, dashed where they run along cells without data, a
lime cross at the peak and a thin grey line around the observed area. Perimeters are traced from the masks read from
the file; nothing about them is recomputed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import contourpy
import matplotlib
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from analysis.touch_response_curves.gui.group_data import (
    LEVELS,
    N_TOUCHES,
    FixedPerimeters,
    GridModel,
    GroupState,
    GroupStore,
    MapRecord,
    UnitGeometry,
)

NOT_COMPUTED_FACE = "0.82"
FAILED_FACE = "0.35"
NO_VALUE_FACE = "0.62"
ERROR_FACE = "#ff00ff"
SELECT_COLOUR = "#ff0000"
OLD_DASH = (0, (4, 3))


# ------------------------------------------------------------------------------------------------ grid
@dataclass
class GridCellTable:
    """Per cell of a grid, what to paint: value (NaN when none) and category."""
    values: np.ndarray  # (ny, nx)
    not_computed: List[Tuple[int, int]]
    failed: List[Tuple[int, int]]
    no_value: List[Tuple[int, int]]
    pending: List[Tuple[int, int]]
    error: List[Tuple[int, int]]


def grid_cell_table(store: GroupStore, model: GridModel, value_name: str,
                    unreadable: Dict[str, str]) -> GridCellTable:
    """`unreadable` holds the groups whose files could not be read: they are marked, never shown as uncomputed."""
    t = GridCellTable(np.full((model.y.n, model.x.n), np.nan), [], [], [], [], [])
    for (i, j), g in model.cells.items():
        state = store.state(g)
        if state is GroupState.INCONSISTENT or g.key in unreadable:
            t.error.append((i, j))
            continue
        if state is GroupState.FAILED:
            t.failed.append((i, j))
        elif state is GroupState.NOT_COMPUTED:
            t.not_computed.append((i, j))
        if value_name == N_TOUCHES:
            t.values[j, i] = g.n_touches
        elif state is GroupState.COMPUTED:
            rec = store.outcomes_ready(g)
            if rec is None:
                t.pending.append((i, j))
            elif np.isfinite(rec.values[value_name]):
                t.values[j, i] = rec.values[value_name]
            else:
                t.no_value.append((i, j))
    return t


def _grid_ticks(ax, model: GridModel) -> None:
    for spec, set_ticks, set_label, rot in ((model.x, ax.set_xticks, ax.set_xlabel, 60),
                                            (model.y, ax.set_yticks, ax.set_ylabel, 0)):
        step = max(1, -(-spec.n // 10))
        idx = list(range(0, spec.n, step))
        set_ticks(idx)
        labels = [f"{spec.centre(k):.3g}" if spec.h < 10 else f"{spec.centre(k):.0f}" for k in idx]
        if rot:
            ax.set_xticklabels(labels, rotation=rot, fontsize=8)
        else:
            ax.set_yticklabels(labels, fontsize=8)
        set_label(f"{spec.name} ({spec.unit}), box centre", fontsize=9)


def draw_grid(fig: Figure, model: GridModel, table: GridCellTable, value_name: str, value_label: str,
              cmap_name: str) -> Tuple[object, Tuple[Rectangle, Rectangle]]:
    """Redraw the whole grid; returns the axes and the (hidden) selection rectangles to move."""
    fig.clf()
    ax = fig.add_axes([0.13, 0.25, 0.68, 0.66])
    cax = fig.add_axes([0.84, 0.25, 0.025, 0.66])
    cmap = matplotlib.colormaps[cmap_name].copy()
    cmap.set_bad((0, 0, 0, 0))
    finite = table.values[np.isfinite(table.values)]
    norm, extend = None, "neither"
    if finite.size:
        if value_name == N_TOUCHES:
            norm = LogNorm(vmin=1, vmax=max(2.0, float(finite.max())))
        else:
            lo, hi = np.percentile(finite, [1, 99])
            if hi <= lo:
                lo, hi = lo - 0.5, hi + 0.5
            norm, extend = Normalize(vmin=float(lo), vmax=float(hi)), "both"
    ax.set_facecolor("white")
    im = ax.imshow(table.values, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="auto", zorder=2)
    if finite.size:
        cb = fig.colorbar(im, cax=cax, extend=extend)
        cb.ax.tick_params(labelsize=8)
        pct = "" if value_name == N_TOUCHES else ", 1st–99th pct of this grid"
        cb.set_label(value_label + pct, fontsize=9)
    else:
        cax.set_axis_off()
        cax.text(0.5, 0.5, "no computed value\nin this grid yet", rotation=90, ha="center", va="center", fontsize=9,
                 transform=cax.transAxes)

    def rects(cells):
        return [Rectangle((i - .5, j - .5), 1, 1) for i, j in cells]

    if table.pending:
        ax.add_collection(PatchCollection(rects(table.pending), facecolor=NOT_COMPUTED_FACE, linewidth=0, zorder=3))
    if table.not_computed:
        # On top of the touch-count colour when there is one, so that the count stays readable through it.
        face = (1, 1, 1, 0.6) if value_name == N_TOUCHES else NOT_COMPUTED_FACE
        ax.add_collection(PatchCollection(rects(table.not_computed), facecolor=face, edgecolor="0.25", hatch="////",
                                          linewidth=0, zorder=3))
    if table.no_value:
        ax.add_collection(PatchCollection(rects(table.no_value), facecolor=NO_VALUE_FACE, linewidth=0, zorder=3))
        ax.plot(*zip(*table.no_value), ls="none", marker="_", color="black", ms=5, mew=1.1, zorder=4)
    if table.failed:
        ax.add_collection(PatchCollection(rects(table.failed), facecolor=FAILED_FACE, linewidth=0, zorder=3))
        ax.plot(*zip(*table.failed), ls="none", marker="x", color="white", ms=5, mew=1.2, zorder=4)
    if table.error:
        ax.add_collection(PatchCollection(rects(table.error), facecolor=ERROR_FACE, linewidth=0, zorder=3))
        ax.plot(*zip(*table.error), ls="none", marker="x", color="black", ms=5, mew=1.2, zorder=4)
    ax.set_xticks(np.arange(-.5, model.x.n), minor=True)
    ax.set_yticks(np.arange(-.5, model.y.n), minor=True)
    ax.grid(which="minor", color="0.88", lw=0.4, zorder=5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(-.5, model.x.n - .5)
    ax.set_ylim(-.5, model.y.n - .5)
    _grid_ticks(ax, model)
    a, b = model.pair.split("x")
    ax.set_title(f"{model.neuron} {model.contact}: {a} × {b}\ncolour = {value_label}", fontsize=10)
    outer = Rectangle((0, 0), 1, 1, fill=False, ec=SELECT_COLOUR, lw=3.2, zorder=8, visible=False)
    inner = Rectangle((0, 0), 1, 1, fill=False, ec="white", lw=1.0, zorder=9, visible=False)
    ax.add_patch(outer)
    ax.add_patch(inner)
    handles = [Patch(fc="white", ec="0.6", label="no touches (not clickable)"),
               Patch(fc=NOT_COMPUTED_FACE, ec="0.25", hatch="////", label="not computed yet"),
               Patch(fc=FAILED_FACE, label="failed: no map (× white)"),
               Patch(fc=NO_VALUE_FACE, label="computed, this value undefined (–)"),
               Patch(fc=ERROR_FACE, label="file unreadable or inconsistent (× black)"),
               Patch(fc="white", ec=SELECT_COLOUR, lw=2.5, label="selected box")]
    if value_name != N_TOUCHES:
        handles.insert(2, Patch(fc=NOT_COMPUTED_FACE, label="computed, outcome being read"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.47, 0.0))
    return ax, (outer, inner)


def move_selection(rects: Tuple[Rectangle, Rectangle], cell: Optional[Tuple[int, int]]) -> None:
    for r in rects:
        r.set_visible(cell is not None)
        if cell is not None:
            r.set_xy((cell[0] - .5, cell[1] - .5))


# ------------------------------------------------------------------------------------------------ map panels
@dataclass
class ColourScale:
    """mode: "own" (each map its 1st to 99.5th percentile) or "fixed" (limits given, same for both panels)."""
    mode: str
    limits: Optional[Tuple[float, float]]
    label: str


@dataclass
class Panel:
    """What one map panel shows: a map, or a message explaining why there is none."""
    title: str
    record: Optional[MapRecord] = None
    message: Optional[str] = None
    message_kind: Optional[str] = None  # "info", "not_computed", "failed", "error"


def map_percentile_limits(rec: MapRecord) -> Tuple[float, float]:
    z = rec.map[rec.valid & np.isfinite(rec.map)]
    if z.size == 0:
        raise ValueError("the map has no finite value inside its observed area")
    lo, hi = np.percentile(z, [1, 99.5])
    return float(lo), float(hi if hi > lo else lo + 1e-9)


def mask_lines(mask: np.ndarray, geo: UnitGeometry) -> List[np.ndarray]:
    """Iso-0.5 lines of a stored mask in mm, the rule of the earlier viewer (rfb figures.mask_lines)."""
    if not mask.any():
        return []
    gen = contourpy.contour_generator(x=geo.u_mm, y=geo.v_mm, z=mask.T.astype(float))
    return [ln for ln in gen.lines(0.5) if len(ln) >= 2]


def _censored(line: np.ndarray, invalid: np.ndarray, geo: UnitGeometry) -> np.ndarray:
    """Per segment: True if any of the 2 x 2 cells around its midpoint has no data (rfb figures.segment_censored)."""
    u, v = geo.u_mm, geo.v_mm
    mid = 0.5 * (line[1:] + line[:-1])
    fu = (mid[:, 0] - u[0]) / (u[1] - u[0])
    fv = (mid[:, 1] - v[0]) / (v[1] - v[0])
    out = np.zeros(len(mid), bool)
    for iu in (np.floor(fu), np.ceil(fu)):
        for iv in (np.floor(fv), np.ceil(fv)):
            a, b = iu.astype(int), iv.astype(int)
            ok = (a >= 0) & (a < invalid.shape[0]) & (b >= 0) & (b < invalid.shape[1])
            hit = np.ones(len(mid), bool)
            hit[ok] = invalid[a[ok], b[ok]]
            out |= hit
    return out


def _add_line(ax, line: np.ndarray, colour: str, width: float, style, zorder: int, gid: str) -> None:
    art = Line2D(line[:, 0], line[:, 1], color=colour, lw=width, ls=style, zorder=zorder, gid=gid)
    art.set_path_effects([pe.Stroke(linewidth=width + 1.3, foreground="black"), pe.Normal()])
    ax.add_line(art)


def _draw_record_perimeters(ax, rec: MapRecord, geo: UnitGeometry, colours: Dict[str, str]) -> None:
    for L in LEVELS:
        for ln in mask_lines(rec.masks[L], geo):
            cen = _censored(ln, rec.invalid, geo)
            # one artist per stretch of equal style, split where a line goes from observed to censored
            starts = np.r_[0, np.nonzero(cen[1:] != cen[:-1])[0] + 1, len(cen)]
            for a, b in zip(starts[:-1], starts[1:]):
                _add_line(ax, ln[a:b + 1], colours[L], 1.5, (0, (2, 2)) if cen[a] else "solid", 5, f"perimeter:{L}")


def _draw_fixed_perimeters(ax, fixed: FixedPerimeters, geo: UnitGeometry, colours: Dict[str, str]) -> None:
    """New solid, old dashed. Mid is wider and core drawn on top, so that a core equal to mid shows both colours."""
    widths = {"foot": 1.6, "mid": 3.2, "core": 1.4}
    for L in ("foot", "mid", "core"):
        for ln in mask_lines(fixed.new[L], geo):
            _add_line(ax, ln, colours[L], widths[L], "solid", 5, f"fixed_new:{L}")
    for L in ("foot", "mid", "core"):
        for ln in mask_lines(fixed.old[L], geo):
            _add_line(ax, ln, colours[L], 1.5, OLD_DASH, 6, f"fixed_old:{L}")


def _panel_message(ax, panel: Panel) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_box_aspect(1)
    colour = {"error": "#c00000", "failed": "#c00000", "not_computed": "0.2", "info": "0.35"}[panel.message_kind]
    bold = panel.message_kind in ("error", "failed", "not_computed")
    if panel.message_kind == "not_computed":
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=NOT_COMPUTED_FACE, ec="0.45", hatch="////", lw=0))
    ax.text(0.5, 0.5, panel.message, transform=ax.transAxes, ha="center", va="center", wrap=True, color=colour,
            fontsize=10, fontweight="bold" if bold else "normal",
            bbox=dict(fc="white", ec=colour, boxstyle="round,pad=0.5"))
    if panel.message_kind in ("error", "failed"):
        for s in ax.spines.values():
            s.set_edgecolor("#c00000")
            s.set_linewidth(2.5)


def _panel_map(fig, ax, cax, panel: Panel, geo: UnitGeometry, scale: ColourScale, cmap_name: str,
               colours: Dict[str, str], fixed: Optional[FixedPerimeters]) -> None:
    rec = panel.record
    cmap = matplotlib.colormaps[cmap_name].copy()
    cmap.set_bad("0.86")
    ax.set_facecolor("0.86")
    vmin, vmax = map_percentile_limits(rec) if scale.mode == "own" else scale.limits
    im = ax.imshow(rec.map.T, origin="lower", extent=geo.extent_mm, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="equal", zorder=1)
    if rec.valid.any() and not rec.valid.all():
        ax.contour(geo.u_mm, geo.v_mm, rec.valid.T.astype(float), levels=[0.5], colors="0.6", linewidths=0.6, zorder=2)
    if fixed is not None:
        _draw_fixed_perimeters(ax, fixed, geo, colours)
    elif rec.status == "ok":
        _draw_record_perimeters(ax, rec, geo, colours)
        for iu, iv in rec.peaks:
            ax.plot(geo.u_mm[iu], geo.v_mm[iv], marker="+", color="lime", ms=10, mew=1.6, ls="none", zorder=7)
    else:
        ax.text(0.5, 0.97, f"Area curve {rec.status}: no perimeters\n{rec.error}", transform=ax.transAxes, ha="center",
                va="top", color="#c00000", fontsize=9, fontweight="bold", wrap=True, bbox=dict(fc="white", ec="#c00000"))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=8)
    cb.set_label(scale.label, fontsize=8)


def draw_panels(fig: Figure, group: Panel, reference: Panel, geo: Optional[UnitGeometry], scale: ColourScale,
                cmap_name: str, colours: Dict[str, str], fixed: Optional[FixedPerimeters]) -> Tuple[object, object]:
    """Group map left, reference right, in the same coordinates. `fixed` not None: the reference panel shows the
    neuron's fixed perimeters instead of its own. Returns the two axes."""
    fig.clf()
    axes = []
    for k, panel in enumerate((group, reference)):
        x0 = 0.06 + k * 0.49
        ax = fig.add_axes([x0, 0.235, 0.43, 0.68])
        cax = fig.add_axes([x0 + 0.04, 0.135, 0.35, 0.02])
        ax.set_title(panel.title, fontsize=10)
        if panel.record is not None:
            _panel_map(fig, ax, cax, panel, geo, scale, cmap_name, colours, fixed if k == 1 else None)
            if k == 1 and group.record is not None:
                # zooming with the toolbar then moves both maps, so that they stay in the same coordinates
                ax.sharex(axes[0])
                ax.sharey(axes[0])
            ax.set_xlim(*geo.xlim)
            ax.set_ylim(*geo.ylim)
            ax.set_xlabel("u (mm)", fontsize=9, labelpad=1)
            ax.tick_params(labelsize=8)
            if k == 0:
                ax.set_ylabel("v (mm)", fontsize=9, labelpad=1)
        else:
            cax.set_axis_off()
            _panel_message(ax, panel)
        axes.append(ax)
    handles = [Line2D([], [], color=colours[L], lw=2.2, label=L, path_effects=[pe.Stroke(linewidth=3.6, foreground="black"),
                                                                                pe.Normal()]) for L in LEVELS]
    handles += [Line2D([], [], color="lime", marker="+", ls="none", ms=9, mew=1.6, label="peak"),
                Line2D([], [], color="0.6", lw=0.8, label="observed area"),
                Line2D([], [], color="0.15", lw=1.5, ls=(0, (2, 2)), label="dashed: next to cells without data")]
    if fixed is not None:
        handles += [Line2D([], [], color="0.15", lw=1.8, label="right panel, solid: new fixed (valid touches)"),
                    Line2D([], [], color="0.15", lw=1.5, ls=OLD_DASH, label="right panel, dashed: old fixed")]
    fig.legend(handles=handles, loc="lower center", ncol=4 if fixed is not None else 6, fontsize=8, frameon=True,
               facecolor="0.55", edgecolor="0.3", bbox_to_anchor=(0.5, 0.0))
    return axes[0], axes[1]
