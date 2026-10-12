"""Extract-stage figure of a multi-level boundary (e.g. core / mid / foot).

One PNG per (session, gesture): the gesture's interpolated map (UV axes, in mm)
with every level of ``BoundaryContour.levels`` drawn on top — main island and
secondary islands. Contour segments whose two end vertices are both flagged in
``censored_vertices`` (the contour runs along unobserved skin) are drawn DASHED;
the rest solid. The legend marks a level whose model-level ``censored`` flag is
set.

Consumes only the contract (capability: ``contour.levels`` non-empty); it never
recomputes a boundary. :func:`draw_level_contours` is the shared drawing step,
also used by downstream figures that overlay the levels on their own axes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.receptive_field_mapping.boundary.contract import (  # noqa: E402
    BoundaryContour,
    LevelContour,
    validate_contour,
)

__all__ = [
    "LEVEL_COLORS",
    "boundary_overlay_kwargs",
    "draw_level_contours",
    "polyline_runs",
    "render_level_contours_figure",
]

# Figure style of the three levels (inner -> outer).
LEVEL_COLORS = {"core": "red", "mid": "orange", "foot": "cyan"}


def polyline_runs(points: np.ndarray, flags: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Split a polyline into maximal runs of equal segment state.

    Segment ``i`` (``points[i] -> points[i+1]``) is censored iff both end vertices
    are flagged. Returns ``[(run_points, censored), ...]`` covering every segment.
    """
    if points.shape[0] != flags.shape[0] or points.shape[0] < 2:
        raise ValueError(
            f"polyline_runs: {points.shape[0]} points vs {flags.shape[0]} flags (need >= 2)"
        )
    seg = flags[:-1] & flags[1:]
    runs = []
    start = 0
    for i in range(1, seg.size + 1):
        if i == seg.size or seg[i] != seg[start]:
            runs.append((points[start:i + 1], bool(seg[start])))
            start = i
    return runs


def boundary_overlay_kwargs(contour: BoundaryContour) -> dict:
    """Boundary-overlay kwargs of ``render_population_rf_circular_crop``, by capability.

    ``{'boundary_levels': contour.levels}`` when the method recorded nested levels
    (every level then drawn in :data:`LEVEL_COLORS`), else
    ``{'boundary_contour_uv': contour.contour_uv}`` (the single closed contour).
    """
    if contour.levels:
        return {"boundary_levels": contour.levels}
    return {"boundary_contour_uv": np.asarray(contour.contour_uv, dtype=np.float64)}


def draw_level_contours(
    ax,
    levels: Mapping[str, LevelContour],
    *,
    scale: float = 1.0,
    linewidth: float = 1.6,
    zorder: float | None = None,
) -> list[Line2D]:
    """Draw every level (main island + secondary islands) on ``ax``.

    Colours follow :data:`LEVEL_COLORS`; a segment whose two end vertices are both
    flagged in ``censored_vertices`` (the contour runs along unobserved skin) is
    dashed, the rest solid. Coordinates are UV times ``scale`` (``1.0`` = UV, the
    UV -> mm factor = mm). Returns one legend handle per level, labelled with its
    iso-value and, when the level's model-level flag is set, ``censored``.
    Raises on an empty mapping or a level without a colour.
    """
    if not levels:
        raise ValueError("draw_level_contours: no levels to draw")
    unknown = sorted(set(levels) - set(LEVEL_COLORS))
    if unknown:
        raise ValueError(f"draw_level_contours: no colour for level(s) {unknown}")
    handles = []
    for name, lv in levels.items():
        color = LEVEL_COLORS[name]
        polys = [(lv.contour_uv, lv.censored_vertices)] + list(
            zip(lv.islands_uv, lv.islands_censored_vertices)
        )
        for pts, flags in polys:
            for run, cens in polyline_runs(np.asarray(pts, float) * scale, flags):
                ax.plot(run[:, 0], run[:, 1], color=color, lw=linewidth,
                        linestyle="--" if cens else "-", zorder=zorder)
        label = f"{name} ({lv.level_value:.3g})" + (" censored" if lv.censored else "")
        handles.append(Line2D([], [], color=color, lw=linewidth, label=label))
    return handles


def render_level_contours_figure(
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    grid_z: np.ndarray,
    contour: BoundaryContour,
    *,
    uv_to_mm: float,
    title: str,
    output_path: Path,
    cmap: str,
) -> Path:
    """Render the levels of ``contour`` over the gesture map; returns ``output_path``."""
    validate_contour(contour)
    if not contour.levels:
        raise ValueError("render_level_contours_figure: the contour carries no levels")
    if not (np.isfinite(uv_to_mm) and uv_to_mm > 0):
        raise ValueError(f"uv_to_mm must be > 0, got {uv_to_mm}")
    du = float(grid_u[1, 0] - grid_u[0, 0])
    dv = float(grid_v[0, 1] - grid_v[0, 0])
    extent = np.array([grid_u[0, 0] - du / 2, grid_u[-1, 0] + du / 2,
                       grid_v[0, 0] - dv / 2, grid_v[0, -1] + dv / 2]) * uv_to_mm

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    try:
        im = ax.imshow(grid_z.T, origin="lower", extent=extent, cmap=cmap, aspect="equal")
        fig.colorbar(im, ax=ax, fraction=0.04, label="response")
        handles = draw_level_contours(ax, contour.levels, scale=uv_to_mm)
        pk = np.asarray(contour.peak_uv, float) * uv_to_mm
        ax.plot(pk[0], pk[1], marker="+", color="white", ms=10, mew=1.5)
        handles.append(Line2D([], [], color="grey", lw=1.6, linestyle="--",
                              label="dashed = unobserved edge"))
        shape = next(iter(contour.levels.values())).plateau_shape
        ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.8)
        ax.set_title(f"{title}\nplateau: {shape}", fontsize=9)
        ax.set_xlabel("u (mm)")
        ax.set_ylabel("v (mm)")
        # frame the outermost level with a margin
        outer = list(contour.levels.values())[-1]
        pts = np.vstack([outer.contour_uv, *outer.islands_uv]) * uv_to_mm
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.3 * float(max(hi - lo)) + 5.0
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=130, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path
