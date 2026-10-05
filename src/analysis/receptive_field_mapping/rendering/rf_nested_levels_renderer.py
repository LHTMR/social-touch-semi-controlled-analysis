"""Extract-stage figure of a multi-level boundary (e.g. core / mid / foot).

One PNG per (session, gesture): the gesture's interpolated map (UV axes, in mm)
with every level of ``BoundaryContour.levels`` drawn on top — main island and
secondary islands. Contour segments whose two end vertices are both flagged in
``censored_vertices`` (the contour runs along unobserved skin) are drawn DASHED;
the rest solid. The legend marks a level whose model-level ``censored`` flag is
set.

Consumes only the contract (capability: ``contour.levels`` non-empty); it never
recomputes a boundary.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.receptive_field_mapping.boundary.contract import (  # noqa: E402
    BoundaryContour,
    validate_contour,
)

__all__ = ["LEVEL_COLORS", "polyline_runs", "render_level_contours_figure"]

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
    unknown = sorted(set(contour.levels) - set(LEVEL_COLORS))
    if unknown:
        raise ValueError(f"render_level_contours_figure: no colour for level(s) {unknown}")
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
        handles = []
        for name, lv in contour.levels.items():
            color = LEVEL_COLORS[name]
            polys = [(lv.contour_uv, lv.censored_vertices)] + list(
                zip(lv.islands_uv, lv.islands_censored_vertices)
            )
            for pts, flags in polys:
                for run, cens in polyline_runs(pts * uv_to_mm, flags):
                    ax.plot(run[:, 0], run[:, 1], color=color, lw=1.6,
                            linestyle="--" if cens else "-")
            label = f"{name} ({lv.level_value:.3g})" + (" censored" if lv.censored else "")
            handles.append(Line2D([], [], color=color, lw=1.6, label=label))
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
