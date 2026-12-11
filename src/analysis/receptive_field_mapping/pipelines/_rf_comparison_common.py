"""Helpers shared by the paired-gesture RF comparison pipelines.

Used by :mod:`rf_tap_stroke_comparison_pipeline` (all / tap / stroke) and
:mod:`rf_proximal_distal_comparison_pipeline` (all / stroke / stroke_proximal /
stroke_distal). Both pipelines follow the same per-gesture contract: a gesture
with no boundary is a legitimate state and NaNs only its own derived columns (with
a warning); a gesture WITH a boundary must carry every key/grid the boundary writer
emits for it, otherwise the input is inconsistent and these helpers raise.
"""

from __future__ import annotations

import logging

import numpy as np

from analysis.receptive_field_mapping.rendering.rf_population_map_renderer import (
    compute_highest_contour_center,
)

logger = logging.getLogger(__name__)


def _require_gesture_key(
    npz,
    key: str,
    gtype: str,
    *,
    log_prefix: str,
    session_id: str,
    method_name: str,
):
    """Return ``npz[key]`` for a gesture that HAS a boundary; raise if it is missing.

    The boundary view writes ``boundary_peak_uv_<g>``, ``boundary_centroid_uv_<g>``
    and ``boundary_iff_at_centroid_<g>`` together with ``boundary_contour_uv_<g>``
    (all mandatory :class:`BoundaryContour` fields), and the grid writer emits
    ``grid_z_<g>`` for every gesture in ``gesture_types``. A boundary without one
    of them is inconsistent boundary/grid data, not an optional field.
    """
    if key not in npz:
        raise KeyError(
            f"{log_prefix} {session_id} [{method_name}]: gesture '{gtype}' has a "
            f"boundary but '{key}' is missing — inconsistent boundary/grid data."
        )
    return npz[key]


def _load_gesture_hotspots(
    npz,
    gtypes: tuple[str, ...],
    *,
    log_prefix: str,
    session_id: str,
    method_name: str,
) -> dict[str, np.ndarray]:
    """Per-gesture hotspot (peak) UV, NaN for a gesture that has no boundary.

    The boundary contract makes ``peak_uv`` a mandatory field of every contour, so
    the view exposes ``boundary_peak_uv_<g>`` iff gesture ``<g>`` has a boundary.
    An absent gesture is a legitimate state: only its own hotspot is NaN (and any
    quantity derived from it), the other gestures keep their values. A boundary
    present without its hotspot key (or vice versa) is corrupt input → raise.
    """
    hotspots: dict[str, np.ndarray] = {}
    for g in gtypes:
        has_contour = f'boundary_contour_uv_{g}' in npz
        has_peak = f'boundary_peak_uv_{g}' in npz
        if has_contour != has_peak:
            raise KeyError(
                f"{log_prefix} {session_id} [{method_name}]: gesture '{g}' has "
                f"boundary_contour_uv={has_contour} but boundary_peak_uv={has_peak} "
                f"— inconsistent boundary data."
            )
        if has_peak:
            hotspots[g] = npz[f'boundary_peak_uv_{g}'].astype(np.float64)
        else:
            logger.warning(
                "%s %s [%s]: no '%s' boundary — '%s' hotspot and dependent hotspot "
                "metrics will be NaN; other gestures' hotspots are kept.",
                log_prefix, session_id, method_name, g, g,
            )
            hotspots[g] = np.full(2, np.nan, dtype=np.float64)
    return hotspots


def _load_gesture_contour_centers(
    gestures_with_centroid: dict[str, tuple],
    gtypes: tuple[str, ...],
    present_gtypes: list[str],
    *,
    log_prefix: str,
    session_id: str,
    method_name: str,
) -> dict[str, np.ndarray | None]:
    """Return ``{gtype: contour center UV (2,) or None}`` for every gesture in ``gtypes``.

    A gesture with no boundary (absent from ``present_gtypes``) yields ``None``, so
    only its own contour-center columns become NaN; the caller is responsible for
    logging its absence. A gesture that HAS a boundary must have a heatmap grid
    from which a contour center can be computed; otherwise the boundary and grid
    data disagree and this raises.
    """
    centers: dict[str, np.ndarray | None] = {}
    for gtype in gtypes:
        if gtype not in present_gtypes:
            centers[gtype] = None
            continue
        if gtype not in gestures_with_centroid:
            raise KeyError(
                f"{log_prefix} {session_id} [{method_name}]: gesture "
                f"'{gtype}' has a boundary but is not listed in the grid NPZ "
                f"'gesture_types' — inconsistent boundary/grid data."
            )
        grid_u, grid_v, grid_z = gestures_with_centroid[gtype][:3]
        center = compute_highest_contour_center(grid_u, grid_v, grid_z, n_levels=6)
        if center is None:
            raise ValueError(
                f"{log_prefix} {session_id} [{method_name}]: gesture "
                f"'{gtype}' has a boundary but its heatmap grid is empty or flat, so "
                f"no contour center exists — inconsistent boundary/grid data."
            )
        centers[gtype] = center
    return centers


def _contour_center_offset_mm(
    cc: np.ndarray | None,
    cc_reference: np.ndarray | None,
    uv_to_mm: float,
) -> np.ndarray | None:
    """Offset (mm) of one gesture's contour center from the reference gesture's.

    Needs only that gesture and the reference: ``None`` iff either is absent, so an
    absent sibling gesture never blanks this one.
    """
    if cc is None or cc_reference is None:
        return None
    return (cc - cc_reference) * uv_to_mm


def _compute_contour_overlap(
    contour_a_uv: np.ndarray,
    contour_b_uv: np.ndarray,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
) -> tuple[float, float]:
    """Compute IoU and Dice overlap between two UV contour polygons.

    Rasterizes both contours onto the given grid using matplotlib.path.Path.
    Returns (iou, dice). Both are 0.0 when neither contour covers any grid cell.
    """
    from matplotlib.path import Path as MplPath

    # Build flat grid of (u, v) points from the meshgrid
    points = np.column_stack([grid_u.ravel(), grid_v.ravel()])

    mask_a = MplPath(contour_a_uv).contains_points(points)
    mask_b = MplPath(contour_b_uv).contains_points(points)

    intersection = np.sum(mask_a & mask_b)
    union = np.sum(mask_a | mask_b)
    sum_ab = np.sum(mask_a) + np.sum(mask_b)

    iou = float(intersection / union) if union > 0 else 0.0
    dice = float(2 * intersection / sum_ab) if sum_ab > 0 else 0.0

    return iou, dice


def _compute_heatmap_similarity(
    grid_z_a: np.ndarray,
    grid_z_b: np.ndarray,
) -> float:
    """Pearson correlation between two heatmap grids (finite cells only)."""
    mask = np.isfinite(grid_z_a) & np.isfinite(grid_z_b)
    if mask.sum() < 3:
        return float('nan')
    a = grid_z_a[mask]
    b = grid_z_b[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])
