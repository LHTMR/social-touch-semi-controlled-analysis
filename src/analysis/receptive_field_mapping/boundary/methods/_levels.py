"""Shared builders for multi-level (core / mid / foot) boundary methods.

Turns per-level grid masks into the contract's :class:`LevelContour` objects and a
:class:`BoundaryContour` whose 11 top-level fields mirror one primary level. Used by
every method that reports ``levels`` (``nested_levels``, ``area_curve``), so the
mask -> polygon conversion, the per-vertex censoring and the primary-level mirroring
are identical across them.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from analysis.receptive_field_mapping.boundary.contract import (
    BoundaryContour,
    LevelContour,
)
from analysis.receptive_field_mapping.metrics.rf_inflection_boundary import (
    compute_contour_pca,
    compute_polygon_area,
    compute_polygon_centroid,
    compute_polygon_perimeter,
    contour_pixels_to_uv,
    sample_grid_along_contour,
    sample_grid_at_uv_point,
)
from analysis.receptive_field_mapping.metrics.rf_level_set_geometry import (
    contour_censored_flags,
    mask_island_contours,
)

__all__ = ["polygon_fields", "level_contours_from_masks", "leveled_boundary_contour"]


def polygon_fields(contour_rc, grid_u, grid_v, grid_z, peak_uv) -> dict:
    """The 11 geometric fields of one polygon (same helpers as the inflection method)."""
    contour_uv = contour_pixels_to_uv(contour_rc, grid_u, grid_v)
    area_uv = compute_polygon_area(contour_uv)
    perimeter_uv = compute_polygon_perimeter(contour_uv)
    circularity = 4.0 * math.pi * area_uv / perimeter_uv ** 2 if perimeter_uv > 0 else float("nan")
    centroid_uv = compute_polygon_centroid(contour_uv)
    major, minor, orient = compute_contour_pca(contour_uv)
    return dict(
        contour_uv=contour_uv,
        area_uv=float(area_uv),
        perimeter_uv=float(perimeter_uv),
        circularity=float(circularity),
        centroid_uv=(float(centroid_uv[0]), float(centroid_uv[1])),
        peak_uv=peak_uv,
        pca_major_uv=float(major),
        pca_minor_uv=float(minor),
        pca_orientation_deg=float(orient),
        mean_iff_on_contour=float(sample_grid_along_contour(grid_z, contour_rc)),
        iff_at_centroid=float(sample_grid_at_uv_point(grid_z, grid_u, grid_v, centroid_uv)),
    )


def level_contours_from_masks(
    *,
    level_order: Sequence[str],
    masks: Mapping[str, np.ndarray],
    level_values: Mapping[str, float],
    level_censored: Mapping[str, bool],
    main_peak: tuple[int, int],
    observed: np.ndarray,
    plateau_shape: str,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    grid_z: np.ndarray,
) -> dict[str, LevelContour]:
    """Per-level masks -> ordered ``{level: LevelContour}`` (inner -> outer).

    Each level's polygon is the outer boundary of the mask component holding
    ``main_peak`` (grid ``(row, col)``); further components are its islands.
    ``censored_vertices`` flags contour vertices next to an unobserved cell
    (outside ``observed``) or the grid edge. Raises when the main peak is not in
    exactly one island of a level, or when a level is missing.
    """
    pk = np.array([[main_peak[0], main_peak[1]]], dtype=float)
    pk_uv = contour_pixels_to_uv(pk, grid_u, grid_v)[0]
    peak_uv = (float(pk_uv[0]), float(pk_uv[1]))
    levels: dict[str, LevelContour] = {}
    for name in level_order:
        for src, what in ((masks, "mask"), (level_values, "level value"),
                          (level_censored, "censored flag")):
            if name not in src:
                raise ValueError(f"level {name!r}: no {what}")
        mask = masks[name]
        islands = mask_island_contours(mask)
        main_idx = [i for i, (comp, _) in enumerate(islands) if comp[main_peak]]
        if len(main_idx) != 1:
            raise ValueError(f"level {name!r}: the main peak is not in exactly one island")
        _main_comp, main_rc = islands[main_idx[0]]
        others = [rc for i, (_, rc) in enumerate(islands) if i != main_idx[0]]
        levels[name] = LevelContour(
            **polygon_fields(main_rc, grid_u, grid_v, grid_z, peak_uv),
            mask=mask.copy(),
            level_value=float(level_values[name]),
            censored=bool(level_censored[name]),
            censored_vertices=contour_censored_flags(main_rc, mask, observed),
            plateau_shape=plateau_shape,
            islands_uv=tuple(contour_pixels_to_uv(rc, grid_u, grid_v) for rc in others),
            islands_censored_vertices=tuple(
                contour_censored_flags(rc, mask, observed) for rc in others
            ),
        )
    return levels


def leveled_boundary_contour(
    levels: Mapping[str, LevelContour],
    primary: str,
    method_name: str,
    diagnostic_fields: Mapping[str, np.ndarray],
) -> BoundaryContour:
    """A :class:`BoundaryContour` carrying ``levels`` whose top-level fields mirror ``primary``."""
    if primary not in levels:
        raise ValueError(f"primary level {primary!r} is not one of {list(levels)}")
    top = levels[primary]
    return BoundaryContour(
        contour_uv=top.contour_uv,
        area_uv=top.area_uv,
        perimeter_uv=top.perimeter_uv,
        circularity=top.circularity,
        centroid_uv=top.centroid_uv,
        peak_uv=top.peak_uv,
        pca_major_uv=top.pca_major_uv,
        pca_minor_uv=top.pca_minor_uv,
        pca_orientation_deg=top.pca_orientation_deg,
        mean_iff_on_contour=top.mean_iff_on_contour,
        iff_at_centroid=top.iff_at_centroid,
        method_name=method_name,
        diagnostic_fields=diagnostic_fields,
        levels=levels,
        primary_level=primary,
    )
