"""Shared computation functions for population RF heatmaps."""

import numpy as np
from scipy.ndimage import label

from analysis.pipeline.shared_constants import GESTURE_TYPES  # noqa: F401  re-exported for consumers
from analysis.receptive_field_mapping.data.vertex_accumulator import (
    accumulate_vertex_values_into,
    empty_accumulator,
)


def compute_rf_heatmap(
    touch_indices: list[int],
    rf_vertex_indices: list[np.ndarray],
    rf_values: list[np.ndarray],
    n_verts: int,
) -> np.ndarray:
    """Mean RF value per vertex across selected touches. NaN for uncontacted.

    Every touch contributes with weight ``1.0``. Cross-touch weighting (a
    deeper touch outranking a shallower one) is deliberately not applied here:
    the depth weighting is a *within-frame* redistribution of credit, and each
    touch's RF value has already been reduced over its own frames.
    """
    accum = empty_accumulator(n_verts)
    for idx in touch_indices:
        verts = rf_vertex_indices[idx]
        vals = rf_values[idx]
        if len(verts) == 0:
            continue
        accumulate_vertex_values_into(
            accum, verts, vals, np.ones(len(verts), dtype=np.float64)
        )
    result = accum.value_sum
    count = accum.point_count.astype(np.float64)
    nonzero = count > 0
    result[nonzero] /= count[nonzero]
    result[~nonzero] = np.nan
    return result


def compute_unique_touch_count(
    cp_vertex_idx: np.ndarray,
    cp_touch_idx: np.ndarray,
    cp_mask: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    """Per-vertex count of distinct touches among masked contact points."""
    vertex_idx = cp_vertex_idx[cp_mask]
    touch_idx = cp_touch_idx[cp_mask]

    if len(vertex_idx) == 0:
        return np.zeros(n_verts, dtype=np.int64)

    # Encode (vertex, touch) pairs as a single integer for fast deduplication.
    max_touch = int(touch_idx.max()) + 1
    key = vertex_idx * max_touch + touch_idx
    unique_keys = np.unique(key)

    # Decode vertex indices from deduplicated keys.
    unique_verts = unique_keys // max_touch

    return np.bincount(unique_verts, minlength=n_verts).astype(np.int64)


def compute_threshold_from_ratio(ratio_pct: float, n_filtered: int) -> int:
    """Convert a percentage threshold to an absolute integer count."""
    return max(1, round(ratio_pct / 100 * n_filtered))


def apply_vertex_threshold(
    heatmap_val: np.ndarray,
    unique_touch_count: np.ndarray,
    threshold: int,
) -> np.ndarray:
    """Set below-threshold contacted vertices to -1.0 (grey marker)."""
    result = heatmap_val.copy()
    # A vertex is "contacted" when it has a positive unique-touch count.
    contacted = unique_touch_count > 0
    below_threshold = contacted & (unique_touch_count < threshold)
    result[below_threshold] = -1.0
    return result


def build_gesture_touch_indices(gesture_types: np.ndarray, gtype: str) -> np.ndarray:
    """Return touch indices where gesture_types == gtype."""
    return np.where(gesture_types == gtype)[0]


def clean_heatmap_islands(grid_z: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component (island) of ``grid_z``.

    The interpolated heatmap is frequently not one unified blob: sparse
    disconnected groups ("islands") surround the main field and produce
    artifacts in every downstream contour mechanism. This collapses the field
    to a single unified region by NaN-filling every component except the one
    with the most non-NaN cells.

    Size, not peak value, selects the island: a tiny patch at the mesh edge can
    carry a marginally higher value than the real receptive field (e.g. an
    11-cell patch with max 17.90 vs an 11,772-cell field with max 17.74), and
    keeping the peak's island would discard the real field.

    Algorithm:
      1. ``valid = ~np.isnan(grid_z)``.
      2. Label connected components of ``valid`` with ``scipy.ndimage.label``
         using the default 4-connectivity structure (matching
         ``_select_peak_basin_contour``'s convention in rf_inflection_boundary).
      3. Count the cells of each component and select the one with the largest
         count.
      4. On a copy, set every cell outside that component to NaN; return the
         copy.

    Fail-fast contract: raises ``ValueError`` if ``grid_z`` is all-NaN (no
    valid component to retain), or if two or more components tie for the
    largest cell count (no unique island to retain).
    """
    if np.all(np.isnan(grid_z)):
        raise ValueError(
            "clean_heatmap_islands: grid_z is all-NaN; no valid component to retain."
        )

    valid = ~np.isnan(grid_z)
    labeled, n_components = label(valid)
    # Component labels run 1..n_components; label 0 is the NaN background.
    component_sizes = np.bincount(labeled[valid], minlength=n_components + 1)[1:]
    largest_size = int(component_sizes.max())
    largest_labels = np.flatnonzero(component_sizes == largest_size) + 1
    if len(largest_labels) > 1:
        raise ValueError(
            "clean_heatmap_islands: components "
            f"{largest_labels.tolist()} tie for the largest size "
            f"({largest_size} cells); no unique island to retain."
        )
    keep_label = int(largest_labels[0])

    cleaned = grid_z.copy()
    cleaned[labeled != keep_label] = np.nan
    return cleaned
