"""The across-neuron table: one row per neuron, description only.

Each row holds what is known about a neuron (type, participant, site), how it
was sampled (touches, trials, blocks, coverage), where its field lies on the
skin and how the skin curves there, and the descriptors of its descriptive
maps with their censoring. Nothing here is pooled over neurons and no p-value
is computed: with 11 units of 5 types on 5 sites recorded by one experimenter
in one protocol order, an association across neurons can only be shown.

Which map
---------
The row is built from one cell per gesture subset (``all``, ``tap``,
``stroke``) of the **primary contactor**, under the primary variant of the
descriptive layer and the settled statistic. The curvature columns refer to
the neural RF region of the primary subset.

Curvature
---------
The primary curvature predictor is **the area-weighted median of the principal
curvatures over the interior of the RF region**: the region vertices at least
one fitting radius from the scan edge, each fitted with a ball of that radius.
It is stable across definitions of the region, where the value at the centroid
is not, and it needs no centroid: it exists whenever three region vertices lie
that far inside the scan. :func:`region_interior_curvature` returns it with an
explicit status (:class:`~analysis.rf_drivers.location_predictors.InteriorStatus`)
instead of a silent blank. The value at the centroid vertex (the region vertex
nearest to the intensity-weighted centroid, hence always on the skin) and the
other radii are kept as sensitivity columns.

Two fitting methods are written side by side. The configured one (``jet``, a
polynomial height fit) is stable on any skin, flat included, but reads a
curved surface too curved as radius x curvature grows: measured on cylinders
with 0.1 mm scan noise, +4 % at 0.5, +22 % at 1.0, +65 % at 1.5. The implicit
quadric is unbiased there (0.99 to 1.00) but unstable under noise at radius x
curvature of 0.4 and below (within-region SD 0.15 to 6 /mm on the recordings,
against 0.001 to 0.008 for the jet), cannot be fitted on flat skin, and its
region summary fails as soon as one vertex of the region fails. The jet
therefore stays the primary column, ``rf_r_times_k1_median_<r>`` says how biased each value
can be, and the ``_quadric`` columns give the unbiased reading where it exists.
The ratio of k1 across radii is not written: with a biased fit it reads the
bias, not a dependence on scale.

Lower bounds
------------
For every size and width descriptor ``<d>`` the row carries ``<d>`` (the
number), ``<d>_censor`` (``none`` / ``right`` / ``indeterminate`` /
``undefined``) and ``<d>_is_lower_bound``. A value whose flag is true is a
lower bound and must be plotted and read as one.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.rf_drivers.config import CurvatureSettings
from analysis.rf_drivers.curvature import (
    CurvatureFitError, Surface, boundary_distance_mm, region_curvature_summary,
)
from analysis.rf_drivers.describe import GESTURE_SUBSETS, PRIMARY_VARIANT, SETTLED_STATISTIC
from analysis.rf_drivers.location_predictors import (
    FIT_OK, REFERENCE_SIDE, InteriorStatus, all_radii, fit_at_radii,
)

logger = logging.getLogger(__name__)

#: Descriptors carried into the neuron table for each gesture subset.
TABLE_DESCRIPTORS: tuple[str, ...] = (
    "peak_hz", "background_hz", "support_area_mm2", "area_0.25", "area_0.5", "area_0.75", "area_eff",
    "sigma_major", "sigma_minor", "sigma_along", "sigma_across", "elongation", "orientation_deg",
    "n_hotspots", "n_satellites", "satellite_area_mm2", "centroid_hotspot_mm", "floor_area_fraction",
    "frac_area_in_scan_edge_band", "centroid_neural_to_contact_mm",
)
_MIN_REGION_VERTICES = 3


def _tag(radius_mm: float) -> str:
    return f"r{radius_mm:g}"


def region_interior_curvature(
    surface: Surface,
    region_vertex_idx: ndarray,
    camera_position_xyz: ndarray,
    curvature: CurvatureSettings,
    radius_mm: float,
) -> dict:
    """Area-weighted median curvature over the region vertices at least ``radius_mm`` from the scan edge.

    Returns the columns ``rf_interior_status_<r>``, ``rf_interior_fit_failure_<r>``,
    ``rf_interior_n_vertices_<r>``, ``rf_frac_area_used_<r>``, ``rf_k1_median_<r>``,
    ``rf_k2_median_<r>``, ``rf_curvedness_median_<r>`` and
    ``rf_min_curv_dir_coherence_<r>``. The four values are ``None`` unless the
    status is ``ok``; a fit that fails at one interior vertex makes the summary
    ``fit_failed`` with the reason of that vertex.
    """
    idx = np.asarray(region_vertex_idx)
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or len(np.unique(idx)) != len(idx):
        raise ValueError("region_vertex_idx must be a 1-D integer array without duplicates.")
    if len(idx) and (idx.min() < 0 or idx.max() >= len(surface.points)):
        raise ValueError("region_vertex_idx outside the vertex array.")
    tag = _tag(radius_mm)
    values = {f"rf_k1_median_{tag}": None, f"rf_k2_median_{tag}": None, f"rf_curvedness_median_{tag}": None,
              f"rf_min_curv_dir_coherence_{tag}": None}
    failure = None
    interior = idx[boundary_distance_mm(surface, surface.points[idx]) >= radius_mm] if len(idx) else idx
    area = surface.vertex_area[idx]
    if len(idx) < _MIN_REGION_VERTICES:
        status = InteriorStatus.REGION_TOO_SMALL
    elif len(interior) < _MIN_REGION_VERTICES:
        status = InteriorStatus.INTERIOR_TOO_SMALL
    else:
        try:
            summary = region_curvature_summary(
                surface, interior, radius_mm, camera_position_xyz, REFERENCE_SIDE, method=curvature.method,
                degree=curvature.degree, neighbourhood=curvature.neighbourhood, min_points=curvature.min_points,
                min_hint_cosine=curvature.min_hint_cosine)
        except CurvatureFitError as error:
            logger.warning("[RF drivers] no interior curvature summary at %s mm: %s", radius_mm, error)
            status, failure = InteriorStatus.FIT_FAILED, error.reason.value
        else:
            status = InteriorStatus.OK
            values = {f"rf_k1_median_{tag}": summary.k1_median, f"rf_k2_median_{tag}": summary.k2_median,
                      f"rf_curvedness_median_{tag}": summary.curvedness_median,
                      f"rf_min_curv_dir_coherence_{tag}": summary.min_curv_dir_coherence}
    return {
        f"rf_interior_status_{tag}": status.value, f"rf_interior_fit_failure_{tag}": failure,
        f"rf_interior_n_vertices_{tag}": int(len(interior)),
        f"rf_frac_area_used_{tag}": (
            float(surface.vertex_area[interior].sum() / area.sum()) if len(idx) and area.sum() > 0 else None),
        **values,
    }


def curvature_columns(
    surface: Surface,
    region_vertex_idx: ndarray,
    centroid_vertex: int,
    camera_position_xyz: ndarray,
    curvature: CurvatureSettings,
) -> dict:
    """Curvature and scan-edge columns of one RF region.

    Interior medians at the primary and the sensitivity radii
    (:func:`region_interior_curvature`), the fit at the centroid vertex at the
    same radii (``skin_k1_<r>``, ``skin_k2_<r>``, ``skin_fit_status_<r>``), and
    how the region sits against the scan edge.
    """
    idx = np.asarray(region_vertex_idx)
    if not np.any(idx == centroid_vertex):
        raise ValueError(f"The centroid vertex {centroid_vertex} is not a vertex of the region.")
    radii = (curvature.primary_radius_mm, *curvature.sensitivity_radii_mm)
    columns: dict = {}
    for radius in radii:
        columns.update(region_interior_curvature(surface, idx, camera_position_xyz, curvature, radius))
    query = surface.points[int(centroid_vertex)]
    fits = fit_at_radii(surface, query, camera_position_xyz, curvature, all_radii(curvature))
    for radius in radii:
        fit, status = fits[float(radius)]
        tag = _tag(radius)
        columns[f"skin_fit_status_{tag}"] = status
        columns[f"skin_k1_{tag}"] = None if fit is None else fit.k1
        columns[f"skin_k2_{tag}"] = None if fit is None else fit.k2
    main, status = fits[float(curvature.primary_radius_mm)]
    tag = _tag(curvature.primary_radius_mm)
    columns[f"skin_mean_curv_{tag}"] = None if main is None else main.mean_curvature
    columns[f"skin_ball_incomplete_{tag}"] = None if main is None else bool(main.ball_incomplete)
    # Radius x curvature of the primary predictor: the jet fit reads a cylinder 5 % too curved at 0.5,
    # 23 % at 1.0 and 66 % at 1.5 (measured), so this product says how far a value can be trusted.
    median_k1 = columns[f"rf_k1_median_{tag}"]
    columns[f"rf_r_times_k1_median_{tag}"] = (
        None if median_k1 is None else float(curvature.primary_radius_mm * median_k1))
    # Indicative only: the factor by which a jet fit over-reads a CYLINDER of that curvature,
    # 1 + (3/16)(r k)^2. The skin is not a cylinder (k1 at 12 mm over k1 at 6 mm is 0.34 to 1.06 in
    # the recordings, against 1.02 to 1.32 for cylinders), so this is not a correction.
    columns[f"rf_jet_cylinder_truncation_factor_{tag}_indicative"] = (
        None if median_k1 is None
        else float(1.0 + (3.0 / 16.0) * (curvature.primary_radius_mm * median_k1) ** 2))
    # The other fitting method at the primary radius, beside the configured one.
    other_method = "quadric" if curvature.method == "jet" else "jet"
    other = dataclasses.replace(curvature, method=other_method)
    for name, value in region_interior_curvature(surface, idx, camera_position_xyz, other,
                                                 curvature.primary_radius_mm).items():
        if name.startswith(("rf_interior_status", "rf_interior_fit_failure", "rf_k1_median", "rf_k2_median")):
            columns[f"{name}_{other_method}"] = value
    other_fit, other_status = fit_at_radii(surface, query, camera_position_xyz, other,
                                           (curvature.primary_radius_mm,))[float(curvature.primary_radius_mm)]
    columns[f"skin_fit_status_{tag}_{other_method}"] = other_status
    columns[f"skin_k1_{tag}_{other_method}"] = None if other_fit is None else other_fit.k1
    columns[f"skin_k2_{tag}_{other_method}"] = None if other_fit is None else other_fit.k2
    columns["curvature_method"] = curvature.method
    edge_distance = boundary_distance_mm(surface, surface.points[idx])
    area = surface.vertex_area[idx]
    columns.update({
        "centroid_vertex": int(centroid_vertex),
        "skin_edge_dist_mm": float(boundary_distance_mm(surface, query[None, :])[0]),
        "rf_min_edge_dist_mm": float(edge_distance.min()),
        f"rf_frac_area_within_{curvature.edge_band_mm:g}mm_of_edge": float(
            area[edge_distance < curvature.edge_band_mm].sum() / area.sum()),
        "rf_region_n_vertices": int(len(idx)), "rf_region_area_mm2": float(area.sum()),
    })
    if status != FIT_OK and main is not None:
        raise AssertionError("A fit exists whose status is not ok.")
    return columns


def descriptor_columns(descriptor_table: pd.DataFrame, session_id: str, contactor: str, subset: str) -> Optional[dict]:
    """Wide columns ``<subset>_<descriptor>...`` of one cell, or ``None`` when the cell was not described."""
    cell = descriptor_table[
        (descriptor_table["session_id"] == session_id) & (descriptor_table["contactor"] == contactor)
        & (descriptor_table["subset"] == subset) & (descriptor_table["variant"] == PRIMARY_VARIANT)
        & (descriptor_table["statistic"] == SETTLED_STATISTIC)]
    if len(cell) == 0:
        return None
    if not cell["descriptor"].is_unique:
        raise ValueError(f"{session_id} / {contactor} / {subset}: a descriptor is listed twice.")
    cell = cell.set_index("descriptor")
    missing = [name for name in TABLE_DESCRIPTORS if name not in cell.index]
    if missing:
        raise ValueError(f"{session_id} / {contactor} / {subset}: descriptor(s) {missing} are missing.")

    def number(value):
        return None if pd.isna(value) else float(value)

    columns: dict = {}
    for name in TABLE_DESCRIPTORS:
        row = cell.loc[name]
        key = f"{subset}_{name}"
        if name == "centroid_neural_to_contact_mm":
            columns[key] = number(row["difference"])
            columns[f"{key}_kind"] = row["difference_kind"]
            continue
        columns[key] = number(row["neural_value"])
        columns[f"{key}_censor"] = row["neural_censor_kind"]
        columns[f"{key}_reason"] = row["neural_reason"]
        columns[f"{key}_is_lower_bound"] = bool(row["neural_censor_kind"] == "right")
        columns[f"{key}_contact"] = number(row["contact_value"])
        columns[f"{key}_contact_censor"] = row["contact_censor_kind"]
        columns[f"{key}_log_ratio"] = number(row["log_ratio"])
        columns[f"{key}_difference"] = number(row["difference"])
        columns[f"{key}_difference_kind"] = row["difference_kind"]
        for field in ("neural_value", "log_ratio"):
            columns[f"{key}_{field}_low"] = number(row[f"{field}_low"])
            columns[f"{key}_{field}_high"] = number(row[f"{field}_high"])
            columns[f"{key}_{field}_n_defined"] = number(row[f"{field}_n_defined"])
            columns[f"{key}_{field}_interval_status"] = row[f"{field}_interval_status"]
        columns[f"{key}_interval_share_censored"] = number(row["interval_share_censored"])
    columns[f"{subset}_interval_kind"] = cell["interval_kind"].iloc[0]
    # Every interval of this row is over the replicates whose value is uncensored, and only those.
    columns[f"{subset}_intervals_conditional_on_uncensored_replicates"] = True
    # How well the regions are sampled (constant over the descriptors of a cell).
    first = cell.iloc[0]
    columns[f"{subset}_floor_touches"] = number(first["floor_touches"])
    for side in ("neural", "contact"):
        columns[f"{subset}_{side}_region_median_touches"] = number(first[f"{side}_region_median_touches"])
        flag = first[f"{side}_region_near_floor"]
        columns[f"{subset}_{side}_region_near_floor"] = None if pd.isna(flag) else bool(flag)
    return columns


def neuron_row(
    neuron: pd.Series,
    touch_table: pd.DataFrame,
    cell_table: pd.DataFrame,
    descriptor_table: pd.DataFrame,
    maps: dict,
    surface: Surface,
    camera_position_xyz: ndarray,
    curvature: CurvatureSettings,
    *,
    contactor: str,
    subset: str,
) -> dict:
    """The row of one neuron (see the module docstring).

    ``maps`` holds the arrays of the session's primary descriptive maps keyed
    ``<contactor>|<subset>|<name>``. Raises when the primary cell
    (``contactor``, ``subset``) was not described: the table has no row to
    fall back on.
    """
    session_id = str(neuron["session_id"])
    row = {name: neuron[name] for name in ("session_id", "unit_name", "participant", "unit_type", "site", "nerve")}
    row.update({
        "n_touches": int(len(touch_table)), "n_taps": int((touch_table["gesture"] == "tap").sum()),
        "n_strokes": int((touch_table["gesture"] == "stroke").sum()),
        "n_trials": int(len(touch_table[["block_order_id", "trial_id"]].drop_duplicates())),
        "n_blocks": int(touch_table["block_order_id"].nunique()),
        "contactors": " | ".join(sorted(touch_table["contactor_instructed"].unique())),
        "table_contactor": contactor, "table_subset": subset,
    })
    cells = cell_table[(cell_table["session_id"] == session_id) & (cell_table["contactor"] == contactor)]
    for name in GESTURE_SUBSETS:
        cell = cells[cells["subset"] == name]
        if len(cell) > 1:
            raise ValueError(f"{session_id} / {contactor} / {name}: listed {len(cell)} times in the cell table.")
        present = len(cell) == 1
        row[f"{name}_cell_status"] = cell["cell_status"].iloc[0] if present else "no_touch"
        for column in ("n_touches", "n_trials", "n_blocks", "support_area_mm2", "support_median_touches"):
            value = cell[column].iloc[0] if present else None
            row[f"{name}_{column}"] = None if value is None or pd.isna(value) else float(value)
        described = descriptor_columns(descriptor_table, session_id, contactor, name)
        if described is not None:
            row.update(described)
    if f"{subset}_area_0.5" not in row:
        raise ValueError(
            f"{session_id}: the primary cell {contactor!r} / {subset!r} was not described "
            f"(status {row[f'{subset}_cell_status']}); the neuron table needs it.")

    prefix = f"{contactor}|{subset}|"
    for name in ("neural_region", "neural_centroid_vertex"):
        if prefix + name not in maps:
            raise ValueError(f"{session_id}: the primary map has no {name!r}; it has no contrast and no RF region.")
    region = np.flatnonzero(maps[prefix + "neural_region"])
    row.update(curvature_columns(surface, region, int(maps[prefix + "neural_centroid_vertex"]),
                                 camera_position_xyz, curvature))
    row["stroke_axis_coherence"] = float(cells["stroke_axis_coherence"].iloc[0])
    return row


def load_descriptive_maps(path: Path) -> dict:
    """The arrays of one session's ``<sid>_descriptive_maps.npz``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Descriptive maps not found: {path} (run the stage 'descriptive' first).")
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.keys()}
