"""Location and skin-curvature predictors of one session's receptive field.

Which surface
-------------
Curvature is fitted to the **vertices of the cleaned session mesh** (``V`` of
``<sid>_slim_uv.npz``), not to the raw scan cloud. Reasons:

1. The RF map lives on these vertices: the stored map, the RF region and its
   centroid are sets of cleaned-mesh vertex indices, so the fit, the region and
   the query share one index space and nothing has to be transferred.
2. Only the mesh has faces, and with them a scan edge (its boundary loop), a
   skin area per vertex and the completeness measures of a fitting ball.
3. The two point sets are nearly the same: on the hand scans 99.6 % or more of
   the cleaned vertices are scan points to the last bit; the rest fill holes.

What the choice costs is reported next to every value rather than assumed away:
``skin_ball_frac_not_scan_<r>`` is the share of the points of the centroid ball
that are not scan points, ``rf_frac_area_not_scan`` the same for the RF region,
and ``skin_k1_<r>_scan_cloud`` / ``skin_k2_<r>_scan_cloud`` repeat the fit on the
raw scan cloud at the same query.

The pipeline links the two sets in one direction only: a cleaned vertex takes
the map value of its nearest raw vertex (up to 3.58 mm away for a hole-filling
vertex). That link moves *map values*; curvature never crosses it, because both
the map and the fit are read on the cleaned vertices.

Index relationships this module relies on, each asserted (here or in a loader):

* the stored map's mesh arrays equal the cleaned mesh's ``V`` and ``F``, so a
  map index is a mesh vertex index (:func:`require_same_mesh`);
* the scan cloud's rows are the raw scan vertices the mesh is linked to, the
  mesh was built from that file, and the camera-frame cloud matches it row by
  row under a rigid motion (``io.scan_cloud.load_scan_cloud``);
* at least ``min_faces_facing_camera`` of the mesh faces face the recovered
  camera position consistently, which is what makes it the outward reference.

RF region
---------
The region is read from the map, never from a pipeline boundary: the supported
vertices whose value exceeds ``background + f x (peak - background)``, with
``f = region_fraction`` (0.5) and the sensitivity fractions (0.25, 0.75) as
further rows. The centroid is the intensity-weighted centroid of the excess
above that level in the chart (``descriptors.describe_map`` with the floor at
``f``); the query point of the curvature fit is the mesh vertex nearest to it
in the chart, so that it lies on the skin.

A region can come in several parts (``region_n_parts``), and the centroid of
two parts can fall between them, even outside the flattened scan. When the
centroid is further than ``curvature.max_snap_mm`` from every vertex in the
chart, there is no skin at the centroid: every centroid-based column is empty
with the status ``centroid_off_surface``. The nearest vertex is then a point of
the scan edge and is not used. A centroid that does land on skin can still lie
between the parts: ``centroid_to_region_mm`` is its distance to the nearest
region vertex (0 when the centroid vertex belongs to the region).

Missing values
--------------
A field cut by the scan edge has its centroid near that edge, where a small
ball can hold too few points for a fit. Such a fit is not an error of the run:
its columns are empty and ``skin_fit_status_<r>`` (or ``fit_status`` in the
per-radius table, ``rf_interior_status`` for the region summary) holds the
reason, one of ``curvature.FitFailure`` or :class:`InteriorStatus`. Only
:class:`~analysis.rf_drivers.curvature.CurvatureFitError` is recorded that way;
every other error stops the run.

Units: curvatures 1/mm (convex seen from outside positive, k1 >= k2), lengths
mm. The 3-D direction vectors are in the session's own frame and must not be
compared across sessions; only angles are frame-free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy import ndarray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analysis.rf_drivers.config import CurvatureSettings, DescriptorConfig, LocationSettings
from analysis.rf_drivers.curvature import (
    CurvatureFitError, CurvatureResult, Surface, boundary_distance_mm, estimate_curvature,
    rf_region_curvature_columns,
)
from analysis.rf_drivers.descriptors import MapDescription, describe_map
from analysis.rf_drivers.io.mesh import Chart, SessionMesh
from analysis.rf_drivers.io.response_fields import StoredResponseFields
from analysis.rf_drivers.io.scan_cloud import ScanCloud

logger = logging.getLogger(__name__)

REFERENCE_SIDE = "exterior"       # the camera is outside the skin
FIT_OK = "ok"
CENTROID_OFF_SURFACE = "centroid_off_surface"
_MIN_REGION_VERTICES = 3          # the smallest set ``rf_region_curvature_columns`` accepts


class InteriorStatus(str, Enum):
    """Whether the region summary away from the scan edge could be computed."""

    OK = "ok"
    REGION_TOO_SMALL = "region_has_fewer_than_3_vertices"
    INTERIOR_TOO_SMALL = "fewer_than_3_region_vertices_beyond_the_radius_from_the_scan_edge"
    FIT_FAILED = "fit_failed"         # the reason is in ``rf_interior_fit_failure``
    CENTROID_OFF_SURFACE = CENTROID_OFF_SURFACE


def require_same_mesh(mesh: SessionMesh, stored: StoredResponseFields) -> None:
    """Raise unless the stored maps are indexed by the vertices of *mesh*."""
    if not (np.array_equal(stored.vertices, mesh.vertices) and np.array_equal(stored.faces, mesh.faces)):
        raise ValueError(
            f"{mesh.session_id}: the stored RF maps are not on the cleaned mesh of the SLIM cache "
            f"({stored.vertices.shape} / {stored.faces.shape} against {mesh.vertices.shape} / {mesh.faces.shape}, "
            f"or different values); a map index would not be a mesh vertex index."
        )
    if not np.array_equal(stored.uv, mesh.uv):
        raise ValueError(f"{mesh.session_id}: the stored RF maps carry another flattening than the SLIM cache.")


def faces_facing_fraction(surface: Surface, viewpoint_xyz: ndarray) -> float:
    """Largest share of faces whose normals point to the same side of the viewpoint.

    1 when every face of a consistently wound mesh is seen from its front (or
    every one from its back). Faces seen edge-on count for neither side.
    """
    triangles = surface.points[surface.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    towards = np.asarray(viewpoint_xyz, dtype=np.float64) - triangles.mean(axis=1)
    side = np.einsum("ij,ij->i", normals, towards)
    return float(max(np.mean(side > 0), np.mean(side < 0)))


@dataclass(frozen=True)
class RFRegion:
    """The map-based RF region at one fraction of the contrast."""

    fraction: float
    description: MapDescription       # descriptors with the floor at ``fraction``
    vertex_idx: ndarray               # region vertices (cleaned-mesh indices)
    centroid_chart_mm: ndarray        # (2,)
    centroid_vertex: int              # mesh vertex nearest to the centroid in the chart
    centroid_xyz: ndarray             # its 3-D position: the query of the curvature fit
    centroid_snap_mm: float           # chart distance between the centroid and that vertex
    weighted_mean_xyz: ndarray        # the same weights applied to the 3-D positions (off the skin when it curves)


def rf_region(
    values: ndarray,
    observed: ndarray,
    mesh: SessionMesh,
    chart: Chart,
    scan_edge_distance_mm: ndarray,
    fraction: float,
    descriptor_config: DescriptorConfig,
) -> RFRegion:
    """The RF region of a map at ``fraction`` of its contrast, and its centroid."""
    surface = mesh.surface
    description = describe_map(
        values, observed, surface.vertex_area, chart.positions_mm, surface.edges, scan_edge_distance_mm, None,
        descriptor_config.settings(floor_fraction=fraction))
    if description.above_floor_mask is None:
        raise ValueError(
            f"{mesh.session_id}: the map has no contrast (peak {description.peak_hz} Hz, background "
            f"{description.background_hz} Hz); it has no RF region.")
    region = description.above_floor_mask
    if not np.all(observed[region]):
        raise AssertionError("The RF region holds unobserved vertices.")
    centroid = np.array([description.value("centroid_x_mm"), description.value("centroid_y_mm")])
    snap, centroid_vertex = cKDTree(chart.positions_mm).query(centroid)
    excess = np.where(region, values - (description.background_hz
                                        + fraction * (description.peak_hz - description.background_hz)), 0.0)
    weight = surface.vertex_area * excess
    return RFRegion(
        fraction=float(fraction), description=description, vertex_idx=np.flatnonzero(region),
        centroid_chart_mm=centroid, centroid_vertex=int(centroid_vertex),
        centroid_xyz=surface.points[int(centroid_vertex)].copy(), centroid_snap_mm=float(snap),
        weighted_mean_xyz=(weight / weight.sum()) @ surface.points,
    )


def region_parts(surface: Surface, region_vertex_idx: ndarray) -> tuple[int, float]:
    """(number of connected parts of the region on the mesh graph, area share of the largest)."""
    inside = np.zeros(len(surface.points), dtype=bool)
    inside[region_vertex_idx] = True
    edges = surface.edges[inside[surface.edges[:, 0]] & inside[surface.edges[:, 1]]]
    n = len(surface.points)
    _, label = connected_components(
        coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)
    part_area = np.bincount(label[region_vertex_idx], weights=surface.vertex_area[region_vertex_idx])
    part_area = part_area[part_area > 0]
    return int(len(np.unique(label[region_vertex_idx]))), float(part_area.max() / part_area.sum())


def _radius_tag(radius_mm: float) -> str:
    return f"r{radius_mm:g}"


def fit_at_radii(
    surface: Surface, query_xyz: ndarray, camera_position_xyz: ndarray, curvature: CurvatureSettings,
    radii_mm: tuple[float, ...],
) -> dict[float, tuple[Optional[CurvatureResult], str]]:
    """``{radius: (fit or None, status)}``: the configured fit at the query for each radius.

    A neighbourhood that cannot be fitted gives ``(None, <FitFailure code>)``.
    """
    fits = {}
    for radius in radii_mm:
        try:
            fits[float(radius)] = (estimate_curvature(
                surface, query_xyz, radius, camera_position_xyz - query_xyz, method=curvature.method,
                degree=curvature.degree, neighbourhood=curvature.neighbourhood, max_snap_mm=curvature.max_snap_mm,
                min_points=curvature.min_points, min_hint_cosine=curvature.min_hint_cosine), FIT_OK)
        except CurvatureFitError as error:
            logger.warning("[RF drivers] no curvature fit at %s mm: %s", radius, error)
            fits[float(radius)] = (None, error.reason.value)
    return fits


def all_radii(curvature: CurvatureSettings) -> tuple[float, ...]:
    """Primary, sensitivity and scale-ratio radii, ascending."""
    return tuple(sorted({curvature.primary_radius_mm, *curvature.sensitivity_radii_mm,
                         *curvature.scale_ratio_radii_mm}))


def curvature_by_radius_rows(
    fits: dict[float, tuple[Optional[CurvatureResult], str]], curvature: CurvatureSettings,
    scan_edge_distance_mm: Optional[float],
) -> list[dict]:
    """One row per radius: the full fit at the query, or its failure status."""
    names = ("k1_per_mm", "k2_per_mm", "mean_curvature_per_mm", "gaussian_curvature_per_mm2", "curvedness_per_mm",
             "shape_index", "shape_index_defined", "fit_residual_rms_mm", "n_neighbours", "r_times_kmax",
             "ball_fill", "ball_incomplete", "ball_touches_scan_edge")
    vectors = tuple(f"{name}_{axis}" for name in ("dir_k1", "dir_k2", "normal") for axis in "xyz")
    rows = []
    for radius, (fit, status) in sorted(fits.items()):
        row = {"radius_mm": radius, "is_primary_radius": bool(radius == curvature.primary_radius_mm),
               "fit_status": status, "scan_edge_distance_mm": scan_edge_distance_mm}
        if fit is None:
            row.update(dict.fromkeys(names + vectors))
        else:
            row.update({
                "k1_per_mm": fit.k1, "k2_per_mm": fit.k2, "mean_curvature_per_mm": fit.mean_curvature,
                "gaussian_curvature_per_mm2": fit.gaussian_curvature, "curvedness_per_mm": fit.curvedness,
                "shape_index": fit.shape_index if fit.shape_index_defined else None,
                "shape_index_defined": fit.shape_index_defined,
                "fit_residual_rms_mm": fit.residual_rms_mm, "n_neighbours": fit.n_vertices,
                "r_times_kmax": radius * max(abs(fit.k1), abs(fit.k2)),
                "ball_fill": fit.area_fill_ratio, "ball_incomplete": fit.ball_incomplete,
                "ball_touches_scan_edge": fit.touches_mesh_boundary,
            })
            for name, vector in (("dir_k1", fit.dir1_xyz), ("dir_k2", fit.dir2_xyz), ("normal", fit.normal_xyz)):
                for axis, component in zip("xyz", vector):
                    row[f"{name}_{axis}"] = float(component)
        rows.append(row)
    return rows


def skin_columns(
    fits: dict[float, tuple[Optional[CurvatureResult], str]], curvature: CurvatureSettings,
    scan_edge_distance_mm: Optional[float],
) -> dict:
    """The centroid columns of ``curvature.skin_curvature_columns``, each radius on its own.

    Same names and values as that function when every fit succeeds (a test
    holds the two equal). Here a failed radius empties only its own columns and
    is named in ``skin_fit_status_<r>``; ``skin_k1_scale_ratio`` needs every
    scale-ratio radius fitted with k1 > 0.
    """
    primary = float(curvature.primary_radius_mm)
    tag = _radius_tag(primary)
    main, status = fits[primary]
    names = ("k1", "k2", "mean_curv", "gauss_curv", "curvedness", "shape_index", "shape_index_defined", "anisotropy")
    columns = {f"skin_fit_status_{tag}": status}
    if main is None:
        columns.update({f"skin_{name}_{tag}": None for name in names})
    else:
        columns.update({
            f"skin_k1_{tag}": main.k1, f"skin_k2_{tag}": main.k2, f"skin_mean_curv_{tag}": main.mean_curvature,
            f"skin_gauss_curv_{tag}": main.gaussian_curvature, f"skin_curvedness_{tag}": main.curvedness,
            f"skin_shape_index_{tag}": main.shape_index if main.shape_index_defined else None,
            f"skin_shape_index_defined_{tag}": main.shape_index_defined,
            f"skin_anisotropy_{tag}": main.k1 - main.k2,
        })
    for radius in curvature.sensitivity_radii_mm:
        fit, fit_status = fits[float(radius)]
        radius_tag = _radius_tag(radius)
        columns[f"skin_fit_status_{radius_tag}"] = fit_status
        columns[f"skin_k1_{radius_tag}"] = None if fit is None else fit.k1
        columns[f"skin_k2_{radius_tag}"] = None if fit is None else fit.k2
    over_radii = [fits[float(radius)][0] for radius in curvature.scale_ratio_radii_mm]
    ratio_defined = all(fit is not None and fit.k1 > 0 for fit in over_radii)
    columns["skin_k1_scale_ratio"] = (
        max(fit.k1 for fit in over_radii) / min(fit.k1 for fit in over_radii) if ratio_defined else None)
    columns["skin_k1_scale_ratio_defined"] = bool(ratio_defined)
    columns.update({
        f"skin_fit_n_vertices_{tag}": None if main is None else main.n_vertices,
        f"skin_fit_resid_mm_{tag}": None if main is None else main.residual_rms_mm,
        f"skin_r_times_kmax_{tag}": None if main is None else primary * max(abs(main.k1), abs(main.k2)),
        "skin_edge_dist_mm": scan_edge_distance_mm,
        f"skin_ball_fill_{tag}": None if main is None else main.area_fill_ratio,
        f"skin_ball_incomplete_{tag}": None if main is None else main.ball_incomplete,
        f"skin_ball_touches_edge_{tag}": None if main is None else main.touches_mesh_boundary,
    })
    return columns


def location_predictor_rows(
    mesh: SessionMesh,
    scan: ScanCloud,
    values: ndarray,
    observed: ndarray,
    *,
    descriptor_config: DescriptorConfig,
    curvature: CurvatureSettings,
    location: LocationSettings,
) -> tuple[list[dict], list[dict]]:
    """Predictor rows of one session's map: (one row per region fraction, one row per fraction and radius).

    ``values`` / ``observed`` are a map on the cleaned mesh and its support
    (the stored ``all`` map under the configured support rule). The first list
    holds the columns of ``06_curvature_prototype.md`` section 4 for each region
    fraction, the primary one first; the second the full fit, with principal
    directions, at every radius.
    """
    surface = mesh.surface
    if len(scan.points) != mesh.n_raw_vertices or not np.array_equal(scan.points, mesh.raw_vertices):
        raise ValueError(f"{mesh.session_id}: the scan cloud is not the raw scan the mesh is linked to.")
    camera = scan.camera_position_xyz
    facing = faces_facing_fraction(surface, camera)
    if facing < location.min_faces_facing_camera:
        raise ValueError(
            f"{mesh.session_id}: only {facing:.3f} of the mesh faces face the recovered camera position "
            f"(minimum {location.min_faces_facing_camera}); it cannot serve as the outward reference.")
    chart = mesh.chart()
    edge_distance = boundary_distance_mm(surface, surface.points)
    not_scan = mesh.clean_to_raw_distance_mm > 0
    scan_surface = Surface(scan.points)
    radius = curvature.primary_radius_mm
    tag = _radius_tag(radius)
    fit_settings = dict(method=curvature.method, degree=curvature.degree, neighbourhood=curvature.neighbourhood,
                        min_points=curvature.min_points, max_snap_mm=curvature.max_snap_mm,
                        min_hint_cosine=curvature.min_hint_cosine)
    radii = all_radii(curvature)

    wide_rows, radius_rows = [], []
    for fraction in location.all_region_fractions:
        region = rf_region(values, observed, mesh, chart, edge_distance, fraction, descriptor_config)
        query = region.centroid_xyz
        description = region.description
        area = surface.vertex_area[region.vertex_idx]
        # The region of the floor-weighted descriptors is the RF region itself.
        region_record = description.get("area_eff")
        n_parts, largest_part = region_parts(surface, region.vertex_idx)
        on_surface = region.centroid_snap_mm <= curvature.max_snap_mm
        row = {
            "region_fraction": region.fraction,
            "is_primary_region": bool(fraction == location.region_fraction),
            "map_peak_hz": description.peak_hz, "map_background_hz": description.background_hz,
            "region_level_hz": description.background_hz + fraction * (description.peak_hz - description.background_hz),
            "region_n_vertices": int(len(region.vertex_idx)), "region_area_mm2": float(area.sum()),
            "region_censor_kind": region_record.censor_kind.value, "region_reason": region_record.reason.value,
            "region_edge_share": region_record.edge_share, "region_edge_share_scan": region_record.edge_share_scan,
            "region_scan_truncated": description.scan_truncated,
            "region_n_parts": n_parts, "region_largest_part_area_fraction": largest_part,
            "peak_vertex": description.peak_vertex,
            "dist_peak_edge_mm": float(edge_distance[description.peak_vertex]),
            "centroid_chart_x_mm": float(region.centroid_chart_mm[0]),
            "centroid_chart_y_mm": float(region.centroid_chart_mm[1]),
            "centroid_snap_mm": region.centroid_snap_mm,
            "centroid_on_surface": bool(on_surface),
            "centroid_vertex": region.centroid_vertex if on_surface else None,
            "centroid_x": float(query[0]) if on_surface else None,
            "centroid_y": float(query[1]) if on_surface else None,
            "centroid_z": float(query[2]) if on_surface else None,
            "centroid_to_weighted_3d_mean_mm": (
                float(np.linalg.norm(region.weighted_mean_xyz - query)) if on_surface else None),
            "centroid_to_region_mm": (
                float(cKDTree(surface.points[region.vertex_idx]).query(query)[0]) if on_surface else None),
        }
        if on_surface:
            fits = fit_at_radii(surface, query, camera, curvature, radii)
            query_edge_distance = float(edge_distance[region.centroid_vertex])
            # The same fit on the raw scan cloud, and how much of the ball is not scan points.
            cloud_fit, cloud_status = fit_at_radii(scan_surface, query, camera, curvature, (radius,))[float(radius)]
            ball_not_scan = float(np.mean(not_scan[surface.ball_indices(query, radius, curvature.neighbourhood)]))
        else:
            logger.warning(
                "[RF drivers] %s: the centroid of the region at fraction %s lies %.1f mm from the nearest "
                "vertex in the chart (%d part(s)); no centroid-based predictor.",
                mesh.session_id, fraction, region.centroid_snap_mm, n_parts)
            fits = {float(r): (None, CENTROID_OFF_SURFACE) for r in radii}
            query_edge_distance, ball_not_scan = None, None
            cloud_fit, cloud_status = None, CENTROID_OFF_SURFACE
        row.update(skin_columns(fits, curvature, query_edge_distance))
        row.update({
            f"skin_fit_status_{tag}_scan_cloud": cloud_status,
            f"skin_k1_{tag}_scan_cloud": None if cloud_fit is None else cloud_fit.k1,
            f"skin_k2_{tag}_scan_cloud": None if cloud_fit is None else cloud_fit.k2,
            f"skin_fit_n_vertices_{tag}_scan_cloud": None if cloud_fit is None else cloud_fit.n_vertices,
            f"skin_ball_frac_not_scan_{tag}": ball_not_scan,
            "rf_frac_area_not_scan": float(area[not_scan[region.vertex_idx]].sum() / area.sum()),
        })

        # Region summary away from the scan edge: an explicit status when there is nothing to summarise.
        region_names = (
            f"rf_long_axis_vs_min_curv_deg_{tag}", "rf_elongation_3d", f"rf_k1_median_{tag}", f"rf_k2_median_{tag}",
            f"rf_min_curv_dir_coherence_{tag}", f"rf_frac_area_used_{tag}",
            f"rf_frac_area_within_{curvature.edge_band_mm:g}mm_of_edge",
        )
        n_interior = int(np.sum(edge_distance[region.vertex_idx] >= radius))
        if not on_surface:
            status = InteriorStatus.CENTROID_OFF_SURFACE
        elif len(region.vertex_idx) < _MIN_REGION_VERTICES:
            status = InteriorStatus.REGION_TOO_SMALL
        elif n_interior < _MIN_REGION_VERTICES:
            status = InteriorStatus.INTERIOR_TOO_SMALL
        else:
            status = InteriorStatus.OK
        row["rf_interior_n_vertices"] = n_interior
        columns, failure = dict.fromkeys(region_names), None
        if status is InteriorStatus.OK:
            try:
                columns = rf_region_curvature_columns(
                    surface, region.vertex_idx, query, camera, REFERENCE_SIDE, radius_mm=radius,
                    edge_band_mm=curvature.edge_band_mm, **fit_settings)
            except CurvatureFitError as error:
                logger.warning("[RF drivers] %s: no region summary at fraction %s: %s",
                               mesh.session_id, fraction, error)
                status, failure = InteriorStatus.FIT_FAILED, error.reason.value
            if tuple(columns) != region_names:
                raise AssertionError(f"Unexpected region columns {tuple(columns)}.")
        row["rf_interior_status"] = status.value
        row["rf_interior_fit_failure"] = failure
        row.update(columns)

        row.update({
            "faces_facing_camera": facing,
            "camera_distance_mm": float(np.linalg.norm(camera - surface.points.mean(axis=0))),
            "scan_rigid_residual_mm": scan.rigid_residual_mm,
            "chart_mm_per_uv_unit": chart.mm_per_uv_unit, "chart_edge_ratio_p05": chart.edge_ratio_p05,
            "chart_edge_ratio_p95": chart.edge_ratio_p95, "mesh_method": mesh.mesh_method,
            "mesh_frac_vertices_not_scan": float(np.mean(not_scan)),
        })
        wide_rows.append(row)
        for by_radius in curvature_by_radius_rows(fits, curvature, query_edge_distance):
            radius_rows.append({"region_fraction": region.fraction,
                                "is_primary_region": bool(fraction == location.region_fraction), **by_radius})
    return wide_rows, radius_rows
