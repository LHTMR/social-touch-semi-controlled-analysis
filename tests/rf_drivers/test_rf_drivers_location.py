"""Location / curvature predictors and the two table-writing runs.

Synthetic tests always run. The real-data tests (one per session) are skipped
unless ``RF_DRIVERS_CONFIG`` names a config file; they read the experimental
data and write nothing.
"""
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.curvature import (
    CurvatureFitError, FitFailure, Surface, estimate_curvature, skin_curvature_columns,
)
from analysis.rf_drivers.descriptors import CensorKind, Reason
from analysis.rf_drivers.flows import (
    CURVATURE_BY_RADIUS_TABLE, DESCRIPTOR_DIRNAME, DESCRIPTOR_GESTURES, DESCRIPTOR_TABLE, LOCATION_DIRNAME,
    LOCATION_TABLE, load_session_inputs, map_descriptor_rows, run_location_predictors, run_map_descriptors,
)
from analysis.rf_drivers.io.mesh import SessionMesh
from analysis.rf_drivers.io.response_fields import SUPPORT_RULES
from analysis.rf_drivers.io.scan_cloud import ScanCloud
from analysis.rf_drivers.location_predictors import (
    CENTROID_OFF_SURFACE, FIT_OK, InteriorStatus, faces_facing_fraction, location_predictor_rows, region_parts,
    require_same_mesh,
)
from analysis.rf_drivers.synthetic_surfaces import make_patch

SHIPPED = load_config(DEFAULT_CONFIG_PATH)


def predictor_rows(config, inputs, **overrides):
    stored = inputs.stored
    support = stored.support("all", config.location.region_support,
                             min_overlap_pct=config.descriptors.support_min_overlap_pct)
    settings = dict(descriptor_config=config.descriptors, curvature=config.curvature, location=config.location)
    settings.update(overrides)
    return location_predictor_rows(inputs.mesh, inputs.scan, stored.heatmap_pre_threshold["all"], support, **settings)


# ------------------------------------------------------------------ mesh chart, support
def test_chart_scale_and_support_rules(synthetic_dataset):
    config, specs = synthetic_dataset
    inputs = load_session_inputs(config, specs[0].session_id)          # plane: the flattening is isometric
    mesh, stored = inputs.mesh, inputs.stored
    chart = mesh.chart()
    assert chart.mm_per_uv_unit == pytest.approx(1.0, abs=1e-12)
    assert chart.edge_ratio_p05 == pytest.approx(1.0) and chart.edge_ratio_p95 == pytest.approx(1.0)
    halved = dataclasses.replace(mesh, uv=mesh.uv * 0.5).chart()
    assert halved.mm_per_uv_unit == pytest.approx(2.0) and np.allclose(halved.positions_mm, chart.positions_mm)
    collapsed = mesh.uv.copy()
    collapsed[mesh.surface.edges[0, 0]] = collapsed[mesh.surface.edges[0, 1]]
    with pytest.raises(ValueError, match="zero length in the flattening"):
        dataclasses.replace(mesh, uv=collapsed).chart()
    # The cylinder's chart is isometric too; the saddle's is a projection (edges up to a few % longer in 3-D).
    saddle = load_session_inputs(config, specs[2].session_id).mesh.chart()
    assert saddle.edge_ratio_p95 > 1.0 and 0.98 < saddle.mm_per_uv_unit < 1.2

    n = stored.n_touches["all"]
    assert stored.min_overlap_threshold("all", 25.0) == max(1, round(0.25 * n))
    assert stored.min_overlap_threshold("all", 0.001) == 1
    everything = stored.support("all", "stored", min_overlap_pct=25.0)
    kept = stored.support("all", "min_overlap", min_overlap_pct=25.0)
    assert np.array_equal(everything, stored.has_estimate("all"))
    assert np.array_equal(kept, everything & (stored.unique_count["all"] >= stored.min_overlap_threshold("all", 25.0)))
    assert 0 < kept.sum() < everything.sum()
    with pytest.raises(ValueError, match="support rule"):
        stored.support("all", "smoothed", min_overlap_pct=25.0)
    with pytest.raises(ValueError, match="min_overlap_pct"):
        stored.support("all", "min_overlap", min_overlap_pct=0.0)
    with pytest.raises(ValueError, match="no stored map"):
        stored.support("pinch", "stored", min_overlap_pct=25.0)


# ------------------------------------------------------------------ location predictors
def test_location_predictors_on_known_surfaces(synthetic_dataset):
    """Plane (k = 0), 10 mm cylinder strip (0.1 and 0) and saddle (1/40 and -1/25)."""
    config, specs = synthetic_dataset
    expected = {"plane": (0.0, 0.0), "cylinder": (0.1, 0.0), "saddle": (1 / 40.0, -1 / 25.0)}
    tolerance = {"plane": (0.003, 0.003), "cylinder": (0.025, 0.012), "saddle": (0.008, 0.008)}
    for spec in specs:
        inputs = load_session_inputs(config, spec.session_id)
        rows, by_radius = predictor_rows(config, inputs)
        assert [r["region_fraction"] for r in rows] == [0.5, 0.25, 0.75]
        assert [r["is_primary_region"] for r in rows] == [True, False, False]
        assert len(by_radius) == 3 * 4 and {r["radius_mm"] for r in by_radius} == {6.0, 8.0, 10.0, 12.0}
        k1, k2 = expected[spec.surface_kind]
        tol1, tol2 = tolerance[spec.surface_kind]
        areas = {r["region_fraction"]: r["region_area_mm2"] for r in rows}
        assert areas[0.25] > areas[0.5] > areas[0.75] > 0
        for row in rows:
            assert row["centroid_on_surface"] and row["skin_fit_status_r8"] == FIT_OK
            assert row["skin_k1_r8"] == pytest.approx(k1, abs=tol1), (spec.surface_kind, row["region_fraction"])
            assert row["skin_k2_r8"] == pytest.approx(k2, abs=tol2)
            assert row["skin_mean_curv_r8"] == pytest.approx(0.5 * (row["skin_k1_r8"] + row["skin_k2_r8"]))
            # The synthetic mesh is the scan in another order: the cloud fit is the mesh fit.
            assert row["skin_k1_r8_scan_cloud"] == pytest.approx(row["skin_k1_r8"], abs=1e-9)
            assert row["skin_ball_frac_not_scan_r8"] == 0.0 and row["rf_frac_area_not_scan"] == 0.0
            assert row["faces_facing_camera"] > 0.99 and row["scan_rigid_residual_mm"] < 1e-9
            # The field is centred on the patch centre. Noise-free sessions put the centroid within
            # 2 mm of it; the saddle session has Poisson spikes and 19 touches (3 to 7 mm off).
            offset = np.hypot(row["centroid_chart_x_mm"], row["centroid_chart_y_mm"])
            assert offset < (2.0 if spec.iff_mode == "rate" else 10.0), (spec.surface_kind, offset)
            assert row["centroid_snap_mm"] < 1.5 and row["centroid_to_region_mm"] < 3.0
            assert row["rf_interior_status"] in {s.value for s in InteriorStatus}
        primary = rows[0]
        if spec.surface_kind == "plane":
            assert primary["skin_shape_index_r8"] is None or abs(primary["skin_curvedness_r8"]) < 0.003
            assert primary["rf_interior_status"] == InteriorStatus.OK.value
            assert primary["rf_k1_median_r8"] == pytest.approx(0.0, abs=0.003)
            assert primary["rf_frac_area_used_r8"] == 1.0
        if spec.surface_kind == "cylinder":
            assert primary["skin_shape_index_r8"] == pytest.approx(0.5, abs=0.08)
            # The strip is 22 mm of arc wide: its edge is about 10 mm from the centre line.
            assert 7.0 < primary["skin_edge_dist_mm"] < 11.0
            assert primary["skin_ball_touches_edge_r8"] in (True, False)
        fits = {r["radius_mm"]: r for r in by_radius if r["is_primary_region"]}
        assert fits[8.0]["is_primary_radius"] and fits[8.0]["k1_per_mm"] == primary["skin_k1_r8"]
        assert fits[6.0]["k1_per_mm"] == primary["skin_k1_r6"] and fits[12.0]["k2_per_mm"] == primary["skin_k2_r12"]
        for fit in fits.values():
            d1 = np.array([fit[f"dir_k1_{a}"] for a in "xyz"])
            d2 = np.array([fit[f"dir_k2_{a}"] for a in "xyz"])
            normal = np.array([fit[f"normal_{a}"] for a in "xyz"])
            assert np.linalg.norm(d1) == pytest.approx(1.0) and np.linalg.norm(normal) == pytest.approx(1.0)
            assert abs(d1 @ d2) < 1e-6 and abs(d1 @ normal) < 1e-6
            assert fit["n_neighbours"] >= config.curvature.min_points and fit["fit_status"] == FIT_OK
        if spec.surface_kind == "cylinder":
            # The minimum-curvature direction is the cylinder axis (chart b = y).
            assert abs(fits[8.0]["dir_k2_y"]) > 0.99


def test_centroid_columns_equal_the_curvature_module_columns(synthetic_dataset):
    """``skin_columns`` assembles per-radius fits; it must give what ``skin_curvature_columns`` gives."""
    config, specs = synthetic_dataset
    inputs = load_session_inputs(config, specs[2].session_id)
    rows, _ = predictor_rows(config, inputs)
    row, c = rows[0], config.curvature
    query = np.array([row["centroid_x"], row["centroid_y"], row["centroid_z"]])
    reference = skin_curvature_columns(
        inputs.mesh.surface, query, inputs.scan.camera_position_xyz, "exterior", method=c.method, degree=c.degree,
        neighbourhood=c.neighbourhood, primary_radius_mm=c.primary_radius_mm,
        sensitivity_radii_mm=c.sensitivity_radii_mm, scale_ratio_radii_mm=c.scale_ratio_radii_mm,
        min_points=c.min_points, max_snap_mm=c.max_snap_mm, min_hint_cosine=c.min_hint_cosine)
    assert set(reference) <= set(row)
    for name, value in reference.items():
        if isinstance(value, float) and np.isnan(value):
            assert row[name] is None, name                # an undefined value is empty here, not NaN
        else:
            assert row[name] == pytest.approx(value, rel=1e-12, abs=1e-15), name


def test_under_populated_ball_is_a_status_not_a_crash(synthetic_dataset):
    config, specs = synthetic_dataset
    inputs = load_session_inputs(config, specs[0].session_id)
    # About 55 vertices lie in a 6 mm ball, 100 in an 8 mm ball, at a pitch of 1.4 mm.
    strict = dataclasses.replace(config.curvature, min_points=75)
    rows, by_radius = predictor_rows(config, inputs, curvature=strict)
    primary = rows[0]
    assert primary["skin_fit_status_r6"] == FitFailure.TOO_FEW_POINTS.value
    assert primary["skin_k1_r6"] is None and primary["skin_k2_r6"] is None
    assert primary["skin_fit_status_r8"] == FIT_OK and primary["skin_k1_r8"] is not None
    assert primary["skin_k1_scale_ratio"] is None and primary["skin_k1_scale_ratio_defined"] is False
    failed = [r for r in by_radius if r["is_primary_region"] and r["radius_mm"] == 6.0][0]
    assert failed["fit_status"] == FitFailure.TOO_FEW_POINTS.value and failed["k1_per_mm"] is None
    assert failed["dir_k1_x"] is None and failed["scan_edge_distance_mm"] > 0
    # The estimator itself still raises, with the reason attached.
    surface = inputs.mesh.surface
    with pytest.raises(CurvatureFitError) as caught:
        estimate_curvature(surface, surface.points[primary["centroid_vertex"]], 3.0, np.array([0.0, 0.0, 1.0]),
                           method="jet", degree=2, neighbourhood="euclidean", max_snap_mm=1.0, min_points=20)
    assert caught.value.reason is FitFailure.TOO_FEW_POINTS and isinstance(caught.value, ValueError)


def two_part_case(config):
    """A flat ring (hole of 9 mm radius) with two equal bumps on either side of the hole."""
    patch = make_patch("plane", np.random.default_rng(1), half_width=35.0, pitch=1.4)
    keep = np.hypot(patch.chart_ab[:, 0], patch.chart_ab[:, 1]) > 9.0
    faces = patch.faces[keep[patch.faces].all(axis=1)]
    remap = -np.ones(len(keep), dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    points, chart, faces = patch.points[keep], patch.chart_ab[keep], remap[faces]
    mesh = SessionMesh(
        session_id="2030-01-04_ST94-01", surface=Surface(points, faces), uv=chart, mesh_method="bpa",
        ply_hash="0" * 64, raw_vertices=points, clean_to_raw=np.arange(len(points)),
        clean_to_raw_distance_mm=np.zeros(len(points)))
    camera = np.array([0.0, 0.0, 400.0])
    scan = ScanCloud(session_id=mesh.session_id, points=points, camera_frame_points=points - camera,
                     rotation=np.eye(3), translation=camera, rigid_residual_mm=0.0, ply_hash="0" * 64)
    values = sum(30.0 * np.exp(-0.5 * (np.hypot(chart[:, 0] - cx, chart[:, 1]) / 4.0) ** 2) for cx in (-18.0, 18.0))
    return mesh, scan, values + 1.0, np.ones(len(points), dtype=bool)


def test_centroid_between_two_parts_is_reported_off_surface():
    mesh, scan, values, observed = two_part_case(SHIPPED)
    rows, by_radius = location_predictor_rows(
        mesh, scan, values, observed, descriptor_config=SHIPPED.descriptors, curvature=SHIPPED.curvature,
        location=SHIPPED.location)
    for row in rows:
        assert row["region_n_parts"] == 2
        assert row["region_largest_part_area_fraction"] == pytest.approx(0.5, abs=0.06)
        # The centroid of the two bumps is the centre of the hole, 9 mm from any skin.
        assert row["centroid_snap_mm"] > 7.0 and row["centroid_on_surface"] is False
        assert row["centroid_vertex"] is None and row["centroid_x"] is None and row["skin_edge_dist_mm"] is None
        for radius in ("r6", "r8", "r12"):
            assert row[f"skin_fit_status_{radius}"] == CENTROID_OFF_SURFACE
            assert row[f"skin_k1_{radius}"] is None
        assert row["skin_fit_status_r8_scan_cloud"] == CENTROID_OFF_SURFACE
        assert row["rf_interior_status"] == InteriorStatus.CENTROID_OFF_SURFACE.value
        assert row["rf_k1_median_r8"] is None and row["rf_interior_fit_failure"] is None
        assert row["region_area_mm2"] > 0
    assert all(r["fit_status"] == CENTROID_OFF_SURFACE and r["k1_per_mm"] is None for r in by_radius)
    surface = mesh.surface
    assert region_parts(surface, np.flatnonzero(mesh.uv[:, 0] > 0)) == (1, 1.0)


def test_location_predictors_fail_fast(synthetic_dataset):
    config, specs = synthetic_dataset
    inputs = load_session_inputs(config, specs[1].session_id)            # cylinder strip
    # A viewpoint level with the cylinder axis sees one flank from outside and the other from inside.
    sideways = dataclasses.replace(inputs.scan, translation=np.array([500.0, 0.0, -10.0]))
    assert faces_facing_fraction(inputs.mesh.surface, sideways.camera_position_xyz) < 0.7
    with pytest.raises(ValueError, match="cannot serve as the outward reference"):
        location_predictor_rows(
            inputs.mesh, sideways, inputs.stored.heatmap_pre_threshold["all"], inputs.stored.has_estimate("all"),
            descriptor_config=config.descriptors, curvature=config.curvature, location=config.location)
    other = dataclasses.replace(inputs.scan, points=inputs.scan.points[::-1])
    with pytest.raises(ValueError, match="not the raw scan the mesh is linked to"):
        location_predictor_rows(
            inputs.mesh, other, inputs.stored.heatmap_pre_threshold["all"], inputs.stored.has_estimate("all"),
            descriptor_config=config.descriptors, curvature=config.curvature, location=config.location)
    flat = np.where(inputs.stored.has_estimate("all"), 5.0, np.nan)
    with pytest.raises(ValueError, match="no contrast"):
        location_predictor_rows(
            inputs.mesh, inputs.scan, flat, inputs.stored.has_estimate("all"),
            descriptor_config=config.descriptors, curvature=config.curvature, location=config.location)
    moved = dataclasses.replace(inputs.stored, vertices=inputs.stored.vertices + 1.0)
    with pytest.raises(ValueError, match="not on the cleaned mesh"):
        require_same_mesh(inputs.mesh, moved)
    flattened = dataclasses.replace(inputs.stored, uv=inputs.stored.uv * 2.0)
    with pytest.raises(ValueError, match="another flattening"):
        require_same_mesh(inputs.mesh, flattened)


# ------------------------------------------------------------------------------ runs
def test_runs_write_their_tables_under_the_output_folder_only(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    # A private copy of the synthetic data set, so that the shared one is left without outputs.
    root = tmp_path / "copy"
    shutil.copytree(config.data_root, root)
    config = dataclasses.replace(
        config, data_root=root, input_analysed_dir=root / config.input_analysed_dir.name,
        merged_dir=root / config.merged_dir.name, output_analysed_dir=root / config.output_analysed_dir.name)
    before = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
    assert not config.output_analysed_dir.exists()

    wide_path, radius_path = run_location_predictors(config, overwrite=False)
    assert wide_path == config.output_analysed_dir / LOCATION_DIRNAME / LOCATION_TABLE
    assert radius_path == config.output_analysed_dir / LOCATION_DIRNAME / CURVATURE_BY_RADIUS_TABLE
    wide, by_radius = pd.read_csv(wide_path), pd.read_csv(radius_path)
    assert len(wide) == 3 * 3 and len(by_radius) == 3 * 3 * 4
    assert list(wide["session_id"].unique()) == [s.session_id for s in specs]
    assert set(wide["support"]) == {"min_overlap"} and set(wide["gesture"]) == {"all"}
    assert (wide.groupby("session_id")["is_primary_region"].sum() == 1).all()
    for column in ("skin_k1_r8", "skin_k2_r8", "skin_k1_r6", "skin_k1_r12", "skin_mean_curv_r8",
                   "skin_shape_index_r8", "skin_curvedness_r8", "skin_fit_resid_mm_r8", "skin_fit_n_vertices_r8",
                   "skin_edge_dist_mm", "rf_k1_median_r8", "rf_k2_median_r8", "rf_frac_area_used_r8"):
        assert column in wide.columns, column
    with pytest.raises(FileExistsError):
        run_location_predictors(config, overwrite=False)
    run_location_predictors(config, overwrite=True)
    assert pd.read_csv(wide_path).equals(wide)

    path = run_map_descriptors(config, overwrite=False)
    assert path == config.output_analysed_dir / DESCRIPTOR_DIRNAME / DESCRIPTOR_TABLE
    tidy = pd.read_csv(path)
    assert list(tidy.columns[:9]) == ["session_id", "gesture", "support", "descriptor", "value", "unit",
                                      "censor_kind", "edge_share", "edge_share_scan"]
    n_descriptors = len(config.descriptors.level_fractions) + 18
    assert len(tidy) == 3 * len(DESCRIPTOR_GESTURES) * len(SUPPORT_RULES) * n_descriptors
    assert set(tidy["gesture"]) == set(DESCRIPTOR_GESTURES) and set(tidy["support"]) == set(SUPPORT_RULES)
    assert set(tidy["censor_kind"]) <= {k.value for k in CensorKind}
    assert set(tidy["reason"]) <= {r.value for r in Reason}
    # A value is empty exactly where the record is undefined.
    assert (tidy["value"].isna() == (tidy["censor_kind"] == CensorKind.UNDEFINED.value)).all()
    axis = tidy[tidy["descriptor"].isin(["sigma_along", "sigma_across"])]
    assert (axis["reason"] == Reason.AXIS_NOT_SUPPLIED.value).all() and axis["value"].isna().all()
    peaks = tidy[tidy["descriptor"] == "peak_hz"]
    assert (peaks["value"] > 0).all() and (peaks["peak_vertex_n_touches"] >= 1).all()
    # Under the minimum-overlap rule the peak sits on a vertex several touches reached.
    overlap = peaks[peaks["support"] == "min_overlap"]
    assert (overlap["peak_vertex_n_touches"] >= np.maximum(1, np.round(0.25 * overlap["n_touches"]))).all()
    with pytest.raises(FileExistsError):
        run_map_descriptors(config, overwrite=False)

    after = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
    written = set(after) - set(before)
    assert all(config.output_analysed_dir.name == p.parts[0] for p in written) and len(written) == 5 and sum(p.name == "run_manifest.json" for p in written) == 2
    assert set(before) <= set(after)


def test_map_descriptor_rows_need_the_three_gesture_maps(synthetic_dataset):
    config, specs = synthetic_dataset
    rows = map_descriptor_rows(config, specs[0].session_id)
    assert {(r["gesture"], r["support"]) for r in rows} == {(g, s) for g in DESCRIPTOR_GESTURES for s in SUPPORT_RULES}
    missing = dataclasses.replace(config, data_root=config.data_root / "absent")
    with pytest.raises(FileNotFoundError, match="data_root"):
        run_map_descriptors(missing, overwrite=False)


# ----------------------------------------------------------------------- real data
@pytest.mark.rf_drivers_real_data
@pytest.mark.parametrize("session_id", SHIPPED.session_ids)
def test_real_scan_cloud_and_mesh_index_relationships(real_data_config, session_id):
    config = real_data_config
    inputs = load_session_inputs(config, session_id)       # asserts PLY = raw vertices, hash, rigid motion, same mesh
    assert inputs.scan.rigid_residual_mm <= config.location.scan_rigid_max_residual_mm
    assert np.all(inputs.scan.camera_frame_points[:, 2] > 400.0)      # a depth camera's working distance, mm
    facing = faces_facing_fraction(inputs.mesh.surface, inputs.scan.camera_position_xyz)
    assert facing >= config.location.min_faces_facing_camera
    # Nearly every cleaned vertex is a scan point to the last bit.
    assert np.mean(inputs.mesh.clean_to_raw_distance_mm == 0) > 0.99
    chart = inputs.mesh.chart()
    assert 0.98 < chart.mm_per_uv_unit < 1.02 and 0.85 < chart.edge_ratio_p05 < chart.edge_ratio_p95 < 1.2


# ------------------------------------------------------------------ fit failures and interior statuses
def single_bump_case(centre, sd_mm, half_width=35.0):
    """A flat disc with one bump; mesh, scan, map and support as ``location_predictor_rows`` takes them."""
    patch = make_patch("plane", np.random.default_rng(2), half_width=half_width, pitch=1.4)
    points, chart = patch.points, patch.chart_ab
    mesh = SessionMesh(
        session_id="2030-01-04_ST94-02", surface=Surface(points, patch.faces), uv=chart, mesh_method="bpa",
        ply_hash="0" * 64, raw_vertices=points, clean_to_raw=np.arange(len(points)),
        clean_to_raw_distance_mm=np.zeros(len(points)))
    camera = np.array([0.0, 0.0, 400.0])
    scan = ScanCloud(session_id=mesh.session_id, points=points, camera_frame_points=points - camera,
                     rotation=np.eye(3), translation=camera, rigid_residual_mm=0.0, ply_hash="0" * 64)
    values = 1.0 + 30.0 * np.exp(-0.5 * (np.hypot(chart[:, 0] - centre[0], chart[:, 1] - centre[1]) / sd_mm) ** 2)
    return mesh, scan, values, np.ones(len(points), dtype=bool)


def _rows(case, **overrides):
    settings = dict(descriptor_config=SHIPPED.descriptors, curvature=SHIPPED.curvature, location=SHIPPED.location)
    settings.update(overrides)
    return location_predictor_rows(*case, **settings)[0]


def test_region_summary_statuses_region_too_small_interior_too_small_and_fit_failed():
    # A bump narrower than the mesh pitch: the region above half of the contrast is one vertex.
    spike = _rows(single_bump_case((0.0, 0.0), 0.5))[0]
    assert spike["region_n_vertices"] < 3
    assert spike["rf_interior_status"] == InteriorStatus.REGION_TOO_SMALL.value
    assert spike["rf_k1_median_r8"] is None and spike["rf_interior_fit_failure"] is None
    assert spike["skin_fit_status_r8"] == FIT_OK                     # the centroid fit does not need a region

    # A bump 4 mm from the scan edge: a region exists, none of it lies 8 mm inside.
    rim = _rows(single_bump_case((31.0, 0.0), 2.0))[0]
    assert rim["region_n_vertices"] >= 3 and rim["rf_interior_n_vertices"] < 3
    assert rim["rf_interior_status"] == InteriorStatus.INTERIOR_TOO_SMALL.value
    assert rim["rf_k1_median_r8"] is None and rim["rf_interior_fit_failure"] is None

    # A region well inside the scan whose vertices cannot be fitted: the reason is carried, no number.
    starved = dataclasses.replace(SHIPPED.curvature, min_points=10 ** 6)
    failed = _rows(single_bump_case((0.0, 0.0), 5.0), curvature=starved)[0]
    assert failed["rf_interior_n_vertices"] >= 3
    assert failed["rf_interior_status"] == InteriorStatus.FIT_FAILED.value
    assert failed["rf_interior_fit_failure"] == FitFailure.TOO_FEW_POINTS.value
    assert failed["rf_k1_median_r8"] is None
    assert failed["skin_fit_status_r8"] == FitFailure.TOO_FEW_POINTS.value

    # The same region with the shipped settings: a value, on a plane zero.
    ok = _rows(single_bump_case((0.0, 0.0), 5.0))[0]
    assert ok["rf_interior_status"] == InteriorStatus.OK.value
    assert ok["rf_k1_median_r8"] == pytest.approx(0.0, abs=1e-6)


def test_ill_conditioned_fit_and_empty_outer_annulus_carry_their_reason():
    mesh, _, _, _ = single_bump_case((0.0, 0.0), 5.0)
    surface, hint = mesh.surface, np.array([0.0, 0.0, 1.0])
    centre = surface.points[int(np.argmin(np.linalg.norm(mesh.uv, axis=1)))]
    arguments = dict(method="jet", degree=2, neighbourhood="euclidean", max_snap_mm=1.0, min_points=20)
    assert estimate_curvature(surface, centre, 8.0, hint, **arguments).k1 == pytest.approx(0.0, abs=1e-6)
    # No design matrix has a condition number below 1: the limit refuses every fit.
    with pytest.raises(CurvatureFitError) as caught:
        estimate_curvature(surface, centre, 8.0, hint, max_condition=1.0, **arguments)
    assert caught.value.reason is FitFailure.ILL_CONDITIONED
    # No sample lies beyond the radius of its own ball: the outer annulus is empty.
    with pytest.raises(CurvatureFitError) as caught:
        estimate_curvature(surface, centre, 8.0, hint, outer_annulus_fraction=1.0, **arguments)
    assert caught.value.reason is FitFailure.EMPTY_OUTER_ANNULUS
    # Both reach the predictor table as a status of the radius, not as a crash.
    row = _rows(single_bump_case((0.0, 0.0), 5.0))[0]
    assert row["skin_fit_status_r8"] == FIT_OK
