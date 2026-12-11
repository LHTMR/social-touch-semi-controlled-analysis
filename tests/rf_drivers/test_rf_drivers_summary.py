"""The across-neuron table and the interior curvature of an RF region, on known surfaces."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.curvature import FitFailure, Surface, boundary_distance_mm
from analysis.rf_drivers.flows import NEURON_DIRNAME, NEURON_TABLE, run_descriptive_maps, run_neuron_table
from analysis.rf_drivers.location_predictors import InteriorStatus
from analysis.rf_drivers.simulate import write_synthetic_dataset
from analysis.rf_drivers.summary import (
    TABLE_DESCRIPTORS, curvature_columns, descriptor_columns, load_descriptive_maps, region_interior_curvature,
)
from analysis.rf_drivers.synthetic_surfaces import make_patch
from rf_drivers_fixtures import FEW_TOUCHES, SCAN_CUT, SMALL_FIELD, descriptive_specs, descriptive_trials, make_spec

CYLINDER = "2030-02-03_ST97-01"
CAMERA = np.array([0.0, 0.0, 450.0])


@pytest.fixture(scope="module")
def curvature():
    return load_config(DEFAULT_CONFIG_PATH).curvature


def cylinder_patch(radius=10.0, half_width=30.0, strip=11.0):
    patch = make_patch("cylinder", np.random.default_rng(0), radius_a=radius, half_width=half_width, pitch=1.2,
                       cut_offset=strip, cut_low=-strip)
    return patch, Surface(patch.points, patch.faces)


# ------------------------------------------------------------------------------ interior curvature
def test_interior_median_on_a_cylinder_and_its_statuses(curvature):
    patch, surface = cylinder_patch()
    edge = boundary_distance_mm(surface, surface.points)
    middle = np.flatnonzero(np.linalg.norm(patch.chart_ab, axis=1) < 6.0)
    columns = region_interior_curvature(surface, middle, CAMERA, curvature, 8.0)
    assert columns["rf_interior_status_r8"] == InteriorStatus.OK.value
    assert columns["rf_interior_fit_failure_r8"] is None
    assert columns["rf_k1_median_r8"] == pytest.approx(1 / 10.0, rel=0.15)        # the digit's radius
    assert columns["rf_k2_median_r8"] == pytest.approx(0.0, abs=0.01)
    assert 0 < columns["rf_frac_area_used_r8"] <= 1.0
    assert columns["rf_interior_n_vertices_r8"] == int(np.sum(edge[middle] >= 8.0))

    # Fewer than three vertices: the region itself is too small.
    tiny = region_interior_curvature(surface, middle[:2], CAMERA, curvature, 8.0)
    assert tiny["rf_interior_status_r8"] == InteriorStatus.REGION_TOO_SMALL.value
    assert tiny["rf_k1_median_r8"] is None and tiny["rf_k2_median_r8"] is None
    none = region_interior_curvature(surface, np.array([], dtype=np.int64), CAMERA, curvature, 8.0)
    assert none["rf_interior_status_r8"] == InteriorStatus.REGION_TOO_SMALL.value
    assert none["rf_frac_area_used_r8"] is None

    # A region hugging the scan edge: nothing of it lies a radius inside.
    rim = np.flatnonzero(edge < 3.0)
    hugging = region_interior_curvature(surface, rim, CAMERA, curvature, 8.0)
    assert hugging["rf_interior_status_r8"] == InteriorStatus.INTERIOR_TOO_SMALL.value
    assert hugging["rf_interior_n_vertices_r8"] == 0 and hugging["rf_frac_area_used_r8"] == 0.0
    assert hugging["rf_k1_median_r8"] is None

    # A fit that cannot be made at an interior vertex: a status with the reason, not a number.
    starved = dataclasses.replace(curvature, min_points=10 ** 6)
    failed = region_interior_curvature(surface, middle, CAMERA, starved, 8.0)
    assert failed["rf_interior_status_r8"] == InteriorStatus.FIT_FAILED.value
    assert failed["rf_interior_fit_failure_r8"] == FitFailure.TOO_FEW_POINTS.value
    assert failed["rf_k1_median_r8"] is None

    with pytest.raises(ValueError, match="without duplicates"):
        region_interior_curvature(surface, np.array([1, 1, 2]), CAMERA, curvature, 8.0)
    with pytest.raises(ValueError, match="outside the vertex array"):
        region_interior_curvature(surface, np.array([0, 1, len(surface.points)]), CAMERA, curvature, 8.0)


def test_curvature_columns_hold_the_interior_medians_and_the_centroid_fit(curvature):
    patch, surface = cylinder_patch()
    region = np.flatnonzero(np.linalg.norm(patch.chart_ab, axis=1) < 6.0)
    centre = int(region[np.argmin(np.linalg.norm(patch.chart_ab[region], axis=1))])
    columns = curvature_columns(surface, region, centre, CAMERA, curvature)
    for radius in ("r6", "r8", "r12"):
        assert f"rf_interior_status_{radius}" in columns and f"skin_k1_{radius}" in columns
    assert columns["rf_interior_status_r8"] == "ok" and columns["skin_fit_status_r8"] == "ok"
    assert columns["skin_k1_r8"] == pytest.approx(0.1, rel=0.15)
    assert columns["rf_k1_median_r8"] == pytest.approx(columns["skin_k1_r8"], rel=0.1)
    # 12 mm reaches past the strip (11 mm to either side): no vertex lies that far inside.
    assert columns["rf_interior_status_r12"] == InteriorStatus.INTERIOR_TOO_SMALL.value
    assert columns["centroid_vertex"] == centre
    assert columns["rf_min_edge_dist_mm"] <= columns["skin_edge_dist_mm"]
    assert columns["rf_region_area_mm2"] == pytest.approx(np.pi * 36.0, rel=0.1)
    assert 0.0 <= columns["rf_frac_area_within_5mm_of_edge"] < 0.2
    outside = int(np.setdiff1d(np.arange(len(surface.points)), region)[0])
    with pytest.raises(ValueError, match="not a vertex of the region"):
        curvature_columns(surface, region, outside, CAMERA, curvature)


# ------------------------------------------------------------------------------ the table
@pytest.fixture(scope="module")
def table_run(tmp_path_factory):
    """Descriptive layer and neuron table of three sessions: plane, scan-cut strip, cylinder (a digit)."""
    by_id = {spec.session_id: spec for spec in descriptive_specs()}
    digit = make_spec(CYLINDER, "cylinder", unit_type="CT", site="middle finger", site_afferents_sheet="Digit III",
                      surface_half_width_mm=40.0, surface_strip_half_width_mm=13.0, depth_dropout_fraction=0.0,
                      touch_position_sd_mm=2.0, trials=descriptive_trials(radius_mm=4.0), seed=31)
    specs = (by_id[SMALL_FIELD], by_id[SCAN_CUT], digit)
    root = tmp_path_factory.mktemp("rf_drivers_neuron_table")
    config = load_config(write_synthetic_dataset(root, specs, load_config(DEFAULT_CONFIG_PATH)))
    layer = dataclasses.replace(config.descriptive_maps, cell_families=("gesture",),
                                support_min_touch_fraction_sensitivity=(0.0,), smoothing_sigma_sensitivity_mm=(3.0,))
    config = dataclasses.replace(config, descriptive_maps=layer)
    with pytest.raises(FileNotFoundError, match="run the stage 'descriptive' first"):
        run_neuron_table(config, overwrite=False)
    _, descriptor_path, maps_dir = run_descriptive_maps(config, overwrite=False, with_intervals=True, n_workers=1)
    path = run_neuron_table(config, overwrite=True)
    return config, pd.read_csv(path), pd.read_csv(descriptor_path), maps_dir, path


def test_neuron_table_has_one_row_per_neuron_with_flags_and_curvature(table_run):
    config, table, _, _, path = table_run
    assert path == config.output_dir(NEURON_DIRNAME) / NEURON_TABLE
    assert table["session_id"].tolist() == [SMALL_FIELD, SCAN_CUT, CYLINDER]
    table = table.set_index("session_id")
    assert table["unit_type"].tolist() == ["SAI", "SAI", "CT"]
    assert table.loc[CYLINDER, "site"] == "middle finger" and table.loc[CYLINDER, "participant"] == "ST97"
    assert table.loc[SMALL_FIELD, "n_touches"] == 144 and table.loc[SMALL_FIELD, "n_taps"] == 24
    assert table.loc[SMALL_FIELD, "n_blocks"] == 6
    assert (table["table_contactor"] == "one finger tip").all() and (table["table_subset"] == "all").all()
    for subset in ("all", "tap", "stroke"):
        assert (table[f"{subset}_cell_status"] == "ok").all()
        for name in ("area_0.5", "sigma_along", "elongation"):
            for suffix in ("", "_censor", "_is_lower_bound", "_contact", "_log_ratio", "_difference_kind"):
                assert f"{subset}_{name}{suffix}" in table.columns

    # A field inside the coverage is a value; a field cut by the scan edge is a lower bound and says so.
    assert table.loc[SMALL_FIELD, "all_area_0.5_censor"] == "none"
    assert not table.loc[SMALL_FIELD, "all_area_0.5_is_lower_bound"]
    # Cut by the scan edge: a lower bound, or indeterminate when the top of the field lies at the cut.
    kind, reason = table.loc[SCAN_CUT, "all_area_0.5_censor"], table.loc[SCAN_CUT, "all_area_0.5_reason"]
    assert (kind, reason) in (("right", "scan_truncated"), ("indeterminate", "peak_on_support_edge"))
    assert bool(table.loc[SCAN_CUT, "all_area_0.5_is_lower_bound"]) == (kind == "right")
    assert table.loc[SCAN_CUT, "all_sigma_across_censor"] == "indeterminate"
    assert not table.loc[SCAN_CUT, "all_sigma_across_is_lower_bound"]
    assert table.loc[SCAN_CUT, "rf_frac_area_within_5mm_of_edge"] > 0.2
    assert table.loc[SCAN_CUT, "rf_interior_status_r8"] == InteriorStatus.INTERIOR_TOO_SMALL.value
    assert np.isnan(table.loc[SCAN_CUT, "rf_k1_median_r8"])

    # Curvature of the skin under the region: flat on the plane, 1 / radius round the digit.
    assert table.loc[SMALL_FIELD, "rf_interior_status_r8"] == "ok"
    assert table.loc[SMALL_FIELD, "rf_k1_median_r8"] == pytest.approx(0.0, abs=0.005)
    assert table.loc[CYLINDER, "rf_interior_status_r8"] == "ok"
    assert table.loc[CYLINDER, "rf_k1_median_r8"] == pytest.approx(0.1, rel=0.2)
    assert table.loc[CYLINDER, "rf_k2_median_r8"] == pytest.approx(0.0, abs=0.012)
    assert table.loc[CYLINDER, "skin_k1_r8"] == pytest.approx(0.1, rel=0.2)

    # Four stroke blocks, one whole-hand block, one tap block: ranges where there are blocks to leave out.
    assert table.loc[SMALL_FIELD, "stroke_interval_kind"] == "leave_one_block_out_range"
    assert table.loc[SMALL_FIELD, "tap_interval_kind"] == "none_too_few_blocks"
    low, high = table.loc[SMALL_FIELD, ["stroke_area_0.5_neural_value_low", "stroke_area_0.5_neural_value_high"]]
    assert low <= high and np.isnan(table.loc[SMALL_FIELD, "tap_area_0.5_neural_value_low"])


def test_neuron_table_values_are_the_descriptor_table_values(table_run):
    _, table, descriptors, _, _ = table_run
    wide = descriptor_columns(descriptors, SMALL_FIELD, "one finger tip", "stroke")
    row = table.set_index("session_id").loc[SMALL_FIELD]
    tidy = descriptors[(descriptors["session_id"] == SMALL_FIELD) & (descriptors["contactor"] == "one finger tip")
                       & (descriptors["subset"] == "stroke") & (descriptors["variant"] == "primary")]
    tidy = tidy.set_index("descriptor")
    for name in TABLE_DESCRIPTORS:
        if name == "centroid_neural_to_contact_mm":
            assert row[f"stroke_{name}"] == pytest.approx(tidy.loc[name, "difference"])
            continue
        assert wide[f"stroke_{name}"] == pytest.approx(tidy.loc[name, "neural_value"])
        assert row[f"stroke_{name}"] == pytest.approx(tidy.loc[name, "neural_value"])
        assert row[f"stroke_{name}_censor"] == tidy.loc[name, "neural_censor_kind"]
    assert descriptor_columns(descriptors, SMALL_FIELD, "two finger pads", "stroke") is None
    with pytest.raises(ValueError, match="listed twice"):
        descriptor_columns(pd.concat([descriptors, descriptors]), SMALL_FIELD, "one finger tip", "stroke")
    with pytest.raises(ValueError, match="are missing"):
        descriptor_columns(descriptors[descriptors["descriptor"] != "area_eff"], SMALL_FIELD, "one finger tip",
                           "stroke")


def test_neuron_table_fails_fast(table_run, tmp_path):
    config, _, _, maps_dir, _ = table_run
    with pytest.raises(FileExistsError):
        run_neuron_table(config, overwrite=False)
    with pytest.raises(FileNotFoundError, match="Descriptive maps not found"):
        load_descriptive_maps(tmp_path / "absent.npz")
    # A primary cell that was never described leaves the neuron without a row: that stops the run.
    other = dataclasses.replace(config.descriptive_maps, table_contactor="two finger pads")
    with pytest.raises(ValueError, match="was not described"):
        run_neuron_table(dataclasses.replace(config, descriptive_maps=other), overwrite=True)
    assert FEW_TOUCHES not in config.session_ids


# ------------------------------------------------------------------------------ jet against implicit quadric
@pytest.mark.parametrize("r_times_k, jet_low, jet_high", [(0.5, 1.02, 1.08), (1.0, 1.17, 1.28), (1.5, 1.55, 1.75)])
def test_jet_reads_curved_skin_too_curved_and_the_quadric_does_not(r_times_k, jet_low, jet_high):
    """Cylinders at radius x curvature 0.5, 1.0, 1.5 with 0.1 mm scan noise, fitted at 8 mm (10 meshes each)."""
    from analysis.rf_drivers.curvature import estimate_curvature

    radius = 8.0 / r_times_k
    ratios = {"jet": [], "quadric": []}
    for seed in range(10):
        patch = make_patch("cylinder", np.random.default_rng(seed), radius_a=radius, half_width=22.0, pitch=1.2,
                           noise_sd=0.1)
        surface = Surface(patch.points, patch.faces)
        centre = patch.points[int(np.argmin(np.linalg.norm(patch.chart_ab, axis=1)))]
        for method in ratios:
            fit = estimate_curvature(surface, centre, 8.0, np.array([0.0, 0.0, 1.0]), method=method, degree=2,
                                     neighbourhood="euclidean", max_snap_mm=1.0, min_points=20)
            ratios[method].append(fit.k1 * radius)
    assert jet_low < np.mean(ratios["jet"]) < jet_high
    assert 0.95 < np.mean(ratios["quadric"]) < 1.03
    assert np.std(ratios["quadric"]) < 0.08


def test_quadric_cannot_be_fitted_on_flat_skin_and_says_so(curvature):
    from analysis.rf_drivers.curvature import CurvatureFitError, estimate_curvature

    patch = make_patch("plane", np.random.default_rng(0), half_width=22.0, pitch=1.2)
    surface = Surface(patch.points, patch.faces)
    centre = patch.points[int(np.argmin(np.linalg.norm(patch.chart_ab, axis=1)))]
    arguments = dict(degree=2, neighbourhood="euclidean", max_snap_mm=1.0, min_points=20)
    assert estimate_curvature(surface, centre, 8.0, np.array([0.0, 0.0, 1.0]), method="jet", **arguments).k1 == (
        pytest.approx(0.0, abs=1e-6))
    with pytest.raises(CurvatureFitError) as caught:
        estimate_curvature(surface, centre, 8.0, np.array([0.0, 0.0, 1.0]), method="quadric", **arguments)
    assert caught.value.reason is FitFailure.ILL_CONDITIONED
    # In the table: the jet columns hold the value, the quadric columns the status.
    region = np.flatnonzero(np.linalg.norm(patch.chart_ab, axis=1) < 6.0)
    columns = curvature_columns(surface, region, int(region[0]), CAMERA, curvature)
    assert columns["curvature_method"] == "jet" and columns["rf_interior_status_r8"] == "ok"
    assert columns["rf_interior_status_r8_quadric"] == InteriorStatus.FIT_FAILED.value
    assert columns["rf_interior_fit_failure_r8_quadric"] == FitFailure.ILL_CONDITIONED.value
    assert columns["rf_k1_median_r8_quadric"] is None and columns["skin_k1_r8_quadric"] is None
    assert columns["skin_fit_status_r8_quadric"] == FitFailure.ILL_CONDITIONED.value
    assert "skin_k1_scale_ratio" not in columns


def test_both_methods_are_written_for_a_digit_with_the_bias_product(curvature):
    patch, surface = cylinder_patch()
    region = np.flatnonzero(np.linalg.norm(patch.chart_ab, axis=1) < 6.0)
    centre = int(region[np.argmin(np.linalg.norm(patch.chart_ab[region], axis=1))])
    columns = curvature_columns(surface, region, centre, CAMERA, curvature)
    assert columns["rf_r_times_k1_median_r8"] == pytest.approx(8.0 * columns["rf_k1_median_r8"])
    assert columns["rf_interior_status_r8_quadric"] == "ok"
    # 10 mm cylinder at 8 mm: radius x curvature 0.8, where the jet is about 14 % high and the quadric is not.
    assert columns["rf_k1_median_r8_quadric"] == pytest.approx(0.1, rel=0.03)
    assert columns["rf_k1_median_r8"] > 1.08 * columns["rf_k1_median_r8_quadric"]
    assert columns["skin_k1_r8_quadric"] == pytest.approx(0.1, rel=0.03)
