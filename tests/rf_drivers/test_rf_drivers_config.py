"""Config loading and the interpreter guard of ``analysis.rf_drivers``."""

import copy
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import analysis
import analysis.rf_drivers.config as config_module
from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, RFDriverConfig, load_config
from analysis.rf_drivers.interpreter_guard import (
    REPO_ROOT,
    require_own_checkout,
    require_package_under,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[2]


def _raw() -> dict:
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as handle:
        return YAML(typ="rt").load(handle)


# ----------------------------------------------------------------- interpreter guard
def test_imported_package_lies_inside_this_worktree():
    src = (WORKTREE_ROOT / "src").resolve()
    assert REPO_ROOT == WORKTREE_ROOT
    assert src in Path(analysis.__file__).resolve().parents
    assert src in Path(config_module.__file__).resolve().parents
    require_own_checkout()


def test_guard_rejects_a_package_from_another_checkout(tmp_path):
    foreign = tmp_path / "other" / "src" / "analysis" / "__init__.py"
    with pytest.raises(ValueError, match="PYTHONPATH"):
        require_package_under(str(foreign), WORKTREE_ROOT)


# ----------------------------------------------------------------- shipped config
def test_shipped_config_loads_and_matches_pipeline_constants():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.expected_rf_estimator == SINGLE_TOUCH_RF_ESTIMATOR
    assert config.expected_depth_weight_alpha == 1.0
    assert config.iff_metric == "mean"
    assert len(config.session_ids) == 11
    assert sum(config.session_touch_counts.values()) == 7172
    assert config.curvature.primary_radius_mm == 8.0
    assert config.curvature.sensitivity_radii_mm == (6.0, 12.0)
    assert config.curvature.degree == 2 and config.curvature.neighbourhood == "euclidean"
    assert config.location.all_region_fractions == (0.5, 0.25, 0.75)
    assert config.location.region_support == "min_overlap"
    settings = config.descriptors.settings()
    assert settings.level_fractions == (0.25, 0.5, 0.75) and settings.floor_fraction == 0.25
    assert settings.background_rule == "area_weighted_quantile" and settings.background_quantile == 0.10
    assert settings.background_value_hz is None
    assert config.descriptors.settings(floor_fraction=0.5).floor_fraction == 0.5


def test_paths_resolve_under_the_configured_roots():
    config = load_config(DEFAULT_CONFIG_PATH)
    sid = "2022-06-17_ST16-03"
    analysed = config.data_root / "4_analysed"
    assert config.single_touch_maps_npz(sid) == (
        analysed / "2_spatial" / "10_map_single_touch" / sid / "single_touch_rf_maps_mean.npz")
    assert config.slim_uv_npz(sid) == (
        analysed / "2_spatial" / "20_precompute_slim_uv" / sid / f"{sid}_slim_uv.npz")
    assert config.response_fields_npz(sid) == (
        analysed / "2_spatial" / "40_build_response_fields" / sid / f"{sid}_response_fields.npz")
    assert config.series_csv(sid) == (
        analysed / "0_foundation" / "20_compute_series" / f"{sid}_series_augmented.csv")
    assert config.raw_vertices_npy(sid) == (
        config.data_root / "3_merged" / sid / f"{sid}_forearm_vertices.npy")
    assert config.scan_ply(sid) == config.data_root / "3_merged" / sid / f"{sid}_forearm.ply"
    assert config.scan_camera_frame_ply(sid) == (
        config.data_root / "3_merged" / sid / "forearm_deduped" / f"{sid}_forearm.ply")
    assert config.output_dir("10_map_descriptors") == (
        config.data_root / "4_analysed - rf_drivers" / "10_map_descriptors")
    assert config.neuron_summary_xlsx.is_absolute()
    assert config.output_analysed_dir == config.data_root / "4_analysed - rf_drivers"
    with pytest.raises(ValueError, match="session_touch_counts"):
        config.series_csv("2022-01-01_ST99-99")


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "absent.yaml")


# ----------------------------------------------------------------- strictness
def test_missing_and_unknown_keys_raise():
    raw = _raw()
    missing = copy.deepcopy(raw)
    del missing["iff_metric"]
    with pytest.raises(ValueError, match="missing key"):
        RFDriverConfig.from_mapping(missing, "cfg")
    unknown = copy.deepcopy(raw)
    unknown["smoothing_sigma_mm"] = 2.0
    with pytest.raises(ValueError, match="unknown key"):
        RFDriverConfig.from_mapping(unknown, "cfg")
    nested = copy.deepcopy(raw)
    del nested["curvature"]["min_points"]
    with pytest.raises(ValueError, match="cfg.curvature is missing"):
        RFDriverConfig.from_mapping(nested, "cfg")
    for section in ("descriptors", "location"):
        absent = copy.deepcopy(raw)
        del absent[section]
        with pytest.raises(ValueError, match="missing key"):
            RFDriverConfig.from_mapping(absent, "cfg")
        extra = copy.deepcopy(raw)
        extra[section]["smoothing_sigma_mm"] = 2.0
        with pytest.raises(ValueError, match=f"cfg.{section} has unknown"):
            RFDriverConfig.from_mapping(extra, "cfg")
    ranges = copy.deepcopy(raw)
    ranges["plausible_ranges"]["extra_mm"] = [0.0, 1.0]
    with pytest.raises(ValueError, match="unknown key"):
        RFDriverConfig.from_mapping(ranges, "cfg")


@pytest.mark.parametrize("key,value,match", [
    ("data_root", "relative/root", "absolute"),
    ("iff_metric", "median", "iff_metric"),
    ("expected_neuron_mode", "rate", "expected_neuron_mode"),
    ("expected_depth_weight_alpha", -1.0, ">= 0"),
    ("expected_depth_weight_alpha", "1.0", "number"),
    ("clean_to_raw_max_distance_mm", 0.0, "> 0"),
    ("parity_max_abs_difference_hz", True, "number"),
    ("parity_max_definition_mismatch_fraction", 1.5, r"\[0, 1\)"),
    ("session_touch_counts", {}, "empty"),
    ("session_touch_counts", {"2022-06-17_ST16-03": 0}, "> 0"),
    ("session_touch_counts", {"2022-06-17_ST16-03": 88.0}, "integer"),
    ("output_analysed_dir", "4_analysed", "overlaps"),
    ("output_analysed_dir", "4_analysed/4_cross/rf_drivers", "overlaps"),
    ("output_analysed_dir", "3_merged/out", "overlaps"),
])
def test_invalid_values_raise(key, value, match):
    raw = _raw()
    raw[key] = value
    with pytest.raises(ValueError, match=match):
        RFDriverConfig.from_mapping(raw, "cfg")


@pytest.mark.parametrize("section,key,value,match", [
    ("plausible_ranges", "iff_hz", [10.0, 0.0], "low < high"),
    ("plausible_ranges", "iff_hz", [0.0], "pair"),
    ("curvature", "sensitivity_radii_mm", [6.0, 6.0], "duplicates"),
    ("curvature", "sensitivity_radii_mm", [8.0, 12.0], "also"),
    ("curvature", "scale_ratio_radii_mm", [6.0, 12.0], "must"),
    ("curvature", "degree", 2.0, "integer"),
    ("curvature", "primary_radius_mm", -8.0, "> 0"),
    ("descriptors", "level_fractions", [0.25, 1.5], "level_fractions"),
    ("descriptors", "level_fractions", [0.5, 0.5], "duplicates"),
    ("descriptors", "floor_fraction", 1.0, "floor_fraction"),
    ("descriptors", "floor_fraction", -0.1, ">= 0"),
    ("descriptors", "background_quantile", 1.0, "background_quantile"),
    ("descriptors", "censor_edge_share", 0.0, "> 0"),
    ("descriptors", "scan_edge_contact_mm", -1.0, ">= 0"),
    ("descriptors", "max_floor_area_fraction", 1.5, "max_floor_area_fraction"),
    ("descriptors", "orientation_min_elongation", 0.5, "orientation_min_elongation"),
    ("descriptors", "support_min_overlap_pct", 250.0, "percentage"),
    ("location", "region_fraction", 1.0, "between 0 and 1"),
    ("location", "region_support", "smoothed", "region_support"),
    ("location", "region_sensitivity_fractions", [0.5, 0.75], "also"),
    ("location", "region_sensitivity_fractions", [], "non-empty"),
    ("location", "scan_rigid_max_residual_mm", 0.0, "> 0"),
    ("location", "min_faces_facing_camera", 1.0, "between 0 and 1"),
])
def test_invalid_section_values_raise(section, key, value, match):
    raw = _raw()
    raw[section][key] = value
    with pytest.raises(ValueError, match=match):
        RFDriverConfig.from_mapping(raw, "cfg")
