"""Flags, counts and the new-depth twin never become per-touch features.

``FRAME_NON_FEATURE_COLUMNS`` is the one definition every numeric-discovery path
consults; summary readers call ``raise_on_non_feature_summary_columns``, so a stale
summary fails loudly rather than being filtered quietly. Synthetic frames only.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.receptive_field_mapping.data.touch_population_data import (  # noqa: E402
    _merge_stage3_features,
)
from analysis.receptive_field_mapping.pipelines.rf_cluster_pipeline import (  # noqa: E402
    _build_cluster_description,
)
from analysis.touch_analytics.clustering_pipeline import _cluster_combination  # noqa: E402
from analysis.touch_analytics.extraction_pipeline import _extract_statistical_batch  # noqa: E402
from analysis.touch_analytics.non_feature_columns import (  # noqa: E402
    _SUMMARY_AGGREGATION_SUFFIXES,
    FRAME_NON_FEATURE_COLUMNS,
    raise_on_non_feature_summary_columns,
)
from analysis.touch_analytics.preparation.interpolation import CONTACT_1KHZ_COLUMNS  # noqa: E402
from analysis.touch_analytics.representation.feature_characterization import (  # noqa: E402
    AGGREGATION_NAMES,
    EXTRACTOR_REGISTRY,
    MeanBeforeIffExtractor,
    MeanDuringIffExtractor,
    StatisticalExtractor,
    statistical,
)

_NEW_DEPTH = "contact_depth_along_normal"
_FLAGS_AND_COUNTS = (
    "implausible_geometry",
    "implausible_geometry_reasons",
    f"{_NEW_DEPTH}_no_value_count",
    f"{_NEW_DEPTH}_incomplete_count",
)
_NEVER_FEATURES = (*_FLAGS_AND_COUNTS, f"{_NEW_DEPTH}_1khz")
_SESSION = "2022-06-14_ST13-01"


def _touch_frame(reasons) -> pd.DataFrame:
    n = 6
    return pd.DataFrame({
        "block_order_id": ["04"] * n,
        "trial_id": [1] * n,
        "single_touch_id": [1] * n,
        "gesture_type": ["tap"] * n,
        "contact_depth": np.linspace(0.0, 2.5, n),
        "contact_area": np.linspace(1.0, 10.0, n),   # the depth and area means run over contact rows (contact_area > 0): the frame must carry the area
        _NEW_DEPTH: np.linspace(0.0, 5.0, n),
        f"{_NEW_DEPTH}_1khz": np.linspace(0.0, 5.0, n),
        "implausible_geometry": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        "implausible_geometry_reasons": reasons,
        f"{_NEW_DEPTH}_no_value_count": [0.0, 2.0, 0.0, 0.0, 3.0, 0.0],
        f"{_NEW_DEPTH}_incomplete_count": [1.0, 0.0, 0.0, 0.0, 4.0, 0.0],
        "Nerve_freq": [0.0, 0.0, 20.0, 0.0, 30.0, 0.0],
        "Nerve_spike": [0, 0, 1, 0, 1, 0],
    })


_ALL_EMPTY_REASONS = [np.nan] * 6
_TEXT_REASONS = [np.nan, "slope", np.nan, np.nan, "slope;range", np.nan]


def _assert_no_leak(names) -> None:
    assert [n for n in names if n.startswith(_NEVER_FEATURES)] == []


# --- the definition --------------------------------------------------------

@pytest.mark.parametrize("column", _NEVER_FEATURES)
def test_column_is_in_the_set(column):
    assert column in FRAME_NON_FEATURE_COLUMNS


def test_every_1khz_twin_is_in_the_set():
    assert set(CONTACT_1KHZ_COLUMNS) <= FRAME_NON_FEATURE_COLUMNS


def test_new_depth_itself_is_a_feature():
    assert _NEW_DEPTH not in FRAME_NON_FEATURE_COLUMNS


def test_private_name_is_gone():
    assert not hasattr(statistical, "_EXCLUDE_FROM_AGGREGATION")


def test_guard_suffixes_match_the_extractor_registry():
    """The literal in the module may not drift from the extractors it describes."""
    expected = AGGREGATION_NAMES | (set(EXTRACTOR_REGISTRY) - {"spike_count"})
    assert set(_SUMMARY_AGGREGATION_SUFFIXES) == expected


def test_all_empty_reasons_would_otherwise_count_as_numeric():
    """The premise of excluding a text column: all-empty reads as float."""
    assert pd.api.types.is_numeric_dtype(_touch_frame(_ALL_EMPTY_REASONS)["implausible_geometry_reasons"])


# --- every numeric-discovery path ------------------------------------------

@pytest.mark.parametrize("reasons", [_TEXT_REASONS, _ALL_EMPTY_REASONS])
def test_statistical_extractor(reasons):
    row = StatisticalExtractor().extract(_touch_frame(reasons), {"aggregations": ["mean", "max"]})
    assert "contact_depth_mean" in row
    assert row[f"{_NEW_DEPTH}_mean"] == pytest.approx(2.5)
    _assert_no_leak(row)


@pytest.mark.parametrize("reasons", [_TEXT_REASONS, _ALL_EMPTY_REASONS])
def test_batched_extraction(reasons):
    result = _extract_statistical_batch(_touch_frame(reasons), ["mean", "std"], True, "S1")
    columns = [c for frame in result.values() for c in frame.columns]
    assert "contact_depth_mean" in columns
    assert f"{_NEW_DEPTH}_std" in columns
    _assert_no_leak(columns)


@pytest.mark.parametrize("extractor, suffix", [
    (MeanDuringIffExtractor, "mean_during_iff"),
    (MeanBeforeIffExtractor, "mean_before_iff"),
])
@pytest.mark.parametrize("reasons", [_TEXT_REASONS, _ALL_EMPTY_REASONS])
def test_iff_windowed_extractors(extractor, suffix, reasons):
    row = extractor().extract(_touch_frame(reasons), {})
    assert f"contact_depth_{suffix}" in row
    assert f"{_NEW_DEPTH}_{suffix}" in row
    _assert_no_leak(row)


# --- the guard -------------------------------------------------------------

@pytest.mark.parametrize("column", [
    "implausible_geometry_mean",
    "implausible_geometry_reasons_max",
    f"{_NEW_DEPTH}_no_value_count_max",
    f"{_NEW_DEPTH}_incomplete_count_mean_during_iff",
    f"{_NEW_DEPTH}_1khz_mean_before_iff",
    "block_row_mean",
])
def test_guard_raises_naming_column_and_place(column):
    with pytest.raises(ValueError) as info:
        raise_on_non_feature_summary_columns(["trial_id", "contact_depth_mean", column], "some summary")
    assert column in str(info.value)
    assert "some summary" in str(info.value)


@pytest.mark.parametrize("column", [
    f"{_NEW_DEPTH}_mean",
    "contact_depth_mean",
    f"{_NEW_DEPTH}_mean_during_iff",
    # Real columns of the summaries on disk: keys stay bare, and this one is the
    # spike-count family reading the spike column on purpose.
    "trial_id", "block_order_id", "mean_contact_x", "spike_elicited", "session_id",
    "Nerve_spike_count",
    "speed_metadata_mean",
])
def test_guard_passes(column):
    raise_on_non_feature_summary_columns([column], "some summary")


# --- the four summary readers ----------------------------------------------

def test_merge_stage3_features_raises_on_stale_summary(tmp_path):
    pd.DataFrame({
        "trial_id": [1], "single_touch_id": [1],
        "contact_depth_mean": [1.0], "implausible_geometry_mean": [0.5],
    }).to_csv(tmp_path / f"{_SESSION}_semicontrolled_touch_summary.csv", index=False)
    with pytest.raises(ValueError, match="implausible_geometry_mean"):
        _merge_stage3_features(
            np.array([[1, 1]]), tmp_path, tmp_path / f"{_SESSION}_series_augmented.csv",
        )


def test_merge_stage3_features_keeps_new_depth(tmp_path):
    pd.DataFrame({
        "trial_id": [1], "single_touch_id": [1], f"{_NEW_DEPTH}_mean": [2.5],
    }).to_csv(tmp_path / f"{_SESSION}_semicontrolled_touch_summary.csv", index=False)
    names, matrix = _merge_stage3_features(
        np.array([[1, 1]]), tmp_path, tmp_path / f"{_SESSION}_series_augmented.csv",
    )
    assert names == [f"{_NEW_DEPTH}_mean"]
    np.testing.assert_array_equal(matrix, [[2.5]])


@pytest.mark.parametrize("override", [None, ["contact_depth_mean"]])
def test_clustering_raises_on_stale_summary(tmp_path, override):
    pooled = pd.DataFrame({
        "session_id": [_SESSION], "gesture_type": ["tap"],
        "contact_depth_mean": [1.0], f"{_NEW_DEPTH}_no_value_count_max": [2.0],
    })
    with pytest.raises(ValueError, match="no_value_count_max"):
        _cluster_combination("combo", {}, pooled, tmp_path, {}, True, override)


def test_cluster_description_raises_on_stale_summary():
    clustered = pd.DataFrame({
        "cluster_label": ["0"], "contact_depth_mean": [1.0], "implausible_geometry_max": [1.0],
    })
    with pytest.raises(ValueError, match="implausible_geometry_max"):
        _build_cluster_description(clustered, "0")


def test_inspect_script_raises_on_stale_summary(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "inspect_touch_feature_ranges", _REPO / "scripts" / "inspect_touch_feature_ranges.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    pd.DataFrame({
        "trial_id": [1], "implausible_geometry_mean": [0.5],
    }).to_csv(tmp_path / f"{_SESSION}_touch_summary.csv", index=False)
    monkeypatch.setattr(script, "path_tools", SimpleNamespace(get_project_data_root=lambda: tmp_path))
    monkeypatch.setattr(script, "analysed_dir", lambda root, task: tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_touch_feature_ranges.py"])
    with pytest.raises(ValueError, match="implausible_geometry_mean"):
        script.main()
