"""Fail-fast behaviour of the RF cluster extraction / metrics / visualization
pipelines and the population cache writer on synthetic tmp_path fixtures."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.receptive_field_mapping.data import touch_population_data as tpd
from analysis.receptive_field_mapping.data.rf_extraction_io import (
    save_neuron_touches,
    save_sessions_metadata,
)
from analysis.receptive_field_mapping.pipelines.rf_cluster_metrics_pipeline import (
    run_cluster_rf_metrics_computation,
)
from analysis.receptive_field_mapping.pipelines.rf_cluster_pipeline import (
    _build_cluster_description,
)
from analysis.receptive_field_mapping.pipelines.rf_cluster_visualization_pipeline import (
    run_cluster_rf_visualization,
)

_GROUP = "grp"
_CLUSTERER = "kmeans"
_GROUP_DEFS = {_GROUP: {"clustering_methods": {_CLUSTERER: {"enabled": True}}}}
_CLUSTERED_DF = pd.DataFrame({"cluster_label": ["0", "0", "1"], "session_id": ["s1"] * 3})


# ---------------------------------------------------------------------------
# _build_cluster_description: cluster_metadata.json is required when given
# ---------------------------------------------------------------------------

def test_description_missing_metadata_raises(tmp_path):
    path = tmp_path / "cluster_metadata.json"
    with pytest.raises(FileNotFoundError) as excinfo:
        _build_cluster_description(_CLUSTERED_DF, "0", path)
    assert str(path) in str(excinfo.value)


def test_description_malformed_metadata_raises(tmp_path):
    path = tmp_path / "cluster_metadata.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="malformed JSON") as excinfo:
        _build_cluster_description(_CLUSTERED_DF, "0", path)
    assert str(path) in str(excinfo.value)


def test_description_non_object_metadata_raises(tmp_path):
    path = tmp_path / "cluster_metadata.json"
    path.write_text("[1]")
    with pytest.raises(ValueError, match="must be a JSON object"):
        _build_cluster_description(_CLUSTERED_DF, "0", path)


def test_description_valid_metadata_reads_generation(tmp_path):
    path = tmp_path / "cluster_metadata.json"
    path.write_text(json.dumps({"algorithm": "kmeans", "k": 2}))
    desc = _build_cluster_description(_CLUSTERED_DF, "0", path)
    assert desc["cluster_label"] == "0"
    assert desc["n_touches"] == 2
    assert desc["generation_params"] == {"algorithm": "kmeans", "k": 2}


# ---------------------------------------------------------------------------
# Metrics / visualization: per-cluster artifacts are required
# ---------------------------------------------------------------------------

def _make_extraction(tmp_path: Path, *, spike_counts: bool, description: bool,
                     cluster_touches: bool) -> tuple:
    output_dir = tmp_path / "rf_out"
    base = output_dir / _GROUP / _CLUSTERER
    cluster_dir = base / "cluster_00"
    cluster_dir.mkdir(parents=True)
    (base / "extraction_summary.json").write_text("{}")
    save_neuron_touches(base, {})
    save_sessions_metadata(base, {})
    if spike_counts:
        pd.DataFrame(
            columns=["x", "y", "z", "spike_count", "unique_touch_spike_count"]
        ).to_csv(cluster_dir / "spike_counts.csv", index=False)
    if description:
        (cluster_dir / "cluster_description.json").write_text(
            json.dumps({"cluster_label": "0", "n_touches": 1})
        )
    if cluster_touches:
        (cluster_dir / "neuron_cluster_touches.json").write_text("{}")
    camera_dir = tmp_path / "camera"
    camera_dir.mkdir()
    return output_dir, cluster_dir, camera_dir


def _run_metrics(output_dir, camera_dir):
    run_cluster_rf_metrics_computation(
        output_dir, cluster_groups=[_GROUP], cluster_group_defs=_GROUP_DEFS,
        force=True, camera_settings_dir=camera_dir,
    )


def _run_viz(output_dir, camera_dir):
    run_cluster_rf_visualization(
        output_dir, cluster_groups=[_GROUP], cluster_group_defs=_GROUP_DEFS,
        force=True, camera_settings_dir=camera_dir,
    )


@pytest.mark.parametrize("runner", [_run_metrics, _run_viz], ids=["metrics", "viz"])
def test_missing_spike_counts_raises(tmp_path, runner):
    output_dir, cluster_dir, camera_dir = _make_extraction(
        tmp_path, spike_counts=False, description=True, cluster_touches=True)
    with pytest.raises(FileNotFoundError) as excinfo:
        runner(output_dir, camera_dir)
    assert str(cluster_dir / "spike_counts.csv") in str(excinfo.value)


@pytest.mark.parametrize("runner", [_run_metrics, _run_viz], ids=["metrics", "viz"])
def test_unreadable_spike_counts_raises(tmp_path, runner):
    output_dir, cluster_dir, camera_dir = _make_extraction(
        tmp_path, spike_counts=False, description=True, cluster_touches=True)
    (cluster_dir / "spike_counts.csv").write_text("")  # zero bytes -> EmptyDataError
    with pytest.raises(pd.errors.EmptyDataError):
        runner(output_dir, camera_dir)


@pytest.mark.parametrize("runner", [_run_metrics, _run_viz], ids=["metrics", "viz"])
def test_missing_cluster_description_raises(tmp_path, runner):
    output_dir, cluster_dir, camera_dir = _make_extraction(
        tmp_path, spike_counts=True, description=False, cluster_touches=True)
    with pytest.raises(FileNotFoundError) as excinfo:
        runner(output_dir, camera_dir)
    assert str(cluster_dir / "cluster_description.json") in str(excinfo.value)


def test_metrics_malformed_cluster_description_raises(tmp_path):
    output_dir, cluster_dir, camera_dir = _make_extraction(
        tmp_path, spike_counts=True, description=False, cluster_touches=True)
    (cluster_dir / "cluster_description.json").write_text("{bad")
    with pytest.raises(ValueError, match="malformed JSON"):
        _run_metrics(output_dir, camera_dir)


def test_viz_missing_neuron_cluster_touches_raises(tmp_path):
    output_dir, cluster_dir, camera_dir = _make_extraction(
        tmp_path, spike_counts=True, description=True, cluster_touches=False)
    with pytest.raises(ValueError, match="neuron_cluster_touches") as excinfo:
        _run_viz(output_dir, camera_dir)
    assert str(cluster_dir / "neuron_cluster_touches.json") in str(excinfo.value)


# ---------------------------------------------------------------------------
# Population cache write failure raises
# ---------------------------------------------------------------------------

def test_population_cache_write_failure_raises(tmp_path):
    data = tpd.PopulationData.__new__(tpd.PopulationData)
    data.forearm_vertices = np.zeros((2, 3))
    data.touch_triple_keys = np.zeros((1, 3), dtype=np.int64)
    data.gesture_types = np.array(["tap"], dtype=object)
    data.spike_elicited = np.array([False])
    data.feature_names = []
    data.feature_matrix = np.zeros((1, 0))
    data.cp_vertex_idx = np.array([0], dtype=np.int64)
    data.cp_touch_idx = np.array([0], dtype=np.int64)
    data.cp_iff = np.array([0.0], dtype=np.float32)
    data.cp_spike = np.array([False])
    data.depth_field_paths = []
    data.coordinate_spaces = []
    # Parent directory of the sidecar does not exist -> the write must raise.
    series_csv = tmp_path / "missing_dir" / "s1_series.csv"
    with pytest.raises(OSError):
        tpd._save_population_cache(series_csv, data)
    assert not tpd._population_cache_path(series_csv).exists()
