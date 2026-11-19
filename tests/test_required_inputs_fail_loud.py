"""Required inputs that used to be optional now raise when missing.

Covers Phase 5 of the analysed-layout-branches plan:

- the camera settings file is a required freshness input of
  ``spatial_map_baseline`` (``run_simple_rf_mapping``) and of the grid-metrics
  stage (``run_population_rf_grid_metrics``);
- ``precompute_forearm_slim_uv`` reads the camera strictly when it is given
  and requires it when diagnostics are requested;
- the ``cross_map_feature_grid`` / ``cross_render_sessions`` flows require the
  ``stimulus_extract_features`` folder;
- ``load_population_data`` raises when a given touch-feature folder is missing.

Synthetic ``tmp_path`` fixtures only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from analysis.pipeline.output_dirs import (
    SPATIAL_SET_CAMERA,
    STIMULUS_EXTRACT_FEATURES,
    TOUCH_COMPUTE_SERIES,
    analysed_dir,
)
from analysis.receptive_field_mapping.data.rf_extraction_io import RF_CAMERA_SETTINGS_FILENAME
from analysis.receptive_field_mapping.data.touch_population_data import load_population_data
from analysis.receptive_field_mapping.pipelines import rf_simple_pipeline
from analysis.receptive_field_mapping.pipelines.rf_population_grid_metrics_pipeline import (
    PopulationRFGridMetricsConfig,
    run_population_rf_grid_metrics,
)
from analysis.receptive_field_mapping.surface.forearm_slim_uv import (
    precompute_forearm_slim_uv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION = "S1"


def _workflow_module():
    """Import ``scripts/analysis_workflow_processing.py`` (not on ``pythonpath``)."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analysis_workflow_processing  # noqa: PLC0415 — deliberate late import

    return analysis_workflow_processing


def _touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _session_csv(db: Path) -> Path:
    return _touch(db / "3_merged" / SESSION / f"{SESSION}.csv")


# -- camera as a required freshness input -------------------------------------

def test_simple_rf_mapping_missing_camera_raises(tmp_path, monkeypatch):
    db = tmp_path / "db"
    csv_path = _session_csv(db)
    _touch(analysed_dir(db, TOUCH_COMPUTE_SERIES) / f"{SESSION}_series_augmented.csv")
    monkeypatch.setattr(
        rf_simple_pipeline, "resolve_forearm_ply",
        lambda session_dir, session_id: session_dir / f"{session_id}_forearm.ply",
    )
    camera_dir = analysed_dir(db, SPATIAL_SET_CAMERA)
    (csv_path.parent / "blocks_contact_interpolated").mkdir()
    with pytest.raises(FileNotFoundError, match="camera settings file not found") as exc:
        rf_simple_pipeline.run_simple_rf_mapping(
            [(csv_path, db)], tmp_path / "out",
            camera_settings_dir=camera_dir,
            slim_uv_cache_dir=tmp_path / "slim",
            contact_depth_field={"blocks_stage_dir": "blocks_contact_interpolated"},
        )
    assert str(camera_dir / RF_CAMERA_SETTINGS_FILENAME) in str(exc.value)
    assert "spatial_map_baseline" in str(exc.value)


def test_grid_metrics_missing_camera_raises(tmp_path):
    grid_dir = tmp_path / "grid" / SESSION
    _touch(grid_dir / "population_rf_grid_all.npz")
    camera_dir = tmp_path / "camera"
    item = {
        "forearm_ply_path": tmp_path / f"{SESSION}_forearm.ply",
        "grid_dir": grid_dir,
        "session_id": SESSION,
    }
    with pytest.raises(FileNotFoundError, match="camera settings file not found") as exc:
        run_population_rf_grid_metrics(
            [item], tmp_path / "out", PopulationRFGridMetricsConfig(),
            camera_settings_dir=camera_dir,
        )
    assert str(camera_dir / RF_CAMERA_SETTINGS_FILENAME) in str(exc.value)
    assert SESSION in str(exc.value)


# -- SLIM UV precompute camera read -------------------------------------------

def _precompute(tmp_path: Path, **kwargs):
    return precompute_forearm_slim_uv(
        tmp_path / f"{SESSION}_forearm.ply", tmp_path / "rf.npz",
        session_id=SESSION, max_degenerate_faces_removed=0, **kwargs,
    )


def test_slim_uv_diagnostics_without_camera_dir_raises(tmp_path):
    with pytest.raises(ValueError, match="save_diagnostics=True requires camera_settings_dir"):
        _precompute(tmp_path, save_diagnostics=True, camera_settings_dir=None)


def test_slim_uv_missing_camera_file_raises(tmp_path):
    camera_dir = tmp_path / "camera"
    camera_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="camera settings file not found") as exc:
        _precompute(tmp_path, save_diagnostics=True, camera_settings_dir=camera_dir)
    assert str(camera_dir / RF_CAMERA_SETTINGS_FILENAME) in str(exc.value)


def test_slim_uv_unreadable_camera_file_raises(tmp_path):
    camera_dir = tmp_path / "camera"
    _touch(camera_dir / RF_CAMERA_SETTINGS_FILENAME, b"{not json")
    with pytest.raises(ValueError, match="unreadable camera settings file"):
        _precompute(tmp_path, save_diagnostics=True, camera_settings_dir=camera_dir)


def test_slim_uv_camera_without_session_raises(tmp_path):
    camera_dir = tmp_path / "camera"
    _touch(camera_dir / RF_CAMERA_SETTINGS_FILENAME, b'{"S9": {"azimuth": 1.0}}')
    with pytest.raises(ValueError, match="has no entry"):
        _precompute(tmp_path, camera_settings_dir=camera_dir)


def test_slim_uv_without_camera_does_not_read_it(tmp_path):
    """No camera requested: the run gets past the camera step and fails on the
    missing input PLY instead (no camera folder exists anywhere)."""
    with pytest.raises(ValueError, match="PLY") as exc:
        _precompute(tmp_path, save_diagnostics=False, camera_settings_dir=None)
    assert "camera settings" not in str(exc.value)


# -- touch-feature folder -----------------------------------------------------

@pytest.mark.parametrize(
    "flow_name", ["cross_map_feature_grid_flow", "cross_render_sessions_flow"],
)
def test_cross_flow_missing_features_dir_raises(tmp_path, flow_name):
    db = tmp_path / "db"
    csv_path = _session_csv(db)
    flow = getattr(_workflow_module(), flow_name)
    features = {"hand_velocity_amplitude_mean_during_iff": {
        "min": 0, "max": 10, "step": 5, "span": 5,
    }}
    with pytest.raises(FileNotFoundError, match="touch-feature folder not found") as exc:
        flow.fn([(csv_path, db)], features=features)
    assert str(analysed_dir(db, STIMULUS_EXTRACT_FEATURES)) in str(exc.value)
    assert flow_name in str(exc.value)


def test_load_population_data_missing_features_dir_raises(tmp_path):
    missing = tmp_path / "no_features"
    with pytest.raises(FileNotFoundError, match="touch-feature folder not found") as exc:
        load_population_data(
            tmp_path / f"{SESSION}_series_augmented.csv",
            tmp_path / f"{SESSION}_forearm.ply",
            touch_features_dir=missing,
            depth_blocks_dir=tmp_path / "blocks",
        )
    assert str(missing) in str(exc.value)
