"""Fail-fast behaviour of stages that now receive resolved paths explicitly.

Covers the fallbacks removed by the analysed-layout-branches plan (Phase 1):
the ``"unknown"`` session id in the SLIM UV cache, the logged-only explorer
cache write, the mtime-0 camera fallback of the explorer cache, and the
``metadata_dir`` default of the response-tuning stages. Synthetic ``tmp_path``
fixtures only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.receptive_field_mapping.data import rf_explorer_data as red
from analysis.receptive_field_mapping.pipelines import (
    rf_response_instruction_tuning_pipeline as rit,
    rf_response_tuning_pipeline as rt,
)
from analysis.receptive_field_mapping.surface.forearm_slim_uv import (
    precompute_forearm_slim_uv,
)


def _tiny_explorer_data() -> red.ExplorerData:
    return red.ExplorerData(
        pressure=np.zeros(2),
        velocity_signed=np.zeros(2),
        gesture_types=np.array(["tap", "tap"], dtype=object),
        spikes=np.zeros(2, dtype=bool),
        iff=np.zeros(2),
        cp_frame_idx=np.arange(2, dtype=np.int64),
        cp_vertex_idx=np.arange(2, dtype=np.int64),
        session_data=red.ExplorerSessionData(
            forearm_vertices=np.zeros((2, 3)),
            tangent_rotation=np.eye(3),
        ),
        depth_field_paths=[],
        coordinate_spaces=[],
    )


@pytest.mark.parametrize("session_id", ["", None])
def test_forearm_slim_uv_requires_session_id(tmp_path, session_id):
    with pytest.raises(ValueError, match="session_id"):
        precompute_forearm_slim_uv(
            tmp_path / "S1_forearm.ply", tmp_path / "rf.npz",
            session_id=session_id, max_degenerate_faces_removed=0,
        )


def test_forearm_slim_uv_session_id_is_keyword_required(tmp_path):
    with pytest.raises(TypeError):
        precompute_forearm_slim_uv(
            tmp_path / "S1_forearm.ply", tmp_path / "rf.npz", max_degenerate_faces_removed=0,
        )


def test_explorer_cache_path_is_inside_given_cache_dir(tmp_path):
    cache_dir = tmp_path / "caches"
    series_csv = tmp_path / "elsewhere" / "S1_series_augmented.csv"
    assert red._explorer_cache_path(cache_dir, series_csv) == (
        cache_dir / "S1_series_augmented_explorer_cache.npz"
    )


def test_explorer_cache_write_failure_raises(tmp_path):
    # The "cache dir" is a regular file, so the write cannot succeed.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    with pytest.raises(OSError):
        red._save_explorer_cache(blocker / "S1_explorer_cache.npz", _tiny_explorer_data())


def test_explorer_cache_write_succeeds_into_given_dir(tmp_path):
    cache_path = tmp_path / "9_viewer" / "caches" / "S1_explorer_cache.npz"
    red._save_explorer_cache(cache_path, _tiny_explorer_data())
    assert cache_path.is_file()


def test_explorer_missing_camera_raises(tmp_path):
    series_csv = tmp_path / "S1_series_augmented.csv"
    series_csv.write_text("a\n1\n")
    forearm_ply = tmp_path / "S1_forearm.ply"
    forearm_ply.write_text("ply\n")
    with pytest.raises(FileNotFoundError, match="spatial_set_camera"):
        red.load_explorer_data(
            series_csv, forearm_ply,
            camera_settings_dir=tmp_path / "missing_camera_dir",
            cache_dir=tmp_path / "caches",
            depth_blocks_dir=tmp_path / "blocks",
        )


def test_response_tuning_requires_metadata_dirs(tmp_path):
    with pytest.raises(TypeError):
        rt.run_response_tuning(
            session_config_paths=[], options={}, output_base_dir=tmp_path,
        )


def test_response_instruction_tuning_requires_metadata_dirs(tmp_path):
    with pytest.raises(TypeError):
        rit.run_response_instruction_tuning(
            session_config_paths=[], options={}, output_base_dir=tmp_path,
        )


def test_metadata_dir_lookup_raises_for_unknown_database(tmp_path):
    known = {tmp_path / "db_a": tmp_path / "db_a" / "prep"}
    assert rt._metadata_dir_for(known, tmp_path / "db_a") == tmp_path / "db_a" / "prep"
    with pytest.raises(ValueError, match="no metadata folder"):
        rt._metadata_dir_for(known, tmp_path / "db_b")


def test_metadata_csv_read_from_given_dir(tmp_path):
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "S1_prepared.csv").write_text("block_id,touch_id,x\n1,1,5\n")
    df = rt._load_session_metadata_df(prep, "{session_id}_prepared.csv", "S1", ["x"])
    assert list(df["x"]) == [5]
