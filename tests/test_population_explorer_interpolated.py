"""Population and RF-explorer loaders read vertex ids off the interpolated field.

The nearest-vertex KDTree (with its 15 mm cut-off) is retired from
``load_population_data`` and ``load_explorer_data``: each CSV row's contact
vertices are the interpolated contact depth field's entries on that row, joined
on ``(block_order_id, block_row)``. Rows without entries contribute nothing. The
declared coordinate space is recorded, and the stage directory comes from the
single ``contact_depth_field`` config block. Synthetic fixtures only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.pipeline.shared_constants import (  # noqa: E402
    NERVE_FREQ_COL,
    NERVE_SPIKE_COL,
    SINGLE_TOUCH_RF_ESTIMATOR,
)
from analysis.pipeline.output_dirs import (  # noqa: E402
    SPATIAL_SET_CAMERA,
    TOUCH_COMPUTE_SERIES,
    VIEWER_EXPLORE_PRECOMPUTE_CACHES,
    analysed_dir,
)
from analysis.receptive_field_mapping.data import rf_explorer_data  # noqa: E402
from analysis.receptive_field_mapping.data import touch_population_data as tpop  # noqa: E402
from analysis.receptive_field_mapping.data.interpolated_contacts import (  # noqa: E402
    depth_blocks_dir_for,
    require_blocks_stage_dir,
)

from interpolated_depth_field_fixtures import (  # noqa: E402
    BLOCKS_STAGE_DIR,
    SESSION,
    block_csv_name,
    block_metadata,
    block_parquet_name,
    entries,
    write_block_parquet,
    write_forearm,
)


def _write_series_csv(path: Path, rows: list[dict]) -> Path:
    frame = pd.DataFrame([
        {
            "block_order_id": r.get("block_order_id", "04"),
            "trial_id": r.get("trial_id", 1),
            "single_touch_id": r.get("single_touch_id", 1),
            NERVE_SPIKE_COL: r.get("spike", 0),
            NERVE_FREQ_COL: r.get("iff", 10.0),
            "gesture_type": r.get("gesture_type", "tap"),
            "pressure": r.get("pressure", 1.0),
            "hand_velocity_signed": r.get("velocity", 0.5),
            "block_row": r["block_row"],
            "source_block_file": block_csv_name(r.get("block_order_id", "04")),
        }
        for r in rows
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


@pytest.fixture()
def env(tmp_path: Path):
    merged_root = tmp_path / "3_merged" / SESSION
    blocks_dir = merged_root / BLOCKS_STAGE_DIR
    blocks_dir.mkdir(parents=True)
    ply_path = merged_root / f"{SESSION}_forearm.ply"
    write_forearm(ply_path)
    csv_path = analysed_dir(tmp_path, TOUCH_COMPUTE_SERIES) / f"{SESSION}_series_augmented.csv"
    # rows 0..2: touch 1; rows 3..4: touch 2. Row 1 and row 4 have no entry.
    write_block_parquet(
        blocks_dir / block_parquet_name("04"),
        entries([0, 0, 2, 3], [5, 6, 7, 8], measured=[True, True, False, True]),
        metadata=block_metadata(coordinate_space="pca_calibrated"),
    )
    _write_series_csv(csv_path, [
        {"block_row": 0, "iff": 11.0, "spike": 1},
        {"block_row": 1, "iff": 12.0},
        {"block_row": 2, "iff": 13.0},
        {"block_row": 3, "iff": 21.0, "single_touch_id": 2},
        {"block_row": 4, "iff": 22.0, "single_touch_id": 2},
    ])
    return {"blocks_dir": blocks_dir, "ply_path": ply_path, "csv_path": csv_path,
            "merged_root": merged_root, "tmp_path": tmp_path}


class TestPopulation:
    def _load(self, env, **kw):
        return tpop.load_population_data(env["csv_path"], env["ply_path"],
                                         depth_blocks_dir=env["blocks_dir"], **kw)

    def test_vertices_and_row_values_come_off_the_entries(self, env):
        data = self._load(env)
        np.testing.assert_array_equal(data.cp_vertex_idx, [5, 6, 7, 8])
        np.testing.assert_array_equal(data.cp_touch_idx, [0, 0, 0, 1])
        np.testing.assert_array_equal(data.cp_iff, np.float32([11.0, 11.0, 13.0, 21.0]))
        np.testing.assert_array_equal(data.cp_spike, [True, True, False, False])
        np.testing.assert_array_equal(data.spike_elicited, [True, False])

    def test_block_key_is_numeric_in_the_triple_keys(self, env):
        np.testing.assert_array_equal(self._load(env).touch_triple_keys, [[4, 1, 1], [4, 1, 2]])

    def test_declared_space_is_recorded(self, env):
        data = self._load(env)
        assert data.coordinate_spaces == ["pca_calibrated"]
        assert [Path(p).name for p in data.depth_field_paths] == [block_parquet_name("04")]

    def test_cache_round_trip_and_blocks_dir_invalidation(self, env, monkeypatch):
        cold = self._load(env)
        monkeypatch.setattr(tpop, "load_block_contacts",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("miss")))
        warm = self._load(env)
        np.testing.assert_array_equal(warm.cp_vertex_idx, cold.cp_vertex_idx)
        assert warm.coordinate_spaces == cold.coordinate_spaces
        assert tpop._load_population_cache(env["csv_path"], env["ply_path"],
                                           env["tmp_path"] / "elsewhere", None) is None

    def test_rf_npz_keys_with_padded_block_ids_match(self, env, tmp_path):
        data = self._load(env)
        npz = tmp_path / "rf.npz"
        np.savez(npz, touch_id_map={("04", 1, 1): 0, ("04", 1, 2): 1},
                 rf_data={0: [(5, 2.0)], 1: []}, neuron_mode="iff",
                 rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR)
        rf = tpop.load_population_rf_data(npz, data.touch_triple_keys, 40)
        np.testing.assert_array_equal(rf.rf_vertex_indices[0], [5])


class TestExplorer:
    def _load(self, env, monkeypatch):
        monkeypatch.setattr(rf_explorer_data, "load_rf_camera_rotation",
                            lambda *_a, **_k: np.eye(3))
        camera_settings_dir = analysed_dir(env["tmp_path"], SPATIAL_SET_CAMERA)
        camera_settings_dir.mkdir(parents=True, exist_ok=True)
        (camera_settings_dir / rf_explorer_data.RF_CAMERA_SETTINGS_FILENAME).write_text(
            "{}", encoding="utf-8")
        return rf_explorer_data.load_explorer_data(
            env["csv_path"], env["ply_path"], camera_settings_dir,
            analysed_dir(env["tmp_path"], VIEWER_EXPLORE_PRECOMPUTE_CACHES),
            depth_blocks_dir=env["blocks_dir"])

    def test_frames_are_rows_with_entries_only(self, env, monkeypatch):
        data = self._load(env, monkeypatch)
        # Rows 1 and 4 have no entry: not frames, and nothing is held over them.
        np.testing.assert_array_equal(data.iff, [11.0, 13.0, 21.0])
        np.testing.assert_array_equal(data.cp_frame_idx, [0, 0, 1, 2])
        np.testing.assert_array_equal(data.cp_vertex_idx, [5, 6, 7, 8])
        assert data.coordinate_spaces == ["pca_calibrated"]

    def test_cache_round_trip(self, env, monkeypatch):
        cold = self._load(env, monkeypatch)
        warm = self._load(env, monkeypatch)
        np.testing.assert_array_equal(warm.cp_vertex_idx, cold.cp_vertex_idx)
        assert warm.depth_field_paths == cold.depth_field_paths


class TestConfig:
    def test_missing_block_raises(self):
        with pytest.raises(ValueError, match="parameters.contact_depth_field"):
            require_blocks_stage_dir(None, "caller")

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="blocks_stage_dir"):
            require_blocks_stage_dir({}, "caller")

    def test_absent_directory_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            depth_blocks_dir_for(tmp_path, {"blocks_stage_dir": "blocks_x"}, "caller")

    def test_composes_under_the_merged_root(self, env):
        assert depth_blocks_dir_for(
            env["merged_root"], {"blocks_stage_dir": BLOCKS_STAGE_DIR}, "caller"
        ) == env["blocks_dir"]
