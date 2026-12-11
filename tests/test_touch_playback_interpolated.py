"""The playback loader reads contacts off the interpolated contact depth field.

Every contact point of a CSV row — position, ``vertex_id``, ``signed_depth_mm``,
``is_measured`` — is the interpolated depth field's entry on that row, joined on
``(block_order_id, block_row)``. A row without entries has no contact: nothing is
forward-filled across onset, offset, skip or no-contact gaps, and nothing is
snapped to the mesh. Measured duplicates are carried (commit a29b4ba semantics).

Fixtures are synthetic and built in ``tmp_path``: a 40-vertex forearm PLY, a
prepared CSV, and block parquets written with the producer's schema and metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.pipeline.output_dirs import TOUCH_PREPARE_SESSIONS, analysed_dir  # noqa: E402
from analysis.pipeline.shared_constants import NERVE_FREQ_COL, NERVE_SPIKE_COL  # noqa: E402
from analysis.receptive_field_mapping.data import touch_playback_data as tpd  # noqa: E402
from analysis.receptive_field_mapping.data.contact_depth_field_interpolated_io import (  # noqa: E402
    InterpolatedDepthFieldError,
)
from analysis.receptive_field_mapping.data.contact_depth_field_io import (  # noqa: E402
    ReferencePlyMismatchError,
)
from analysis.receptive_field_mapping.data.touch_playback_data import (  # noqa: E402
    PLAYBACK_CACHE_SCHEMA_VERSION,
    _playback_cache_path,
    load_playback_data,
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


def _write_csv(csv_path: Path, rows: list[dict]) -> Path:
    """A prepared CSV; each dict is one 1 kHz touch row (block '04' by default)."""
    frame = pd.DataFrame([
        {
            "block_order_id": r.get("block_order_id", "04"),
            "trial_id": r.get("trial_id", 1),
            "single_touch_id": r.get("single_touch_id", 1),
            NERVE_SPIKE_COL: r.get("spike", 0),
            NERVE_FREQ_COL: r.get("iff", 10.0),
            "gesture_type": r.get("gesture_type", "tap"),
            "block_row": r["block_row"],
            "source_block_file": r.get(
                "source_block_file", block_csv_name(r.get("block_order_id", "04"))),
            # Present in real prepared CSVs; never read by the loader any more.
            "contact_points": "[]",
            "contact_points_is_interpolated": False,
        }
        for r in rows
    ])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture()
def env(tmp_path: Path):
    merged_root = tmp_path / "3_merged" / SESSION
    blocks_dir = merged_root / BLOCKS_STAGE_DIR
    blocks_dir.mkdir(parents=True)
    ply_path = merged_root / f"{SESSION}_forearm.ply"
    write_forearm(ply_path)
    csv_path = analysed_dir(tmp_path, TOUCH_PREPARE_SESSIONS) / f"{SESSION}_prepared.csv"

    def load():
        return load_playback_data(csv_path, ply_path, depth_blocks_dir=blocks_dir,
                                  session_id=SESSION)

    def parquet(block_id: str, cols, **kwargs):
        return write_block_parquet(blocks_dir / block_parquet_name(block_id), cols, **kwargs)

    return {"blocks_dir": blocks_dir, "ply_path": ply_path, "csv_path": csv_path,
            "load": load, "parquet": parquet}


def _touch(data, block="04", trial=1):
    return data.touches_by_block_trial[(block, trial)][0]


def _rows(*block_rows, **kw):
    return [{"block_row": r, **kw} for r in block_rows]


class TestTheJoin:
    def test_each_row_gets_its_own_entries(self, env):
        env["parquet"]("04", entries(
            [3, 3, 4, 5], [7, 8, 9, 10], depths=[-1.0, -2.0, -0.5, -3.0],
            measured=[True, True, False, True]))
        _write_csv(env["csv_path"], _rows(3, 4, 5))
        touch = _touch(env["load"]())
        np.testing.assert_array_equal(touch.frame_vertex_indices[0], [7, 8])
        np.testing.assert_array_equal(touch.frame_vertex_indices[1], [9])
        np.testing.assert_array_equal(touch.frame_vertex_indices[2], [10])
        np.testing.assert_array_equal(touch.frame_depths[0], [-1.0, -2.0])
        np.testing.assert_array_equal(touch.frame_is_measured[1], [False])
        # x of the fixture entries is the vertex position (vertex k at x = k).
        np.testing.assert_array_equal(touch.frame_contact_pts[0][:, 0], [7.0, 8.0])
        assert touch.frame_contact_pts[0].shape == (2, 3)
        assert touch.frame_vertex_indices[0].dtype == np.int64
        assert touch.frame_depths[0].dtype == np.float64
        assert touch.frame_is_measured[0].dtype == bool

    def test_a_row_without_entries_has_no_contact_and_is_not_forward_filled(self, env):
        env["parquet"]("04", entries([10, 13], [5, 6]))
        _write_csv(env["csv_path"], _rows(10, 11, 12, 13))
        touch = _touch(env["load"]())
        assert [len(v) for v in touch.frame_vertex_indices] == [1, 0, 0, 1]
        assert touch.frame_contact_pts[1].shape == (0, 3)
        assert len(touch.frame_depths[2]) == 0 and len(touch.frame_is_measured[2]) == 0

    def test_measured_duplicates_are_carried_in_file_order(self, env):
        env["parquet"]("04", entries([2, 2, 2], [30, 31, 30], depths=[-1.0, -2.0, -3.0]))
        _write_csv(env["csv_path"], _rows(2))
        touch = _touch(env["load"]())
        np.testing.assert_array_equal(touch.frame_vertex_indices[0], [30, 31, 30])
        np.testing.assert_array_equal(touch.frame_depths[0], [-1.0, -2.0, -3.0])

    def test_depth_is_carried_verbatim_including_grazing(self, env):
        env["parquet"]("04", entries([0, 0], [1, 2], depths=[0.004, -2.0]))
        _write_csv(env["csv_path"], _rows(0))
        np.testing.assert_array_equal(_touch(env["load"]()).frame_depths[0], [0.004, -2.0])

    def test_per_row_nerve_values_are_kept(self, env):
        env["parquet"]("04", entries([0], [1]))
        _write_csv(env["csv_path"], [{"block_row": 0, "spike": 1, "iff": 42.0},
                                     {"block_row": 1, "spike": 0, "iff": 7.0}])
        touch = _touch(env["load"]())
        np.testing.assert_array_equal(touch.frame_spikes, [True, False])
        np.testing.assert_array_equal(touch.frame_iff, [42.0, 7.0])

    def test_non_touch_rows_are_dropped(self, env):
        env["parquet"]("04", entries([0, 1], [1, 2]))
        _write_csv(env["csv_path"], _rows(0) + [{"block_row": 1, "single_touch_id": 0}])
        assert len(_touch(env["load"]()).frame_iff) == 1


class TestBlockIdentity:
    def test_zero_padded_block_id_survives(self, env):
        env["parquet"]("04", entries([0], [1]))
        _write_csv(env["csv_path"], _rows(0))
        data = env["load"]()
        assert data.block_order_ids == ["04"]
        assert _touch(data).block_order_id == "04"

    def test_two_blocks_join_their_own_parquets(self, env):
        env["parquet"]("02", entries([5], [11]))
        env["parquet"]("04", entries([5], [22]))
        _write_csv(env["csv_path"], _rows(5, block_order_id="02") + _rows(5, trial_id=2))
        data = env["load"]()
        assert data.block_order_ids == ["02", "04"]
        np.testing.assert_array_equal(_touch(data, "02").frame_vertex_indices[0], [11])
        np.testing.assert_array_equal(_touch(data, "04", 2).frame_vertex_indices[0], [22])
        assert [pv.source_block_file for pv in data.depth_field_provenance] == [
            block_csv_name("02"), block_csv_name("04")]

    def test_block_id_disagreeing_with_its_file_raises(self, env):
        env["parquet"]("04", entries([0], [1]))
        _write_csv(env["csv_path"], _rows(0, block_order_id="4",
                                          source_block_file=block_csv_name("04")))
        with pytest.raises(ValueError, match="whose block is '04'"):
            env["load"]()

    def test_touch_spanning_two_files_raises(self, env):
        _write_csv(env["csv_path"], _rows(0) + _rows(1, source_block_file=block_csv_name("05")))
        with pytest.raises(ValueError, match="spans several"):
            env["load"]()


class TestFailuresAreLoud:
    def test_missing_parquet_is_file_not_found(self, env):
        _write_csv(env["csv_path"], _rows(0))
        with pytest.raises(FileNotFoundError, match="interpolated contact depth field"):
            env["load"]()

    def test_missing_block_row_raises(self, env):
        _write_csv(env["csv_path"], _rows(0))
        pd.read_csv(env["csv_path"]).drop(columns=["block_row"]).to_csv(
            env["csv_path"], index=False)
        with pytest.raises(ValueError, match="block_row"):
            env["load"]()

    def test_nan_block_row_raises(self, env):
        _write_csv(env["csv_path"], [{"block_row": 0}, {"block_row": None}])
        with pytest.raises(ValueError, match="block_row"):
            env["load"]()

    def test_duplicated_block_row_raises(self, env):
        env["parquet"]("04", entries([0], [1]))
        _write_csv(env["csv_path"], _rows(0, 0))
        with pytest.raises(ValueError, match="duplicated"):
            env["load"]()

    def test_forearm_of_another_size_raises(self, env):
        env["parquet"]("04", entries([0], [1]),
                       metadata=block_metadata(reference_ply_vertex_count="41"))
        _write_csv(env["csv_path"], _rows(0))
        with pytest.raises(ReferencePlyMismatchError, match="41"):
            env["load"]()

    def test_undocumented_space_raises(self, env):
        env["parquet"]("04", entries([0], [1]),
                       metadata=block_metadata(coordinate_space="kinect_space_1"))
        _write_csv(env["csv_path"], _rows(0))
        with pytest.raises(InterpolatedDepthFieldError, match="coordinate_space"):
            env["load"]()


class TestCoordinateSpaceIsRecorded:
    @pytest.mark.parametrize("space", ["rf_centered", "pca_calibrated"])
    def test_declared_space_reaches_provenance(self, env, space):
        path = env["parquet"]("04", entries([0], [1]),
                              metadata=block_metadata(coordinate_space=space))
        _write_csv(env["csv_path"], _rows(0))
        (pv,) = env["load"]().depth_field_provenance
        assert pv.coordinate_space == space
        assert Path(pv.sidecar_path) == path


class TestOnlyTouchRowsAreRead:
    def test_row_groups_outside_the_touches_are_skipped(self, env, monkeypatch):
        rows = np.arange(100)
        env["parquet"]("04", entries(rows, rows % 40), row_group_size=10)
        _write_csv(env["csv_path"], _rows(41, 42, 43))
        read_groups: list[int] = []
        original = pq.ParquetFile.read_row_group

        def spy(self, i, *args, **kwargs):
            read_groups.append(i)
            return original(self, i, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
        touch = _touch(env["load"]())
        assert read_groups == [4]
        np.testing.assert_array_equal(np.concatenate(touch.frame_vertex_indices), [1, 2, 3])


class TestCache:
    def _setup(self, env):
        env["parquet"]("04", entries([0, 0, 1, 3], [5, 5, 6, 7],
                                     depths=[-1.0, -2.0, -3.0, -4.0],
                                     measured=[True, True, False, True]))
        _write_csv(env["csv_path"], _rows(0, 1, 2, 3))

    def test_version_is_six(self):
        assert PLAYBACK_CACHE_SCHEMA_VERSION == 6

    def test_round_trip_is_exact_and_skips_the_parquet(self, env, monkeypatch):
        self._setup(env)
        cold = env["load"]()
        assert _playback_cache_path(env["csv_path"]).exists()

        def boom(*_a, **_k):
            raise AssertionError("cache miss: the parquet was read again")

        monkeypatch.setattr(tpd, "load_block_contacts", boom)
        warm = env["load"]()
        a, b = _touch(cold), _touch(warm)
        for name in ("frame_contact_pts", "frame_vertex_indices", "frame_depths",
                     "frame_is_measured"):
            for x, y in zip(getattr(a, name), getattr(b, name)):
                np.testing.assert_array_equal(x, y)
                assert x.dtype == y.dtype
        assert warm.depth_field_provenance == cold.depth_field_provenance
        assert warm.block_order_ids == ["04"]

    def test_an_older_version_is_not_reused(self, env):
        self._setup(env)
        env["load"]()
        cache = _playback_cache_path(env["csv_path"])
        payload = dict(np.load(cache))
        payload["cache_schema_version"] = np.array(5, dtype=np.int64)
        np.savez_compressed(cache, **payload)
        assert tpd._load_playback_cache(env["csv_path"], env["ply_path"],
                                        env["blocks_dir"]) is None

    def test_a_cache_from_another_blocks_dir_is_not_reused(self, env, tmp_path):
        self._setup(env)
        env["load"]()
        assert tpd._load_playback_cache(env["csv_path"], env["ply_path"],
                                        tmp_path / "blocks_other") is None

    def test_a_cache_with_a_corrupt_payload_raises(self, env):
        self._setup(env)
        env["load"]()
        cache = _playback_cache_path(env["csv_path"])
        payload = dict(np.load(cache))
        payload["cp_depth"] = payload["cp_depth"][:-1]
        np.savez_compressed(cache, **payload)
        with pytest.raises(ValueError, match="cp_depth"):
            tpd._load_playback_cache(env["csv_path"], env["ply_path"], env["blocks_dir"])
