"""The strict streaming reader of the interpolated contact depth fields.

Pins the contract mirrored from the producer (schema name and version, exact
columns and dtypes, required metadata and its values), the row-group skipping that
keeps a 100-150 M-row block out of memory, and the ``(block_order_id, row)`` join
of the session table. Synthetic parquets only, several row groups each.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.receptive_field_mapping.data import contact_depth_field_interpolated_io as io  # noqa: E402
from analysis.receptive_field_mapping.data.contact_depth_field_interpolated_io import (  # noqa: E402
    BLOCK_COLUMN_DTYPES,
    InterpolatedDepthFieldError,
    interpolated_depth_field_path_for_csv,
    iter_block_row_groups,
    read_block_metadata,
    read_block_rows,
    read_session_metadata,
    read_session_rows,
)

from interpolated_depth_field_fixtures import (  # noqa: E402
    BLOCK_CSV,
    BLOCK_PARQUET,
    block_metadata,
    entries,
    session_metadata,
    write_block_parquet,
    write_session_parquet,
)

ALL = list(BLOCK_COLUMN_DTYPES)


def _block(tmp_path: Path, **kwargs) -> Path:
    # Rows 0..29, one entry each, plus a measured duplicate on row 10; groups of 4.
    rows = list(range(30)) + [10]
    vids = [r % 40 for r in range(30)] + [11]
    order = np.argsort(rows, kind="stable")
    cols = entries(np.array(rows)[order], np.array(vids)[order],
                   depths=-np.arange(31, dtype=float)[order])
    return write_block_parquet(tmp_path / BLOCK_PARQUET, cols,
                               row_group_size=kwargs.pop("row_group_size", 4), **kwargs)


class TestPathRule:
    def test_marker_substitution(self, tmp_path):
        assert interpolated_depth_field_path_for_csv(tmp_path / BLOCK_CSV) == (
            tmp_path / BLOCK_PARQUET
        )

    def test_no_marker_raises(self, tmp_path):
        with pytest.raises(ValueError, match="_merged_data"):
            interpolated_depth_field_path_for_csv(tmp_path / "block.csv")

    def test_not_a_csv_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not a .csv"):
            interpolated_depth_field_path_for_csv(tmp_path / "x_merged_data.parquet")


class TestBlockMetadata:
    def test_valid_metadata_reads_without_rows(self, tmp_path):
        meta = read_block_metadata(_block(tmp_path))
        assert meta["coordinate_space"] == "rf_centered"
        assert meta["schema_version"] == "4"

    @pytest.mark.parametrize("space", ["rf_centered", "pca_calibrated"])
    def test_both_documented_spaces_are_accepted(self, tmp_path, space):
        path = _block(tmp_path, metadata=block_metadata(coordinate_space=space))
        assert read_block_metadata(path)["coordinate_space"] == space

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("schema", "contact_depth_field", "schema"),
            ("schema_version", "1", "refusing to decode"),
            ("schema_version", "2", "outdated.*Recompute"),
            ("schema_version", "3", "outdated.*Recompute"),
            ("units", "m", "units"),
            ("sign_convention", "positive_is_penetrating", "sign_convention"),
            ("coordinate_space", "kinect_space_1", "coordinate_space"),
            ("contact_mode", "auto", "contact_mode"),
            ("gap_counts", json.dumps({"onset": 1.5}), "gap_counts"),
            ("reference_ply_vertex_count", "0", "reference_ply_vertex_count"),
        ],
    )
    def test_unknown_values_raise(self, tmp_path, key, value, match):
        path = _block(tmp_path, metadata=block_metadata(**{key: value}))
        with pytest.raises(InterpolatedDepthFieldError, match=match):
            read_block_metadata(path)

    @pytest.mark.parametrize("key", ["merged_csv", "gap_counts", "reference_ply_vertex_count",
                                     "source_commit", "pipeline_stage"])
    def test_missing_key_raises(self, tmp_path, key):
        meta = block_metadata()
        del meta[key]
        with pytest.raises(InterpolatedDepthFieldError, match="metadata lacks"):
            read_block_metadata(_block(tmp_path, metadata=meta))

    def test_missing_file_is_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_block_metadata(tmp_path / BLOCK_PARQUET)


class TestBlockSchema:
    def test_reordered_columns_raise(self, tmp_path):
        fields = list(io.BLOCK_ARROW_SCHEMA)
        schema = pa.schema([fields[0], fields[2]] + [fields[1]] + fields[3:])
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0], [1]), schema=schema)
        with pytest.raises(InterpolatedDepthFieldError, match="not exactly"):
            read_block_rows(path, [0], ALL)

    def test_widened_dtype_raises(self, tmp_path):
        schema = io.BLOCK_ARROW_SCHEMA.set(6, pa.field("vertex_id", pa.int64()))
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0], [1]), schema=schema)
        with pytest.raises(InterpolatedDepthFieldError, match="not exactly"):
            next(iter_block_row_groups(path, ["row", "vertex_id"]))

    def test_non_finite_depth_raises(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET,
                                   entries([0, 1], [1, 2], depths=[-1.0, np.nan]))
        with pytest.raises(InterpolatedDepthFieldError, match="non-finite"):
            read_block_rows(path, [0, 1], ALL)

    def test_vertex_id_outside_the_reference_forearm_raises(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0], [40]))
        with pytest.raises(InterpolatedDepthFieldError, match="reference forearm has 40"):
            read_block_rows(path, [0], ["row", "vertex_id"])

    def test_negative_touch_id_raises(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0], [1], touch_ids=[-1]))
        with pytest.raises(InterpolatedDepthFieldError, match="negative touch_id"):
            read_block_rows(path, [0], ["row", "touch_id"])

    def test_edge_projected_flag_is_read_as_bool(self, tmp_path):
        path = write_block_parquet(
            tmp_path / BLOCK_PARQUET, entries([0, 1], [1, 2], edge_projected=[False, True])
        )
        data, _ = read_block_rows(path, [0, 1], ["row", "is_edge_projected"])
        assert data["is_edge_projected"].dtype == bool
        assert data["is_edge_projected"].tolist() == [False, True]

    def test_table_without_is_edge_projected_raises(self, tmp_path):
        schema = pa.schema(list(io.BLOCK_ARROW_SCHEMA)[:-1])
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0], [1]), schema=schema)
        with pytest.raises(InterpolatedDepthFieldError, match="not exactly"):
            read_block_rows(path, [0], ["row", "vertex_id"])

    def test_unsorted_rows_across_groups_raise_from_statistics(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET,
                                   entries([5, 6, 1, 2], [1, 1, 1, 1]), row_group_size=2)
        with pytest.raises(InterpolatedDepthFieldError, match="sorted"):
            read_block_rows(path, [1], ALL)

    def test_missing_statistics_raise(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([0, 1], [1, 2]),
                                   write_statistics=False)
        with pytest.raises(InterpolatedDepthFieldError, match="statistics"):
            read_block_rows(path, [0], ALL)

    def test_unknown_column_request_raises(self, tmp_path):
        with pytest.raises(ValueError, match="including 'row'"):
            read_block_rows(_block(tmp_path), [0], ["vertex_id"])


class TestReadBlockRows:
    def test_returns_exactly_the_requested_rows_in_file_order(self, tmp_path):
        got, meta = read_block_rows(_block(tmp_path), [3, 10, 29], ALL)
        np.testing.assert_array_equal(got["row"], [3, 10, 10, 29])
        # The measured duplicate on row 10 is carried, in file order.
        np.testing.assert_array_equal(got["vertex_id"], [3, 10, 11, 29])
        assert got["vertex_id"].dtype == np.int32
        assert got["signed_depth_mm"].dtype == np.float64
        assert got["is_measured"].dtype == bool
        assert meta["schema"] == "contact_depth_field_interpolated"

    def test_only_intersecting_row_groups_are_read(self, tmp_path, monkeypatch):
        path = _block(tmp_path)  # groups of 4 rows: [0-3] [4-7] [8-10] ...
        read_groups: list[int] = []
        original = pq.ParquetFile.read_row_group

        def spy(self, i, *args, **kwargs):
            read_groups.append(i)
            return original(self, i, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
        got, _ = read_block_rows(path, [5, 6], ["row", "vertex_id"])
        np.testing.assert_array_equal(got["row"], [5, 6])
        assert read_groups == [1]
        assert pq.ParquetFile(path).metadata.num_row_groups == 8

    def test_rows_without_entries_come_back_empty(self, tmp_path):
        path = write_block_parquet(tmp_path / BLOCK_PARQUET, entries([2, 9], [1, 2]))
        got, _ = read_block_rows(path, [3, 4, 5], ALL)
        assert all(len(v) == 0 for v in got.values())
        assert got["vertex_id"].dtype == np.int32

    def test_requested_rows_must_be_strictly_increasing(self, tmp_path):
        with pytest.raises(ValueError, match="strictly increasing"):
            read_block_rows(_block(tmp_path), [4, 3], ALL)

    def test_iter_block_row_groups_streams_every_group(self, tmp_path):
        groups = list(iter_block_row_groups(_block(tmp_path), ["row", "is_measured"]))
        assert len(groups) == 8
        assert sum(len(g["row"]) for g in groups) == 31


class TestSessionTable:
    def _session(self, tmp_path, **kwargs):
        blocks = {
            "02": entries([0, 1, 1, 5], [1, 2, 3, 4]),
            "04": entries([0, 1, 7], [10, 11, 12], measured=[True, False, True]),
        }
        return write_session_parquet(tmp_path / "session.parquet", blocks,
                                     row_group_size=kwargs.pop("row_group_size", 2), **kwargs)

    def test_join_on_block_order_id_and_row(self, tmp_path):
        got, meta = read_session_rows(self._session(tmp_path), "04", [1, 7],
                                      ["row", "vertex_id", "is_measured", "block_order_id"])
        np.testing.assert_array_equal(got["row"], [1, 7])
        np.testing.assert_array_equal(got["vertex_id"], [11, 12])
        np.testing.assert_array_equal(got["is_measured"], [False, True])
        assert list(got["block_order_id"]) == ["04", "04"]
        assert meta["schema"] == "contact_depth_field_interpolated_session"

    def test_row_restarts_per_block(self, tmp_path):
        got, _ = read_session_rows(self._session(tmp_path), "02", [1], ["row", "vertex_id"])
        np.testing.assert_array_equal(got["vertex_id"], [2, 3])

    def test_block_order_id_must_be_a_string(self, tmp_path):
        with pytest.raises(TypeError, match="'04'"):
            read_session_rows(self._session(tmp_path), 4, [1], ["row"])

    def test_unlisted_block_raises(self, tmp_path):
        with pytest.raises(InterpolatedDepthFieldError, match="not listed"):
            read_session_rows(self._session(tmp_path), "4", [1], ["row"])

    def test_wrong_session_schema_version_raises(self, tmp_path):
        path = self._session(tmp_path, metadata=session_metadata(["02", "04"], schema_version="4"))
        with pytest.raises(InterpolatedDepthFieldError, match="refusing to decode"):
            read_session_metadata(path)

    @pytest.mark.parametrize("version", ["1", "2"])
    def test_outdated_session_schema_version_asks_for_a_recompute(self, tmp_path, version):
        path = self._session(tmp_path, metadata=session_metadata(["02", "04"], schema_version=version))
        with pytest.raises(InterpolatedDepthFieldError, match="outdated.*Recompute"):
            read_session_metadata(path)

    def test_block_table_is_not_a_session_table(self, tmp_path):
        with pytest.raises(InterpolatedDepthFieldError, match="metadata lacks|schema"):
            read_session_metadata(_block(tmp_path))
