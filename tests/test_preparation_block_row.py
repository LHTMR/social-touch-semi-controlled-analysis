"""Preparation carries the positional join key ``block_row`` and a string block id.

``block_row`` is the interpolated depth field's ``row``: the position of a row
inside its block CSV, ``groupby("block_order_id", sort=False).cumcount()`` on the
aggregated session CSV **before** any row is dropped. Preparation drops every
``single_touch_id == 0`` row, so a key computed after that would be shifted.
``block_order_id`` is a zero-padded label and must survive as ``"04"``.
Synthetic CSVs in ``tmp_path`` only.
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

from analysis.pipeline.output_dirs import TOUCH_PREPARE_SESSIONS, analysed_dir  # noqa: E402
from analysis.touch_analytics.preparation.block_id import (  # noqa: E402
    BLOCK_ROW_COL,
    add_block_row_column,
)
from analysis.touch_analytics.preparation.loader import load_session_csv  # noqa: E402
from analysis.touch_analytics.preparation_pipeline import _prepare_session  # noqa: E402

SESSION = "2022-06-15_ST14-02"


def _file(block_id: str) -> str:
    return f"{SESSION}_semicontrolled_block-order-{block_id}_merged_data_pca-xyz.csv"


def _aggregated(n_per_block: int = 10) -> pd.DataFrame:
    """Two blocks, ``"02"`` then ``"04"``, one tap touch in each, on rows 3-6."""
    parts = []
    for block_id in ("02", "04"):
        touch = np.zeros(n_per_block, dtype=int)
        touch[3:7] = 1
        parts.append(pd.DataFrame({
            "block_order_id": [block_id] * n_per_block,
            "source_block_file": [_file(block_id)] * n_per_block,
            "trial_id": np.where(touch > 0, 1, 0),
            "single_touch_id": touch,
            "type_metadata": ["tap"] * n_per_block,
            "time": np.arange(n_per_block) * 0.001,
            "time_nerve": np.arange(n_per_block) * 0.001,
            "contact_depth": np.where(touch > 0, 1.0, 0.0),
            "contact_depth_along_normal": np.where(touch > 0, 3.0, 0.0),
            "implausible_geometry": np.zeros(n_per_block),
            "contact_points": ["[]"] * n_per_block,
            "contact_points_is_interpolated": [False] * n_per_block,
            "frame_index": np.arange(n_per_block),
            "Nerve_spike": np.zeros(n_per_block, dtype=int),
            "Nerve_freq": np.zeros(n_per_block),
        }))
    return pd.concat(parts, ignore_index=True)


class TestAddBlockRowColumn:
    def test_counts_rows_inside_each_block(self):
        out = add_block_row_column(_aggregated())
        np.testing.assert_array_equal(out[BLOCK_ROW_COL], list(range(10)) * 2)
        assert out[BLOCK_ROW_COL].dtype == np.int64

    def test_null_block_id_raises(self):
        df = _aggregated()
        df.loc[4, "block_order_id"] = None
        with pytest.raises(ValueError, match="null"):
            add_block_row_column(df)

    def test_non_contiguous_block_raises(self):
        df = _aggregated()
        df = pd.concat([df.iloc[:5], df.iloc[10:], df.iloc[5:10]], ignore_index=True)
        with pytest.raises(ValueError, match="contiguous"):
            add_block_row_column(df)

    def test_two_files_in_one_block_raise(self):
        df = _aggregated()
        df.loc[2, "source_block_file"] = _file("09")
        with pytest.raises(ValueError, match="source_block_file"):
            add_block_row_column(df)

    def test_missing_source_block_file_raises(self):
        with pytest.raises(ValueError, match="source_block_file"):
            add_block_row_column(_aggregated().drop(columns=["source_block_file"]))

    def test_existing_key_is_never_recomputed(self):
        with pytest.raises(ValueError, match="already a column"):
            add_block_row_column(add_block_row_column(_aggregated()))


def test_loader_keeps_the_zero_padded_block_id(tmp_path):
    path = tmp_path / "agg.csv"
    _aggregated().to_csv(path, index=False)
    df = load_session_csv(path)
    assert sorted(df["block_order_id"].unique()) == ["02", "04"]


def test_loader_reads_sparse_metadata_labels_as_text(tmp_path):
    # Labels only after a long empty stretch: inferred, the first parser chunk
    # is typed float and pandas raises a DtypeWarning (seen on ST16-02).
    import warnings

    n = 300_000
    labels = {
        "type_metadata": "tap",
        "contact_area_metadata": "whole hand",
        "force_metadata": "light",
    }
    df = pd.DataFrame({"block_order_id": ["01"] * n, "x": np.arange(n, dtype=float)})
    for col, label in labels.items():
        values = np.full(n, np.nan, dtype=object)
        values[n - 100::33] = label
        df[col] = values
    path = tmp_path / "sparse.csv"
    df.to_csv(path, index=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.DtypeWarning)
        loaded = load_session_csv(path)

    for col, label in labels.items():
        present = loaded[col].dropna()
        assert len(present) == len(range(n - 100, n, 33))
        assert set(present) == {label}
        assert all(isinstance(v, str) for v in present)
        assert loaded[col].isna().sum() == n - len(present)


def test_prepared_csv_carries_the_key_computed_before_filtering(tmp_path):
    agg = tmp_path / "3_merged" / SESSION / f"{SESSION}_semicontrolled_aggregated_session.csv"
    agg.parent.mkdir(parents=True)
    _aggregated().to_csv(agg, index=False)

    out_dir = analysed_dir(tmp_path, TOUCH_PREPARE_SESSIONS)
    out_dir.mkdir(parents=True)
    output_path, _ = _prepare_session(
        agg, out_dir, force=True, cached_counts={}, contact_from_1khz=False,
    )

    prepared = pd.read_csv(output_path, dtype={"block_order_id": str})
    # Only the touch rows 3-6 of each block survive, still keyed by their
    # position in the block CSV, not by their position after filtering.
    assert list(prepared["block_order_id"]) == ["02"] * 4 + ["04"] * 4
    np.testing.assert_array_equal(prepared[BLOCK_ROW_COL], [3, 4, 5, 6] * 2)
    assert "source_block_file" in prepared.columns
