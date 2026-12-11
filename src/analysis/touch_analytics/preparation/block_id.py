# preparation/block_id.py
"""
Block-ID synthesis and the per-block positional row key for semi-controlled
touch sessions.

Block-ID synthesis was extracted from extraction_pipeline._extract_session
(lines 183–190).
"""

from pathlib import Path
from typing import Union

import pandas as pd


def extract_block_id(df: pd.DataFrame) -> pd.Series:
    """
    Derive the ``block_order_id`` column when it is absent from *df*.

    If ``block_order_id`` is already present it is returned as-is.
    If ``source_block_file`` is present, extracts the integer from the
    ``_block-order-<N>_`` fragment of the filename.
    Otherwise returns a Series of ``None``.

    Parameters
    ----------
    df : pd.DataFrame
        Session touch DataFrame, as loaded from a session CSV.

    Returns
    -------
    pd.Series
        A Series aligned to *df* containing block-order IDs (strings or None).
    """
    if 'block_order_id' in df.columns:
        return df['block_order_id']
    if 'source_block_file' in df.columns:
        return (
            df['source_block_file'].astype(str)
            .str.extract(r'_block-order-(\d+)_', expand=False)
        )
    return pd.Series([None] * len(df), index=df.index)


def ensure_block_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of *df* with ``block_order_id`` guaranteed to exist.

    If the column is already present, the DataFrame is returned unchanged.
    Otherwise the column is synthesised via :func:`extract_block_id`.

    Parameters
    ----------
    df : pd.DataFrame
        Session touch DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``block_order_id`` column present.
    """
    if 'block_order_id' in df.columns:
        return df
    df = df.copy()
    df['block_order_id'] = extract_block_id(df)
    return df


#: Name of the per-block positional row key carried by the prepared CSV. It is
#: the ``row`` column of the interpolated contact depth field
#: (``<block>_contact_depth_field_interpolated_pca-xyz.parquet``): the 0-based
#: position of the row inside its block CSV. See
#: docs/data-contracts/contact-depth-field.md.
BLOCK_ROW_COL = 'block_row'


def add_block_row_column(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with the positional per-block row key ``block_row``.

    ``block_row = df.groupby('block_order_id', sort=False).cumcount()``: the
    position of each row inside its block. It must be computed on the aggregated
    session CSV **as read**, before any row is interpolated, filtered or dropped,
    because it is the join key to the interpolated contact depth field, whose
    ``row`` counts every row of the block CSV.

    The count is only a block-CSV row position if the aggregated CSV holds each
    block as one contiguous, complete run. What can be checked here is checked,
    and any violation raises:

    * ``block_order_id`` is present and non-null on every row;
    * each block appears as exactly one contiguous run of rows;
    * ``source_block_file`` is present and names exactly one file per block;
    * ``block_row`` is not already a column (it is never recomputed over a
      partial table).

    Raises
    ------
    ValueError
        On any of the violations above.
    """
    if BLOCK_ROW_COL in df.columns:
        raise ValueError(
            f"add_block_row_column: {BLOCK_ROW_COL!r} is already a column. It is "
            f"computed once, on the aggregated CSV as read; recomputing it on a "
            f"filtered table would silently shift the join key."
        )
    for col in ('block_order_id', 'source_block_file'):
        if col not in df.columns:
            raise ValueError(
                f"add_block_row_column: required column {col!r} is missing; columns "
                f"are {list(df.columns)}."
            )
    block_ids = df['block_order_id']
    if block_ids.isna().any():
        raise ValueError(
            f"add_block_row_column: block_order_id is null on "
            f"{int(block_ids.isna().sum())} row(s); every row of the aggregated CSV "
            f"belongs to one block."
        )
    n_runs = int((block_ids != block_ids.shift()).sum())
    n_blocks = int(block_ids.nunique())
    if n_runs != n_blocks:
        raise ValueError(
            f"add_block_row_column: {n_blocks} block(s) appear as {n_runs} runs of "
            f"rows. Each block must be one contiguous run, or the running count is "
            f"not a position in the block CSV."
        )
    files_per_block = df.groupby('block_order_id', sort=False)['source_block_file'].nunique(
        dropna=False
    )
    bad = files_per_block[files_per_block != 1]
    if len(bad):
        raise ValueError(
            f"add_block_row_column: block(s) {list(bad.index)} carry "
            f"{list(bad.values)} distinct source_block_file values; exactly one is "
            f"required per block."
        )
    df = df.copy()
    df[BLOCK_ROW_COL] = df.groupby('block_order_id', sort=False).cumcount().astype('int64')
    return df
