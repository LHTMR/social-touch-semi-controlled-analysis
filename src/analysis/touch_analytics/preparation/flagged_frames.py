# preparation/flagged_frames.py
"""
The rows of a session that depend on a flagged Kinect frame.

The depth-along-normal producer sets ``implausible_geometry`` to 0 or 1 on every
Kinect row and leaves it empty on the 1 kHz rows between. A filled 1 kHz row lies on
the straight line between the Kinect rows either side of it, so its value depends on
both. This module holds the one definition of the rule; it knows no contact column.
"""

import pandas as pd

IMPLAUSIBLE_GEOMETRY_COL = 'implausible_geometry'

_BLOCK_COL = 'block_order_id'
_TIME_COL = 'time'


def _raise_on_unusable_rows(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` unless flags are valid and rows run in time order per block."""
    missing = [c for c in (IMPLAUSIBLE_GEOMETRY_COL, _BLOCK_COL, _TIME_COL) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Session is missing column(s) {missing}, needed to find the rows that depend "
            f"on a flagged frame. Re-run the upstream postprocessing that writes them."
        )
    flag = df[IMPLAUSIBLE_GEOMETRY_COL]
    invalid = flag[flag.notna() & ~flag.isin((0, 1))]
    if len(invalid):
        raise ValueError(
            f"{IMPLAUSIBLE_GEOMETRY_COL} holds {invalid.unique().tolist()[:10]} on "
            f"{len(invalid)} row(s); allowed: 0, 1 or empty."
        )
    n_null_blocks = int(df[_BLOCK_COL].isna().sum())
    if n_null_blocks:
        raise ValueError(f"{_BLOCK_COL} is null on {n_null_blocks} row(s).")
    time = df[_TIME_COL]
    n_out_of_order = int((time.groupby(df[_BLOCK_COL], sort=False).diff() <= 0).sum())
    n_null_times = int(time.isna().sum())
    if n_out_of_order or n_null_times:
        raise ValueError(
            f"{_TIME_COL} must increase row by row inside a block, or the Kinect rows either "
            f"side of a row are not its neighbours: {n_out_of_order} row(s) out of order, "
            f"{n_null_times} null."
        )


def rows_excluded_with_flagged_frames(df: pd.DataFrame) -> pd.Series:
    """Return a bool Series, True on each row excluded with flagged frames.

    A row is excluded if it is a flagged Kinect row, or if it lies between two Kinect
    rows of its own block and at least one of them is flagged. Rows are only ever
    compared within one ``block_order_id``. The mask says nothing about whether a row
    holds a number; a row with no Kinect row on one side answers from the other side.

    Raises
    ------
    ValueError
        If ``implausible_geometry``, ``block_order_id`` or ``time`` is missing, if a
        flag is other than 0, 1 or empty, if a block id is null, or if ``time`` does
        not increase inside a block.
    """
    _raise_on_unusable_rows(df)
    flags_in_block = df[IMPLAUSIBLE_GEOMETRY_COL].groupby(df[_BLOCK_COL], sort=False)
    # A Kinect row's nearest flag on both sides is its own.
    return flags_in_block.ffill().eq(1) | flags_in_block.bfill().eq(1)
