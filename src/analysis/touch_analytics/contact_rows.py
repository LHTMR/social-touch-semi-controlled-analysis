# contact_rows.py
"""
The one definition of a contact row and of the per-single-touch means taken over contact rows only.

A contact row is a series row with ``contact_area > 0``. The rows of a single touch also hold rows without contact
(the hand has not arrived yet or has left, ``contact_area`` and ``contact_depth`` are 0 there); averaging them in
biases depth and area towards zero (taps 2-7 % low). The depth and area means of a single touch therefore run over its
contact rows only. A single touch without any contact row has no depth and no area: its means are NaN (never 0).

Used by the feature extraction (the ``mean`` aggregation of the columns below) and by the single-touch table, so both
give the same number for the same single touch.
"""

from typing import Sequence

import numpy as np
import pandas as pd

CONTACT_AREA_COLUMN = 'contact_area'

# Columns whose per-single-touch ``mean`` is taken over contact rows only. Every other aggregation (median, std, min,
# max, ...) and every other column (contact_location_*, contact_detected, ...) is unchanged.
CONTACT_ROW_MEAN_COLUMNS = (
    'contact_depth',
    'contact_depth_along_normal',
    'contact_depth_along_normal_unflagged',
    'contact_area',
)


def contact_row_mask(df: pd.DataFrame) -> pd.Series:
    """True on contact rows (``contact_area > 0``; a missing area is no contact row). Raises when the area column is absent."""
    if CONTACT_AREA_COLUMN not in df.columns:
        raise ValueError(f"contact rows need the column {CONTACT_AREA_COLUMN!r}; got {sorted(df.columns)}")
    return df[CONTACT_AREA_COLUMN] > 0


def contact_row_means(df: pd.DataFrame, keys: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
    """Mean of ``columns`` over the contact rows of every single touch (group of ``keys``), one row per single touch of ``df``.

    A single touch with no contact row gets NaN. A column that is NaN on every contact row of a single touch also gives NaN.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"contact-row means: columns missing from the frame: {missing}")
    every = df.groupby(list(keys), sort=False).size().index
    contact = df[contact_row_mask(df)]
    means = contact.groupby(list(keys), sort=False)[list(columns)].mean()
    return means.reindex(every)


def contact_row_counts(df: pd.DataFrame, keys: Sequence[str]) -> pd.Series:
    """Number of contact rows of every single touch (0 when there is none), one entry per single touch of ``df``."""
    flag = contact_row_mask(df).astype(np.int64)
    return flag.groupby([df[k] for k in keys], sort=False).sum()
