"""Loader of the per-touch table.

Built from the 1 kHz series ``<sid>_series_augmented.csv``
(``touch_compute_series``), read with ``usecols`` and reduced to one row per
touch ``(block_order_id, trial_id, single_touch_id)``.

Columns of the returned table (:data:`TOUCH_TABLE_COLUMNS`):

==============================  ======  ==========================================
``block_order_id``, ``trial_id``, ``single_touch_id``  --  touch key (int64)
``gesture``                     --      ``type_metadata``: tap / stroke
``gesture_type``                --      tap / stroke_proximal / stroke_distal /
                                        stroke_unknown, as labelled upstream from
                                        the contact path (the RF map stage relabels
                                        strokes from a hand-drawn axis; the two can
                                        differ)
``speed_instructed_cm_s``       cm/s    ``speed_metadata``
``contactor_instructed``        --      ``contact_area_metadata``
``force_instructed``            --      ``force_metadata``
``n_rows``, ``n_contact_rows``  rows    1 kHz samples; with ``contact_detected == 1``
``n_depth_rows``                rows    contact rows that carry a tracked depth
``duration_s``                  s       last minus first ``time`` of the touch
``contact_duration_s``          s       ``n_contact_rows`` / 1000
``has_contact``                 bool    ``n_contact_rows > 0``
``has_depth``                   bool    ``n_depth_rows > 0``
``hand_speed_mm_s_mean``        mm/s    mean ``hand_velocity_amplitude``, all rows
``hand_speed_mm_s_contact``     mm/s    same, contact rows only
``contact_depth_mm_contact``    mm      mean ``contact_depth`` over the depth rows
``contact_area_mm2_contact``    mm^2    mean ``contact_area`` over the depth rows
``iff_mean_hz``, ``iff_max_hz`` Hz      mean and max ``Nerve_freq``, all rows
``spike_count``                 count   sum of ``Nerve_spike``
==============================  ======  ==========================================

The tracker reports depth and area on most contact rows, not on all of them
(2 to 11 % of the contact rows of a session carry neither). A mean is taken over
the rows that exist: ``hand_speed_mm_s_contact`` is NaN exactly where
``has_contact`` is False, ``contact_depth_mm_contact`` and
``contact_area_mm2_contact`` are NaN exactly where ``has_depth`` is False, and
the flags say so. No other column may hold a NaN.

Speed is the tracked hand-marker speed, not the speed of the contact patch.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.pipeline.shared_constants import (
    NERVE_FREQ_COL,
    NERVE_SPIKE_COL,
    TOUCH_ID_COLS,
)

logger = logging.getLogger(__name__)

SAMPLING_RATE_HZ = 1000.0

GESTURES: tuple[str, ...] = ("tap", "stroke")
GESTURE_TYPE_LABELS: tuple[str, ...] = (
    "tap", "stroke_proximal", "stroke_distal", "stroke_unknown",
)
INSTRUCTED_SPEEDS_CM_S: tuple[float, ...] = (1.0, 3.0, 9.0, 18.0, 24.0)
INSTRUCTED_CONTACTORS: tuple[str, ...] = ("one finger tip", "two finger pads", "whole hand")
INSTRUCTED_FORCES: tuple[str, ...] = ("light", "moderate", "strong")

#: Columns read from the series CSV.
SERIES_COLUMNS: tuple[str, ...] = (
    "time", *TOUCH_ID_COLS, "type_metadata", "speed_metadata", "contact_area_metadata",
    "force_metadata", "gesture_type", "contact_detected", "contact_depth", "contact_area",
    "hand_velocity_amplitude", NERVE_FREQ_COL, NERVE_SPIKE_COL,
)

_LABEL_COLUMNS: dict[str, str] = {
    "type_metadata": "gesture",
    "gesture_type": "gesture_type",
    "speed_metadata": "speed_instructed_cm_s",
    "contact_area_metadata": "contactor_instructed",
    "force_metadata": "force_instructed",
}

TOUCH_TABLE_COLUMNS: tuple[str, ...] = (
    *TOUCH_ID_COLS, "gesture", "gesture_type", "speed_instructed_cm_s",
    "contactor_instructed", "force_instructed", "n_rows", "n_contact_rows", "n_depth_rows",
    "duration_s", "contact_duration_s", "has_contact", "has_depth", "hand_speed_mm_s_mean",
    "hand_speed_mm_s_contact",
    "contact_depth_mm_contact", "contact_area_mm2_contact", "iff_mean_hz", "iff_max_hz",
    "spike_count",
)

#: Column that may be NaN -> the flag that must be False exactly there.
_NAN_FLAG: dict[str, str] = {
    "hand_speed_mm_s_contact": "has_contact",
    "contact_depth_mm_contact": "has_depth",
    "contact_area_mm2_contact": "has_depth",
}

# A touch's rows are consecutive 1 kHz samples: its time span must equal
# (rows - 1) / 1000 to within this many seconds.
_TIME_SPAN_TOLERANCE_S = 2e-3


def _require_vocabulary(series: pd.Series, allowed: tuple, where: str) -> None:
    found = set(series.unique().tolist())
    unknown = sorted(found - set(allowed), key=str)
    if unknown:
        raise ValueError(f"{where}: unknown value(s) {unknown}; expected a subset of {allowed}.")


def _require_within(values: pd.Series, bounds: tuple[float, float], where: str) -> None:
    low, high = bounds
    if values.isna().any():
        raise ValueError(f"{where}: {int(values.isna().sum())} missing value(s).")
    if values.min() < low or values.max() > high:
        raise ValueError(
            f"{where}: spans [{values.min():.4g}, {values.max():.4g}], outside [{low}, {high}]."
        )


def load_touch_table(
    series_csv_path: Path,
    *,
    session_id: str,
    expected_n_touches: int,
    contact_depth_range_mm: tuple[float, float],
    contact_area_range_mm2: tuple[float, float],
    hand_speed_range_mm_s: tuple[float, float],
    iff_range_hz: tuple[float, float],
    touch_duration_range_s: tuple[float, float],
) -> pd.DataFrame:
    """Read the session's 1 kHz series and return one validated row per touch.

    Rows are ordered by touch key. The ``*_range_*`` arguments are inclusive
    unit checks applied to the 1 kHz samples (depth, area, speed, IFF) and to
    the per-touch duration.
    """
    series_csv_path = Path(series_csv_path)
    if not series_csv_path.is_file():
        raise FileNotFoundError(f"{session_id}: series CSV not found: {series_csv_path}")
    keys = list(TOUCH_ID_COLS)

    header = pd.read_csv(series_csv_path, nrows=0).columns
    missing = [c for c in SERIES_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{series_csv_path}: missing column(s) {missing}.")
    df = pd.read_csv(series_csv_path, usecols=list(SERIES_COLUMNS), low_memory=False)
    if len(df) == 0:
        raise ValueError(f"{series_csv_path}: no rows.")

    # -- sample-level validation -------------------------------------------
    for column in ("time", *keys, *_LABEL_COLUMNS, "contact_detected",
                   "hand_velocity_amplitude", NERVE_FREQ_COL, NERVE_SPIKE_COL):
        n_missing = int(df[column].isna().sum())
        if n_missing:
            raise ValueError(f"{series_csv_path}: column {column!r} has {n_missing} missing value(s).")
    for column in keys:
        if np.any(df[column].to_numpy() != np.round(df[column].to_numpy())):
            raise ValueError(f"{series_csv_path}: touch key column {column!r} is not integer-valued.")
        df[column] = df[column].astype(np.int64)
    _require_vocabulary(df["type_metadata"], GESTURES, f"{series_csv_path} type_metadata")
    _require_vocabulary(df["gesture_type"], GESTURE_TYPE_LABELS, f"{series_csv_path} gesture_type")
    _require_vocabulary(df["speed_metadata"], INSTRUCTED_SPEEDS_CM_S, f"{series_csv_path} speed_metadata")
    _require_vocabulary(
        df["contact_area_metadata"], INSTRUCTED_CONTACTORS, f"{series_csv_path} contact_area_metadata")
    _require_vocabulary(df["force_metadata"], INSTRUCTED_FORCES, f"{series_csv_path} force_metadata")
    _require_vocabulary(df["contact_detected"], (0, 1), f"{series_csv_path} contact_detected")
    _require_vocabulary(df[NERVE_SPIKE_COL], (0, 1), f"{series_csv_path} {NERVE_SPIKE_COL}")
    _require_within(df["hand_velocity_amplitude"], hand_speed_range_mm_s,
                    f"{series_csv_path} hand_velocity_amplitude (mm/s)")
    _require_within(df[NERVE_FREQ_COL], iff_range_hz, f"{series_csv_path} {NERVE_FREQ_COL} (Hz)")

    in_contact = df["contact_detected"] == 1
    contact_rows = df.loc[in_contact]
    if len(contact_rows) == 0:
        raise ValueError(f"{series_csv_path}: no row with contact_detected == 1.")
    has_depth = contact_rows["contact_depth"].notna()
    if (has_depth != contact_rows["contact_area"].notna()).any():
        raise ValueError(
            f"{series_csv_path}: contact_depth and contact_area are not missing on the same contact rows."
        )
    depth_rows = contact_rows.loc[has_depth]
    if len(depth_rows) == 0:
        raise ValueError(f"{series_csv_path}: no contact row carries a depth.")
    _require_within(depth_rows["contact_depth"], contact_depth_range_mm,
                    f"{series_csv_path} contact_depth on contact rows (mm)")
    _require_within(depth_rows["contact_area"], contact_area_range_mm2,
                    f"{series_csv_path} contact_area on contact rows (mm^2)")

    # -- one row per touch ---------------------------------------------------
    grouped = df.groupby(keys, sort=True)
    for column in _LABEL_COLUMNS:
        varying = int((grouped[column].nunique() > 1).sum())
        if varying:
            raise ValueError(
                f"{series_csv_path}: {column!r} changes inside {varying} touch(es); "
                f"instruction labels must be constant within a touch."
            )
    table = grouped.agg(
        **{new: (old, "first") for old, new in _LABEL_COLUMNS.items()},
        n_rows=("time", "size"),
        time_first=("time", "min"),
        time_last=("time", "max"),
        hand_speed_mm_s_mean=("hand_velocity_amplitude", "mean"),
        iff_mean_hz=(NERVE_FREQ_COL, "mean"),
        iff_max_hz=(NERVE_FREQ_COL, "max"),
        spike_count=(NERVE_SPIKE_COL, "sum"),
    )
    contact = contact_rows.groupby(keys, sort=True).agg(
        n_contact_rows=("time", "size"),
        hand_speed_mm_s_contact=("hand_velocity_amplitude", "mean"),
    )
    depth = depth_rows.groupby(keys, sort=True).agg(
        n_depth_rows=("time", "size"),
        contact_depth_mm_contact=("contact_depth", "mean"),
        contact_area_mm2_contact=("contact_area", "mean"),
    )
    table = table.join(contact, how="left", validate="one_to_one")
    table = table.join(depth, how="left", validate="one_to_one")
    # A touch absent from the contact (depth) rows has zero such rows: a count, not a guess.
    for count_column, flag in (("n_contact_rows", "has_contact"), ("n_depth_rows", "has_depth")):
        table[count_column] = table[count_column].fillna(0).astype(np.int64)
        table[flag] = table[count_column] > 0
    table["duration_s"] = table["time_last"] - table["time_first"]
    table["contact_duration_s"] = table["n_contact_rows"] / SAMPLING_RATE_HZ
    table["spike_count"] = table["spike_count"].astype(np.int64)
    table["n_rows"] = table["n_rows"].astype(np.int64)
    table["speed_instructed_cm_s"] = table["speed_instructed_cm_s"].astype(np.float64)

    # -- touch-level validation ----------------------------------------------
    if len(table) != expected_n_touches:
        raise ValueError(f"{series_csv_path}: {len(table)} touches, expected {expected_n_touches}.")
    expected_span = (table["n_rows"] - 1) / SAMPLING_RATE_HZ
    off = (table["duration_s"] - expected_span).abs() > _TIME_SPAN_TOLERANCE_S
    if off.any():
        raise ValueError(
            f"{series_csv_path}: {int(off.sum())} touch(es) whose time span is not "
            f"(rows - 1) / {SAMPLING_RATE_HZ:g} s; the series is not contiguous 1 kHz "
            f"within a touch (first: {table.index[off][0]})."
        )
    _require_within(table["duration_s"], touch_duration_range_s, f"{series_csv_path} touch duration (s)")
    stroke_labels = table.loc[table["gesture"] == "stroke", "gesture_type"]
    tap_labels = table.loc[table["gesture"] == "tap", "gesture_type"]
    if (stroke_labels == "tap").any() or (tap_labels != "tap").any():
        raise ValueError(f"{series_csv_path}: gesture_type contradicts type_metadata for some touches.")

    table = table.reset_index()[list(TOUCH_TABLE_COLUMNS)]
    for column, flag in _NAN_FLAG.items():
        if (table[column].isna() != ~table[flag]).any():
            raise ValueError(f"{series_csv_path}: {column!r} is not missing exactly where {flag!r} is False.")
    other = table.drop(columns=list(_NAN_FLAG))
    if other.isna().any().any():
        raise ValueError(
            f"{series_csv_path}: missing values in {other.columns[other.isna().any()].tolist()}."
        )
    logger.info(
        "[RF drivers] %s: %d touches (%d taps, %d strokes, %d without a contact row, %d without a depth) from %d samples.",
        session_id, len(table), int((table["gesture"] == "tap").sum()),
        int((table["gesture"] == "stroke").sum()), int((~table["has_contact"]).sum()),
        int((~table["has_depth"]).sum()), len(df),
    )
    return table
