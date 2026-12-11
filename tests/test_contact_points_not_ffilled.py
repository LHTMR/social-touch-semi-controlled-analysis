"""``contact_points`` stays measured-only through preparation.

The per-frame contact-point list is present only on Kinect (~30 Hz) rows; the 1 kHz
rows between them must stay empty (docs/data-contracts/contact-depth-field.md).
Forward-filling it onto every 1 kHz row inflated the prepared CSV ~10-20x.
``led_on`` and ``contact_detected`` are still forward-filled inside a touch.
Synthetic frames only.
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

from analysis.pipeline.shared_constants import CONTACT_POINTS_COL  # noqa: E402
from analysis.touch_analytics.preparation.interpolation import (  # noqa: E402
    BINARY_FFILL,
    MEASURED_ONLY_COLUMNS,
    interpolate_touch_columns,
    prepare_touch_columns,
)

N = 7
KINECT = [0, 3, 6]
NAN = np.nan


def _sparse(values):
    out = [NAN] * N
    for row, value in zip(KINECT, values):
        out[row] = value
    return out


def _session() -> pd.DataFrame:
    """One touch at 1 kHz; Kinect columns set on rows 0, 3, 6 only (as read_csv gives them)."""
    data = {
        "block_order_id": ["02"] * N,
        "trial_id": [1] * N,
        "single_touch_id": [1] * N,
        "time": np.arange(N) * 0.001,
        "Nerve_spike": [0] * N,
        "Nerve_freq": [0.0] * N,
        "led_on": _sparse([1.0, 1.0, 0.0]),
        "contact_detected": _sparse([0.0, 1.0, 1.0]),
        CONTACT_POINTS_COL: _sparse(["[[1, 2.0]]", "[[3, 4.0]]", "[[5, 6.0]]"]),
        "contact_points_is_interpolated": [False] * N,
        "implausible_geometry": _sparse([0.0, 0.0, 0.0]),
    }
    for col in ("contact_depth", "contact_depth_along_normal", "contact_area",
                "contact_location_x", "contact_location_y", "contact_location_z"):
        data[col] = _sparse([1.0, 2.0, 4.0])
        data[f"{col}_1khz"] = _sparse([1.0, 2.0, 4.0])
    for sticker in ("blue", "green", "yellow"):
        for axis in "xyz":
            data[f"sticker_{sticker}_position_{axis}"] = _sparse([0.0, 30.0, 60.0])
    return pd.DataFrame(data)


def test_contact_points_is_not_a_fill_column():
    assert CONTACT_POINTS_COL not in BINARY_FFILL
    assert CONTACT_POINTS_COL in MEASURED_ONLY_COLUMNS


@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_contact_points_empty_rows_stay_empty_inside_touch(contact_from_1khz):
    df = _session()
    out = prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)
    cp = out[CONTACT_POINTS_COL]
    between = [i for i in range(N) if i not in KINECT]
    assert cp.iloc[between].isna().all()
    assert list(cp.iloc[KINECT]) == ["[[1, 2.0]]", "[[3, 4.0]]", "[[5, 6.0]]"]


@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_led_on_and_contact_detected_still_forward_filled(contact_from_1khz):
    out = prepare_touch_columns(_session(), contact_from_1khz=contact_from_1khz)
    np.testing.assert_array_equal(out["led_on"].to_numpy(), [1, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(out["contact_detected"].to_numpy(), [0, 0, 0, 1, 1, 1, 1])


def test_interpolate_touch_columns_leaves_contact_points_unchanged():
    df = _session()
    out = interpolate_touch_columns(df)
    pd.testing.assert_series_equal(out[CONTACT_POINTS_COL], df[CONTACT_POINTS_COL])
