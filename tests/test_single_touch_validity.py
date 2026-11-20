"""The one validity function of the single-touch table (plan phase 4): depth > 0, area > 0, velocity > 0, with a named reason for every invalid single touch."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from analysis.touch_analytics.single_touch import validity as VAL

NAN = np.nan


def row(i, contact="tap", n=3, depth=1.0, area=5.0, vel=1.0) -> dict:
    return dict(touch_id=f"ST00-01_{contact}_{i}", neuron_id="ST00-01", contact_type=contact, touch=i, block_order_id=1, trial_id=1, single_touch_id=i + 1,
                n_contact_rows=n, touch_depth_along_normal=depth, touch_area=area,
                tap_fall_speed=vel if contact == "tap" else NAN, stroke_contact_speed=vel if contact == "stroke" else NAN)


def table(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_truth_table_over_every_combination_of_depth_area_velocity_and_contact_type():
    rows = []
    for i, (contact, depth, area, vel) in enumerate(itertools.product(("tap", "stroke"), (1.0, 0.0, -1.0, NAN), (5.0, 0.0, -2.0, NAN), (1.0, 0.0, -1.0, NAN))):
        rows.append(row(i, contact, 3, depth, area, vel))
    t = table(*rows)
    expected = (t.touch_depth_along_normal.fillna(-1) > 0) & (t.touch_area.fillna(-1) > 0) & (t.tap_fall_speed.fillna(t.stroke_contact_speed).fillna(-1) > 0)
    got = VAL.valid_single_touch(t)
    assert got.tolist() == expected.tolist()
    assert int(got.sum()) == 2 and len(t) == 2 * 4 * 4 * 4                      # one valid combination per contact type
    assert len(VAL.invalid_single_touches(t)) == len(t) - 2


def test_a_single_touch_without_contact_rows_is_invalid_with_that_reason_even_with_a_velocity():
    t = table(row(0, n=0, depth=NAN, area=NAN, vel=5.0))
    assert VAL.valid_single_touch(t).tolist() == [False]
    inv = VAL.invalid_single_touches(t)
    assert inv.reason.tolist() == ["no_contact_rows"] and inv.all_reasons.tolist() == ["no_contact_rows"]


def test_every_reason_is_named_and_the_first_applicable_one_is_the_reason():
    t = table(row(0, n=0, depth=NAN, area=NAN, vel=NAN),            # no contact rows and no velocity
              row(1, depth=NAN), row(2, depth=0.0), row(3, depth=-0.5),
              row(4, area=NAN), row(5, area=0.0),
              row(6, vel=NAN), row(7, "stroke", vel=NAN), row(8, vel=0.0), row(9, "stroke", vel=-3.0),
              row(10, depth=0.0, vel=NAN),                            # two reasons
              row(11))                                                # valid
    inv = VAL.invalid_single_touches(t).set_index("touch_id")
    want = {0: "no_contact_rows", 1: "depth_missing", 2: "depth_not_positive", 3: "depth_not_positive", 4: "area_missing", 5: "area_not_positive",
            6: "velocity_missing", 7: "velocity_missing", 8: "velocity_not_positive", 9: "velocity_not_positive", 10: "depth_not_positive"}
    got = {int(k.rsplit("_", 1)[1]): v for k, v in inv.reason.items()}
    assert got == want and "ST00-01_tap_11" not in inv.index
    assert inv.loc["ST00-01_tap_0", "all_reasons"] == "no_contact_rows;velocity_missing"
    assert inv.loc["ST00-01_tap_10", "all_reasons"] == "depth_not_positive;velocity_missing"
    assert set(want.values()) <= set(VAL.INVALID_REASONS)
    assert list(inv.reset_index().columns) == VAL.LIST_COLUMNS
    assert inv.loc["ST00-01_stroke_9", "velocity"] == -3.0 and np.isnan(inv.loc["ST00-01_tap_6", "velocity"])


def test_count_by_reason_lists_every_reason_for_both_contact_types():
    t = table(row(0, n=0, depth=NAN, area=NAN, vel=NAN), row(1, "stroke", vel=NAN), row(2, "stroke", vel=NAN), row(3, depth=-1.0), row(4))
    c = VAL.count_by_reason(VAL.invalid_single_touches(t))
    assert set(c) == {"tap", "stroke"} and all(set(v) == set(VAL.INVALID_REASONS) for v in c.values())
    assert c["tap"]["no_contact_rows"] == 1 and c["tap"]["depth_not_positive"] == 1 and c["stroke"]["velocity_missing"] == 2
    assert sum(sum(v.values()) for v in c.values()) == 4


def test_inconsistent_tables_raise():
    with pytest.raises(ValueError, match="without contact rows has a depth or area"):
        VAL.valid_single_touch(table(row(0, n=0, depth=2.0, area=NAN)))
    with pytest.raises(ValueError, match="other contact type"):
        VAL.valid_single_touch(table(dict(row(0), stroke_contact_speed=3.0)))
    with pytest.raises(ValueError, match="duplicate"):
        VAL.valid_single_touch(table(row(0), row(0)))
    with pytest.raises(ValueError, match="columns missing"):
        VAL.valid_single_touch(table(row(0)).drop(columns=["n_contact_rows"]))
    with pytest.raises(ValueError, match="unknown contact types"):
        VAL.valid_single_touch(table(dict(row(0), contact_type="swipe")))
    with pytest.raises(ValueError, match="n_contact_rows"):
        VAL.valid_single_touch(table(dict(row(0), n_contact_rows=NAN)))
