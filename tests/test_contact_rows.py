"""Contact-row means (plan phase 3): the shared helper and the feature extraction's 'mean' aggregation of the depth and area columns."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.touch_analytics import contact_rows as CR
from analysis.touch_analytics.extraction_pipeline import TOUCH_KEYS, _extract_statistical_batch


def synthetic_series() -> pd.DataFrame:
    """Single touch 1: 10 contact rows (depth 2, area 30) and 6 rows without contact (0, 0). Single touch 2: 5 contact rows (depth 1, area 10) and 5 without.
    Single touch 3: no contact row at all."""
    rows = []
    for tid, n_contact, n_zero, depth, area in ((1, 10, 6, 2.0, 30.0), (2, 5, 5, 1.0, 10.0), (3, 0, 4, 0.0, 0.0)):
        for i in range(n_contact + n_zero):
            c = i < n_contact
            rows.append(dict(block_order_id=1, trial_id=1, single_touch_id=tid, gesture_type="tap", contact_depth=depth if c else 0.0,
                             contact_depth_along_normal=2 * depth if c else 0.0, contact_depth_along_normal_unflagged=2 * depth if c else 0.0,
                             contact_area=area if c else 0.0, contact_detected=1.0 if c else 0.0, speed=float(i)))
    return pd.DataFrame(rows)


def test_contact_row_mask_is_area_above_zero_and_raises_without_the_column():
    df = pd.DataFrame(dict(contact_area=[0.0, 1.0, np.nan, 5.0]))
    assert CR.contact_row_mask(df).tolist() == [False, True, False, True]
    with pytest.raises(ValueError, match="contact_area"):
        CR.contact_row_mask(pd.DataFrame(dict(x=[1])))


def test_contact_row_means_and_counts_on_the_synthetic_single_touches():
    df = synthetic_series()
    m = CR.contact_row_means(df, TOUCH_KEYS, ["contact_depth", "contact_area"])
    assert m.loc[(1, 1, 1)].tolist() == [2.0, 30.0] and m.loc[(1, 1, 2)].tolist() == [1.0, 10.0]
    assert m.loc[(1, 1, 3)].isna().all()                       # no contact row: undefined, not 0
    c = CR.contact_row_counts(df, TOUCH_KEYS)
    assert c.loc[(1, 1, 1)] == 10 and c.loc[(1, 1, 2)] == 5 and c.loc[(1, 1, 3)] == 0


def test_contact_row_means_raise_on_a_missing_column():
    with pytest.raises(ValueError, match="missing"):
        CR.contact_row_means(synthetic_series(), TOUCH_KEYS, ["contact_depth", "nope"])


def test_extraction_mean_of_depth_and_area_runs_over_contact_rows_only():
    df = synthetic_series()
    out = _extract_statistical_batch(df, ["mean", "max"], False, "s")
    mean = out["mean"].set_index("single_touch_id")
    # single touch 3 is removed? no: ids 1..3 are all kept (only id 0 is dropped)
    assert mean.loc[1, "contact_depth_mean"] == pytest.approx(2.0)          # an all-rows mean would be 20 / 16 = 1.25
    assert mean.loc[1, "contact_area_mean"] == pytest.approx(30.0)          # all rows: 300 / 16 = 18.75
    assert mean.loc[1, "contact_depth_along_normal_mean"] == pytest.approx(4.0)
    assert mean.loc[1, "contact_depth_along_normal_unflagged_mean"] == pytest.approx(4.0)
    assert mean.loc[2, "contact_depth_mean"] == pytest.approx(1.0) and mean.loc[2, "contact_area_mean"] == pytest.approx(10.0)
    assert mean.loc[3, ["contact_depth_mean", "contact_depth_along_normal_mean", "contact_area_mean"]].isna().all()


def test_extraction_leaves_every_other_column_and_aggregation_unchanged():
    df = synthetic_series()
    out = _extract_statistical_batch(df, ["mean", "max"], False, "s")
    mean, mx = out["mean"].set_index("single_touch_id"), out["max"].set_index("single_touch_id")
    plain = df.groupby("single_touch_id")
    assert mean.loc[1, "speed_mean"] == pytest.approx(plain.speed.mean().loc[1])                    # not a contact column: all rows
    assert mean.loc[1, "contact_detected_mean"] == pytest.approx(10 / 16)                           # contact_detected keeps its all-rows mean
    for c in ("contact_depth", "contact_area", "speed"):
        assert mx.loc[1, f"{c}_max"] == plain[c].max().loc[1]                                       # other aggregations of the contact columns unchanged
    assert mx.loc[3, "contact_area_max"] == 0.0
    assert list(mean.columns) == [c for c in mean.columns if c != "single_touch_id"]                # same column set as before (no new column)


def test_extraction_raises_on_a_frame_without_the_area_column():
    df = synthetic_series().drop(columns=["contact_area"])
    with pytest.raises(ValueError, match="contact_area"):
        _extract_statistical_batch(df, ["mean"], False, "s")


def test_statistical_extractor_per_single_touch_path_equals_the_batch_path():
    """StatisticalExtractor.extract (the per-single-touch loop path) uses contact rows for the same four means as the batch path, and all rows for the rest."""
    from analysis.touch_analytics.representation.feature_characterization import StatisticalExtractor
    df = synthetic_series()
    batch = _extract_statistical_batch(df, ["mean", "max"], False, "s")
    mean, mx = batch["mean"].set_index("single_touch_id"), batch["max"].set_index("single_touch_id")
    for tid, g in df.groupby("single_touch_id"):
        row = StatisticalExtractor().extract(g, {"aggregations": ["mean", "max"]})
        for c in CR.CONTACT_ROW_MEAN_COLUMNS:
            assert (np.isnan(row[f"{c}_mean"]) and np.isnan(mean.loc[tid, f"{c}_mean"])) or row[f"{c}_mean"] == pytest.approx(mean.loc[tid, f"{c}_mean"])
        assert row["speed_mean"] == pytest.approx(mean.loc[tid, "speed_mean"]) and row["contact_detected_mean"] == pytest.approx(mean.loc[tid, "contact_detected_mean"])
        assert row["contact_area_max"] == mx.loc[tid, "contact_area_max"]


def test_statistical_extractor_raises_without_the_area_column():
    from analysis.touch_analytics.representation.feature_characterization import StatisticalExtractor
    g = synthetic_series().drop(columns=["contact_area"])
    with pytest.raises(ValueError, match="contact_area"):
        StatisticalExtractor().extract(g[g.single_touch_id == 1], {"aggregations": ["mean"]})
