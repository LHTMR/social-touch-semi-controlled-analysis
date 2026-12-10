"""LEGACY behaviour of the 2026-11-19 run for the single-touch table, kept ONLY as a test fixture (plan phase 3).

The 2026-11-19 table averaged depth and area over every 1 kHz row of a single touch, no-contact rows included. The builder no longer implements that
(config depth_area_mean_rows accepts contact_rows only); this module rebuilds those means from a session's series file so that the phase-1 equivalence of the
speeds, ids, counts and legacy validity with the frozen tables stays provable. Never import it from src/ or scripts/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.touch_analytics.single_touch import validity as VAL
from analysis.touch_analytics.single_touch.config import SingleTouchTableConfig
from analysis.touch_analytics.single_touch.session_io import KEY, read_csv, session_files



def legacy_all_rows_means(series_csv) -> pd.DataFrame:
    """touch_depth, touch_depth_along_normal, touch_area per single touch: plain means over every row of the series (the 2026-11-19 rule)."""
    s = read_csv(series_csv, usecols=[*KEY, "contact_depth", "contact_depth_along_normal", "contact_area"])
    s = s[s[KEY].notna().all(axis=1)]
    g = s.groupby(KEY)
    per = pd.DataFrame({"touch_depth": g.contact_depth.mean(), "touch_depth_along_normal": g.contact_depth_along_normal.mean(), "touch_area": g.contact_area.mean()}).reset_index()
    per[KEY] = per[KEY].astype(np.int64)
    return per


def legacy_table(cfg: SingleTouchTableConfig, data_root, built_all: pd.DataFrame) -> pd.DataFrame:
    """The built table (touch_table_all.csv) with the three legacy all-rows means and the legacy validity: what the 2026-11-19 builder would have written."""
    parts = []
    for neuron in sorted(built_all.neuron_id.unique()):
        files = session_files(cfg, data_root, neuron)
        mine = built_all[built_all.neuron_id == neuron].drop(columns=["touch_depth", "touch_depth_along_normal", "touch_area"])
        parts.append(mine.merge(legacy_all_rows_means(files.series), on=KEY, how="left", validate="one_to_one"))
    t = pd.concat(parts, ignore_index=True).sort_values(["neuron_id", "contact_type", "touch"], kind="stable").reset_index(drop=True)
    # the legacy expression: depth along the normal, area and velocity above 0, a missing number is not above 0 (production: validity.valid_single_touch)
    t["valid"] = (t.touch_depth_along_normal > 0) & (t.touch_area > 0) & (VAL.velocity_of(t) > 0)
    return t
