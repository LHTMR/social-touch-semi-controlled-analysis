"""Per-single-touch depth and area, the legacy validity rule, and the assembled single-touch table.

Ported from dn1_touch_depth.py (series mean per single touch, series against feature file), dn2_valid_groups.py (validity), dn3_perimeters.py and
x1c_touch_table.py (table layout). The depth and area means run over the CONTACT rows of the single touch only (contact_area > 0, plan phase 3; config
depth_area_mean_rows: contact_rows), the same rule as the feature extraction (analysis.touch_analytics.contact_rows); a single touch without any contact row
has no depth and no area (NaN). LEGACY behaviour kept until plan phase 4: a single touch is valid when depth along the normal, area and velocity are all above
0 (a missing number is not above 0, so it makes the single touch invalid).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.touch_analytics.contact_rows import contact_row_counts, contact_row_means
from analysis.touch_analytics.single_touch.config import DEPTH_AREA_RULES, VALIDITY_RULES, SingleTouchTableConfig
from analysis.touch_analytics.single_touch.session_io import KEY, SessionFiles, read_csv

SUMMARY_TOLERANCE = 1e-9   # series mean against the feature file's mean (dn1_touch_depth.py)
IDENTITY = ["touch_id", "neuron_id", "contact_type", "touch", *KEY]


def depth_area(files: SessionFiles, rule: str) -> pd.DataFrame:
    """touch_depth, touch_depth_along_normal, touch_area (means over the contact rows) and row / frame counts per single touch of one session (every touch of the series).

    n_contact_rows = rows with contact_area > 0; n_contact_frames = Kinect frames with depth along the normal > 0 (unchanged)."""
    if rule not in DEPTH_AREA_RULES:
        raise ValueError(f"depth_area_mean_rows {rule!r} is not implemented (known: {DEPTH_AREA_RULES})")
    series = read_csv(files.series, usecols=[*KEY, "frame_index", "implausible_geometry", "contact_depth", "contact_depth_along_normal", "contact_area"])
    q = series[series[KEY].notna().all(axis=1)].copy()
    q["kinect"] = q.frame_index.notna()
    q["flagged"] = (q.implausible_geometry == 1) & q.kinect
    q["contact_frame"] = q.kinect & (q.contact_depth_along_normal > 0)
    grouped = q.groupby(KEY)
    contact_means = contact_row_means(q, KEY, ["contact_depth", "contact_depth_along_normal", "contact_area"])
    per = pd.DataFrame({
        "touch_depth": contact_means.contact_depth,
        "touch_depth_along_normal": contact_means.contact_depth_along_normal,
        "touch_area": contact_means.contact_area,
        "n_contact_rows": contact_row_counts(q, KEY),
        "n_contact_frames": grouped.contact_frame.sum(),
        "n_flagged_frames": grouped.flagged.sum(),
    }).reset_index()
    per[KEY] = per[KEY].astype(np.int64)
    summary = read_csv(files.summary)
    summary[KEY] = summary[KEY].astype(np.int64)
    pairs = {"touch_depth": "contact_depth_mean", "touch_depth_along_normal": "contact_depth_along_normal_mean", "touch_area": "contact_area_mean"}
    joined = per.merge(summary[[*KEY, *pairs.values()]], on=KEY, how="outer", validate="one_to_one", indicator=True)
    if (joined._merge != "both").any():
        raise ValueError(f"{files.neuron}: touches in only one of series and summary:\n{joined[joined._merge != 'both']}")
    for ours, theirs in pairs.items():
        if (joined[ours].isna() != joined[theirs].isna()).any():
            raise ValueError(f"{files.neuron} {ours}: blank in one of the series contact-row mean and the feature file only (a summary written before the contact-row means were introduced must be rebuilt: run touch_extract_features again)")
        worst = float(np.nanmax(np.abs(joined[ours] - joined[theirs])))
        if worst > SUMMARY_TOLERANCE:
            raise ValueError(f"{files.neuron} {ours}: series contact-row mean and touch summary differ by {worst} (a summary written before the contact-row means were introduced must be rebuilt: run touch_extract_features again)")
    return per.astype({"n_contact_rows": np.int64, "n_contact_frames": np.int64, "n_flagged_frames": np.int64})


def velocity_of(table: pd.DataFrame) -> pd.Series:
    """Tap fall speed for taps, stroke contact speed for strokes."""
    if (table.loc[table.contact_type == "tap", "stroke_contact_speed"].notna().any()
            or table.loc[table.contact_type == "stroke", "tap_fall_speed"].notna().any()):
        raise ValueError("a single touch carries the velocity of the other contact type")
    return table.tap_fall_speed.where(table.contact_type == "tap", table.stroke_contact_speed)


def valid_legacy(table: pd.DataFrame, rule: str) -> pd.Series:
    if rule not in VALIDITY_RULES:
        raise ValueError(f"validity_rule {rule!r} is not implemented (known: {VALIDITY_RULES})")
    return (table.touch_depth_along_normal > 0) & (table.touch_area > 0) & (velocity_of(table) > 0)


def select_single_touches(cfg: SingleTouchTableConfig, touches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(single touches of the table, frozen-list rows of the built neurons).

    'touches' = tap / stroke summary rows. The frozen list of the 2026-11-19 run decides which of them are single touches of the table: the summary rows it does
    not hold must be exactly those listed in config excluded_single_touches (of the built neurons), and every frozen row must be a summary row with the same
    index and block / trial / single-touch ids. Any difference raises."""
    f = read_csv(cfg.frozen_touch_list.path)
    need = set(IDENTITY) | set(cfg.frozen_touch_list.carried_columns)
    if not need <= set(f.columns):
        raise ValueError(f"{cfg.frozen_touch_list.path} lacks columns {sorted(need - set(f.columns))}")
    built = set(touches.neuron_id.unique())
    f = f[f.neuron_id.isin(built)]
    if f.touch_id.duplicated().any():
        raise ValueError("frozen list holds a duplicate touch_id")
    only_summary = set(touches.touch_id) - set(f.touch_id)
    listed = {x.touch_id for x in cfg.excluded_single_touches if x.touch_id.split("_")[0] in built}
    if only_summary != listed:
        raise ValueError(f"summary rows missing from the frozen list {sorted(only_summary - listed)}; listed as excluded but present in the frozen list or not in the summaries {sorted(listed - only_summary)}")
    kept = touches[~touches.touch_id.isin(listed)].reset_index(drop=True)
    m = kept.merge(f[[*IDENTITY, *cfg.frozen_touch_list.carried_columns]], on="touch_id", how="outer", suffixes=("", "_frozen"), validate="one_to_one", indicator=True)
    if (m._merge != "both").any():
        raise ValueError(f"single touches in the frozen list but not in the summaries: {m[m._merge != 'both'].touch_id.tolist()[:10]}")
    for c in IDENTITY[1:]:
        if (m[c].astype(str) != m[c + "_frozen"].astype(str)).any():
            raise ValueError(f"frozen list and summaries disagree on {c}")
    return kept, f
