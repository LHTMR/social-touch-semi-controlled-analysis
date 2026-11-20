"""The one definition of a valid single touch, and the list of the invalid ones with the reason of each (plan phase 4).

A single touch is valid when its depth (along the skin normal) is above 0, its contact area is above 0 and its velocity is above 0; the velocity is the tap fall
speed for a tap and the stroke contact speed for a stroke. Depth and area are means over the contact rows of the single touch (analysis.touch_analytics.contact_rows),
so a single touch without any contact row has neither (NaN) and is invalid with the reason no_contact_rows.

Nothing is guessed: a single touch is invalid with a named reason or valid, never "valid with a missing number". An inconsistent table (a depth or area
mean for a single touch without contact rows, a velocity of the other contact type) raises.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REASON_NO_CONTACT_ROWS = "no_contact_rows"
REASON_DEPTH_MISSING = "depth_missing"
REASON_DEPTH_NOT_POSITIVE = "depth_not_positive"
REASON_AREA_MISSING = "area_missing"
REASON_AREA_NOT_POSITIVE = "area_not_positive"
REASON_VELOCITY_MISSING = "velocity_missing"
REASON_VELOCITY_NOT_POSITIVE = "velocity_not_positive"
# Order of the reasons: the first one that applies is the `reason` of the invalid single touch, all that apply are in `all_reasons`.
INVALID_REASONS = (REASON_NO_CONTACT_ROWS, REASON_DEPTH_MISSING, REASON_DEPTH_NOT_POSITIVE, REASON_AREA_MISSING, REASON_AREA_NOT_POSITIVE,
                   REASON_VELOCITY_MISSING, REASON_VELOCITY_NOT_POSITIVE)
REQUIRED_COLUMNS = ("touch_id", "contact_type", "n_contact_rows", "touch_depth_along_normal", "touch_area", "tap_fall_speed", "stroke_contact_speed")
LIST_COLUMNS = ["touch_id", "neuron_id", "contact_type", "touch", "block_order_id", "trial_id", "single_touch_id", "reason", "all_reasons", "n_contact_rows",
                "touch_depth_along_normal", "touch_area", "velocity"]


def velocity_of(table: pd.DataFrame) -> pd.Series:
    """Tap fall speed for taps, stroke contact speed for strokes."""
    if (table.loc[table.contact_type == "tap", "stroke_contact_speed"].notna().any()
            or table.loc[table.contact_type == "stroke", "tap_fall_speed"].notna().any()):
        raise ValueError("a single touch carries the velocity of the other contact type")
    return table.tap_fall_speed.where(table.contact_type == "tap", table.stroke_contact_speed)


def _check_table(table: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"validity: columns missing from the single-touch table: {missing}")
    unknown = sorted(set(table.contact_type) - {"tap", "stroke"})
    if unknown:
        raise ValueError(f"validity: unknown contact types {unknown}")
    if table.touch_id.duplicated().any():
        raise ValueError("validity: duplicate touch_id")
    if table.n_contact_rows.isna().any() or (table.n_contact_rows < 0).any():
        raise ValueError("validity: n_contact_rows must be a count >= 0 for every single touch")
    none = table.n_contact_rows == 0
    if (table.loc[none, ["touch_depth_along_normal", "touch_area"]].notna()).any().any():
        raise ValueError("validity: a single touch without contact rows has a depth or area (they are undefined without contact rows)")


def reason_flags(table: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per reason in INVALID_REASONS (True = the reason applies), same index as the table."""
    _check_table(table)
    vel = velocity_of(table)
    depth, area = table.touch_depth_along_normal, table.touch_area
    has = table.n_contact_rows > 0
    flags = {
        REASON_NO_CONTACT_ROWS: ~has,
        REASON_DEPTH_MISSING: has & depth.isna(),
        REASON_DEPTH_NOT_POSITIVE: has & depth.notna() & ~(depth > 0),
        REASON_AREA_MISSING: has & area.isna(),
        REASON_AREA_NOT_POSITIVE: has & area.notna() & ~(area > 0),
        REASON_VELOCITY_MISSING: vel.isna(),
        REASON_VELOCITY_NOT_POSITIVE: vel.notna() & ~(vel > 0),
    }
    return pd.DataFrame(flags, index=table.index)


def valid_single_touch(table: pd.DataFrame) -> pd.Series:
    """True where depth > 0, area > 0 and velocity > 0 (and the single touch has contact rows). The one validity function of the pipeline."""
    flags = reason_flags(table)
    valid = ~flags.any(axis=1)
    check = (table.touch_depth_along_normal > 0) & (table.touch_area > 0) & (velocity_of(table) > 0)
    if not (valid == check).all():
        raise ValueError("validity: the reason flags and the depth / area / velocity expression disagree")
    return valid


def invalid_single_touches(table: pd.DataFrame) -> pd.DataFrame:
    """The invalid single touches with their reason (first applicable) and all applicable reasons joined by ';'; columns LIST_COLUMNS, table order."""
    flags = reason_flags(table)
    bad = flags.any(axis=1)
    out = table.loc[bad].copy()
    f = flags.loc[bad]
    out["reason"] = [next(r for r in INVALID_REASONS if row[r]) for _, row in f.iterrows()]
    out["all_reasons"] = [";".join(r for r in INVALID_REASONS if row[r]) for _, row in f.iterrows()]
    out["velocity"] = velocity_of(table).loc[bad]
    missing = [c for c in LIST_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"validity: columns missing for the invalid list: {missing}")
    return out[LIST_COLUMNS].reset_index(drop=True)


def count_by_reason(invalid: pd.DataFrame) -> dict[str, dict[str, int]]:
    """{contact type: {reason: number of invalid single touches}} for the first reason of each; every reason of INVALID_REASONS appears (0 when none)."""
    out = {g: {r: 0 for r in INVALID_REASONS} for g in ("tap", "stroke")}
    for (g, r), n in invalid.groupby(["contact_type", "reason"]).size().items():
        out[g][r] = int(n)
    return out
