"""PINNED LEGACY coverage rule of the 2026-11-19 run, kept ONLY so that the phase-1 equivalence tests stay provable.

The production code has no coverage rule (plan phase 2: a vertex pressed by at least one single touch keeps its value). The 2026-11-19 sandbox
chain blanked every vertex pressed by fewer than max(1, ceil(25 % x 5)) = 2 of the 5 single touches of a group, and by fewer than
max(1, round(25 % x n)) of the n single touches of a global receptive-field half. The equivalence tests install these two rules into their worker
processes with install(); nothing in src/ or configs/ knows them.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from analysis.receptive_field_mapping.global_rf import unit_map as UM
from analysis.receptive_field_mapping.groups import group_map as GM

LEGACY_SHARE_PCT = 25


def group_threshold(n: int, share_pct: int = LEGACY_SHARE_PCT) -> int:
    """Group maps: max(1, ceil(share_pct * n / 100)); 2 of 5 single touches for 25 %."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return max(1, math.ceil(share_pct * n / 100))


def half_threshold(n: int, share_pct: int = LEGACY_SHARE_PCT) -> int:
    """Global receptive-field halves: max(1, round(share_pct / 100 * n)), Python round (half to even)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return max(1, round(float(share_pct) / 100 * n))


def blank_below(pre: np.ndarray, count: np.ndarray, threshold: int) -> np.ndarray:
    """Set every pressed vertex whose press count is below the threshold to -1; the others keep their value."""
    out = pre.copy()
    out[(count > 0) & (count < threshold)] = -1.0
    return out


def legacy_group_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], members: np.ndarray, share_pct: int = LEGACY_SHARE_PCT) -> GM.GroupMap:
    members = GM.check_members(touch_data, session["gesture"], members)
    w = np.zeros(touch_data["n_touches"])
    w[members] = 1
    pre, cnt = GM.single_touch_fields(touch_data, w)
    n = int(round(w.sum()))
    return GM.map_from_fields(session, blank_below(pre, cnt, group_threshold(n, share_pct)), cnt, n)


def legacy_half_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], members: np.ndarray, share_pct: int = LEGACY_SHARE_PCT) -> UM.HalfMap:
    members = UM.check_members(touch_data, session["gesture"], members)
    w = np.zeros(touch_data["n_touches"])
    w[members] = 1
    pre, cnt = GM.single_touch_fields(touch_data, w)
    return UM.half_map_from_fields(session, blank_below(pre, cnt, half_threshold(len(members), share_pct)), cnt, len(members))


def install() -> None:
    """Replace the two production map builders by the legacy ones in THIS process (call from a worker initializer)."""
    GM.build_group_map = legacy_group_map
    UM.build_half_map = legacy_half_map
