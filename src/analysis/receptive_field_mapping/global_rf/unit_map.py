"""Map of one contact half (small or large single touches) of a neuron x contact type, ported from the 2026-11-19 sandbox chain.

Same construction as the group map (groups/group_map.py: per-vertex mean of the weighted single-touch values, harmonic fill on the SLIM mesh, cubic
interpolation on the 150 x 150 UV grid, largest island); only the member set (every single touch of the half instead of 5) differs, and the half carries the neuron-level coverage rule (build_half_map). Sandbox chain: small_large_contact/02_build_halves.build -> rfb touchdata.resampled_session -> make_map.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from analysis.receptive_field_mapping.data.rf_grid_interpolation import interpolate_on_mesh
from analysis.receptive_field_mapping.data.rf_population_heatmap import clean_heatmap_islands
from analysis.receptive_field_mapping.groups import group_map as GM


@dataclass(frozen=True)
class HalfMap:
    z: np.ndarray          # float64 map on the UV grid, NaN outside the largest island
    n: int                 # single touches of the half
    vertex_count: np.ndarray


def check_members(touch_data: Mapping[str, Any], contact: str, members: np.ndarray) -> np.ndarray:
    if contact not in GM.CONTACT_GESTURES:
        raise ValueError(f"unknown contact type {contact!r}")
    m = np.asarray(members)
    if m.ndim != 1 or len(m) < 1:
        raise ValueError(f"a half needs a non-empty 1-D index list, got {m.shape}")
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError("single-touch indices must be integers")
    if len(set(m.tolist())) != len(m):
        raise ValueError("single touches repeat inside the half")
    if m.min() < 0 or m.max() >= touch_data["n_touches"]:
        raise ValueError(f"single-touch index outside 0..{touch_data['n_touches'] - 1}")
    wrong = [int(t) for t in m if touch_data["gtypes"][t] not in GM.CONTACT_GESTURES[contact]]
    if wrong:
        raise ValueError(f"single touches {wrong[:5]} are not {contact} single touches of {touch_data['session_id']}")
    return np.sort(m.astype(np.int64))


def half_threshold(n: int, share_pct: int) -> int:
    """Fewest single touches that must press a vertex of a half with n single touches: max(1, round(share_pct / 100 * n)).
    Python round, so exact halves go to the even integer (round(2.5) = 2); e.g. 25 %: n = 677 -> 169, n = 65 -> 16, n = 1 -> 1."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if isinstance(share_pct, bool) or not isinstance(share_pct, (int, np.integer)) or not 1 <= share_pct <= 100:
        raise ValueError(f"share_pct must be an integer in 1..100, got {share_pct!r}")
    return max(1, round(float(share_pct) / 100 * int(n)))


def blank_below_threshold(pre: np.ndarray, cnt: np.ndarray, threshold: int) -> np.ndarray:
    """Copy of the per-vertex field with every pressed vertex (cnt > 0) pressed by fewer than 'threshold' single touches set to -1 (blank); others keep their value."""
    out = pre.copy()
    out[(cnt > 0) & (cnt < threshold)] = -1.0
    return out


def build_half_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], members: np.ndarray, share_pct: int) -> HalfMap:
    """Map of the single touches 'members' (indices into the neuron's single-touch matrices) under the neuron-level coverage rule.

    Why (the researcher, 2026-11-23): without the rule the neuron's small-contact outline started at the highest point of its map even when only about 2 single touches pressed it (ST16-05 stroke: 2 of 677, 33 mm from the well-pressed area), so 288 groups in 4 neuron x contact types had no point inside the foot and came out blank; with the 25 % rule all 288 get an outline; 10 % was tested and is not enough (ST14-02 stroke keeps 56 of 101 blank groups, ST13-02 tap 10 of 14).
    Pages: ../../../../../GitHub/touch_projects/figure_review_2026-10-05/groups_of_5_port_vs_2026-11-19/blank_groups_with_without_25pct.html and ../../../../../GitHub/touch_projects/figure_review_2026-10-05/groups_of_5_port_vs_2026-11-19/coverage_10_vs_25.html
    A pressed vertex pressed by fewer than half_threshold(len(members), share_pct) single touches is blanked. Group-of-5 maps do NOT use this rule.
    """
    members = check_members(touch_data, session["gesture"], members)
    w = np.zeros(touch_data["n_touches"])
    w[members] = 1
    pre, cnt = GM.single_touch_fields(touch_data, w)
    return half_map_from_fields(session, blank_below_threshold(pre, cnt, half_threshold(len(members), share_pct)), cnt, len(members))


def half_map_from_fields(session: Mapping[str, Any], pre: np.ndarray, cnt: np.ndarray, n: int) -> HalfMap:
    """Interpolate a per-vertex field of a half to the UV grid (largest island); the per-vertex field arrives with the coverage rule already applied."""
    vx = session["vertex"]
    z = interpolate_on_mesh(vx["uv"], vx["faces"], vx["V"], pre, session["grid_u"], session["grid_v"], median_filter_size=None)
    z = clean_heatmap_islands(z)
    return HalfMap(z=z, n=n, vertex_count=cnt)
