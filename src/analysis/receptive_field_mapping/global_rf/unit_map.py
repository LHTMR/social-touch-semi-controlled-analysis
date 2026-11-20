"""Map of one contact half (small or large single touches) of a neuron x contact type, ported from the 2026-11-19 sandbox chain.

Same construction as the group map (groups/group_map.py: per-vertex mean of the weighted single-touch values, harmonic fill on the SLIM mesh, cubic
interpolation on the 150 x 150 UV grid, largest island); only the member set (every single touch of the half instead of 5) differs. No coverage rule: a vertex pressed by one single touch keeps its value. Sandbox chain: small_large_contact/02_build_halves.build -> rfb touchdata.resampled_session -> make_map.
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


def build_half_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], members: np.ndarray) -> HalfMap:
    """Map of the single touches 'members' (indices into the neuron's single-touch matrices)."""
    members = check_members(touch_data, session["gesture"], members)
    w = np.zeros(touch_data["n_touches"])
    w[members] = 1
    pre, cnt = GM.single_touch_fields(touch_data, w)
    return half_map_from_fields(session, pre, cnt, len(members))


def half_map_from_fields(session: Mapping[str, Any], pre: np.ndarray, cnt: np.ndarray, n: int) -> HalfMap:
    """Interpolate a per-vertex field of a half to the UV grid (largest island); every pressed vertex keeps its value."""
    vx = session["vertex"]
    z = interpolate_on_mesh(vx["uv"], vx["faces"], vx["V"], pre, session["grid_u"], session["grid_v"], median_filter_size=None)
    z = clean_heatmap_islands(z)
    return HalfMap(z=z, n=n, vertex_count=cnt)
