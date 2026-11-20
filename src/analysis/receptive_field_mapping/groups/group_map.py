"""Receptive-field map of one group of 5 single touches (neuron x contact type), ported from the 2026-11-19 sandbox run.

Sandbox chain: cs4_group_maps.compute_group -> moving_window.run_map -> rfb touchdata.resampled_session / make_map. One group map is built from
the per-single-touch matrices of the neuron on the SLIM mesh vertices (R = depth-weighted rate, M = vertex pressed, C = contact count):

    pre[v]   = sum_t w_t R[t, v] / sum_t w_t M[t, v]     (w_t = 1 for the 5 single touches of the group, 0 otherwise)
    count[v] = sum_t w_t C[t, v]                           (number of single touches that pressed the vertex)
    keep     = pre where count >= threshold, -1 where 0 < count < threshold
    z        = harmonic fill on the 3-D SLIM mesh + cubic interpolation on the stored 150 x 150 UV grid + NaN outside pressed faces + clip >= 0
    map      = z restricted to its largest island

LEGACY coverage rule (plan phase 1 only, removed in phase 2): the threshold is an explicit config value, ceil(share_pct / 100 * 5) = 2 of 5
single touches for share_pct 25. The sandbox obtained it by replacing rf_population_heatmap.compute_threshold_from_ratio inside the worker
processes; here it is a field of the config and nothing is replaced.

Inputs are the frozen rfb results caches of the sandbox (results_dir/_touch/<neuron>.pkl and results_dir/_sessions/<neuron>_<contact>.pkl); their
folders come from the config (configs/groups_maps.yaml), never from this code.
"""
from __future__ import annotations

import hashlib
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from analysis.receptive_field_mapping.data.rf_grid_interpolation import interpolate_on_mesh
from analysis.receptive_field_mapping.data.rf_population_heatmap import clean_heatmap_islands

CONTACT_GESTURES = {"tap": ("tap",), "stroke": ("stroke_proximal", "stroke_distal")}
GROUP_SIZE = 5


@dataclass(frozen=True)
class LegacyCoverageRule:
    """LEGACY (phase 1 only): a vertex pressed by fewer than ceil(share_pct / 100 * n) of the n single touches of a group is blanked."""
    share_pct: int
    rounding: str

    def __post_init__(self) -> None:
        if isinstance(self.share_pct, bool) or not isinstance(self.share_pct, int) or not 0 < self.share_pct <= 100:
            raise ValueError(f"coverage share_pct must be an integer in (0, 100], got {self.share_pct!r}")
        if self.rounding != "ceil":
            raise ValueError(f"coverage rounding must be 'ceil' (the rule of the 2026-11-19 group maps), got {self.rounding!r}")

    def threshold(self, n: int) -> int:
        """Number of single touches a vertex needs: max(1, ceil(share_pct * n / 100))."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        return max(1, math.ceil(self.share_pct * n / 100))


def load_touch_data(results_dir: Path, neuron: str) -> dict[str, Any]:
    """Per-single-touch sparse matrices of one neuron (rfb results cache). Validates the keys and shapes."""
    p = Path(results_dir) / "_touch" / f"{neuron}.pkl"
    if not p.is_file():
        raise FileNotFoundError(p)
    with open(p, "rb") as f:
        d = pickle.load(f)
    need = {"session_id", "gtypes", "R", "M", "C", "n_touches"}
    if not need <= set(d):
        raise ValueError(f"{p}: missing keys {sorted(need - set(d))}")
    if d["session_id"] != neuron:
        raise ValueError(f"{p}: holds session {d['session_id']!r}, expected {neuron!r}")
    for k in ("R", "M", "C"):
        if d[k].shape[0] != d["n_touches"]:
            raise ValueError(f"{p}: {k} has {d[k].shape[0]} rows for {d['n_touches']} single touches")
    return d


def load_session(results_dir: Path, neuron: str, contact: str) -> dict[str, Any]:
    """Published session of one neuron x contact type (SLIM mesh, UV grid, cell size). Validates the keys."""
    p = Path(results_dir) / "_sessions" / f"{neuron}_{contact}.pkl"
    if not p.is_file():
        raise FileNotFoundError(p)
    with open(p, "rb") as f:
        s = pickle.load(f)
    need = {"session_id", "gesture", "grid_u", "grid_v", "cell_mm", "vertex"}
    if not need <= set(s):
        raise ValueError(f"{p}: missing keys {sorted(need - set(s))}")
    if s["session_id"] != neuron or s["gesture"] != contact:
        raise ValueError(f"{p}: holds {s['session_id']} {s['gesture']}, expected {neuron} {contact}")
    if not {"uv", "faces", "V"} <= set(s["vertex"]):
        raise ValueError(f"{p}: vertex block lacks uv, faces or V")
    return s


def single_touch_fields(d: Mapping[str, Any], w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex mean of the weighted single-touch values (NaN where no weighted single touch pressed the vertex) and the press count."""
    num = d["R"].T @ w
    den = d["M"].T @ w
    pre = np.full(num.shape, np.nan)
    ok = den > 0
    pre[ok] = num[ok] / den[ok]
    cnt = np.rint(d["C"].T @ w).astype(np.int64)
    return pre, cnt


def apply_vertex_threshold(pre: np.ndarray, count: np.ndarray, threshold: int) -> np.ndarray:
    """Blank (-1) every pressed vertex whose press count is below the threshold; other vertices keep their value."""
    out = pre.copy()
    out[(count > 0) & (count < threshold)] = -1.0
    return out


@dataclass(frozen=True)
class GroupMap:
    """Map of one group of 5 single touches on the 150 x 150 UV grid."""
    z: np.ndarray              # float64, NaN outside the largest island
    valid: np.ndarray          # bool, finite(z)
    threshold: int             # press count a vertex needed (legacy rule)
    n: int                     # single touches in the group
    vertex_count: np.ndarray   # per SLIM vertex: single touches of the group that pressed it
    cell_mm: tuple[float, float]

    @property
    def z_stored(self) -> np.ndarray:
        """The map as the sandbox stored it (float32)."""
        return np.asarray(self.z, np.float32)


def check_members(d: Mapping[str, Any], contact: str, members: np.ndarray) -> np.ndarray:
    if contact not in CONTACT_GESTURES:
        raise ValueError(f"unknown contact type {contact!r}")
    m = np.asarray(members)
    if m.ndim != 1 or len(m) != GROUP_SIZE:
        raise ValueError(f"a group has exactly {GROUP_SIZE} single touches, got {m.shape}")
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError("single-touch indices must be integers")
    if len(set(m.tolist())) != GROUP_SIZE:
        raise ValueError(f"single touches repeat inside the group: {m.tolist()}")
    if m.min() < 0 or m.max() >= d["n_touches"]:
        raise ValueError(f"single-touch index outside 0..{d['n_touches'] - 1}: {m.tolist()}")
    wrong = [int(t) for t in m if d["gtypes"][t] not in CONTACT_GESTURES[contact]]
    if wrong:
        raise ValueError(f"single touches {wrong} are not {contact} single touches of {d['session_id']}")
    return np.sort(m.astype(np.int64))


def build_group_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], members: np.ndarray, rule: LegacyCoverageRule) -> GroupMap:
    """Map of the group made of ``members`` (indices into the neuron's single-touch matrices)."""
    members = check_members(touch_data, session["gesture"], members)
    w = np.zeros(touch_data["n_touches"])
    w[members] = 1
    pre, cnt = single_touch_fields(touch_data, w)
    n = int(round(w.sum()))
    thr = rule.threshold(n)
    hm = apply_vertex_threshold(pre, cnt, thr)
    vx = session["vertex"]
    z = interpolate_on_mesh(vx["uv"], vx["faces"], vx["V"], hm, session["grid_u"], session["grid_v"], median_filter_size=None)
    z = clean_heatmap_islands(z)
    return GroupMap(z=z, valid=np.isfinite(z), threshold=thr, n=n, vertex_count=cnt,
                    cell_mm=(float(session["cell_mm"][0]), float(session["cell_mm"][1])))


def group_key(neuron: str, contact: str, members: np.ndarray) -> str:
    """Stable key of a group: neuron, contact type and a hash of its sorted single-touch indices (not the sandbox cache name)."""
    m = np.sort(np.asarray(members, np.int64))
    return f"{neuron}_{contact}_{hashlib.sha1(np.ascontiguousarray(m).tobytes()).hexdigest()[:16]}"


def install_interpolation_memo() -> None:
    """Speed only: memoise two pure geometry functions of matplotlib's cubic interpolator (barycentric coordinates of the grid points,
    HCT bending matrices). They depend on the mesh and grid only, identical for every group map of a neuron; the arrays returned are copies
    of the same values (tests/test_groups_maps.py checks a map is bit-identical with and without). Call once per worker process."""
    import matplotlib.tri._triinterpolate as TI

    if getattr(TI, "_groups_memo_installed", False):
        return
    orig_alpha = TI.CubicTriInterpolator.__dict__["_get_alpha_vec"].__func__
    alpha_memo: dict = {}

    def alpha_cached(x, y, tris_pts):
        key = hashlib.sha1(np.ascontiguousarray(x).tobytes() + np.ascontiguousarray(y).tobytes() + np.ascontiguousarray(tris_pts).tobytes()).digest()
        if key not in alpha_memo:
            if len(alpha_memo) >= 8:
                alpha_memo.clear()
            alpha_memo[key] = orig_alpha(x, y, tris_pts)
        return alpha_memo[key].copy()

    TI.CubicTriInterpolator._get_alpha_vec = staticmethod(alpha_cached)

    orig_bend = TI._ReducedHCT_Element.get_bending_matrices
    bend_memo: dict = {}

    def bend_cached(self, J, ecc):
        key = hashlib.sha1(np.ascontiguousarray(J).tobytes() + np.ascontiguousarray(ecc).tobytes()).digest()
        if key not in bend_memo:
            if len(bend_memo) >= 4:
                bend_memo.clear()
            bend_memo[key] = orig_bend(self, J, ecc)
        v = bend_memo[key]
        return tuple(a.copy() for a in v) if isinstance(v, tuple) else v.copy()

    TI._ReducedHCT_Element.get_bending_matrices = bend_cached
    TI._groups_memo_installed = True
