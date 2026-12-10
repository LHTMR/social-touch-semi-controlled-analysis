"""PINNED LEGACY rules and inputs of the 2026-11-19 run, kept ONLY so that the phase-1 equivalence tests stay provable.

The production code has no coverage rule (plan phase 2: a vertex pressed by at least one single touch keeps its value). The 2026-11-19 sandbox
chain blanked every vertex pressed by fewer than max(1, ceil(25 % x 5)) = 2 of the 5 single touches of a group, and by fewer than
max(1, round(25 % x n)) of the n single touches of a global receptive-field half. The equivalence tests install these two rules into their worker
processes with install(); nothing in src/ or configs/ knows them.

Plan phase 6a also pins the LEGACY INPUTS here: the frozen sandbox caches (rfb results _touch / _sessions, the single-touch basic-map caches) that the
2026-11-19 chain read. install() swaps the three loaders of groups/single_touch_inputs.py for readers of those caches, so the numbers of 2026-11-19 stay provable.
The folders are test constants, not config and not code defaults.
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root
from typing import Any, Mapping

import numpy as np

from analysis.receptive_field_mapping.global_rf import unit_map as UM
from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import single_touch_inputs as SI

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
    install_legacy_inputs()


# ---------------------------------------------------------------- pinned legacy inputs (plan phase 6a)
_SR = resolve_under_data_root("../../../../../GitHub/touch_projects/figure_review_2026-10-05")
LEGACY_RESULTS_DIR = _SR / "handoff_blueprint_code/scratchpad_dependencies_backup_2026-11-19/rfb/results"
LEGACY_RESULTS_DIR_REPROCESSED = _SR / "port_reference_2026-11-19/run/maps/_rfb_results"       # ST18-01 on the reprocessed (cloth-free) scan
LEGACY_BASIC_MAP_CACHE = _SR / "rf_boundary_methods_investigation/single_touch_vs_group/all_neurons/_cache"
LEGACY_REPROCESSED_MAP_CACHE = _SR / "st18-01_reprocess_2026-11-14/ext/out/mv/cache"
LEGACY_REPROCESSED_NEURON = "ST18-01"


def _results_dir(neuron: str) -> Path:
    return LEGACY_RESULTS_DIR_REPROCESSED if neuron == LEGACY_REPROCESSED_NEURON else LEGACY_RESULTS_DIR


def legacy_load_touch_data(inp, neuron: str) -> dict:
    p = _results_dir(neuron) / "_touch" / f"{neuron}.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    if d["session_id"] != neuron:
        raise ValueError(f"{p}: holds {d['session_id']!r}, expected {neuron!r}")
    return d


def legacy_load_session(inp, neuron: str, contact: str) -> dict:
    p = _results_dir(neuron) / "_sessions" / f"{neuron}_{contact}.pkl"
    with open(p, "rb") as f:
        s = pickle.load(f)
    if s["session_id"] != neuron or s["gesture"] != contact:
        raise ValueError(f"{p}: holds {s['session_id']} {s['gesture']}, expected {neuron} {contact}")
    return s


def legacy_basic_map(session: Mapping[str, Any], touch_data: Mapping[str, Any], t: int) -> np.ndarray:
    """Stored float32 basic map of single touch t (sandbox single-touch map caches)."""
    neuron, contact, t = session["session_id"], session["gesture"], int(t)
    if neuron == LEGACY_REPROCESSED_NEURON:
        files = [(LEGACY_REPROCESSED_MAP_CACHE / f"tmaps_{neuron}_{contact}_all.npz", f"m_{t}")]
    else:
        files = [(LEGACY_BASIC_MAP_CACHE / f"touchmaps_clean_{neuron}_{contact}{s}.npz", f"basic_{t}") for s in ("", "_add72")]
    hits = []
    for path, key in files:
        if path.is_file():
            z = np.load(path)
            if key in z.files:
                hits.append(z[key])
    if len(hits) != 1:
        raise ValueError(f"{neuron} {contact}: single touch {t} found in {len(hits)} legacy map caches, expected 1")
    return hits[0].astype(np.float32).astype(float)


def install_legacy_inputs() -> None:
    SI.load_touch_data = legacy_load_touch_data
    SI.load_session = legacy_load_session
    SI.single_touch_basic_map = legacy_basic_map
