"""LEGACY test fixture (never imported from src/ or scripts/): the group outcome of the 2026-11-19 run for a unit WITHOUT a small-contact outline.

That run grew the group outlines of ST16-03 tap from an unrestricted start (highest smoothed cell of the group map). Production no longer does this (plan phase 6b,
edge case 7.1: such a unit gets status no_reference_outline, blank outline outcomes, no fits). The phase-1 equivalence tests assert the 2026-11-19 numbers, so they
install this function in their worker processes (install()); with a start mask it is the production function unchanged.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from analysis.receptive_field_mapping.groups import outcomes as OC
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups.outcomes import GroupOutcome, ZONES, zone_means
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams

_production = OC.compute_outcome


def legacy_compute_outcome(z: np.ndarray, cell_mm: tuple, params: AreaCurveParams, allowed: np.ndarray | None, u_mm: np.ndarray, v_mm: np.ndarray,
                    single_touch_maps: Sequence[np.ndarray], max_raw_iff: np.ndarray, where: str) -> GroupOutcome:
    """z: group map as stored (float32, NaN outside). allowed: boolean grid of the small-contact foot, or None for an unrestricted start (declared units only).
    single_touch_maps: basic map (150 x 150, float) of each single touch of the group. max_raw_iff: raw maximum of each single touch (finite)."""
    raw = np.asarray(max_raw_iff, float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{where}: largest raw IFF is blank for a single touch of the group")
    off = OL.grow(np.asarray(z, float), cell_mm, params)
    if off.status != "ok":
        raise ValueError(f"{where}: unrestricted regrow status {off.status} {off.reason} (expected ok)")
    con = OL.grow(np.asarray(z, float), cell_mm, params, allowed=allowed)
    same = con.status == "ok" and all(np.array_equal(off.masks[L], con.masks[L]) for L in OL.LEVELS)
    nan3 = {L: np.nan for L in OL.LEVELS}
    area = OL.zone_areas_mm2(con.masks, cell_mm) if con.masks is not None else nan3
    if con.seed is not None:
        move = float(np.hypot(u_mm[con.seed[0]] - u_mm[con.global_seed[0]], v_mm[con.seed[1]] - v_mm[con.global_seed[1]]))
        moved = bool(con.seed != off.seed)
    else:
        move, moved = np.nan, True
    vals = {k: [] for k in ZONES}
    if con.status == "ok":
        for zb in single_touch_maps:
            if zb.shape != con.masks["foot"].shape:
                raise ValueError(f"{where}: single-touch map shape {zb.shape} differs from the group grid {con.masks['foot'].shape}")
            m = zone_means(zb, con.masks)
            for k in ZONES:
                vals[k].append(m[k])
    mean, nfin = {}, {}
    for k in ZONES:
        v = np.array(vals[k], float)
        mean[k] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan
        nfin[k] = int(np.isfinite(v).sum())
    return GroupOutcome(status=con.status, reason=con.reason, outline_changed=not same, seed_moved=moved, move_mm=move, area_mm2=area,
                        zone_mean=mean, zone_n_finite=nfin, max_raw_iff=float(raw.mean()))


def compute_outcome(z, cell_mm, params, allowed, u_mm, v_mm, single_touch_maps, max_raw_iff, where):
    if allowed is None:
        return legacy_compute_outcome(z, cell_mm, params, allowed, u_mm, v_mm, single_touch_maps, max_raw_iff, where)
    return _production(z, cell_mm, params, allowed, u_mm, v_mm, single_touch_maps, max_raw_iff, where)


def install() -> None:
    OC.compute_outcome = compute_outcome
