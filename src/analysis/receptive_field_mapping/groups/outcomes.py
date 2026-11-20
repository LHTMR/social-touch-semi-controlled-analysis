"""Outcomes of one group of 5 single touches, ported from the 2026-11-19 sandbox stage s3_outlines_and_outcomes (+ footseed_lib.grow, av1_maps.read_regions).

For one group map:
  outline   core / mid / foot regrown on the group map with the start cell restricted to the unit's small-contact FOOT outline ('allowed'); the unrestricted
            growth is run as well, only to report whether the outline or start moved (it must succeed, else the stage raises).
  zones     core, mid ring (mid minus core), foot ring (foot minus mid) of THAT group's own outlines.
  firing    mean IFF in each zone of every single touch's basic map, then the mean over the single touches that pressed the zone (n_finite of 5 is reported;
            a zone no single touch pressed stays blank, never filled).
  raw max   largest raw IFF per single touch, mean over the 5.
  areas     core / mid / foot area of the outlines (mm2).
Status: ok | no_value_inside_reference (the group map has no value inside the allowed start mask) | outline_failed (the hill analysis raised) |
no_reference_outline (the unit has no small-contact outline, so no start mask exists: no outline is grown at all; only the raw maximum is computed).
The last two keep their row; outline outcomes (zone firing, areas) are blank (NaN, n_finite 0) and the row is counted by the stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams

ZONES = ("core", "ring_mid", "ring_foot")
STATUS_OK = "ok"
STATUS_NO_REFERENCE_OUTLINE = "no_reference_outline"


@dataclass(frozen=True)
class GroupOutcome:
    status: str
    reason: str
    outline_changed: bool           # the restricted outline differs from the unrestricted one
    seed_moved: bool                # the restricted start cell differs from the unrestricted one (True when no start was possible)
    move_mm: float                  # distance between the two start cells (NaN when no start was possible)
    area_mm2: dict                  # core / mid / foot (NaN each when the outline does not exist)
    zone_mean: dict                 # ZONES -> mean over the single touches that pressed the zone (NaN if none)
    zone_n_finite: dict             # ZONES -> number of single touches that pressed the zone
    max_raw_iff: float


def zone_regions(masks: dict) -> dict:
    return dict(core=masks["core"], ring_mid=masks["mid"] & ~masks["core"], ring_foot=masks["foot"] & ~masks["mid"])


def zone_means(z: np.ndarray, masks: dict) -> dict:
    """Mean of the finite values of z inside each zone (NaN when the zone has no finite value)."""
    fin = np.isfinite(z)
    out = {}
    for name, region in zone_regions(masks).items():
        s = region & fin
        out[name] = float(z[s].mean()) if s.any() else np.nan
    return out


def compute_outcome(z: np.ndarray, cell_mm: tuple, params: AreaCurveParams, allowed: np.ndarray | None, u_mm: np.ndarray, v_mm: np.ndarray,
                    single_touch_maps: Sequence[np.ndarray], max_raw_iff: np.ndarray, where: str) -> GroupOutcome:
    """z: group map as stored (float32, NaN outside). allowed: boolean grid of the small-contact foot, or None when the unit has no small-contact outline (declared units
    only): then no outline is grown, status is no_reference_outline and every outline outcome is blank.
    single_touch_maps: basic map (150 x 150, float) of each single touch of the group. max_raw_iff: raw maximum of each single touch (finite)."""
    raw = np.asarray(max_raw_iff, float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{where}: largest raw IFF is blank for a single touch of the group")
    if allowed is None:
        nan3 = {L: np.nan for L in OL.LEVELS}
        return GroupOutcome(status=STATUS_NO_REFERENCE_OUTLINE, reason="the unit has no small-contact outline", outline_changed=False, seed_moved=False, move_mm=np.nan,
                            area_mm2=nan3, zone_mean={k: np.nan for k in ZONES}, zone_n_finite={k: 0 for k in ZONES}, max_raw_iff=float(raw.mean()))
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
