"""Small-contact and large-contact outlines of one neuron x contact type, ported from the 2026-11-19 sandbox chain.

Sandbox chain: small_large_contact/02_build_halves.build + map_versions/02_build_maps.add_alt (small outline without the 40 percent seed rule) and
touch_level_rfs/07_seeded_build (large outline).

  small half  highest smoothed cell of the small map is the start; outline by the area curve.
  large half  start = the area-weighted centre of the small-contact CORE (cell nearest to the mean of the core cells in the mm plane). If that cell is not
              inside the core the stage RAISES. The sandbox moved the start to the nearest core cell in that case; that branch never fired in the
              2026-11-19 run and is not ported. A start cell without a value on the large map raises as well.
  no_outline  a half with fewer single touches than the configured minimum, a half whose outline has no core, and a large half whose small half has no
              outline get status 'no_outline' with the reason. Never skipped silently.
Any other failure (empty map, outline analysis error) raises.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from analysis.receptive_field_mapping.global_rf import split as SPLIT
from analysis.receptive_field_mapping.global_rf import unit_map as UM
from analysis.receptive_field_mapping.global_rf.config import GlobalRfConfig
from analysis.receptive_field_mapping.groups import outline as OL

STATUS_OK = "ok"
STATUS_NO_OUTLINE = "no_outline"


@dataclass(frozen=True)
class HalfOutline:
    half: str                                   # 'small' | 'large'
    n: int                                      # single touches of the half
    touches: np.ndarray                         # their indices into the neuron's single-touch matrices (sorted)
    status: str                                 # STATUS_OK | STATUS_NO_OUTLINE
    reason: str
    z: np.ndarray | None                        # float64 map (None when no map was built)
    masks: dict[str, np.ndarray] | None         # core, mid, foot (None for no_outline)
    start: tuple[int, int] | None               # start cell of the outline
    centre_mm: tuple[float, float] | None       # large half: mm-plane centre of the small core the start was taken from


@dataclass(frozen=True)
class UnitRf:
    unit: str
    cell_mm: tuple[float, float]
    u_mm: np.ndarray
    v_mm: np.ndarray
    small: HalfOutline
    large: HalfOutline


def grid_axes_mm(session: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre coordinates (mm) along the two grid axes, exactly as the sandbox stored them (u_mm, v_mm)."""
    sc = float(session["uv_to_mm"])
    return np.asarray(session["grid_u"])[:, 0] * sc, np.asarray(session["grid_v"])[0, :] * sc


def _no_outline(half: str, touches: np.ndarray, reason: str, z: np.ndarray | None = None) -> HalfOutline:
    return HalfOutline(half, len(touches), touches, STATUS_NO_OUTLINE, reason, z, None, None, None)


def _grown(half: str, touches: np.ndarray, z: np.ndarray, g: OL.GrowResult, cell_mm: tuple[float, float], where: str,
           centre_mm: tuple[float, float] | None = None) -> HalfOutline:
    if g.status != "ok":
        raise ValueError(f"{where}: outline status {g.status} {g.reason}")
    if not g.masks["core"].any():
        return _no_outline(half, touches, "outline has no core", z)
    return HalfOutline(half, len(touches), touches, STATUS_OK, "", z, g.masks, g.seed, centre_mm)


def small_outline(cfg: GlobalRfConfig, session: Mapping[str, Any], touch_data: Mapping[str, Any], touches: np.ndarray, where: str) -> HalfOutline:
    touches = np.sort(np.asarray(touches, np.int64))
    if len(touches) < cfg.min_single_touches:
        return _no_outline("small", touches, f"n = {len(touches)} < {cfg.min_single_touches}")
    hm = UM.build_half_map(session, touch_data, touches, cfg.half_share_pct)
    if not np.isfinite(hm.z).any():
        raise ValueError(f"{where}: small map has no finite cell")
    cell = (float(session["cell_mm"][0]), float(session["cell_mm"][1]))
    return _grown("small", touches, hm.z, OL.grow(hm.z, cell, cfg.maps.area_curve), cell, f"{where} small")


def core_centre_start(core: np.ndarray, u_mm: np.ndarray, v_mm: np.ndarray) -> tuple[tuple[int, int], tuple[float, float]]:
    """Start cell of the large outline: the grid cell nearest to the mean mm position of the core cells (equal cell areas, so the area-weighted centre).
    Raises when that cell is not a core cell."""
    ii, jj = np.nonzero(core)
    if len(ii) == 0:
        raise ValueError("core is empty")
    cu, cv = float(u_mm[ii].mean()), float(v_mm[jj].mean())
    ci, cj = int(np.argmin(np.abs(u_mm - cu))), int(np.argmin(np.abs(v_mm - cv)))
    if not core[ci, cj]:
        raise ValueError(f"centre of the small-contact core ({cu:.3f}, {cv:.3f}) mm falls on cell {(ci, cj)}, which is outside the core")
    return (ci, cj), (cu, cv)


REASON_START_UNCOVERED = "declared: the start cell (centre of the small-contact core) has no value under the coverage rule"
"""Reason text of a large half that has no outline because its start cell lies outside the cells the coverage rule keeps (declared in expected.large_start_uncovered_units)."""

REASON_OUTLINE_FAILED = "declared: the outline growth of the large half failed"
"""Reason text of a large half that has no outline because its area curve has no usable range (final run, 2026-12-09: ST18-01 tap); declared in the same list, expected.large_start_uncovered_units."""


def large_outline(cfg: GlobalRfConfig, session: Mapping[str, Any], touch_data: Mapping[str, Any], touches: np.ndarray, small: HalfOutline,
                  where: str, start_uncovered_reason: str | None = None) -> HalfOutline:
    touches = np.sort(np.asarray(touches, np.int64))
    if len(touches) < cfg.min_single_touches:
        return _no_outline("large", touches, f"n = {len(touches)} < {cfg.min_single_touches}")
    if small.status != STATUS_OK:
        return _no_outline("large", touches, f"small half has no outline ({small.reason})")
    hm = UM.build_half_map(session, touch_data, touches, cfg.half_share_pct)
    if not np.isfinite(hm.z).any():
        raise ValueError(f"{where}: large map has no finite cell")
    u_mm, v_mm = grid_axes_mm(session)
    start, centre = core_centre_start(small.masks["core"], u_mm, v_mm)
    cell = (float(session["cell_mm"][0]), float(session["cell_mm"][1]))
    g = OL.grow(hm.z, cell, cfg.maps.area_curve, seed=start)
    if start_uncovered_reason is not None:
        # Declared exception: the large half really has no outline, either because the start cell has no map value or because the area curve of the grown outline has no usable
        # range (status outline_failed); otherwise the declaration is stale and raises.
        if g.status == "no_value_inside_reference":
            return _no_outline("large", touches, f"{REASON_START_UNCOVERED}: {start_uncovered_reason}", hm.z)
        if g.status == "outline_failed":
            return _no_outline("large", touches, f"{REASON_OUTLINE_FAILED} ({g.reason}): {start_uncovered_reason}", hm.z)
        raise ValueError(f"{where} large: declared as start uncovered or outline failed ({start_uncovered_reason}) but the outline status is {g.status}")
    return _grown("large", touches, hm.z, g, cell, f"{where} large", centre)


def build_unit_rf(cfg: GlobalRfConfig, unit: str, session: Mapping[str, Any], touch_data: Mapping[str, Any], touch_index: np.ndarray,
                  area_mm2: np.ndarray, large_start_uncovered_reason: str | None = None) -> UnitRf:
    """Small and large outlines of one unit. touch_index / area_mm2: the unit's valid single touches (index into the single-touch matrices, contact area)."""
    idx = np.asarray(touch_index, np.int64)
    if len(idx) != len(area_mm2):
        raise ValueError(f"{unit}: {len(idx)} single-touch indices but {len(area_mm2)} areas")
    small = SPLIT.small_mask(area_mm2, cfg.split_threshold_mm2)
    s = small_outline(cfg, session, touch_data, idx[small], unit)
    lg = large_outline(cfg, session, touch_data, idx[~small], s, unit, large_start_uncovered_reason)
    u_mm, v_mm = grid_axes_mm(session)
    return UnitRf(unit, (float(session["cell_mm"][0]), float(session["cell_mm"][1])), u_mm, v_mm, s, lg)
