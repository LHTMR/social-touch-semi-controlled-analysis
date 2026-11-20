"""Area-curve outline of one group map (core, mid, foot masks) and the zone areas read from it.

The outline is the repo's ``compute_area_curve`` (metrics/rf_area_curve_boundary.py). That function was proven bit-identical to the sandbox
rfb/methods/area_curve.py on every one of the 1365 stored group maps of the 2026-11-19 run (tests/test_groups_maps_equivalence.py, exact mask
equality, same peaks, same levels), so the sandbox function is not ported a second time.

Masks are stored bit-packed (np.packbits) exactly like the sandbox group-map pickles, so stored and recomputed masks compare directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy import ndimage

from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import (
    AreaCurveParams, AreaCurveResult, analyse_hill, compute_area_curve, smooth_nan)
from analysis.receptive_field_mapping.metrics.rf_level_set_geometry import EIGHT_CONNECTIVITY

LEVELS = ("core", "mid", "foot")


def area_curve_outline(z: np.ndarray, cell_mm: tuple[float, float], params: AreaCurveParams) -> AreaCurveResult:
    """Area-curve levels and nested masks of the map ``z`` (NaN outside the observed region). Raises when the map cannot support the analysis."""
    if params.multi_peak:
        raise ValueError("group outlines use the main hill only (multi_peak must be false)")
    return compute_area_curve(z, cell_mm, params)


def zone_areas_mm2(masks: Mapping[str, np.ndarray], cell_mm: tuple[float, float]) -> dict[str, float]:
    """Area of each level mask in mm2: number of mask cells times the cell area (same arithmetic as the sandbox)."""
    cell = float(np.prod(cell_mm))
    return {L: float(masks[L].sum() * cell) for L in LEVELS}


def pack_mask(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    m = np.asarray(mask, bool)
    return np.packbits(m), m.shape


def unpack_mask(packed: tuple[np.ndarray, tuple[int, ...]]) -> np.ndarray:
    bits, shape = packed
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)


@dataclass(frozen=True)
class GrowResult:
    """Outcome of one outline growth. status: 'ok' | 'no_value_inside_reference' (no map value inside the allowed start mask) | 'outline_failed'."""
    status: str
    seed: tuple[int, int] | None        # start cell used (None when no start was possible)
    global_seed: tuple[int, int]        # highest smoothed cell of the whole map (what an unrestricted growth would start from)
    masks: dict[str, np.ndarray] | None
    reason: str


def grow(z: np.ndarray, cell_mm: tuple[float, float], params: AreaCurveParams, *, allowed: np.ndarray | None = None,
         seed: tuple[int, int] | None = None) -> GrowResult:
    """Main-hill area-curve outline with a chosen start cell (port of sandbox footseed_lib.grow and of the seeded growth of the small/large page).

    Same steps as compute_area_curve with multi_peak false: smooth, region = valid and finite smoothed, start, connected component of the start,
    analyse_hill. Only the start differs:
      * neither 'allowed' nor 'seed': the highest smoothed cell of the map;
      * 'allowed' (boolean grid): the highest smoothed cell inside it; none inside -> status 'no_value_inside_reference';
      * 'seed' (cell index): that cell; a cell without a smoothed value -> status 'no_value_inside_reference'.
    A ValueError of the hill analysis is returned as status 'outline_failed' with its text; the caller decides whether that raises.
    """
    if params.multi_peak:
        raise ValueError("outlines use the main hill only (multi_peak must be false)")
    if allowed is not None and seed is not None:
        raise ValueError("give either an allowed start mask or a start cell, not both")
    z = np.asarray(z, float)
    if z.ndim != 2:
        raise ValueError(f"map must be 2-D, got shape {z.shape}")
    cell = (float(cell_mm[0]), float(cell_mm[1]))
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError("map has no finite cell")
    s = smooth_nan(z, valid, params.sigma_mm, cell)
    region = valid & np.isfinite(s)
    g = np.unravel_index(np.nanargmax(np.where(region, s, -np.inf)), s.shape)
    gij = (int(g[0]), int(g[1]))
    if allowed is not None:
        allowed = np.asarray(allowed, bool)
        if allowed.shape != s.shape:
            raise ValueError(f"allowed start mask shape {allowed.shape} differs from the map grid {s.shape}")
        elig = region & allowed
        if not elig.any():
            return GrowResult("no_value_inside_reference", None, gij, None, "")
        a = np.unravel_index(np.nanargmax(np.where(elig, s, -np.inf)), s.shape)
        ij = (int(a[0]), int(a[1]))
    elif seed is not None:
        ij = (int(seed[0]), int(seed[1]))
        if not (0 <= ij[0] < s.shape[0] and 0 <= ij[1] < s.shape[1]):
            raise ValueError(f"start cell {ij} outside the map grid {s.shape}")
        if not region[ij]:
            return GrowResult("no_value_inside_reference", None, gij, None, "")
    else:
        ij = gij
    lab, _ = ndimage.label(region, structure=EIGHT_CONNECTIVITY)
    reg = lab == lab[ij]
    try:
        res = analyse_hill(s, reg & np.isfinite(s), valid, ij, cell, params)
    except ValueError as e:
        return GrowResult("outline_failed", ij, gij, None, f"{type(e).__name__}: {e}")
    return GrowResult("ok", ij, gij, {L: np.asarray(res["masks"][L], bool) for L in LEVELS}, "")
