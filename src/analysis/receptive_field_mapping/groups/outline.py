"""Area-curve outline of one group map (core, mid, foot masks) and the zone areas read from it.

The outline is the repo's ``compute_area_curve`` (metrics/rf_area_curve_boundary.py). That function was proven bit-identical to the sandbox
rfb/methods/area_curve.py on every one of the 1365 stored group maps of the 2026-11-19 run (tests/test_groups_maps_equivalence.py, exact mask
equality, same peaks, same levels), so the sandbox function is not ported a second time.

Masks are stored bit-packed (np.packbits) exactly like the sandbox group-map pickles, so stored and recomputed masks compare directly.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams, AreaCurveResult, compute_area_curve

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
