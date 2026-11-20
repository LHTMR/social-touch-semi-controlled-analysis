"""Grids of inside-curve numbers.

Ported from the sandbox package eqsearch (grids.py); hinge shapes removed.
Every non-linear shape is scanned over a grid; the grid of an input follows
the range of that input among the touches being fitted (`x_fit`). Grid sizes and ranges come
from the configuration (`GridsConfig`).

Ordering conventions of the original R code: `expand.grid(first, second)` varies `first` fastest, so
pairs are generated as [(f, s) for s in second for f in first]. `seq(lo, hi, length.out = n)`
is numpy linspace. R's sorted[k] (1-based) is Python sorted[k - 1].
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from analysis.equation_search.config import GridsConfig
from analysis.equation_search.shapes import (
    FWHM_PER_SD, LOGISTIC_10_90, ActiveShapes, ShapeConstants, ShapeEntry,
)


def _pairs_of(first: Sequence[float], second: Sequence[float]) -> list[tuple[float, float]]:
    return [(f, s) for s in second for f in first]


def grid_numbers(shape: str, k: ShapeConstants, x_fit: np.ndarray, grids: GridsConfig) -> list[tuple[float, ...]]:
    """Inside-curve numbers of one grid shape, each a tuple ."""
    range_x = k.hi - k.lo
    f_lo, f_hi = grids.width_range_factors

    def centres(lo: float, hi: float) -> np.ndarray:
        return np.linspace(lo, hi, grids.centre_points)

    def widths(lo_value: float, hi_value: float) -> np.ndarray:
        return np.exp(np.linspace(math.log(lo_value), math.log(hi_value), grids.width_points))

    if shape == "power":
        e_lo, e_hi = grids.power_exponent_range
        return [(float(v),) for v in np.exp(np.linspace(math.log(e_lo), math.log(e_hi), grids.power_points))]
    if shape == "bell":
        return _pairs_of(centres(k.lo, k.hi),
                         widths(f_lo * range_x / FWHM_PER_SD, f_hi * range_x / FWHM_PER_SD))
    if shape == "sigmoid":
        return _pairs_of(centres(k.lo, k.hi),
                         widths(LOGISTIC_10_90 / (f_hi * range_x), LOGISTIC_10_90 / (f_lo * range_x)))
    if shape == "bell_log":
        return _pairs_of(centres(k.log_lo, k.log_hi),
                         widths(f_lo * k.log_range / FWHM_PER_SD, f_hi * k.log_range / FWHM_PER_SD))
    if shape == "sigmoid_log":
        return _pairs_of(centres(k.log_lo, k.log_hi),
                         widths(LOGISTIC_10_90 / (f_hi * k.log_range), LOGISTIC_10_90 / (f_lo * k.log_range)))
    raise ValueError(f"no grid for shape {shape}")


def pair_factor_entries(k: ShapeConstants, x_fit: np.ndarray, shapes: ActiveShapes, grids: GridsConfig) -> list[ShapeEntry]:
    """Every entry a pair factor can take for one input, in order: linear, log, the two
    quadratics at a grid of angles k * pi / steps (k = 1 .. steps - 1), then every configured
    grid shape at every grid point."""
    entries: list[ShapeEntry] = []
    if "linear" in shapes.pair_factors:
        entries.append(ShapeEntry("linear", ()))
    if "log" in shapes.pair_factors:
        entries.append(ShapeEntry("log", ()))
    steps = grids.quadratic_angle_steps
    for shape in ("quadratic", "quadratic_log"):
        if shape in shapes.pair_factors:
            for step in range(1, steps):
                entries.append(ShapeEntry(shape, (step * math.pi / steps,)))
    for shape in shapes.grid_shapes:
        for num in grid_numbers(shape, k, x_fit, grids):
            entries.append(ShapeEntry(shape, num))
    return entries


def number_bounds(shape: str, k: ShapeConstants, x_fit: np.ndarray, grids: GridsConfig) -> list[tuple[float, float]]:
    """Admissible range of each inside-curve number of a shape."""
    range_x = k.hi - k.lo
    f_lo, f_hi = grids.width_range_factors
    if shape in ("linear", "log"):
        return []
    if shape in ("quadratic", "quadratic_log"):
        return [(0.0, np.pi)]
    if shape == "power":
        return [tuple(grids.power_exponent_range)]
    if shape == "bell":
        return [(k.lo, k.hi), (f_lo * range_x / FWHM_PER_SD, f_hi * range_x / FWHM_PER_SD)]
    if shape == "bell_log":
        return [(k.log_lo, k.log_hi), (f_lo * k.log_range / FWHM_PER_SD, f_hi * k.log_range / FWHM_PER_SD)]
    if shape == "sigmoid":
        return [(k.lo, k.hi), (LOGISTIC_10_90 / (f_hi * range_x), LOGISTIC_10_90 / (f_lo * range_x))]
    if shape == "sigmoid_log":
        return [(k.log_lo, k.log_hi), (LOGISTIC_10_90 / (f_hi * k.log_range), LOGISTIC_10_90 / (f_lo * k.log_range))]
    raise ValueError(f"no bounds for shape {shape}")
