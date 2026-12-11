"""The catalogue of curve shapes and their formulas (production list: flat plus nine shapes, no hinge).

A shape is a curve of ONE input. Non-linear shapes carry inside-curve numbers (centre, width, exponent, angle)
found on a grid; the amplitude in front of the curve is an ordinary coefficient of the GLM.
Ported from the sandbox package eqsearch (shapes.py), hinge shapes removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import expit

# Conversion constants (definitions, not choices).
FWHM_PER_SD = 2.0 * np.sqrt(2.0 * np.log(2.0))   # full width at half maximum of a Gaussian, in SD
LOGISTIC_10_90 = 2.0 * np.log(9.0)                # width between the 10 % and 90 % points, times steepness

# Canonical order: candidate lists, grids and tie-breaks follow it.
CATALOGUE_ORDER: tuple[str, ...] = (
    "linear", "log", "quadratic", "quadratic_log", "power", "bell", "bell_log", "sigmoid", "sigmoid_log",
)
# Fitted numbers of a single-input term (amplitudes plus inside-curve numbers); flat has none.
SINGLE_NUMBERS: dict[str, int] = {
    "flat": 0, "linear": 1, "log": 1, "quadratic": 2, "quadratic_log": 2, "power": 2,
    "bell": 3, "bell_log": 3, "sigmoid": 3, "sigmoid_log": 3,
}
# Fitted numbers of one factor inside a pair term (the pair adds one amplitude of its own).
PAIR_FACTOR_NUMBERS: dict[str, int] = {
    "linear": 0, "log": 0, "quadratic": 1, "quadratic_log": 1, "power": 1,
    "bell": 2, "bell_log": 2, "sigmoid": 2, "sigmoid_log": 2,
}
# Shapes whose inside-curve numbers are scanned on a grid.
GRID_SHAPES_IN_ORDER: tuple[str, ...] = ("power", "bell", "bell_log", "sigmoid", "sigmoid_log")


@dataclass(frozen=True)
class ShapeEntry:
    shape: str
    num: tuple[float, ...]


@dataclass(frozen=True)
class ShapeConstants:
    """Mean, spread (ddof = 1) and range of one input, and of its natural log."""

    mean: float
    sd: float
    log_mean: float
    log_sd: float
    lo: float
    hi: float
    log_lo: float
    log_hi: float
    log_range: float


@dataclass(frozen=True)
class ActiveShapes:
    single_candidates: tuple[str, ...]   # "flat" first, then the non-flat shapes in catalogue order
    pair_factors: tuple[str, ...]        # non-flat shapes in catalogue order
    grid_shapes: tuple[str, ...]         # grid shapes present, in GRID_SHAPES_IN_ORDER order


def validate_shape_names(shapes: Sequence[str]) -> None:
    known = set(CATALOGUE_ORDER) | {"flat"}
    unknown = [s for s in shapes if s not in known]
    if unknown:
        raise ValueError(f"unknown shape(s): {', '.join(unknown)}")
    if len(set(shapes)) != len(shapes):
        raise ValueError("duplicate shape names in config")
    if "flat" not in shapes:
        raise ValueError("the shape list must contain flat")
    if len(shapes) < 2:
        raise ValueError("the shape list needs at least one non-flat shape")


def active_shapes(shapes: Sequence[str]) -> ActiveShapes:
    validate_shape_names(shapes)
    non_flat = tuple(s for s in CATALOGUE_ORDER if s in shapes)
    return ActiveShapes(
        single_candidates=("flat",) + non_flat,
        pair_factors=non_flat,
        grid_shapes=tuple(s for s in GRID_SHAPES_IN_ORDER if s in non_flat),
    )


def unit_shape_matrix(entries: Sequence[ShapeEntry], x: np.ndarray, k: ShapeConstants) -> np.ndarray:
    """Unit-amplitude values of each entry at the values x (one column per entry)."""
    out = np.empty((x.shape[0], len(entries)), dtype=np.float64)
    lx = np.log(x)
    for j, entry in enumerate(entries):
        out[:, j] = _unit_shape_column(entry, x, lx, k)
    return out


def _unit_shape_column(entry: ShapeEntry, x: np.ndarray, lx: np.ndarray, k: ShapeConstants) -> np.ndarray:
    s = entry.shape
    n1 = entry.num[0] if len(entry.num) >= 1 else np.nan
    n2 = entry.num[1] if len(entry.num) >= 2 else np.nan
    if s == "linear":
        return (x - k.mean) / k.sd
    if s == "log":
        return (lx - k.log_mean) / k.log_sd
    if s == "quadratic":
        z = (x - k.mean) / k.sd
        return np.cos(n1) * z + np.sin(n1) * z ** 2
    if s == "quadratic_log":
        zl = (lx - k.log_mean) / k.log_sd
        return np.cos(n1) * zl + np.sin(n1) * zl ** 2
    if s == "power":
        return (x / k.hi) ** n1
    if s == "bell":
        return np.exp(-(x - n1) ** 2 / (2.0 * n2 ** 2))
    if s == "bell_log":
        return np.exp(-(lx - n1) ** 2 / (2.0 * n2 ** 2))
    if s == "sigmoid":
        return expit(n2 * (x - n1))
    if s == "sigmoid_log":
        return expit(n2 * (lx - n1))
    raise ValueError(f"no unit formula for shape {s}")


def unit_shape(shape: str, num: tuple[float, ...], x: np.ndarray, k: ShapeConstants) -> np.ndarray:
    return unit_shape_matrix([ShapeEntry(shape, num)], x, k)[:, 0]


def single_columns(shape: str, num: tuple[float, ...], x: np.ndarray, k: ShapeConstants) -> np.ndarray:
    """Columns of a single-input term before its amplitude: two for the quadratics, else one."""
    if shape == "quadratic":
        z = (x - k.mean) / k.sd
        return np.column_stack([z, z ** 2])
    if shape == "quadratic_log":
        zl = (np.log(x) - k.log_mean) / k.log_sd
        return np.column_stack([zl, zl ** 2])
    return unit_shape(shape, num, x, k)[:, None]
