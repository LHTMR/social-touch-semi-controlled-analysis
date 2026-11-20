"""Turn a fitted curve into behaviour words, feature checks and a coverage gap.

Definitions are the plan's. All thresholds arrive as arguments, because config supplies
them (plan's choice P8). Percentiles use numpy's default linear interpolation.

The curve arrives as a plain function of x, so this module does not depend on how it
was fitted. It must not know about files or figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import numpy as np

from analysis.touch_response_curves.curve_shapes import FLAT_SHAPE_NAME

WORDS_FLAT = "flat"
WORDS_PEAK = "peak"
WORDS_VALLEY = "valley"
WORDS_LEVELS_OFF = "{direction}, then levels off"
WORDS_SLOWLY_THEN_QUICKLY = "{direction} slowly, then quickly"
WORDS_STEADILY = "{direction} steadily"
WORDS_NO_CHANGE = "no change between the percentile limits"

# Two change sizes this close count as equal, so a straight line's equal-sized changes
# do not compete on rounding error. Numerical guard, not a modelling choice.
_EQUAL_CHANGE_RELATIVE_TOLERANCE = 1e-9

CurveFunction = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class BehaviourThresholds:
    """Settings of the behaviour words.

    ``interior_extreme_share``: an interior extreme must exceed both ends by this share
    of the curve's total change to be a peak or valley. ``quiet_quarter_share``: a
    quarter of the range holding under this share of the change is levelled off.
    ``grid_points`` must put grid points on the quarter marks.
    """

    interior_extreme_share: float
    quiet_quarter_share: float
    lower_percentile: float
    upper_percentile: float
    grid_points: int

    def __post_init__(self) -> None:
        if not 0 < self.interior_extreme_share < 1:
            raise ValueError(f"interior_extreme_share out of (0, 1): {self.interior_extreme_share}")
        if not 0 < self.quiet_quarter_share < 1:
            raise ValueError(f"quiet_quarter_share out of (0, 1): {self.quiet_quarter_share}")
        if not 0 <= self.lower_percentile < self.upper_percentile <= 100:
            raise ValueError(f"Bad percentiles: {self.lower_percentile}, {self.upper_percentile}")
        if self.grid_points < 5 or (self.grid_points - 1) % 4 != 0:
            raise ValueError(f"grid_points - 1 must be a multiple of 4, got {self.grid_points}")


@dataclass(frozen=True)
class BehaviourDescription:
    """Words for a curve, and the shares they were decided on (None for flat)."""

    words: str
    grid_lower_x: float
    grid_upper_x: float
    total_change: Optional[float]
    first_quarter_share: Optional[float]
    last_quarter_share: Optional[float]


def _validate_x(x: np.ndarray) -> None:
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"x must be non-empty 1D, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x holds NaN or infinite values")


def _extreme_type(curve_on_grid: np.ndarray, required_excess: float) -> Optional[str]:
    """Return peak, valley or None. Having both cannot arise from the six shapes, so raises."""
    interior = curve_on_grid[1:-1]
    first, last = curve_on_grid[0], curve_on_grid[-1]
    is_peak = interior.max() - max(first, last) >= required_excess
    is_valley = min(first, last) - interior.min() >= required_excess
    if is_peak and is_valley:
        raise ValueError("Curve has both a peak and a valley; words are not defined for it")
    if is_peak:
        return WORDS_PEAK
    if is_valley:
        return WORDS_VALLEY
    return None


def describe_curve_behaviour(
    curve: CurveFunction, shape_name: str, x: np.ndarray, thresholds: BehaviourThresholds
) -> BehaviourDescription:
    """Return the behaviour words of a curve between the percentile limits of x.

    Tests run in the plan's order, so a curve quiet in both its first and last quarter
    reads "levels off". A curve reversing by less than the peak threshold is not
    strictly monotonic. The plan leaves that case open, so it takes the words of its net
    direction. A curve with no change on the grid (for example equal percentile limits)
    gets ``WORDS_NO_CHANGE``, since no direction exists to describe.
    """
    _validate_x(x)
    lower_x, upper_x = np.percentile(x, (thresholds.lower_percentile, thresholds.upper_percentile))
    if shape_name == FLAT_SHAPE_NAME:
        return BehaviourDescription(WORDS_FLAT, float(lower_x), float(upper_x), None, None, None)

    grid = np.linspace(lower_x, upper_x, thresholds.grid_points)
    curve_on_grid = curve(grid)
    if not np.all(np.isfinite(curve_on_grid)):
        raise ValueError(f"Curve {shape_name} is not finite on its grid")
    total_change = float(np.ptp(curve_on_grid))
    if total_change == 0:
        return BehaviourDescription(WORDS_NO_CHANGE, float(lower_x), float(upper_x), 0.0, None, None)

    quarter_end = (thresholds.grid_points - 1) // 4
    first_share = float(np.ptp(curve_on_grid[: quarter_end + 1]) / total_change)
    last_share = float(np.ptp(curve_on_grid[-(quarter_end + 1) :]) / total_change)

    extreme = _extreme_type(curve_on_grid, thresholds.interior_extreme_share * total_change)
    if extreme is not None:
        words = extreme
    else:
        direction = "rises" if curve_on_grid[-1] > curve_on_grid[0] else "falls"
        if last_share < thresholds.quiet_quarter_share:
            words = WORDS_LEVELS_OFF.format(direction=direction)
        elif first_share < thresholds.quiet_quarter_share:
            words = WORDS_SLOWLY_THEN_QUICKLY.format(direction=direction)
        else:
            words = WORDS_STEADILY.format(direction=direction)
    return BehaviourDescription(
        words, float(lower_x), float(upper_x), total_change, first_share, last_share
    )


@dataclass(frozen=True)
class SigmoidFeatureCheck:
    """Whether the name "sigmoidal" may appear in a sentence, and why not if not."""

    transition_inside_x_range: bool
    plateaus_inside_outcome_range: bool

    @property
    def name_is_shown(self) -> bool:
        return self.transition_inside_x_range and self.plateaus_inside_outcome_range


def check_sigmoid_features(
    x0: float,
    s: float,
    L: float,
    U: float,
    x: np.ndarray,
    y: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
    transition_half_widths: float,
) -> SigmoidFeatureCheck:
    """Check a sigmoid's features are visible in the data.

    ``x0 ± transition_half_widths * s`` must lie inside the percentile limits of x, and
    both plateaus inside the observed outcome range.
    """
    _validate_x(x)
    if y.ndim != 1 or y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("y must be non-empty, 1D and finite")
    if not s > 0:
        raise ValueError(f"Sigmoid width must be > 0, got {s}")
    lower_x, upper_x = np.percentile(x, (lower_percentile, upper_percentile))
    half_width = transition_half_widths * s
    return SigmoidFeatureCheck(
        transition_inside_x_range=bool(lower_x <= x0 - half_width and x0 + half_width <= upper_x),
        plateaus_inside_outcome_range=bool(
            y.min() <= min(L, U) and max(L, U) <= y.max()
        ),
    )


class CoverageStatus(str, Enum):
    """Whether a coverage gap exists, or whether it could not be looked for."""

    GAP_FOUND = "gap_found"
    NO_GAP = "no_gap"
    NO_SPREAD_BETWEEN_PERCENTILES = "no_spread_between_percentiles"


@dataclass(frozen=True)
class CoverageSettings:
    """Equal-width bins between two percentiles of x; a sparse bin holds under the share."""

    lower_percentile: float
    upper_percentile: float
    n_bins: int
    sparse_share: float

    def __post_init__(self) -> None:
        if not 0 <= self.lower_percentile < self.upper_percentile <= 100:
            raise ValueError(f"Bad percentiles: {self.lower_percentile}, {self.upper_percentile}")
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {self.n_bins}")
        if not 0 < self.sparse_share < 1:
            raise ValueError(f"sparse_share out of (0, 1): {self.sparse_share}")


@dataclass(frozen=True)
class CoverageGap:
    """A run of adjacent sparse bins, with its limits and how many touches it holds."""

    lower_x: float
    upper_x: float
    n_touches: int
    first_bin: int
    last_bin: int


@dataclass(frozen=True)
class CoverageResult:
    """Outcome of the gap search. ``gap`` is set only for ``GAP_FOUND``."""

    status: CoverageStatus
    gap: Optional[CoverageGap]
    bin_edges: Optional[tuple[float, ...]]


def find_coverage_gap(x: np.ndarray, settings: CoverageSettings) -> CoverageResult:
    """Return the largest run of adjacent bins each holding under the sparse share of touches.

    The share counts all touches, including those outside the percentile limits. When
    two runs have the same number of bins, the one at lower x is reported.
    """
    _validate_x(x)
    lower_x, upper_x = np.percentile(x, (settings.lower_percentile, settings.upper_percentile))
    if not upper_x > lower_x:
        return CoverageResult(CoverageStatus.NO_SPREAD_BETWEEN_PERCENTILES, None, None)

    counts, edges = np.histogram(x, bins=settings.n_bins, range=(lower_x, upper_x))
    is_sparse = counts < settings.sparse_share * x.size
    best_first, best_length = None, 0
    run_first = None
    for index, sparse in enumerate(np.append(is_sparse, False)):
        if sparse and run_first is None:
            run_first = index
        elif not sparse and run_first is not None:
            if index - run_first > best_length:
                best_first, best_length = run_first, index - run_first
            run_first = None

    bin_edges = tuple(float(edge) for edge in edges)
    if best_first is None:
        return CoverageResult(CoverageStatus.NO_GAP, None, bin_edges)
    last = best_first + best_length - 1
    gap = CoverageGap(
        lower_x=bin_edges[best_first],
        upper_x=bin_edges[last + 1],
        n_touches=int(counts[best_first : last + 1].sum()),
        first_bin=best_first,
        last_bin=last,
    )
    return CoverageResult(CoverageStatus.GAP_FOUND, gap, bin_edges)


def _curve_change_over_bins(
    curve: CurveFunction, edges: np.ndarray, first_bin: int, last_bin: int, points_per_bin: int
) -> float:
    n_points = (last_bin - first_bin + 1) * points_per_bin + 1
    grid = np.linspace(edges[first_bin], edges[last_bin + 1], n_points)
    return float(np.ptp(curve(grid)))


def gap_holds_largest_change(
    curve: CurveFunction, coverage: CoverageResult, points_per_bin: int
) -> bool:
    """Return whether the curve changes as much inside the gap as anywhere else.

    The plan's "largest change falls inside it" is read as: no window of the gap's width
    along the binned range holds more change than the gap. A straight line changes
    equally everywhere, so it counts: its stretch across the gap is as unsupported as
    any curve's, which is the risk the sentence must flag.
    """
    if coverage.status is not CoverageStatus.GAP_FOUND:
        raise ValueError(f"No gap to compare: status {coverage.status}")
    if points_per_bin < 1:
        raise ValueError(f"points_per_bin must be >= 1, got {points_per_bin}")
    edges = np.array(coverage.bin_edges)
    n_bins = edges.size - 1
    width = coverage.gap.last_bin - coverage.gap.first_bin
    change_in_gap = _curve_change_over_bins(
        curve, edges, coverage.gap.first_bin, coverage.gap.last_bin, points_per_bin
    )
    largest_change = max(
        _curve_change_over_bins(curve, edges, first, first + width, points_per_bin)
        for first in range(n_bins - width)
    )
    return change_in_gap >= largest_change * (1.0 - _EQUAL_CHANGE_RELATIVE_TOLERANCE)
