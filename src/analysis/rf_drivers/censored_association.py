"""Association statistics that stay honest when some values are only lower bounds.

Nothing here reads a file. The functions take numbers and the censoring kind of
each (``none``: the value; ``right``: the true value is at or above the number;
``indeterminate`` / ``undefined``: no usable number) and return numbers with a
status from a closed enum whenever a number cannot be given.

* :func:`kendall_tau_interval`: Kendall's tau-b between a predictor and an
  outcome with right-censored values, as the interval ``[tau_min, tau_max]``
  over every completion of the censored values, plus tau on the plain values
  alone.
* :func:`smallest_attainable_p`: the smallest two-sided p the exact permutation
  distribution of tau can produce for the values at hand (what the sample size
  allows, whatever the data say).
* :func:`level_summary`, :func:`range_relation`: what is known of the range of
  a group of values, and whether two groups' ranges overlap, are separated or
  cannot be told.
* :func:`paired_difference`: ``b - a`` of two values of one neuron with the
  censoring logic (the difference of two lower bounds is indeterminate).
* :func:`sign_count_tail`: exact two-sided binomial tail of a sign count.

The tau interval, precisely
---------------------------
A *completion* replaces every right-censored value by a real number at or above
its bound, **without creating a tie**: the completed value differs from every
plain value and from every other completed value (the outcomes are continuous
quantities, for which a tie has probability zero; ties among the plain values
are kept as observed). Over completions the denominator of tau-b is constant
(it depends only on the ties of the predictor and on the ties among the plain
values), so the extremes of tau-b are the extremes of the numerator
``S = sum over pairs of sign(x_i - x_j) sign(y_i - y_j)``.

The pairs are not independent (if ``a < b`` and ``b < c`` then ``a < c``), so
the extremes of ``S`` are **not** obtained by setting every free pair to its
best sign. They are computed exactly by a dynamic programme that builds the
completed order from the lowest value upwards. A state is (number of plain
levels already placed, set of censored values already placed); placing a value
on top of the values below it adds ``sum over the values below of
sign(x_new - x_below)`` to ``S``, which depends on the state only, not on the
order in which the state was reached. A censored value may be placed once every
plain level at or below its bound is placed. Every completion is one path
through the states and every path is a completion (values can always be chosen
inside a gap between two plain levels, each at or above its own bound), hence
the maximum and the minimum over paths are **attained**: the interval is exact,
not an outer bound. The cost is ``(levels + 1) x 2^censored x (censored + 1)``.

:func:`kendall_tau_interval_brute_force` enumerates the completions as orders
and calls scipy on each; the tests compare the two on small samples.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np
from scipy.stats import binom, kendalltau

from analysis.rf_drivers.descriptors import CensorKind


class TauStatus(str, Enum):
    """Why a tau is, or is not, a number."""

    OK = "ok"
    FEWER_THAN_2_VALUES = "fewer_than_2_values"
    PREDICTOR_CONSTANT = "predictor_is_constant_over_the_values"
    OUTCOME_CONSTANT = "outcome_is_constant_over_the_values"


class AttainablePKind(str, Enum):
    """How the smallest attainable two-sided permutation p was obtained."""

    EXACT_NO_TIES = "exact_2_over_n_factorial_no_ties"
    EXACT_ENUMERATED_TIES = "exact_enumerated_with_ties"
    LOWER_BOUND_TIES = "at_least_2_over_n_factorial_ties_present"
    NOT_APPLICABLE = "not_applicable_no_tau_on_plain_values"


class RangeRelation(str, Enum):
    """What the recorded numbers establish about the ranges of two groups of values."""

    A_BELOW_B = "separated_first_below_second"
    B_BELOW_A = "separated_second_below_first"
    OVERLAP = "overlap"
    UNKNOWN = "depends_on_the_unknown_true_values"
    NO_VALUES = "a_group_has_no_usable_value"


class DifferenceKind(str, Enum):
    """What the paired difference ``b - a`` of two censored values is."""

    PLAIN = "plain"
    LOWER_BOUND = "lower_bound"                     # a plain, b a lower bound: the difference is at least the number
    UPPER_BOUND = "upper_bound"                     # a a lower bound, b plain: the difference is at most the number
    TWO_LOWER_BOUNDS = "indeterminate_difference_of_two_lower_bounds"
    SIDE_INDETERMINATE = "indeterminate_a_side_is_indeterminate"
    SIDE_UNDEFINED = "undefined_a_side_is_undefined"
    SIDE_NOT_DESCRIBED = "a_side_has_no_described_cell"


class Sign(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    ZERO = "zero"
    UNKNOWN = "unknown"


_KINDS = tuple(kind.value for kind in CensorKind)
_USABLE = (CensorKind.NONE.value, CensorKind.RIGHT.value)


def _check_kinds(kinds: Sequence[str]) -> list[str]:
    kinds = [kind.value if isinstance(kind, CensorKind) else kind for kind in kinds]
    unknown = sorted({str(kind) for kind in kinds if kind not in _KINDS})
    if unknown:
        raise ValueError(f"Unknown censoring kind(s) {unknown}; expected one of {_KINDS}.")
    return kinds


def _as_finite(values: Sequence[float], what: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional, got shape {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{what} holds a non-finite number.")
    return array


# ------------------------------------------------------------------ Kendall numerator bounds
def kendall_s_bounds(x: Sequence[float], y: Sequence[float], right_censored: Sequence[bool], *,
                     max_censored: int) -> tuple[int, int]:
    """Exact minimum and maximum of Kendall's numerator ``S`` over tie-free completions (module docstring)."""
    x = _as_finite(x, "x")
    y = _as_finite(y, "y")
    censored = np.asarray(right_censored, dtype=bool)
    if not (len(x) == len(y) == len(censored)):
        raise ValueError(f"x, y and right_censored differ in length: {len(x)}, {len(y)}, {len(censored)}.")
    censored_index = np.flatnonzero(censored)
    n_censored = len(censored_index)
    if n_censored > max_censored:
        raise ValueError(f"{n_censored} right-censored values exceed max_censored={max_censored}: the exact "
                         f"interval costs 2^censored states.")
    sign_x = np.sign(x[:, None] - x[None, :]).astype(np.int64)
    levels = np.unique(y[~censored])                      # ascending distinct plain values
    members = [np.flatnonzero(~censored & (y == level)) for level in levels]
    n_levels = len(levels)
    # below_levels[k][p]: sum of sign(x_p - x_q) over the plain values q of the first k levels.
    below_levels = np.zeros((n_levels + 1, len(x)), dtype=np.int64)
    for k, group in enumerate(members):
        below_levels[k + 1] = below_levels[k] + sign_x[:, group].sum(axis=1)
    # A censored value sits above every plain level at or below its bound.
    needed = [int(np.searchsorted(levels, y[j], side="right")) for j in censored_index]
    n_masks = 1 << n_censored
    # below_mask[c][mask]: sum of sign(x_c - x_q) over the censored values q in mask.
    between = sign_x[np.ix_(censored_index, censored_index)]
    below_mask = np.zeros((n_censored, n_masks), dtype=np.int64)
    for mask in range(1, n_masks):
        low = (mask & -mask).bit_length() - 1
        below_mask[:, mask] = below_mask[:, mask & (mask - 1)] + between[:, low]
    # level_gain[k][mask]: S added by placing plain level k on top of levels < k and the censored values in mask.
    unreached = np.iinfo(np.int64).min
    best = np.full((n_levels + 1, n_masks), unreached, dtype=np.int64)
    worst = np.full((n_levels + 1, n_masks), np.iinfo(np.int64).max, dtype=np.int64)
    best[0, 0] = worst[0, 0] = 0
    level_vs_censored = [sign_x[np.ix_(group, censored_index)].sum(axis=0) for group in members]
    for k in range(n_levels + 1):
        for mask in range(n_masks):
            if best[k, mask] == unreached:
                continue
            for c in range(n_censored):
                bit = 1 << c
                if mask & bit or needed[c] > k:
                    continue
                gain = below_levels[k, censored_index[c]] + below_mask[c, mask]
                target = mask | bit
                best[k, target] = max(best[k, target], best[k, mask] + gain)
                worst[k, target] = min(worst[k, target], worst[k, mask] + gain)
            if k < n_levels:
                group = members[k]
                gain = int(below_levels[k, group].sum())
                gain += int(sum(level_vs_censored[k][c] for c in range(n_censored) if mask & (1 << c)))
                best[k + 1, mask] = max(best[k + 1, mask], best[k, mask] + gain)
                worst[k + 1, mask] = min(worst[k + 1, mask], worst[k, mask] + gain)
    if best[n_levels, n_masks - 1] == unreached:
        raise AssertionError("The completed order was not reached; the dynamic programme is inconsistent.")
    return int(worst[n_levels, n_masks - 1]), int(best[n_levels, n_masks - 1])


def _tied_pairs(values: np.ndarray) -> int:
    _, counts = np.unique(values, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


@dataclass(frozen=True)
class TauInterval:
    """Kendall's tau-b of a predictor against a partly right-censored outcome."""

    n_plain: int
    n_right: int
    n_indeterminate: int
    n_undefined: int
    n_predictor_missing: int          # usable outcome, no predictor value: left out of both taus
    n_interval: int                   # values entering the interval (plain + right, predictor present)
    tau_min: float
    tau_max: float
    interval_status: TauStatus
    n_tau_plain: int                  # plain values with a predictor value
    tau_plain: float
    plain_status: TauStatus
    smallest_p: float
    smallest_p_kind: AttainablePKind


def _plain_tau(x: np.ndarray, y: np.ndarray) -> tuple[float, TauStatus]:
    if len(x) < 2:
        return math.nan, TauStatus.FEWER_THAN_2_VALUES
    if np.unique(x).size == 1:
        return math.nan, TauStatus.PREDICTOR_CONSTANT
    if np.unique(y).size == 1:
        return math.nan, TauStatus.OUTCOME_CONSTANT
    tau = float(kendalltau(x, y, variant="b").statistic)
    if not math.isfinite(tau):
        raise AssertionError("scipy returned a non-finite tau for non-constant inputs.")
    return tau, TauStatus.OK


def kendall_tau_interval(predictor: Sequence[float], outcome: Sequence[float], kinds: Sequence[str], *,
                         max_censored: int, max_enumeration_n: int) -> TauInterval:
    """Tau-b as an interval over the completions of the right-censored outcomes, and on the plain values.

    *predictor* may hold NaN (no predictor value for that neuron): such an entry
    is counted in ``n_predictor_missing`` when its outcome is usable and enters
    no tau. *outcome* must be finite where its kind is ``none`` or ``right``.
    Indeterminate and undefined outcomes are excluded and counted.
    """
    kinds = _check_kinds(kinds)
    predictor = np.asarray(predictor, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if not (predictor.ndim == outcome.ndim == 1 and len(predictor) == len(outcome) == len(kinds)):
        raise ValueError("predictor, outcome and kinds must be one-dimensional and of one length.")
    kind_array = np.array(kinds, dtype=object)
    usable = np.isin(kind_array, _USABLE)
    if not np.isfinite(outcome[usable]).all():
        raise ValueError("An outcome of kind 'none' or 'right' is not a finite number.")
    if np.isinf(predictor).any():
        raise ValueError("The predictor holds an infinite value.")
    present = usable & ~np.isnan(predictor)
    x, y = predictor[present], outcome[present]
    censored = kind_array[present] == CensorKind.RIGHT.value
    n = len(x)
    tau_min = tau_max = math.nan
    if n < 2:
        status = TauStatus.FEWER_THAN_2_VALUES
    elif np.unique(x).size == 1:
        status = TauStatus.PREDICTOR_CONSTANT
    else:
        pairs = n * (n - 1) // 2
        untied_y = pairs - _tied_pairs(y[~censored])
        if untied_y == 0:
            status = TauStatus.OUTCOME_CONSTANT
        else:
            s_min, s_max = kendall_s_bounds(x, y, censored, max_censored=max_censored)
            denominator = math.sqrt((pairs - _tied_pairs(x)) * untied_y)
            tau_min, tau_max, status = s_min / denominator, s_max / denominator, TauStatus.OK
    tau_plain, plain_status = _plain_tau(x[~censored], y[~censored])
    if plain_status is TauStatus.OK:
        smallest_p, p_kind = smallest_attainable_p(x[~censored], y[~censored], max_enumeration_n=max_enumeration_n)
    else:
        smallest_p, p_kind = math.nan, AttainablePKind.NOT_APPLICABLE
    return TauInterval(
        n_plain=int((kind_array == CensorKind.NONE.value).sum()),
        n_right=int((kind_array == CensorKind.RIGHT.value).sum()),
        n_indeterminate=int((kind_array == CensorKind.INDETERMINATE.value).sum()),
        n_undefined=int((kind_array == CensorKind.UNDEFINED.value).sum()),
        n_predictor_missing=int((usable & np.isnan(predictor)).sum()),
        n_interval=n, tau_min=tau_min, tau_max=tau_max, interval_status=status,
        n_tau_plain=int((~censored).sum()), tau_plain=tau_plain, plain_status=plain_status,
        smallest_p=smallest_p, smallest_p_kind=p_kind)


def kendall_tau_interval_brute_force(x: Sequence[float], y: Sequence[float],
                                     right_censored: Sequence[bool]) -> tuple[float, float]:
    """``(tau_min, tau_max)`` by enumerating every tie-free completion as an order (factorial cost; for tests).

    Independent of :func:`kendall_s_bounds`: an order of the plain levels and
    the censored values is kept when the plain levels ascend and every censored
    value sits above all plain levels at or below its bound; tau-b of each kept
    order is scipy's.
    """
    x = _as_finite(x, "x")
    y = _as_finite(y, "y")
    censored = np.asarray(right_censored, dtype=bool)
    levels = np.unique(y[~censored])
    items = [("level", k) for k in range(len(levels))] + [("censored", j) for j in np.flatnonzero(censored)]
    if len(items) > 9:
        raise ValueError(f"Brute force over {len(items)} items is {math.factorial(len(items))} orders; use the "
                         f"exact method.")
    taus = []
    for order in itertools.permutations(range(len(items))):
        rank = np.empty(len(x))
        level_position = {}
        feasible, last_level = True, -1
        for position, item in enumerate(order):
            kind, index = items[item]
            if kind == "level":
                if index != last_level + 1:
                    feasible = False
                    break
                last_level = index
                level_position[index] = position
                rank[~censored & (y == levels[index])] = position
            else:
                # every plain level at or below the bound must already be placed
                if int(np.searchsorted(levels, y[index], side="right")) > last_level + 1:
                    feasible = False
                    break
                rank[index] = position
        if not feasible:
            continue
        tau = kendalltau(x, rank, variant="b").statistic
        if not math.isfinite(tau):
            raise ValueError("tau is undefined for this sample (a constant predictor or outcome).")
        taus.append(float(tau))
    if not taus:
        raise AssertionError("No completion was enumerated.")
    return min(taus), max(taus)


# ------------------------------------------------------------------ what n allows
def smallest_attainable_p(x: Sequence[float], y: Sequence[float], *, max_enumeration_n: int
                          ) -> tuple[float, AttainablePKind]:
    """Smallest two-sided p of the exact permutation test of Kendall's tau for these values.

    It is the probability, when the outcomes are permuted against the
    predictor, of the most extreme ``|S|`` there is. Without ties it is
    ``2 / n!``. With ties it is enumerated for ``n <= max_enumeration_n``;
    beyond that ``2 / n!`` is returned and labelled as a lower bound (with a
    tie, at least two permutations give each extreme arrangement, so the
    smallest p is at least ``2 / n!``).
    """
    x = _as_finite(x, "x")
    y = _as_finite(y, "y")
    n = len(x)
    if n != len(y):
        raise ValueError(f"x and y differ in length: {n}, {len(y)}.")
    if n < 2 or np.unique(x).size == 1 or np.unique(y).size == 1:
        raise ValueError("The permutation distribution needs at least 2 values and a non-constant predictor "
                         "and outcome.")
    closed_form = min(1.0, 2.0 / math.factorial(n))
    if np.unique(x).size == n and np.unique(y).size == n:
        return closed_form, AttainablePKind.EXACT_NO_TIES
    if n > max_enumeration_n:
        return closed_form, AttainablePKind.LOWER_BOUND_TIES
    permutations = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
    first, second = np.triu_indices(n, k=1)
    sign_x = np.sign(x[first] - x[second])
    permuted = y[permutations]
    s = (np.sign(permuted[:, first] - permuted[:, second]) * sign_x[None, :]).sum(axis=1)
    extreme = np.abs(s).max()
    return float((np.abs(s) == extreme).mean()), AttainablePKind.EXACT_ENUMERATED_TIES


def smallest_attainable_p_two_groups(n_first: int, n_second: int) -> float:
    """Smallest two-sided p of an exact rank permutation test between two groups of distinct values.

    ``2 / C(n, k)``: one arrangement puts the first group entirely below the
    second, one entirely above. 2 against 9 gives 2 / 55 = 0.036.
    """
    if n_first < 1 or n_second < 1:
        raise ValueError(f"Both groups need at least one value, got {n_first} and {n_second}.")
    return min(1.0, 2.0 / math.comb(n_first + n_second, n_first))


# ------------------------------------------------------------------ groups of values
@dataclass(frozen=True)
class LevelSummary:
    """What the recorded numbers of one group establish about the group's true values.

    The smallest true value lies in ``[min_low, min_high]`` and the largest in
    ``[max_low, max_high]``; ``min_high`` is infinite without a plain value and
    ``max_high`` is infinite with a lower bound in the group.
    """

    n_plain: int
    n_right: int
    n_indeterminate: int
    n_undefined: int
    min_low: float
    min_high: float
    max_low: float
    max_high: float

    @property
    def n_usable(self) -> int:
        return self.n_plain + self.n_right


def level_summary(values: Sequence[float], kinds: Sequence[str]) -> LevelSummary:
    kinds = np.array(_check_kinds(kinds), dtype=object)
    values = np.asarray(values, dtype=float)
    if values.shape != kinds.shape:
        raise ValueError("values and kinds differ in length.")
    plain = values[kinds == CensorKind.NONE.value]
    bounds = values[kinds == CensorKind.RIGHT.value]
    if not (np.isfinite(plain).all() and np.isfinite(bounds).all()):
        raise ValueError("A value of kind 'none' or 'right' is not a finite number.")
    recorded = np.concatenate([plain, bounds])
    counts = dict(n_plain=len(plain), n_right=len(bounds),
                  n_indeterminate=int((kinds == CensorKind.INDETERMINATE.value).sum()),
                  n_undefined=int((kinds == CensorKind.UNDEFINED.value).sum()))
    if len(recorded) == 0:
        return LevelSummary(**counts, min_low=math.nan, min_high=math.nan, max_low=math.nan, max_high=math.nan)
    return LevelSummary(
        **counts, min_low=float(recorded.min()),
        min_high=float(plain.min()) if len(plain) else math.inf,
        max_low=float(recorded.max()),
        max_high=math.inf if len(bounds) else float(plain.max()))


def range_relation(first: LevelSummary, second: LevelSummary) -> RangeRelation:
    """Whether the true ranges ``[min, max]`` of two groups are separated, overlap, or cannot be told."""
    if first.n_usable == 0 or second.n_usable == 0:
        return RangeRelation.NO_VALUES
    if first.max_high < second.min_low:
        return RangeRelation.A_BELOW_B
    if second.max_high < first.min_low:
        return RangeRelation.B_BELOW_A
    if first.max_low >= second.min_high and second.max_low >= first.min_high:
        return RangeRelation.OVERLAP
    return RangeRelation.UNKNOWN


# ------------------------------------------------------------------ paired differences
def _sign_of(value: float) -> Sign:
    return Sign.POSITIVE if value > 0 else Sign.NEGATIVE if value < 0 else Sign.ZERO


def paired_difference(value_a: Optional[float], kind_a: Optional[str], value_b: Optional[float],
                      kind_b: Optional[str]) -> tuple[float, DifferenceKind, Sign]:
    """``b - a`` with its kind and the sign that is certain.

    A kind of ``None`` says the side has no described cell. A plain value minus
    a lower bound is an upper bound of the difference, a lower bound minus a
    plain value a lower bound; the sign is known only when the bound lies on
    the far side of zero. Two lower bounds leave the difference indeterminate.
    The number is NaN exactly when the kind is not plain / lower / upper bound.
    """
    if kind_a is None or kind_b is None:
        return math.nan, DifferenceKind.SIDE_NOT_DESCRIBED, Sign.UNKNOWN
    kind_a, kind_b = _check_kinds([kind_a, kind_b])
    undefined, indeterminate = CensorKind.UNDEFINED.value, CensorKind.INDETERMINATE.value
    if undefined in (kind_a, kind_b):
        return math.nan, DifferenceKind.SIDE_UNDEFINED, Sign.UNKNOWN
    if indeterminate in (kind_a, kind_b):
        return math.nan, DifferenceKind.SIDE_INDETERMINATE, Sign.UNKNOWN
    if value_a is None or value_b is None or not (math.isfinite(value_a) and math.isfinite(value_b)):
        raise ValueError(f"A value of kind 'none' or 'right' is not a finite number: {value_a!r}, {value_b!r}.")
    right = CensorKind.RIGHT.value
    if kind_a == right and kind_b == right:
        return math.nan, DifferenceKind.TWO_LOWER_BOUNDS, Sign.UNKNOWN
    difference = float(value_b) - float(value_a)
    if kind_b == right:
        return difference, DifferenceKind.LOWER_BOUND, Sign.POSITIVE if difference > 0 else Sign.UNKNOWN
    if kind_a == right:
        return difference, DifferenceKind.UPPER_BOUND, Sign.NEGATIVE if difference < 0 else Sign.UNKNOWN
    return difference, DifferenceKind.PLAIN, _sign_of(difference)


def sign_count_tail(n_positive: int, n_negative: int) -> tuple[float, float]:
    """``(tail, smallest attainable tail)`` of a sign count under a fair coin, two-sided and exact.

    ``tail`` = P(a count at least as lopsided as the one seen); the smallest
    attainable is the tail of a unanimous count, ``2 x 0.5^m`` (1 for m = 1).
    Zero differences are not part of the count. Description, not a test: the
    neurons share participants and sites.
    """
    if n_positive < 0 or n_negative < 0:
        raise ValueError(f"Counts cannot be negative: {n_positive}, {n_negative}.")
    m = n_positive + n_negative
    if m == 0:
        raise ValueError("A sign count needs at least one signed difference.")
    larger = max(n_positive, n_negative)
    tail = min(1.0, 2.0 * float(binom.sf(larger - 1, m, 0.5)))
    return tail, min(1.0, 2.0 * 0.5 ** m)
