"""Censoring-honest association statistics: the tau interval is a bound, exact, and reduces to scipy."""
import math

import numpy as np
import pytest
from scipy.stats import kendalltau

from analysis.rf_drivers.censored_association import (
    AttainablePKind, DifferenceKind, RangeRelation, Sign, TauStatus, kendall_s_bounds, kendall_tau_interval,
    kendall_tau_interval_brute_force, level_summary, paired_difference, range_relation, sign_count_tail,
    smallest_attainable_p, smallest_attainable_p_two_groups,
)

LIMITS = dict(max_censored=16, max_enumeration_n=8)


def _censor(rng, truth, share):
    """Right-censor a share of *truth*: the recorded number is somewhere at or below the true value."""
    censored = rng.random(len(truth)) < share
    recorded = np.where(censored, truth - rng.uniform(0.0, 2.0, len(truth)) * rng.integers(0, 2, len(truth)), truth)
    return recorded, censored


def _kinds(censored):
    return ["right" if flag else "none" for flag in censored]


# ------------------------------------------------------------------ (a) the interval is a bound
def test_interval_contains_the_true_tau_in_every_random_draw():
    rng = np.random.default_rng(20261013)
    n_draws = contained = 0
    widths = []
    for _ in range(3000):
        n = int(rng.integers(3, 12))
        x = rng.normal(size=n)
        truth = 0.6 * x + rng.normal(size=n)
        recorded, censored = _censor(rng, truth, share=rng.uniform(0.0, 0.9))
        result = kendall_tau_interval(x, recorded, _kinds(censored), **LIMITS)
        assert result.interval_status is TauStatus.OK
        true_tau = kendalltau(x, truth).statistic
        n_draws += 1
        contained += result.tau_min - 1e-12 <= true_tau <= result.tau_max + 1e-12
        widths.append(result.tau_max - result.tau_min)
        assert -1.0 - 1e-12 <= result.tau_min <= result.tau_max <= 1.0 + 1e-12
    assert contained == n_draws == 3000                      # a bound: 100 % containment
    assert max(widths) > 1.0 and min(widths) == 0.0          # heavy censoring is wide, none is a point


def test_interval_contains_the_true_tau_with_tied_plain_values_and_tied_predictors():
    rng = np.random.default_rng(5)
    for _ in range(1500):
        n = int(rng.integers(4, 10))
        x = rng.integers(0, 4, n).astype(float)
        plain_truth = rng.integers(0, 4, n).astype(float)            # ties among the plain values
        censored = rng.random(n) < 0.4
        truth = np.where(censored, plain_truth + rng.uniform(0.01, 0.99, n), plain_truth)  # censored: no tie
        recorded = np.where(censored, np.floor(truth) - rng.integers(0, 3, n), truth)
        result = kendall_tau_interval(x, recorded, _kinds(censored), **LIMITS)
        if result.interval_status is not TauStatus.OK:
            assert result.interval_status in (TauStatus.PREDICTOR_CONSTANT, TauStatus.OUTCOME_CONSTANT)
            continue
        # The denominator of the interval is that of the completed sample only when the completion adds no tie.
        true_tau = kendalltau(x, truth).statistic
        assert result.tau_min - 1e-12 <= true_tau <= result.tau_max + 1e-12


# ------------------------------------------------------------------ (b) no censoring: scipy's tau
def test_without_censoring_the_interval_is_scipys_tau():
    rng = np.random.default_rng(1)
    for ties in (False, True):
        for _ in range(200):
            n = int(rng.integers(3, 12))
            x = rng.integers(0, 5, n).astype(float) if ties else rng.normal(size=n)
            y = rng.integers(0, 5, n).astype(float) if ties else rng.normal(size=n)
            result = kendall_tau_interval(x, y, ["none"] * n, **LIMITS)
            if np.unique(x).size == 1 or np.unique(y).size == 1:
                assert result.interval_status is not TauStatus.OK and math.isnan(result.tau_min)
                continue
            expected = kendalltau(x, y).statistic
            assert result.tau_min == pytest.approx(expected, abs=1e-12)
            assert result.tau_max == pytest.approx(expected, abs=1e-12)
            assert result.tau_plain == pytest.approx(expected, abs=1e-12)
            assert result.n_tau_plain == result.n_interval == n and result.n_right == 0


# ------------------------------------------------------------------ exactness against brute force
def test_exact_method_equals_brute_force_over_all_completions():
    rng = np.random.default_rng(7)
    n_compared = n_free_pairs_would_differ = 0
    for _ in range(400):
        n = int(rng.integers(3, 8))
        x = rng.integers(0, 6, n).astype(float) if rng.random() < 0.3 else rng.normal(size=n)
        y = rng.integers(0, 4, n).astype(float) if rng.random() < 0.3 else rng.normal(size=n)
        censored = rng.random(n) < rng.uniform(0.2, 0.9)
        if np.unique(x).size == 1 or (not censored.any() and np.unique(y).size == 1):
            continue
        if (~censored).sum() >= 2 and np.unique(y[~censored]).size == 1 and not censored.any():
            continue
        result = kendall_tau_interval(x, y, _kinds(censored), **LIMITS)
        if result.interval_status is not TauStatus.OK:
            continue
        low, high = kendall_tau_interval_brute_force(x, y, censored)
        assert result.tau_min == pytest.approx(low, abs=1e-12)
        assert result.tau_max == pytest.approx(high, abs=1e-12)
        n_compared += 1
        # The naive bound (every free pair at its best sign) ignores transitivity; it is wider in some samples.
        s_min, s_max = kendall_s_bounds(x, y, censored, max_censored=16)
        sign_x = np.sign(x[:, None] - x[None, :])
        naive = 0
        for i in range(n):
            for j in range(i + 1, n):
                if not censored[i] and not censored[j]:
                    naive += sign_x[i, j] * np.sign(y[i] - y[j])
                elif censored[i] and censored[j]:
                    naive += abs(sign_x[i, j])
                else:
                    c, p = (i, j) if censored[i] else (j, i)
                    naive += sign_x[c, p] if y[c] >= y[p] else abs(sign_x[c, p])
        assert s_max <= naive
        n_free_pairs_would_differ += s_max < naive
    assert n_compared > 250
    assert n_free_pairs_would_differ > 0          # pairs are not independent: the naive bound is not attained


def test_a_worked_example_by_hand():
    # x ascending. y: 1, >=0, 3. The censored middle value can sit below 1, between 1 and 3, or above 3.
    x, y, censored = [1.0, 2.0, 3.0], [1.0, 0.0, 3.0], [False, True, False]
    # orders (low to high): c,1,3 -> S = -1 +1 +1 = 1 ; 1,c,3 -> 3 ; 1,3,c -> 1
    assert kendall_s_bounds(x, y, censored, max_censored=4) == (1, 3)
    result = kendall_tau_interval(x, y, _kinds(censored), **LIMITS)
    assert (result.tau_min, result.tau_max) == (pytest.approx(1 / 3), pytest.approx(1.0))
    assert result.tau_plain == pytest.approx(1.0) and result.n_tau_plain == 2
    # A bound equal to a plain value: the censored value is above it (no tie is created).
    assert kendall_s_bounds([1.0, 2.0], [5.0, 5.0], [True, False], max_censored=4) == (-1, -1)
    assert kendall_s_bounds([1.0, 2.0], [5.0, 5.0], [False, True], max_censored=4) == (1, 1)
    # Two censored values are free against each other.
    assert kendall_s_bounds([1.0, 2.0], [5.0, 9.0], [True, True], max_censored=4) == (-1, 1)


# ------------------------------------------------------------------ (d) statuses and exclusions
def test_statuses_when_a_tau_cannot_be_given():
    limits = LIMITS
    one = kendall_tau_interval([1.0, 2.0, 3.0], [5.0, 1.0, 2.0], ["none", "indeterminate", "undefined"], **limits)
    assert one.interval_status is TauStatus.FEWER_THAN_2_VALUES and one.plain_status is TauStatus.FEWER_THAN_2_VALUES
    assert math.isnan(one.tau_min) and math.isnan(one.tau_plain) and math.isnan(one.smallest_p)
    assert one.smallest_p_kind is AttainablePKind.NOT_APPLICABLE
    assert (one.n_plain, one.n_right, one.n_indeterminate, one.n_undefined) == (1, 0, 1, 1)

    flat_x = kendall_tau_interval([2.0, 2.0, 2.0], [1.0, 2.0, 3.0], ["none"] * 3, **limits)
    assert flat_x.interval_status is TauStatus.PREDICTOR_CONSTANT and flat_x.plain_status is TauStatus.PREDICTOR_CONSTANT
    flat_y = kendall_tau_interval([1.0, 2.0, 3.0], [4.0, 4.0, 4.0], ["none"] * 3, **limits)
    assert flat_y.interval_status is TauStatus.OUTCOME_CONSTANT and flat_y.plain_status is TauStatus.OUTCOME_CONSTANT

    # One plain value and two bounds: an interval exists, a plain tau does not.
    mixed = kendall_tau_interval([1.0, 2.0, 3.0], [4.0, 1.0, 1.0], ["none", "right", "right"], **limits)
    assert mixed.interval_status is TauStatus.OK and mixed.plain_status is TauStatus.FEWER_THAN_2_VALUES
    assert (mixed.tau_min, mixed.tau_max) == (pytest.approx(-1.0), pytest.approx(1.0))

    # A neuron without a predictor value is counted and left out; its outcome may be anything usable.
    missing = kendall_tau_interval([1.0, np.nan, 3.0, 4.0], [1.0, 9.0, 2.0, 3.0], ["none", "right", "none", "none"],
                                   **limits)
    assert missing.n_predictor_missing == 1 and missing.n_interval == 3 and missing.n_right == 1
    assert missing.tau_min == missing.tau_max == pytest.approx(1.0)
    # A predictor missing where the outcome is not usable is not counted twice.
    assert kendall_tau_interval([np.nan, 1.0], [np.nan, 1.0], ["undefined", "none"], **limits).n_predictor_missing == 0


def test_bad_input_raises():
    with pytest.raises(ValueError, match="Unknown censoring kind"):
        kendall_tau_interval([1.0, 2.0], [1.0, 2.0], ["none", "left"], **LIMITS)
    with pytest.raises(ValueError, match="not a finite number"):
        kendall_tau_interval([1.0, 2.0], [1.0, np.nan], ["none", "right"], **LIMITS)
    with pytest.raises(ValueError, match="infinite"):
        kendall_tau_interval([1.0, np.inf], [1.0, 2.0], ["none", "none"], **LIMITS)
    with pytest.raises(ValueError, match="one length"):
        kendall_tau_interval([1.0], [1.0, 2.0], ["none", "none"], **LIMITS)
    with pytest.raises(ValueError, match="exceed max_censored"):
        kendall_s_bounds([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [True, True, True], max_censored=2)
    with pytest.raises(ValueError, match="differ in length"):
        kendall_s_bounds([1.0, 2.0], [1.0], [True], max_censored=2)
    with pytest.raises(ValueError, match="one-dimensional"):
        kendall_s_bounds([[1.0, 2.0]], [1.0], [True], max_censored=2)
    with pytest.raises(ValueError, match="use the exact method"):
        kendall_tau_interval_brute_force(np.arange(10.0), np.arange(10.0), [True] * 10)
    with pytest.raises(ValueError, match="tau is undefined"):
        kendall_tau_interval_brute_force([1.0, 1.0], [1.0, 2.0], [False, False])


# ------------------------------------------------------------------ what n allows
def test_smallest_attainable_p():
    rng = np.random.default_rng(3)
    for n in range(2, 8):
        x, y = rng.normal(size=n), rng.normal(size=n)
        p, kind = smallest_attainable_p(x, y, max_enumeration_n=8)
        assert kind is AttainablePKind.EXACT_NO_TIES and p == pytest.approx(min(1.0, 2 / math.factorial(n)))
        # the closed form is what the enumeration gives (ask for it by adding a tie-free copy through the tie path)
    assert smallest_attainable_p([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], max_enumeration_n=8)[0] == pytest.approx(1 / 12)
    # With ties the smallest p is enumerated and never below 2 / n!.
    for _ in range(60):
        n = int(rng.integers(3, 8))
        x, y = rng.integers(0, 3, n).astype(float), rng.integers(0, 3, n).astype(float)
        if np.unique(x).size == 1 or np.unique(y).size == 1 or (np.unique(x).size == n and np.unique(y).size == n):
            continue
        p, kind = smallest_attainable_p(x, y, max_enumeration_n=8)
        assert kind is AttainablePKind.EXACT_ENUMERATED_TIES and 2 / math.factorial(n) - 1e-15 <= p <= 1.0
        bound, bound_kind = smallest_attainable_p(x, y, max_enumeration_n=2)
        assert bound_kind is AttainablePKind.LOWER_BOUND_TIES and bound <= p + 1e-15
    # two against two tied values: the 4 extreme arrangements out of 6, by hand
    assert smallest_attainable_p([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], max_enumeration_n=8)[0] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="at least 2 values"):
        smallest_attainable_p([1.0], [1.0], max_enumeration_n=8)
    with pytest.raises(ValueError, match="differ in length"):
        smallest_attainable_p([1.0, 2.0], [1.0], max_enumeration_n=8)
    assert smallest_attainable_p_two_groups(2, 9) == pytest.approx(2 / 55)
    assert smallest_attainable_p_two_groups(1, 1) == 1.0
    with pytest.raises(ValueError, match="at least one value"):
        smallest_attainable_p_two_groups(0, 3)


# ------------------------------------------------------------------ groups
def test_level_summaries_and_range_relations():
    low = level_summary([1.0, 2.0], ["none", "none"])
    high = level_summary([5.0, 6.0], ["none", "none"])
    assert range_relation(low, high) is RangeRelation.A_BELOW_B
    assert range_relation(high, low) is RangeRelation.B_BELOW_A
    assert range_relation(low, level_summary([1.5, 9.0], ["none", "none"])) is RangeRelation.OVERLAP
    # A lower bound in the lower group: its true value may reach into the upper group.
    bounded = level_summary([1.0, 2.0], ["none", "right"])
    assert (bounded.min_low, bounded.min_high, bounded.max_low, bounded.max_high) == (1.0, 1.0, 2.0, math.inf)
    assert range_relation(bounded, high) is RangeRelation.UNKNOWN
    # A lower bound in the upper group keeps the separation: its true value is only higher.
    assert range_relation(low, level_summary([5.0, 6.0], ["right", "none"])) is RangeRelation.A_BELOW_B
    # Overlap can be certain with a bound: a bound above the other group's plain minimum.
    assert range_relation(level_summary([1.0, 7.0], ["none", "right"]), high) is RangeRelation.OVERLAP
    # Only bounds: the smallest true value is unknown from above.
    only_bounds = level_summary([3.0], ["right"])
    assert only_bounds.min_high == math.inf and range_relation(only_bounds, low) is RangeRelation.B_BELOW_A
    assert range_relation(only_bounds, high) is RangeRelation.UNKNOWN
    empty = level_summary([np.nan, 4.0], ["undefined", "indeterminate"])
    assert empty.n_usable == 0 and math.isnan(empty.min_low) and (empty.n_undefined, empty.n_indeterminate) == (1, 1)
    assert range_relation(empty, low) is RangeRelation.NO_VALUES
    with pytest.raises(ValueError, match="not a finite number"):
        level_summary([np.nan], ["none"])
    with pytest.raises(ValueError, match="differ in length"):
        level_summary([1.0, 2.0], ["none"])


# ------------------------------------------------------------------ (c) paired differences
def test_paired_difference_logic():
    assert paired_difference(2.0, "none", 5.0, "none") == (3.0, DifferenceKind.PLAIN, Sign.POSITIVE)
    assert paired_difference(5.0, "none", 2.0, "none") == (-3.0, DifferenceKind.PLAIN, Sign.NEGATIVE)
    assert paired_difference(2.0, "none", 2.0, "none") == (0.0, DifferenceKind.PLAIN, Sign.ZERO)
    # b is a lower bound: b - a is at least the number; the sign is certain only when the number is positive.
    assert paired_difference(2.0, "none", 5.0, "right") == (3.0, DifferenceKind.LOWER_BOUND, Sign.POSITIVE)
    assert paired_difference(5.0, "none", 2.0, "right") == (-3.0, DifferenceKind.LOWER_BOUND, Sign.UNKNOWN)
    assert paired_difference(2.0, "none", 2.0, "right") == (0.0, DifferenceKind.LOWER_BOUND, Sign.UNKNOWN)
    # a is a lower bound: b - a is at most the number.
    assert paired_difference(5.0, "right", 2.0, "none") == (-3.0, DifferenceKind.UPPER_BOUND, Sign.NEGATIVE)
    assert paired_difference(2.0, "right", 5.0, "none") == (3.0, DifferenceKind.UPPER_BOUND, Sign.UNKNOWN)
    # two lower bounds: nothing is known of the difference
    value, kind, sign = paired_difference(2.0, "right", 5.0, "right")
    assert math.isnan(value) and kind is DifferenceKind.TWO_LOWER_BOUNDS and sign is Sign.UNKNOWN
    for kinds, expected in ((("indeterminate", "none"), DifferenceKind.SIDE_INDETERMINATE),
                            (("right", "indeterminate"), DifferenceKind.SIDE_INDETERMINATE),
                            (("undefined", "indeterminate"), DifferenceKind.SIDE_UNDEFINED),
                            (("none", "undefined"), DifferenceKind.SIDE_UNDEFINED),
                            ((None, "none"), DifferenceKind.SIDE_NOT_DESCRIBED),
                            (("none", None), DifferenceKind.SIDE_NOT_DESCRIBED)):
        value, kind, sign = paired_difference(1.0, kinds[0], 2.0, kinds[1])
        assert math.isnan(value) and kind is expected and sign is Sign.UNKNOWN
    with pytest.raises(ValueError, match="not a finite number"):
        paired_difference(math.nan, "none", 1.0, "none")
    with pytest.raises(ValueError, match="Unknown censoring kind"):
        paired_difference(1.0, "left", 1.0, "none")


def test_paired_difference_bounds_hold_for_random_true_values():
    rng = np.random.default_rng(9)
    for _ in range(2000):
        true_a, true_b = rng.normal(size=2)
        cut_a, cut_b = rng.random(2) < 0.5
        a = true_a - rng.uniform(0, 1) if cut_a else true_a
        b = true_b - rng.uniform(0, 1) if cut_b else true_b
        value, kind, sign = paired_difference(a, "right" if cut_a else "none", b, "right" if cut_b else "none")
        truth = true_b - true_a
        if kind is DifferenceKind.PLAIN:
            assert value == pytest.approx(truth)
        elif kind is DifferenceKind.LOWER_BOUND:
            assert truth >= value
        elif kind is DifferenceKind.UPPER_BOUND:
            assert truth <= value
        else:
            assert kind is DifferenceKind.TWO_LOWER_BOUNDS
        if sign is Sign.POSITIVE:
            assert truth > 0
        if sign is Sign.NEGATIVE:
            assert truth < 0


def test_sign_count_tail():
    assert sign_count_tail(5, 0) == (pytest.approx(2 / 32), pytest.approx(2 / 32))
    assert sign_count_tail(0, 1) == (1.0, 1.0)
    tail, smallest = sign_count_tail(8, 2)                 # 2 x P(X >= 8 | 10) = 2 x 56 / 1024
    assert tail == pytest.approx(112 / 1024) and smallest == pytest.approx(2 / 1024)
    assert sign_count_tail(3, 3)[0] == 1.0
    with pytest.raises(ValueError, match="at least one signed difference"):
        sign_count_tail(0, 0)
    with pytest.raises(ValueError, match="cannot be negative"):
        sign_count_tail(-1, 2)
