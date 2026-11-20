"""Tests for behaviour words, the sigmoid feature check and coverage gaps, on hand-built curves."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.touch_response_curves.curve_description import (
    BehaviourThresholds,
    CoverageSettings,
    CoverageStatus,
    WORDS_NO_CHANGE,
    check_sigmoid_features,
    describe_curve_behaviour,
    find_coverage_gap,
    gap_holds_largest_change,
)

# The plan's P8 proposals and Definitions, stated here because the modules hold no defaults.
THRESHOLDS = BehaviourThresholds(
    interior_extreme_share=0.25,
    quiet_quarter_share=0.10,
    lower_percentile=5.0,
    upper_percentile=95.0,
    grid_points=101,
)
COVERAGE = CoverageSettings(lower_percentile=1.0, upper_percentile=99.0, n_bins=10, sparse_share=0.02)

# Percentiles 5 and 95 of this x are exactly 0 and 1.
UNIT_X = np.linspace(-0.05 / 0.9, 1 + 0.05 / 0.9, 1001)


def words_of(curve) -> str:
    return describe_curve_behaviour(curve, "quadratic", UNIT_X, THRESHOLDS).words


def test_flat_shape_reads_flat_without_looking_at_the_curve():
    description = describe_curve_behaviour(lambda x: x, "flat", UNIT_X, THRESHOLDS)
    assert description.words == "flat"
    assert description.total_change is None


@pytest.mark.parametrize(
    "curve, expected",
    [
        (lambda x: 3.0 * x + 1.0, "rises steadily"),
        (lambda x: -3.0 * x + 1.0, "falls steadily"),
        (lambda x: 1.0 - np.exp(-8.0 * x), "rises, then levels off"),
        (lambda x: np.exp(-8.0 * x), "falls, then levels off"),
        (lambda x: np.exp(8.0 * x), "rises slowly, then quickly"),
        (lambda x: -np.exp(8.0 * x), "falls slowly, then quickly"),
        (lambda x: -((x - 0.6) ** 2), "peak"),
        (lambda x: (x - 0.6) ** 2, "valley"),
    ],
)
def test_each_behaviour_word_on_a_hand_built_curve(curve, expected):
    assert words_of(curve) == expected


def test_peak_needs_the_interior_extreme_above_both_ends_by_the_threshold():
    # Hand computation with vertex v: ends are -v² and -(1-v)², total change max(v², (1-v)²).
    # v = 0.6: ends -0.36 and -0.16, excess over the higher end 0.16, change 0.36, share 44%.
    assert words_of(lambda x: -((x - 0.6) ** 2)) == "peak"
    # v = 0.9: ends -0.81 and -0.01, excess 0.01, change 0.81, share 1.2%: not a peak.
    # Last quarter runs from -(0.15)² to 0 and on to -0.01, a change of 0.0225, share 2.8%.
    assert words_of(lambda x: -((x - 0.9) ** 2)) == "rises, then levels off"


def test_peak_threshold_is_an_argument_not_a_constant():
    strict = BehaviourThresholds(0.50, 0.10, 5.0, 95.0, 101)
    # The share at v = 0.6 is 44%, under a threshold of 50%, and its last quarter is not quiet.
    assert describe_curve_behaviour(lambda x: -((x - 0.6) ** 2), "quadratic", UNIT_X, strict).words == "rises steadily"


def test_small_reversal_takes_the_words_of_its_net_direction():
    # v = 0.8: ends -0.64 and -0.04, excess 0.04, share 6.25%: too small to be a peak, yet
    # not strictly monotonic. The last quarter spans -0.0025, 0, -0.04: a change of 0.04, or 6.25%.
    description = describe_curve_behaviour(lambda x: -((x - 0.8) ** 2), "quadratic", UNIT_X, THRESHOLDS)
    assert description.words == "rises, then levels off"


def test_curve_quiet_at_both_ends_reads_levels_off_by_the_plans_order():
    steep = lambda x: 1.0 / (1.0 + np.exp(-(x - 0.5) / 0.02))
    description = describe_curve_behaviour(steep, "sigmoid", UNIT_X, THRESHOLDS)
    assert description.first_quarter_share < 0.10
    assert description.last_quarter_share < 0.10
    assert description.words == "rises, then levels off"


def test_no_change_between_equal_percentile_limits_is_stated():
    x = np.concatenate((np.full(98, 5.0), [1.0, 9.0]))
    description = describe_curve_behaviour(lambda v: 2.0 * v, "linear", x, THRESHOLDS)
    assert description.words == WORDS_NO_CHANGE


def test_grid_without_points_on_the_quarter_marks_raises():
    with pytest.raises(ValueError, match="multiple of 4"):
        BehaviourThresholds(0.25, 0.10, 5.0, 95.0, 100)


def test_corrupt_x_raises():
    with pytest.raises(ValueError, match="NaN"):
        describe_curve_behaviour(lambda v: v, "linear", np.array([1.0, np.nan]), THRESHOLDS)


def test_non_finite_curve_raises():
    with pytest.raises(ValueError, match="not finite"):
        describe_curve_behaviour(lambda v: v * np.inf, "linear", UNIT_X, THRESHOLDS)


def sigmoid_check(x0, s, L, U, x, y):
    return check_sigmoid_features(
        x0=x0, s=s, L=L, U=U, x=x, y=y,
        lower_percentile=5.0, upper_percentile=95.0, transition_half_widths=2.0,
    )


def test_sigmoid_name_shown_when_transition_and_plateaus_are_visible():
    check = sigmoid_check(0.5, 0.1, 2.0, 8.0, UNIT_X, np.array([0.0, 10.0]))
    assert check.name_is_shown


def test_sigmoid_name_withheld_when_a_plateau_is_outside_the_observed_range():
    # The -7.7 Hz case: firing cannot go below 0, so a fitted plateau there is not visible.
    check = sigmoid_check(0.5, 0.1, -7.7, 8.0, UNIT_X, np.array([0.0, 10.0]))
    assert check.transition_inside_x_range
    assert not check.plateaus_inside_outcome_range
    assert not check.name_is_shown


def test_sigmoid_name_withheld_when_the_transition_leaves_the_percentile_range():
    # x0 + 2s = 1.1 is above the 95th percentile, 1.0.
    check = sigmoid_check(0.9, 0.1, 2.0, 8.0, UNIT_X, np.array([0.0, 10.0]))
    assert not check.transition_inside_x_range
    assert check.plateaus_inside_outcome_range
    assert not check.name_is_shown


def test_falling_sigmoid_plateaus_are_checked_regardless_of_order():
    assert sigmoid_check(0.5, 0.1, 8.0, 2.0, UNIT_X, np.array([0.0, 10.0])).name_is_shown


def test_coverage_gap_found_between_two_clumps():
    rng = np.random.default_rng(101)
    x = np.concatenate((rng.uniform(15, 25, 100), rng.uniform(100, 280, 100)))
    coverage = find_coverage_gap(x, COVERAGE)
    assert coverage.status is CoverageStatus.GAP_FOUND
    assert coverage.gap.lower_x < 100 and coverage.gap.lower_x >= 15
    assert coverage.gap.upper_x <= 110
    assert coverage.gap.first_bin == 1
    assert coverage.gap.n_touches == int(((x >= coverage.gap.lower_x) & (x < coverage.gap.upper_x)).sum())
    assert coverage.gap.last_bin - coverage.gap.first_bin + 1 >= 2


def test_coverage_gap_absent_on_uniform_data():
    x = np.random.default_rng(102).uniform(0, 1, 2000)
    coverage = find_coverage_gap(x, COVERAGE)
    assert coverage.status is CoverageStatus.NO_GAP
    assert coverage.gap is None


def test_largest_gap_is_the_longest_run_of_sparse_bins():
    # Ten bins of width 1 on the uniform base, with sparse runs at bins 2 and 5 to 7.
    rng = np.random.default_rng(103)
    edges = np.arange(11.0)
    sparse_bins = {2, 5, 6, 7}
    x = np.concatenate(
        [rng.uniform(edges[b], edges[b + 1], 0 if b in sparse_bins else 100) for b in range(10)]
    )
    x = np.concatenate((x, [0.0, 10.0]))
    settings = CoverageSettings(0.0, 100.0, 10, 0.02)
    coverage = find_coverage_gap(x, settings)
    assert (coverage.gap.first_bin, coverage.gap.last_bin) == (5, 7)
    assert coverage.gap.n_touches == 0


def test_equal_length_runs_report_the_one_at_lower_x():
    rng = np.random.default_rng(104)
    sparse_bins = {2, 7}
    x = np.concatenate(
        [rng.uniform(b, b + 1, 0 if b in sparse_bins else 100) for b in range(10)] + [np.array([0.0, 10.0])]
    )
    coverage = find_coverage_gap(x, CoverageSettings(0.0, 100.0, 10, 0.02))
    assert coverage.gap.first_bin == 2


def test_no_spread_between_percentiles_is_stated():
    x = np.concatenate((np.full(1000, 3.0), [1.0, 9.0]))
    coverage = find_coverage_gap(x, COVERAGE)
    assert coverage.status is CoverageStatus.NO_SPREAD_BETWEEN_PERCENTILES


def clump_coverage():
    rng = np.random.default_rng(105)
    x = np.concatenate((rng.uniform(0, 10, 500), rng.uniform(40, 100, 500)))
    return find_coverage_gap(x, COVERAGE)


def test_change_inside_the_gap_is_detected_for_a_jump_there():
    coverage = clump_coverage()
    assert coverage.status is CoverageStatus.GAP_FOUND
    jump_at_25 = lambda v: 1.0 / (1.0 + np.exp(-(v - 25.0) / 2.0))
    assert gap_holds_largest_change(jump_at_25, coverage, points_per_bin=10)


def test_change_outside_the_gap_is_not_flagged():
    coverage = clump_coverage()
    jump_at_70 = lambda v: 1.0 / (1.0 + np.exp(-(v - 70.0) / 2.0))
    assert not gap_holds_largest_change(jump_at_70, coverage, points_per_bin=10)


def test_straight_line_bridging_a_gap_is_flagged():
    assert gap_holds_largest_change(lambda v: 2.0 * v + 1.0, clump_coverage(), points_per_bin=10)


def test_asking_about_a_gap_that_does_not_exist_raises():
    x = np.random.default_rng(106).uniform(0, 1, 2000)
    with pytest.raises(ValueError, match="No gap"):
        gap_holds_largest_change(lambda v: v, find_coverage_gap(x, COVERAGE), points_per_bin=10)
