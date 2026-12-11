"""Preferred / not preferred selection and the means of the group features (analysis.feature_outcomes.preferred_spider.combination)."""
import numpy as np
import pandas as pd
import pytest

from analysis.feature_outcomes.preferred_spider.combination import combine, geometric_mean, select_sets


@pytest.mark.parametrize("n, k", [(6, 3), (10, 3), (21, 3), (31, 4), (50, 5), (51, 6), (100, 10), (70, 7), (263, 27)])
def test_set_size_is_ten_percent_with_at_least_three(n, k):
    top, bot, got = select_sets(np.arange(float(n)), 0.10, 3)
    assert got == k and len(top) == k and len(bot) == k


def test_top_and_bottom_hold_the_extreme_outcomes():
    y = np.array([5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 0.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0])
    top, bot, k = select_sets(y, 0.10, 3)
    assert k == 3
    assert sorted(y[top]) == [27.0, 28.0, 29.0]
    assert sorted(y[bot]) == [0.0, 1.0, 2.0]


def test_ties_keep_input_order():
    top, bot, k = select_sets(np.zeros(10), 0.10, 3)
    assert list(bot) == [0, 1, 2] and list(top) == [7, 8, 9]


def test_too_few_groups_for_two_sets_raises():
    with pytest.raises(ValueError, match="too few"):
        select_sets(np.arange(5.0), 0.10, 3)


def test_non_finite_outcome_raises():
    with pytest.raises(ValueError, match="finite"):
        select_sets(np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0]), 0.10, 3)


def test_geometric_mean_of_area():
    assert geometric_mean(np.array([100.0, 400.0])) == pytest.approx(200.0)
    assert geometric_mean(np.array([5.0, 5.0, 5.0])) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        geometric_mean(np.array([10.0, 0.0]))


def test_combine_uses_arithmetic_means_for_velocity_and_depth_and_geometric_mean_for_area():
    sub = pd.DataFrame({"mean_velocity_mm_s": [10.0, 30.0], "mean_depth_mm": [1.0, 2.0], "geomean_area_mm2": [100.0, 400.0]})
    got = combine(sub)
    assert got == {"mean_velocity_mm_s": pytest.approx(20.0), "mean_depth_mm": pytest.approx(1.5), "geomean_area_mm2": pytest.approx(200.0)}
