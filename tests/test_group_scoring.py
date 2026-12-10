"""Tests for hiding one group at a time: no trace of a hidden group, the tie rule, failures."""

from __future__ import annotations

from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves import group_scoring
from analysis.touch_response_curves.curve_shapes import (
    CURVE_SHAPES,
    FitStatus,
    ShapeFit,
    SolverSettings,
    fit_shape_on_training_touches,
    select_curve_shapes,
)
from analysis.touch_response_curves.group_scoring import (
    GroupCurveSetStatus,
    HidingRule,
    baseline_squared_errors,
    compare_shapes,
    explain_why_curve_set_has_no_score,
    held_out_errors_of_shape,
    training_masks,
)
from analysis.touch_response_curves.group_table import overlap_matrix, parse_members

SOLVER = SolverSettings(max_evaluations=1000, relative_tolerance=1e-6)
REAL_GROUPS = resolve_under_data_root(
    "../../../../../GitHub/touch_projects/figure_review_2026-10-05/rf_boundary_methods_investigation/"
    "moving_window_k30_fullrange/similarity_boxes_validtouches_nomin/groups_outcomes.csv"
)
needs_real_groups = pytest.mark.skipif(not REAL_GROUPS.is_file(), reason=f"Input not on this machine: {REAL_GROUPS}")


def windows_over_touches(n_touches: int, width: int, step: int) -> list[tuple[int, ...]]:
    return [tuple(range(first, first + width)) for first in range(0, n_touches - width + 1, step)]


@pytest.fixture
def overlapping_groups():
    """Sliding windows over sorted touches, so neighbours overlap and far groups do not."""
    rng = np.random.default_rng(3)
    members = windows_over_touches(120, width=12, step=4)
    touch_x = np.sort(rng.uniform(5, 200, 120))
    touch_y = 2 + 0.05 * touch_x + rng.normal(0, 1, 120)
    x = np.array([np.median(touch_x[list(group)]) for group in members])
    y = np.array([np.mean(touch_y[list(group)]) for group in members])
    return members, x, y, overlap_matrix(members)


def test_overlap_comes_from_the_member_lists():
    overlap = overlap_matrix([(1, 2, 3), (3, 4), (5, 6), (6, 1)])
    expected = np.array(
        [
            [True, True, False, True],
            [True, True, False, False],
            [False, False, True, True],
            [True, False, True, True],
        ]
    )
    assert np.array_equal(overlap, expected)


def test_training_masks_of_both_rules():
    overlap = overlap_matrix([(1, 2), (2, 3), (4, 5)])
    left_out = training_masks(overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    assert left_out.tolist() == [[False, False, True], [False, False, True], [True, True, False]]
    all_others = training_masks(overlap, HidingRule.ALL_OTHER_GROUPS)
    assert all_others.tolist() == [[False, True, True], [True, False, True], [True, True, False]]


def test_training_masks_raise_on_an_impossible_overlap():
    with pytest.raises(ValueError, match="symmetric"):
        training_masks(np.array([[True, True], [False, True]]), HidingRule.LEAVE_OUT_OVERLAPPING)
    with pytest.raises(ValueError, match="overlap itself"):
        training_masks(np.array([[False, False], [False, True]]), HidingRule.LEAVE_OUT_OVERLAPPING)


@pytest.mark.parametrize("shape", CURVE_SHAPES, ids=lambda shape: shape.name)
def test_values_of_the_hidden_group_and_its_overlapping_groups_cannot_affect_its_prediction(
    shape, overlapping_groups
):
    """Change y of the hidden group and every overlapping group, and x of the overlapping ones."""
    _, x, y, overlap = overlapping_groups
    masks = training_masks(overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    hidden = x.size // 2
    before = held_out_errors_of_shape(shape, x, y, masks, SOLVER)

    overlapping = overlap[hidden]
    assert overlapping.sum() > 1, "The test needs groups overlapping the hidden group"
    changed_y = y.copy()
    changed_y[overlapping] += 1000.0
    changed_x = x.copy()
    changed_x[overlapping & (np.arange(x.size) != hidden)] *= 3.0
    after = held_out_errors_of_shape(shape, changed_x, changed_y, masks, SOLVER)

    assert after.predictions[hidden] == before.predictions[hidden]
    # The test would pass on a constant predictor, so a non-overlapping value must matter.
    far = np.flatnonzero(~overlapping)[0]
    moved_y = y.copy()
    moved_y[far] += 1000.0
    moved = held_out_errors_of_shape(shape, x, moved_y, masks, SOLVER)
    assert moved.predictions[hidden] != before.predictions[hidden]


@pytest.mark.parametrize("shape", CURVE_SHAPES, ids=lambda shape: shape.name)
def test_all_other_groups_rule_does_let_overlapping_values_in(shape, overlapping_groups):
    """The contrast that shows the test above can fail: under this rule the prediction moves."""
    _, x, y, overlap = overlapping_groups
    masks = training_masks(overlap, HidingRule.ALL_OTHER_GROUPS)
    hidden = x.size // 2
    neighbour = np.flatnonzero(overlap[hidden] & (np.arange(x.size) != hidden))[0]
    before = held_out_errors_of_shape(shape, x, y, masks, SOLVER)
    moved_y = y.copy()
    moved_y[neighbour] += 1000.0
    after = held_out_errors_of_shape(shape, x, moved_y, masks, SOLVER)
    assert after.predictions[hidden] != before.predictions[hidden]


def test_each_fit_receives_only_the_training_groups_and_no_fit_sees_all(monkeypatch, overlapping_groups):
    """The warm-start error must not recur: no fit may receive a hidden or overlapping value."""
    _, x, y, overlap = overlapping_groups
    masks = training_masks(overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    calls: list[tuple[np.ndarray, np.ndarray]] = []

    def recording_fit(shape, train_x, train_y, solver):
        calls.append((train_x.copy(), train_y.copy()))
        return fit_shape_on_training_touches(shape, train_x, train_y, solver)

    monkeypatch.setattr(group_scoring, "fit_shape_on_training_touches", recording_fit)
    for shape in select_curve_shapes(("linear", "sigmoid")):
        calls.clear()
        held_out_errors_of_shape(shape, x, y, masks, SOLVER)
        assert len(calls) == x.size
        for hidden, (train_x, train_y) in enumerate(calls):
            assert np.array_equal(train_x, x[masks[hidden]])
            assert np.array_equal(train_y, y[masks[hidden]])
            assert not np.isin(y[overlap[hidden]], train_y).any()
            assert train_x.size < x.size


@needs_real_groups
@pytest.mark.parametrize("shape_name", ["linear", "sigmoid"])
def test_real_groups_hidden_and_overlapping_outcomes_cannot_affect_the_prediction(shape_name):
    table = pd.read_csv(REAL_GROUPS)
    unit = table[(table["session_id"] == "ST16-03") & (table["gesture"] == "stroke")]
    members = [parse_members(text, "test") for text in unit["members"]]
    overlap = overlap_matrix(members)
    x = unit["median_depth"].to_numpy(dtype=float)
    y = unit["foot_dice"].to_numpy(dtype=float)
    masks = training_masks(overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    shape = select_curve_shapes((shape_name,))[0]
    hidden = int(np.argmin(masks.sum(axis=1)))
    before = held_out_errors_of_shape(shape, x, y, masks, SOLVER)
    changed = y.copy()
    changed[overlap[hidden]] = -5.0
    after = held_out_errors_of_shape(shape, x, changed, masks, SOLVER)
    assert after.predictions[hidden] == before.predictions[hidden]


@needs_real_groups
def test_real_groups_linear_score_rederived_without_the_stage_code():
    """Rework one curve set by hand: member sets, neighbours, a polyfit per hidden group."""
    table = pd.read_csv(REAL_GROUPS)
    unit = table[(table["session_id"] == "ST16-03") & (table["gesture"] == "stroke")]
    sets = [set(text.split()) for text in unit["members"]]
    x = unit["median_area"].to_numpy(dtype=float)
    y = unit["coverage_mm2"].to_numpy(dtype=float)
    error_sum = baseline_sum = 0.0
    fewest = len(sets)
    for hidden, members in enumerate(sets):
        keep = np.array([not (members & other) for other in sets])
        fewest = min(fewest, int(keep.sum()))
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        error_sum += (y[hidden] - (intercept + slope * x[hidden])) ** 2
        baseline_sum += (y[hidden] - y[keep].mean()) ** 2
    by_hand = 1.0 - error_sum / baseline_sum

    masks = training_masks(overlap_matrix([parse_members(t, "t") for t in unit["members"]]), HidingRule.LEAVE_OUT_OVERLAPPING)
    baseline = baseline_squared_errors(y, masks)
    errors = {
        shape.name: held_out_errors_of_shape(shape, x, y, masks, SOLVER).squared_errors
        for shape in select_curve_shapes(("flat", "linear"))
    }
    assert fewest == 11
    assert compare_shapes(errors, baseline).held_out_r2["linear"] == pytest.approx(by_hand, abs=1e-9)


def test_compare_shapes_scores_ties_and_names_by_hand():
    """Five hidden groups, errors written out, the standard error of the difference worked by hand."""
    baseline = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    errors = {
        "flat": baseline.copy(),
        "linear": np.array([5.0, 6.0, 4.0, 5.0, 5.0]),
        "quadratic": np.array([4.0, 6.0, 4.0, 5.0, 4.0]),
    }
    comparison = compare_shapes(errors, baseline)
    # Quadratic: 1 - 23/50 = 0.54. Linear: 1 - 25/50 = 0.50.
    assert comparison.highest_shape == "quadratic"
    assert comparison.held_out_r2["quadratic"] == pytest.approx(0.54)
    assert comparison.held_out_r2["linear"] == pytest.approx(0.50)
    # d = (1, 0, 0, 0, 1): sd = sqrt(0.3) with ddof 1, so SE = sqrt(5) * sqrt(0.3) / 50 = 0.02449.
    assert comparison.difference_standard_error["linear"] == pytest.approx(np.sqrt(5 * 0.3) / 50)
    # The difference is 0.04, above that, so linear is not tied, and flat is further still.
    assert comparison.tied_shapes == ("quadratic",)
    assert comparison.named_shape == "quadratic"


def test_tied_simpler_shape_is_named_and_the_highest_kept():
    baseline = np.full(4, 10.0)
    errors = {
        "flat": baseline.copy(),
        "linear": np.array([5.0, 5.0, 5.0, 8.0]),
        "sigmoid": np.array([5.0, 5.0, 5.0, 5.0]),
    }
    comparison = compare_shapes(errors, baseline)
    # d = (0, 0, 0, 3): the difference is 3/40, its standard error sqrt(4) * 1.5 / 40 = 3/40: tied.
    assert comparison.highest_shape == "sigmoid"
    assert comparison.tied_shapes == ("linear", "sigmoid")
    assert comparison.named_shape == "linear"


def test_one_catastrophic_error_always_ties_under_the_proposed_rule():
    """A documented weakness of the proposal: t = 1 exactly when one group holds the whole difference."""
    baseline = np.full(50, 10.0)
    catastrophe = np.full(50, 5.0)
    catastrophe[7] = 1e6
    errors = {"flat": baseline.copy(), "quadratic": catastrophe, "sigmoid": np.full(50, 5.0)}
    comparison = compare_shapes(errors, baseline)
    assert comparison.held_out_r2["quadratic"] < -1000
    assert comparison.difference_to_highest["quadratic"] == pytest.approx(
        comparison.difference_standard_error["quadratic"]
    )


def test_a_score_below_flat_is_not_clipped_and_flat_wins():
    baseline = np.full(3, 1.0)
    errors = {"flat": baseline.copy(), "linear": np.full(3, 5.0)}
    comparison = compare_shapes(errors, baseline)
    assert comparison.held_out_r2["linear"] == pytest.approx(-4.0)
    assert comparison.named_shape == "flat"


def test_comparison_raises_without_flat_or_on_a_zero_baseline():
    with pytest.raises(ValueError, match="Flat must take part"):
        compare_shapes({"linear": np.ones(3)}, np.ones(3))
    with pytest.raises(ValueError, match="sum to above 0"):
        compare_shapes({"flat": np.zeros(3)}, np.zeros(3))
    with pytest.raises(ValueError, match="cannot be compared"):
        compare_shapes({"flat": np.ones(3), "linear": np.array([1.0, np.nan, 1.0])}, np.ones(3))


def test_a_failed_training_set_is_recorded_on_its_hidden_group(monkeypatch, overlapping_groups):
    _, x, y, overlap = overlapping_groups
    masks = training_masks(overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    shape = select_curve_shapes(("sigmoid",))[0]
    n_calls = {"count": 0}

    def fails_on_third_call(fit_shape, train_x, train_y, solver):
        n_calls["count"] += 1
        if n_calls["count"] == 3:
            return ShapeFit(fit_shape, FitStatus.DID_NOT_CONVERGE, None, "no grid point converged")
        return fit_shape_on_training_touches(fit_shape, train_x, train_y, solver)

    monkeypatch.setattr(group_scoring, "fit_shape_on_training_touches", fails_on_third_call)
    errors = held_out_errors_of_shape(shape, x, y, masks, SOLVER)
    assert not errors.all_converged
    assert errors.statuses[2] == FitStatus.DID_NOT_CONVERGE.value
    assert errors.reasons[2] == "no grid point converged"
    assert np.isnan(errors.squared_errors[2]) and np.isnan(errors.predictions[2])
    assert np.isfinite(np.delete(errors.squared_errors, 2)).all()


def test_too_small_training_set_is_not_computable_with_group_wording():
    members = [(1,), (2,), (3,), (4,), (5,)]
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    masks = training_masks(overlap_matrix(members), HidingRule.LEAVE_OUT_OVERLAPPING)
    errors = held_out_errors_of_shape(select_curve_shapes(("sigmoid",))[0], x, y, masks, SOLVER)
    assert set(errors.statuses) == {FitStatus.NOT_COMPUTABLE.value}
    assert "4 groups is not more than 4 parameters" in errors.reasons[0]


def test_statuses_of_curve_sets_that_cannot_be_compared():
    members = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    masks = training_masks(overlap_matrix(members), HidingRule.ALL_OTHER_GROUPS)
    x = np.arange(1.0, 6.0)
    y = np.array([1.0, 2.0, 1.0, 3.0, 1.0])
    assert explain_why_curve_set_has_no_score(x, y, masks) is None
    assert explain_why_curve_set_has_no_score(np.full(5, 2.0), y, masks)[0] is GroupCurveSetStatus.X_HAS_NO_VARIATION
    assert explain_why_curve_set_has_no_score(x, np.zeros(5), masks)[0] is GroupCurveSetStatus.OUTCOME_HAS_NO_VARIATION
    assert explain_why_curve_set_has_no_score(x[:2], y[:2], masks[:2][:, :2])[0] is GroupCurveSetStatus.TOO_FEW_GROUPS
    # Every group overlaps every other, so hiding one leaves nothing to draw from.
    crowded = training_masks(overlap_matrix([(1, 2, 3)] * 5), HidingRule.LEAVE_OUT_OVERLAPPING)
    assert explain_why_curve_set_has_no_score(x, y, crowded)[0] is GroupCurveSetStatus.HIDDEN_GROUP_WITHOUT_TRAINING


def test_zeros_are_real_values_and_stay():
    members = [(index,) for index in range(8)]
    x = np.arange(1.0, 9.0)
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.7, 0.9])
    masks = training_masks(overlap_matrix(members), HidingRule.LEAVE_OUT_OVERLAPPING)
    errors = held_out_errors_of_shape(select_curve_shapes(("linear",))[0], x, y, masks, SOLVER)
    assert errors.all_converged
    assert errors.squared_errors[0] > 0
