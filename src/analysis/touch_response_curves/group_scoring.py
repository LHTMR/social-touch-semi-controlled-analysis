"""Hide one group at a time and score the candidate shapes on the hidden groups.

The firing scorer hides 20% of the points per fold. On overlapping groups that fails: hiding
20% of the groups and everything overlapping them leaves almost nothing to draw from. Here one
group is hidden at a time, and the curve is drawn from the groups that share no touch with it.

- Two scores are printed (the researcher's decision, 2026-11-02), and neither is clipped. Against the training
  average: ``1 - Σ(y_i - pred_i)² / Σ(y_i - mean of the training groups of i)²``, so a flat curve
  scores 0. Against the overall average: ``1 - Σ(y_i - pred_i)² / Σ(y_i - mean of all groups)²``, so a
  flat curve scores below 0, because each of its predictions misses by more than the overall average
  does. On known simulated curves the training-average score is nearer the truth, and the
  overall-average score reads low, most with few groups. The two have the same order of shapes and
  the same ties, since the denominator scales all differences and standard errors alike.
- Each training set gets a full fit of its own, through the same fit code as the firing scorer:
  standardisation, grid, limits and starts come from its groups alone. No fit on all groups is
  used here, so the warm-start error found earlier cannot recur.
- Every shape's error per hidden group is kept, so the naming step can change without a refit.

A shape failing on a training set (working choice): the failure is recorded on that hidden group,
and the shape leaves this curve set's comparison, as a shape with a failed fold does in the firing
scorer. No error is filled in for it. The hidden group still counts for every other shape.

Tie rule (the researcher's decision, 2026-11-02, like hiding one group at a time): a shape is tied with the
highest if its score is within one standard error of the difference to the highest, computed from the
per-group squared-error differences d_i: ``SE = sqrt(G) * sd(d) / Σ baseline``. That is the same as a
paired t statistic of at most 1. Overlap makes this margin too small, because neighbouring groups'
differences are not independent while the formula treats them as if they were.

This module must not know about neuron ids, outcomes or files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from analysis.touch_response_curves.curve_shapes import (
    FLAT_SHAPE_NAME,
    CurveShape,
    FitStatus,
    SolverSettings,
    fit_shape_on_training_touches,
)

MINIMUM_TRAINING_GROUPS_FOR_BASELINE = 2
_FLAT_SCORE_ROUNDING_LIMIT = 1e-9


class HidingRule(str, Enum):
    """What a curve may be drawn from when one group is hidden."""

    LEAVE_OUT_OVERLAPPING = "leave_out_overlapping"
    ALL_OTHER_GROUPS = "all_other_groups"


class GroupCurveSetStatus(str, Enum):
    """Whether a curve set could be compared at all, and if not, why."""

    SCORED = "scored"
    TOO_FEW_GROUPS = "too_few_groups"
    X_HAS_NO_VARIATION = "x_has_no_variation"
    OUTCOME_HAS_NO_VARIATION = "outcome_has_no_variation"
    HIDDEN_GROUP_WITHOUT_TRAINING = "hidden_group_without_training"
    BASELINE_IS_ZERO = "baseline_is_zero"


def training_masks(overlap: np.ndarray, rule: HidingRule) -> np.ndarray:
    """Return a groups × groups boolean matrix: row i marks the training groups when i is hidden."""
    if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1] or overlap.dtype != bool:
        raise ValueError(f"overlap must be a square boolean matrix, got {overlap.shape} {overlap.dtype}")
    if not np.all(np.diagonal(overlap)):
        raise ValueError("Every group must overlap itself")
    if not np.array_equal(overlap, overlap.T):
        raise ValueError("overlap must be symmetric")
    if rule is HidingRule.LEAVE_OUT_OVERLAPPING:
        return ~overlap
    if rule is HidingRule.ALL_OTHER_GROUPS:
        return ~np.eye(overlap.shape[0], dtype=bool)
    raise ValueError(f"Unknown hiding rule {rule}")


@dataclass(frozen=True, eq=False)
class HeldOutErrors:
    """One shape's result per hidden group. A failed group has NaN prediction and error."""

    shape_name: str
    statuses: tuple[str, ...]
    reasons: tuple[str, ...]
    predictions: np.ndarray
    squared_errors: np.ndarray

    @property
    def all_converged(self) -> bool:
        return all(status == FitStatus.CONVERGED.value for status in self.statuses)


def as_group_wording(reason: str) -> str:
    """Return a fit's reason in this stage's words: its points are groups, not touches."""
    return reason.replace("touches", "groups")


def held_out_errors_of_shape(
    shape: CurveShape, x: np.ndarray, y: np.ndarray, masks: np.ndarray, solver: SolverSettings
) -> HeldOutErrors:
    """Fit one shape once per hidden group, on that group's training set alone.

    The fit receives only the training groups' x and y. The hidden group's x enters only as the
    point to predict at. Its y enters only as the point the error is measured against.
    """
    n_groups = x.size
    statuses: list[str] = []
    reasons: list[str] = []
    predictions = np.full(n_groups, np.nan)
    squared_errors = np.full(n_groups, np.nan)
    for hidden in range(n_groups):
        mask = masks[hidden]
        if mask[hidden]:
            raise ValueError(f"Group {hidden} is in its own training set")
        if not mask.any():
            statuses.append(FitStatus.NOT_COMPUTABLE.value)
            reasons.append("no training groups")
            continue
        fit = fit_shape_on_training_touches(shape, x[mask], y[mask], solver)
        if fit.curve is None:
            statuses.append(fit.status.value)
            reasons.append(as_group_wording(fit.reason))
            continue
        prediction = float(fit.curve.predict(x[[hidden]])[0])
        if not np.isfinite(prediction):
            statuses.append(FitStatus.DID_NOT_CONVERGE.value)
            reasons.append("prediction for the hidden group is not finite")
            continue
        with np.errstate(over="ignore"):
            error = (y[hidden] - prediction) ** 2
        if not np.isfinite(error):
            statuses.append(FitStatus.DID_NOT_CONVERGE.value)
            reasons.append("error of the hidden group is too large to represent")
            continue
        statuses.append(FitStatus.CONVERGED.value)
        reasons.append("")
        predictions[hidden] = prediction
        squared_errors[hidden] = error
    return HeldOutErrors(shape.name, tuple(statuses), tuple(reasons), predictions, squared_errors)


def baseline_squared_errors(y: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Return (y_i - mean of i's training groups)² per hidden group, NaN with no training groups."""
    errors = np.full(y.size, np.nan)
    for hidden in range(y.size):
        mask = masks[hidden]
        if mask.any():
            errors[hidden] = (y[hidden] - float(np.mean(y[mask]))) ** 2
    return errors


def explain_why_curve_set_has_no_score(
    x: np.ndarray, y: np.ndarray, masks: np.ndarray
) -> Optional[tuple[GroupCurveSetStatus, str]]:
    """Return the status and reason of a curve set that cannot be compared, or None if it can."""
    n_groups = x.size
    if n_groups < MINIMUM_TRAINING_GROUPS_FOR_BASELINE + 1:
        return (
            GroupCurveSetStatus.TOO_FEW_GROUPS,
            f"{n_groups} groups, hiding one needs at least "
            f"{MINIMUM_TRAINING_GROUPS_FOR_BASELINE} others to draw from",
        )
    if np.ptp(x) == 0:
        return GroupCurveSetStatus.X_HAS_NO_VARIATION, f"all {n_groups} x values equal {x[0]}"
    if np.ptp(y) == 0:
        return (
            GroupCurveSetStatus.OUTCOME_HAS_NO_VARIATION,
            f"all {n_groups} outcome values equal {y[0]}; R² is undefined",
        )
    n_training = masks.sum(axis=1)
    if n_training.min() < MINIMUM_TRAINING_GROUPS_FOR_BASELINE:
        n_affected = int((n_training < MINIMUM_TRAINING_GROUPS_FOR_BASELINE).sum())
        return (
            GroupCurveSetStatus.HIDDEN_GROUP_WITHOUT_TRAINING,
            f"{n_affected} of {n_groups} hidden groups leave fewer than "
            f"{MINIMUM_TRAINING_GROUPS_FOR_BASELINE} groups to draw from",
        )
    if not baseline_squared_errors(y, masks).sum() > 0:
        return (
            GroupCurveSetStatus.BASELINE_IS_ZERO,
            "every hidden group equals the mean of its training groups; R² is undefined",
        )
    return None


@dataclass(frozen=True)
class ShapeComparison:
    """The comparison of the shapes that have an error on every hidden group.

    ``tied_shapes`` holds the highest shape and those tied with it, simplest first.
    ``named_shape`` is the simplest of them. All mappings hold the compared shapes only. The numbers
    here are against the training average. The order and the ties do not depend on the denominator.
    """

    held_out_r2: Mapping[str, float]
    highest_shape: str
    named_shape: str
    tied_shapes: tuple[str, ...]
    difference_to_highest: Mapping[str, float]
    difference_standard_error: Mapping[str, float]


def total_variation(y: np.ndarray) -> float:
    """Return Σ(y - mean of y)², the denominator of the score."""
    return float(np.sum((y - np.mean(y)) ** 2))


def errors_are_representable(errors: np.ndarray) -> bool:
    """Return whether the score and the tie's standard error can be computed in floats."""
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.all(np.isfinite(errors)) and np.isfinite(np.sum(errors**2)))


def compare_shapes(errors_by_shape: Mapping[str, np.ndarray], baseline: np.ndarray) -> ShapeComparison:
    """Score the shapes on the hidden groups and name the simplest shape tied with the highest.

    ``errors_by_shape`` must be ordered simplest first and hold flat, since flat is the baseline
    and always computable once a curve set can be scored. Corrupt input raises.
    """
    if FLAT_SHAPE_NAME not in errors_by_shape:
        raise ValueError(f"Flat must take part in the comparison, got {list(errors_by_shape)}")
    if baseline.size < 2 or not np.all(np.isfinite(baseline)):
        raise ValueError("The baseline needs at least 2 finite values")
    total_baseline = float(np.sum(baseline))
    if not total_baseline > 0:
        raise ValueError(f"The baseline must sum to above 0, got {total_baseline}")
    held_out_r2: dict[str, float] = {}
    for name, errors in errors_by_shape.items():
        if errors.shape != baseline.shape or not errors_are_representable(errors):
            raise ValueError(f"Errors of {name} cannot be compared")
        held_out_r2[name] = 1.0 - float(np.sum(errors)) / total_baseline
    if abs(held_out_r2[FLAT_SHAPE_NAME]) > _FLAT_SCORE_ROUNDING_LIMIT:
        raise ValueError(f"Flat must score 0 up to rounding, got {held_out_r2[FLAT_SHAPE_NAME]}")

    highest = max(held_out_r2, key=held_out_r2.get)
    differences: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    tied: list[str] = []
    for name, errors in errors_by_shape.items():
        difference = held_out_r2[highest] - held_out_r2[name]
        per_group = errors - errors_by_shape[highest]
        standard_error = float(np.sqrt(per_group.size) * np.std(per_group, ddof=1) / total_baseline)
        if not np.isfinite(standard_error):
            raise ValueError(f"Standard error of the difference of {name} to {highest} is not finite")
        differences[name] = difference
        standard_errors[name] = standard_error
        if difference <= standard_error:
            tied.append(name)
    return ShapeComparison(held_out_r2, highest, tied[0], tuple(tied), differences, standard_errors)
