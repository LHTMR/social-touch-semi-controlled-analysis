"""Repeated held-out scoring of the candidate shapes for one curve set.

Definitions (plan): held-out R² is ``1 - Σ(y - pred)² / Σ(y - mean_train)²`` on touches
the curve did not see. It can be negative and is never clipped. Within one repeat the
sums run over all held-out touches of all folds, so one repeat gives one R². Shapes
within one standard error of the highest mean over repeats are tied, and the answer is
the simplest tied shape. A low score is not filtered out here: the printed strength is
the reader's guard against a weak fit.

Every fold's curve comes from a search on that fold's training touches alone: its
standardisation, grid, limits and starts. Starting a fold from a fit on all touches would
let the held-out touches choose where the curve looks, which on shuffled firing gives
positive scores with no relation behind them.

This module must not know about neuron ids, outcomes or files.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from analysis.touch_response_curves.curve_shapes import (
    CurveShape,
    FitStatus,
    FittedCurve,
    SolverSettings,
    explain_why_not_computable,
    fit_shape_on_training_touches,
    fit_shape_with_multiple_starts,
    order_simplest_first,
)


class CurveSetStatus(str, Enum):
    """Whether a curve set could be compared at all, and if not, why."""

    SCORED = "scored"
    TOO_FEW_TOUCHES_FOR_FOLDS = "too_few_touches_for_folds"
    X_HAS_NO_VARIATION = "x_has_no_variation"
    OUTCOME_HAS_NO_VARIATION = "outcome_has_no_variation"
    NO_SHAPE_COMPARABLE = "no_shape_comparable"


@dataclass(frozen=True)
class SplitSettings:
    """Number of folds and repeats, supplied by the caller."""

    n_folds: int
    n_repeats: int

    def __post_init__(self) -> None:
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {self.n_folds}")
        if self.n_repeats < 2:
            raise ValueError(
                f"n_repeats must be >= 2 for a standard error, got {self.n_repeats}"
            )

    @property
    def total_folds(self) -> int:
        return self.n_folds * self.n_repeats


@dataclass(frozen=True, eq=False)
class ShapeScore:
    """Score of one shape. All score fields are None unless status is converged."""

    shape_name: str
    status: FitStatus
    reason: str
    n_parameters: int
    converged_folds: int
    total_folds: int
    parameters: Optional[dict[str, float]]
    curve: Optional[FittedCurve]
    fitted_r2: Optional[float]
    held_out_r2_mean: Optional[float]
    held_out_r2_standard_error: Optional[float]


@dataclass(frozen=True, eq=False)
class CurveSetScores:
    """All shapes of one curve set, simplest first, with the comparison between them.

    ``highest_scoring_shape`` has the highest mean held-out R². ``tied_shapes`` includes
    it, simplest first. ``best_shape`` is the plan's answer, the simplest tied shape, and
    its curve is the one to describe in words.
    """

    status: CurveSetStatus
    reason: str
    n_touches: int
    shape_scores: tuple[ShapeScore, ...]
    highest_scoring_shape: Optional[str]
    best_shape: Optional[str]
    tied_shapes: tuple[str, ...]


def curve_set_seed_sequence(base_seed: int, curve_set_key: tuple[int, ...]) -> np.random.SeedSequence:
    """Return the seed of one curve set, independent of the order curve sets are run in."""
    return np.random.SeedSequence(entropy=base_seed, spawn_key=curve_set_key)


def draw_fold_assignments(
    n_touches: int, split_settings: SplitSettings, seed: np.random.SeedSequence
) -> np.ndarray:
    """Return an int array (repeats × touches) giving each touch's fold in each repeat.

    Fold sizes within a repeat differ by at most one.
    """
    rng = np.random.default_rng(seed)
    fold_of_position = np.arange(n_touches) % split_settings.n_folds
    return np.stack([rng.permutation(fold_of_position) for _ in range(split_settings.n_repeats)])


def held_out_r2(squared_error_sum: float, squared_baseline_error_sum: float) -> float:
    """Return ``1 - Σ(y - pred)² / Σ(y - mean_train)²``, unclipped.

    A zero baseline cannot arise once the outcome varies: if each held-out y equalled
    its training mean in every fold, all y would be equal. It therefore raises.
    """
    if not squared_baseline_error_sum > 0:
        raise ValueError(
            f"Baseline error sum must be > 0, got {squared_baseline_error_sum}; "
            "the caller must report a constant outcome by status."
        )
    return 1.0 - squared_error_sum / squared_baseline_error_sum


def _r2_on_fitted_touches(curve: FittedCurve, x: np.ndarray, y: np.ndarray) -> float:
    residual = y - curve.predict(x)
    deviation = y - np.mean(y)
    return held_out_r2(float(residual @ residual), float(deviation @ deviation))


def _unscored_shape(shape: CurveShape, status: FitStatus, reason: str, converged: int, total: int) -> ShapeScore:
    return ShapeScore(
        shape_name=shape.name,
        status=status,
        reason=reason,
        n_parameters=shape.n_parameters,
        converged_folds=converged,
        total_folds=total,
        parameters=None,
        curve=None,
        fitted_r2=None,
        held_out_r2_mean=None,
        held_out_r2_standard_error=None,
    )


def _explain_fold_not_computable(
    shape: CurveShape, x: np.ndarray, fold_assignments: np.ndarray
) -> Optional[str]:
    for assignment in fold_assignments:
        for fold in np.unique(assignment):
            reason = explain_why_not_computable(shape, x[assignment != fold])
            if reason is not None:
                return f"training fold: {reason}"
    return None


def _baseline_error_per_repeat(y: np.ndarray, fold_assignments: np.ndarray) -> np.ndarray:
    """Return Σ(y - mean_train)² per repeat, summed over held-out touches of all folds."""
    totals = np.zeros(fold_assignments.shape[0])
    for repeat, assignment in enumerate(fold_assignments):
        for fold in np.unique(assignment):
            is_held_out = assignment == fold
            deviation = y[is_held_out] - np.mean(y[~is_held_out])
            totals[repeat] += float(deviation @ deviation)
    return totals


def _score_one_shape(
    shape: CurveShape,
    x: np.ndarray,
    y: np.ndarray,
    fold_assignments: np.ndarray,
    baseline_per_repeat: np.ndarray,
    solver: SolverSettings,
) -> ShapeScore:
    n_repeats, _ = fold_assignments.shape
    total_folds = sum(np.unique(assignment).size for assignment in fold_assignments)

    fold_reason = _explain_fold_not_computable(shape, x, fold_assignments)
    if fold_reason is not None:
        return _unscored_shape(shape, FitStatus.NOT_COMPUTABLE, fold_reason, 0, total_folds)

    all_touch_fit = fit_shape_with_multiple_starts(shape, x, y, solver)
    if all_touch_fit.curve is None:
        return _unscored_shape(shape, all_touch_fit.status, all_touch_fit.reason, 0, total_folds)

    converged_folds = 0
    first_failure = ""
    error_per_repeat = np.zeros(n_repeats)
    for repeat, assignment in enumerate(fold_assignments):
        for fold in np.unique(assignment):
            is_held_out = assignment == fold
            fold_fit = fit_shape_on_training_touches(shape, x[~is_held_out], y[~is_held_out], solver)
            if fold_fit.curve is None:
                first_failure = first_failure or fold_fit.reason
                continue
            prediction = fold_fit.curve.predict(x[is_held_out])
            if not np.all(np.isfinite(prediction)):
                # A held-out touch can lie far beyond the training touches, and a limit set
                # from them does not bound the exponential's value out there.
                first_failure = first_failure or "prediction for a held-out touch is not finite"
                continue
            residual = y[is_held_out] - prediction
            with np.errstate(over="ignore"):
                error_per_repeat[repeat] += float(residual @ residual)
            converged_folds += 1

    if converged_folds < total_folds:
        return _unscored_shape(
            shape, FitStatus.DID_NOT_CONVERGE, first_failure, converged_folds, total_folds
        )

    r2_per_repeat = np.array(
        [held_out_r2(error, baseline) for error, baseline in zip(error_per_repeat, baseline_per_repeat)]
    )
    with np.errstate(over="ignore", invalid="ignore"):
        r2_mean = float(np.mean(r2_per_repeat))
        r2_standard_error = float(np.std(r2_per_repeat, ddof=1) / np.sqrt(n_repeats))
    if not (np.isfinite(r2_mean) and np.isfinite(r2_standard_error)):
        # At few touches a fold fit can pass almost exactly through its training touches
        # with huge parameters, and its held-out error then exceeds what a float can hold.
        return _unscored_shape(
            shape,
            FitStatus.DID_NOT_CONVERGE,
            "held-out error too large to represent as a finite score",
            converged_folds,
            total_folds,
        )
    return ShapeScore(
        shape_name=shape.name,
        status=FitStatus.CONVERGED,
        reason="",
        n_parameters=shape.n_parameters,
        converged_folds=converged_folds,
        total_folds=total_folds,
        parameters=all_touch_fit.curve.raw_parameters(),
        curve=all_touch_fit.curve,
        fitted_r2=_r2_on_fitted_touches(all_touch_fit.curve, x, y),
        held_out_r2_mean=r2_mean,
        held_out_r2_standard_error=r2_standard_error,
    )


def _uncompared_curve_set(
    status: CurveSetStatus,
    reason: str,
    n_touches: int,
    ordered_shapes: tuple[CurveShape, ...],
    split_settings: SplitSettings,
) -> CurveSetScores:
    shape_scores = tuple(
        _unscored_shape(shape, FitStatus.NOT_COMPUTABLE, reason, 0, split_settings.total_folds)
        for shape in ordered_shapes
    )
    return CurveSetScores(status, reason, n_touches, shape_scores, None, None, ())


def _compare_shapes(n_touches: int, shape_scores: tuple[ShapeScore, ...]) -> CurveSetScores:
    comparable = [score for score in shape_scores if score.status is FitStatus.CONVERGED]
    if not comparable:
        return CurveSetScores(
            CurveSetStatus.NO_SHAPE_COMPARABLE,
            "no shape was scored; see each shape's status",
            n_touches,
            shape_scores,
            None,
            None,
            (),
        )
    highest = max(comparable, key=lambda score: score.held_out_r2_mean)
    tie_limit = highest.held_out_r2_mean - highest.held_out_r2_standard_error
    tied = tuple(score.shape_name for score in comparable if score.held_out_r2_mean >= tie_limit)
    return CurveSetScores(CurveSetStatus.SCORED, "", n_touches, shape_scores, highest.shape_name, tied[0], tied)


def score_curve_set(
    x: np.ndarray,
    y: np.ndarray,
    shapes: tuple[CurveShape, ...],
    split_settings: SplitSettings,
    solver: SolverSettings,
    seed: np.random.SeedSequence,
) -> CurveSetScores:
    """Score the given shapes on one x and y, all on the same seeded splits.

    Each shape is fitted on all touches for its reported parameters, its R² on fitted
    touches and the curve its words describe. Scores come only from separate fits on each
    fold's training touches. A shape needs every fold to converge to enter the comparison,
    because one repeat's R² sums over all its folds. Otherwise it gets
    ``did_not_converge`` with its converged folds counted.

    Corrupt input raises: NaN or infinite values, unequal lengths, or x <= 0 reaching
    the logarithmic shape. Statuses report what simply cannot be computed.
    """
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError(f"x and y must be equal-length, non-empty 1D; got {x.shape} and {y.shape}")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x or y holds NaN or infinite values")
    if not shapes:
        raise ValueError("At least one shape is required")

    ordered_shapes = order_simplest_first(shapes)
    for shape in ordered_shapes:
        if shape.uses_x:
            shape.x_transform(x)

    n_touches = x.size
    if n_touches < split_settings.n_folds:
        return _uncompared_curve_set(
            CurveSetStatus.TOO_FEW_TOUCHES_FOR_FOLDS,
            f"{n_touches} touches cannot fill {split_settings.n_folds} folds",
            n_touches,
            ordered_shapes,
            split_settings,
        )
    if np.ptp(x) == 0:
        return _uncompared_curve_set(
            CurveSetStatus.X_HAS_NO_VARIATION,
            f"all {n_touches} x values equal {x[0]}",
            n_touches,
            ordered_shapes,
            split_settings,
        )
    if np.ptp(y) == 0:
        return _uncompared_curve_set(
            CurveSetStatus.OUTCOME_HAS_NO_VARIATION,
            f"all {n_touches} outcome values equal {y[0]}; R² is undefined",
            n_touches,
            ordered_shapes,
            split_settings,
        )

    fold_assignments = draw_fold_assignments(n_touches, split_settings, seed)
    baseline_per_repeat = _baseline_error_per_repeat(y, fold_assignments)
    shape_scores = tuple(
        _score_one_shape(shape, x, y, fold_assignments, baseline_per_repeat, solver)
        for shape in ordered_shapes
    )
    return _compare_shapes(n_touches, shape_scores)
