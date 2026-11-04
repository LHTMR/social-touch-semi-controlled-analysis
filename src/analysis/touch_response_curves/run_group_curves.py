"""Fit every curve set of the map outcomes on groups of touches, then name the shapes.

One curve set is one neuron × contact type × outcome × dimension. Each group is one point:
x is the group's median of that dimension and y its outcome value, on raw axes.

Two steps, kept apart so that the naming can change with no refit:

- The fit step fits and describes every shape, and stores every shape's error on every hidden
  group. It decides nothing about which shape is named.
- The naming step reads only what the fit step stored, compares the shapes and writes
  curve_fits.parquet and curve_summary.csv.

The firing path stays as it is: this module imports its shapes, description and worker set-up
and changes none of them.

This module must not know about plotting.
"""

from __future__ import annotations

import json
import platform
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow
import scipy

from analysis.touch_response_curves.curve_description import (
    BehaviourThresholds,
    CoverageSettings,
    CoverageStatus,
    check_sigmoid_features,
    describe_curve_behaviour,
    find_coverage_gap,
    gap_holds_largest_change,
)
from analysis.touch_response_curves.curve_scoring import held_out_r2
from analysis.touch_response_curves.curve_shapes import (
    FLAT_SHAPE_NAME,
    SIGMOID_SHAPE_NAME,
    CurveShape,
    FitStatus,
    FittedCurve,
    SolverSettings,
    fit_shape_with_multiple_starts,
    select_curve_shapes,
)
from analysis.touch_response_curves.group_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    EXCLUDED_GROUPS_FILENAME,
    FIT_STAGE_CURVE_SETS_FILENAME,
    FIT_STAGE_SHAPES_FILENAME,
    GROUP_SIZE_RELATION_FILENAME,
    HELD_OUT_PER_GROUP_FILENAME,
    RUN_META_FILENAME,
)
from analysis.touch_response_curves.group_scoring import (
    GroupCurveSetStatus,
    HidingRule,
    as_group_wording,
    baseline_squared_errors,
    compare_shapes,
    errors_are_representable,
    explain_why_curve_set_has_no_score,
    held_out_errors_of_shape,
    total_variation,
    training_masks,
)
from analysis.touch_response_curves.group_table import (
    GroupTableExpectation,
    members_of_groups,
    overlap_matrix,
)
from analysis.touch_response_curves.run_curves import (
    ComputeSettings,
    _rank_correlation,
    _set_up_worker,
)

CURVE_SET_KEY = ["neuron_id", "contact_type", "outcome", "dimension"]
_PROGRESS_EVERY_N_CURVE_SETS = 25
_ALL_DIMENSIONS_LABEL = "all"


@dataclass(frozen=True)
class GroupOutcome:
    key: str
    column: str


@dataclass(frozen=True)
class GroupDimension:
    key: str
    column: str
    unit: str


@dataclass(frozen=True)
class GroupCurveColumns:
    """The outcomes and dimensions of the run, and the curve sets it must end up with."""

    outcomes: tuple[GroupOutcome, ...]
    dimensions: tuple[GroupDimension, ...]
    n_curve_sets: int


@dataclass(frozen=True)
class GroupFitSettings:
    """Everything one curve set needs, sent to each worker."""

    shape_names: tuple[str, ...]
    solver: SolverSettings
    thresholds: BehaviourThresholds
    coverage: CoverageSettings
    coverage_points_per_bin: int
    sigmoid_transition_half_widths: float


@dataclass(frozen=True, eq=False)
class GroupCurveSetTask:
    """The groups of one curve set, ready for fitting."""

    neuron_id: str
    contact_type: str
    outcome: str
    outcome_column: str
    dimension: str
    x_column: str
    x_unit: str
    group_keys: tuple[str, ...]
    n_touches: np.ndarray
    x: np.ndarray
    y: np.ndarray
    overlap: np.ndarray
    n_groups_of_neuron_contact: int
    n_no_outcome_value: int
    rank_correlations: Mapping[str, Optional[float]]


def build_group_curve_set_tasks(
    groups: pd.DataFrame, expectation: GroupTableExpectation, columns: GroupCurveColumns
) -> list[GroupCurveSetTask]:
    """Return one task per neuron × contact type × outcome × dimension, or raise on a wrong count.

    A group with no value for the outcome is not a point of that curve set: it is neither
    hidden nor drawn from. Overlap is read from all the member lists of the neuron × contact type.
    """
    tasks = []
    for neuron in sorted(groups[expectation.neuron_column].unique()):
        for contact_type in expectation.contact_types:
            unit = groups[
                (groups[expectation.neuron_column] == neuron) & (groups[expectation.contact_type_column] == contact_type)
            ]
            overlap = overlap_matrix(members_of_groups(unit, expectation))
            for outcome in columns.outcomes:
                has_value = unit[outcome.column].notna().to_numpy()
                for dimension in columns.dimensions:
                    correlations = {
                        other.key: _rank_correlation(
                            unit.loc[has_value, dimension.column], unit.loc[has_value, other.column]
                        )
                        for other in columns.dimensions
                        if other.key != dimension.key
                    }
                    tasks.append(
                        GroupCurveSetTask(
                            neuron_id=neuron,
                            contact_type=contact_type,
                            outcome=outcome.key,
                            outcome_column=outcome.column,
                            dimension=dimension.key,
                            x_column=dimension.column,
                            x_unit=dimension.unit,
                            group_keys=tuple(unit.loc[has_value, expectation.group_key_column]),
                            n_touches=unit.loc[has_value, expectation.n_touches_column].to_numpy(dtype=int),
                            x=unit.loc[has_value, dimension.column].to_numpy(dtype=float),
                            y=unit.loc[has_value, outcome.column].to_numpy(dtype=float),
                            overlap=overlap[np.ix_(has_value, has_value)],
                            n_groups_of_neuron_contact=len(unit),
                            n_no_outcome_value=int((~has_value).sum()),
                            rank_correlations=correlations,
                        )
                    )
    if len(tasks) != columns.n_curve_sets:
        raise ValueError(f"Built {len(tasks)} curve sets, expected {columns.n_curve_sets}")
    return tasks


def _sigmoid_feature_columns(
    shape: CurveShape, curve: Optional[FittedCurve], task: GroupCurveSetTask, settings: GroupFitSettings
) -> dict[str, bool]:
    if shape.name != SIGMOID_SHAPE_NAME or curve is None:
        return {
            "sigmoid_transition_inside_x_range": False,
            "sigmoid_plateaus_inside_outcome_range": False,
            "sigmoid_name_shown": False,
        }
    parameters = curve.raw_parameters()
    check = check_sigmoid_features(
        parameters["x0"],
        parameters["s"],
        parameters["L"],
        parameters["U"],
        task.x,
        task.y,
        settings.thresholds.lower_percentile,
        settings.thresholds.upper_percentile,
        settings.sigmoid_transition_half_widths,
    )
    return {
        "sigmoid_transition_inside_x_range": check.transition_inside_x_range,
        "sigmoid_plateaus_inside_outcome_range": check.plateaus_inside_outcome_range,
        "sigmoid_name_shown": check.name_is_shown,
    }


def _fit_on_all_groups(
    shape: CurveShape, task: GroupCurveSetTask, settings: GroupFitSettings, coverage: Any
) -> dict[str, Any]:
    """Return one shape's fit on all groups and its description. It takes no part in the scores."""
    fit = fit_shape_with_multiple_starts(shape, task.x, task.y, settings.solver)
    row: dict[str, Any] = {
        "shape": shape.name,
        "n_parameters": shape.n_parameters,
        "all_groups_fit_status": fit.status.value,
        "all_groups_fit_reason": as_group_wording(fit.reason),
        "fitted_r2": None,
        "words": None,
        "curve_total_change": None,
        "curve_first_quarter_share": None,
        "curve_last_quarter_share": None,
        "gap_holds_largest_change": False,
        "parameters": {},
        **_sigmoid_feature_columns(shape, fit.curve, task, settings),
    }
    if fit.curve is None:
        return row
    residual = task.y - fit.curve.predict(task.x)
    deviation = task.y - np.mean(task.y)
    description = describe_curve_behaviour(fit.curve.predict, shape.name, task.x, settings.thresholds)
    row.update(
        fitted_r2=held_out_r2(float(residual @ residual), float(deviation @ deviation)),
        words=description.words,
        curve_total_change=description.total_change,
        curve_first_quarter_share=description.first_quarter_share,
        curve_last_quarter_share=description.last_quarter_share,
        parameters=fit.curve.raw_parameters(),
    )
    if shape.name != FLAT_SHAPE_NAME and coverage.status is CoverageStatus.GAP_FOUND:
        row["gap_holds_largest_change"] = gap_holds_largest_change(
            fit.curve.predict, coverage, settings.coverage_points_per_bin
        )
    return row


def _outside_training_range(x: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Return, per hidden group, whether its x lies outside the x of its training groups."""
    outside = np.zeros(x.size, dtype=bool)
    for hidden in range(x.size):
        mask = masks[hidden]
        if mask.any():
            outside[hidden] = x[hidden] < x[mask].min() or x[hidden] > x[mask].max()
    return outside


def _fit_curve_set(
    task: GroupCurveSetTask, settings: GroupFitSettings
) -> tuple[dict[str, Any], list[dict[str, Any]], Optional[pd.DataFrame]]:
    """Fit one curve set. Returns its curve-set row, its shape rows and its per-group errors."""
    identity = {
        "neuron_id": task.neuron_id,
        "contact_type": task.contact_type,
        "outcome": task.outcome,
        "dimension": task.dimension,
    }
    n_groups = task.x.size
    curve_set: dict[str, Any] = {
        **identity,
        "outcome_column": task.outcome_column,
        "x_column": task.x_column,
        "x_unit": task.x_unit,
        "n_groups": n_groups,
        "n_groups_of_neuron_contact": task.n_groups_of_neuron_contact,
        "n_no_outcome_value": task.n_no_outcome_value,
    }
    masks = training_masks(task.overlap, HidingRule.LEAVE_OUT_OVERLAPPING)
    shapes = select_curve_shapes(settings.shape_names)
    n_training = masks.sum(axis=1)
    curve_set.update(
        n_training_groups_min=int(n_training.min()),
        n_training_groups_median=float(np.median(n_training)),
        n_training_groups_max=int(n_training.max()),
    )
    lower, upper = np.percentile(task.x, (settings.thresholds.lower_percentile, settings.thresholds.upper_percentile))
    curve_set.update(x_percentile_lower=float(lower), x_percentile_upper=float(upper))
    coverage = find_coverage_gap(task.x, settings.coverage)
    curve_set.update(
        gap_status=coverage.status.value,
        gap_lower_x=coverage.gap.lower_x if coverage.gap is not None else None,
        gap_upper_x=coverage.gap.upper_x if coverage.gap is not None else None,
        gap_n_groups=coverage.gap.n_touches if coverage.gap is not None else None,
    )
    curve_set.update({f"rank_correlation_with_{key}": value for key, value in task.rank_correlations.items()})

    no_score = explain_why_curve_set_has_no_score(task.x, task.y, masks)
    if no_score is not None:
        status, reason = no_score
        curve_set.update(status=status.value, reason=reason, n_hidden_outside_training_range=None)
        shape_rows = [
            {
                **identity,
                "shape": shape.name,
                "n_parameters": shape.n_parameters,
                "all_groups_fit_status": FitStatus.NOT_COMPUTABLE.value,
                "all_groups_fit_reason": reason,
                "fitted_r2": None,
                "words": None,
                "curve_total_change": None,
                "curve_first_quarter_share": None,
                "curve_last_quarter_share": None,
                "gap_holds_largest_change": False,
                "parameters": {},
                "sigmoid_transition_inside_x_range": False,
                "sigmoid_plateaus_inside_outcome_range": False,
                "sigmoid_name_shown": False,
            }
            for shape in shapes
        ]
        return curve_set, shape_rows, None

    outside = _outside_training_range(task.x, masks)
    baseline = baseline_squared_errors(task.y, masks)
    curve_set.update(
        status=GroupCurveSetStatus.SCORED.value,
        reason="",
        n_hidden_outside_training_range=int(outside.sum()),
    )
    shape_rows = []
    per_group: list[pd.DataFrame] = []
    for shape in shapes:
        shape_rows.append({**identity, **_fit_on_all_groups(shape, task, settings, coverage)})
        errors = held_out_errors_of_shape(shape, task.x, task.y, masks, settings.solver)
        per_group.append(
            pd.DataFrame(
                {
                    **{key: value for key, value in identity.items()},
                    "group_key": task.group_keys,
                    "n_touches": task.n_touches,
                    "x": task.x,
                    "y": task.y,
                    "n_training_groups": n_training,
                    "x_outside_training_range": outside,
                    "baseline_squared_error": baseline,
                    "shape": shape.name,
                    "status": errors.statuses,
                    "reason": errors.reasons,
                    "prediction": errors.predictions,
                    "squared_error": errors.squared_errors,
                }
            )
        )
    return curve_set, shape_rows, pd.concat(per_group, ignore_index=True)


def _fit_curve_set_naming_it_on_failure(
    job: tuple[GroupCurveSetTask, GroupFitSettings],
) -> tuple[dict[str, Any], list[dict[str, Any]], Optional[pd.DataFrame]]:
    task, settings = job
    try:
        return _fit_curve_set(task, settings)
    except Exception as error:
        raise RuntimeError(
            f"Curve set {task.neuron_id} {task.contact_type} {task.outcome} {task.dimension} "
            f"failed with {type(error).__name__}: {error}"
        ) from error


def fit_all_group_curve_sets(
    tasks: list[GroupCurveSetTask], settings: GroupFitSettings, compute: ComputeSettings
) -> tuple[list[dict], list[dict], list[pd.DataFrame]]:
    """Fit all tasks in worker processes. Results keep the tasks' order, whatever the workers do."""
    jobs = [(task, settings) for task in tasks]
    curve_sets: list[dict] = []
    shape_rows: list[dict] = []
    per_group: list[pd.DataFrame] = []
    with ProcessPoolExecutor(
        max_workers=compute.n_workers, initializer=_set_up_worker, initargs=(compute,)
    ) as pool:
        for done, (curve_set, rows, errors) in enumerate(
            pool.map(_fit_curve_set_naming_it_on_failure, jobs, chunksize=1), start=1
        ):
            curve_sets.append(curve_set)
            shape_rows.extend(rows)
            if errors is not None:
                per_group.append(errors)
            if done % _PROGRESS_EVERY_N_CURVE_SETS == 0 or done == len(jobs):
                print(f"[group curves] {done} of {len(jobs)} curve sets done", flush=True)
    return curve_sets, shape_rows, per_group


def fit_stage_tables(
    curve_sets: list[dict], shape_rows: list[dict], per_group: list[pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the fit step's three tables, with one column per parameter name."""
    parameter_names = list(dict.fromkeys(name for row in shape_rows for name in row["parameters"]))
    flattened = []
    for row in shape_rows:
        flat = {key: value for key, value in row.items() if key != "parameters"}
        for name in parameter_names:
            flat[f"parameter_{name}"] = row["parameters"].get(name)
        flattened.append(flat)
    shapes = pd.DataFrame(flattened)
    float_columns = [
        "fitted_r2",
        "curve_total_change",
        "curve_first_quarter_share",
        "curve_last_quarter_share",
        *[f"parameter_{name}" for name in parameter_names],
    ]
    shapes[float_columns] = shapes[float_columns].astype(float)
    sets = pd.DataFrame(curve_sets)
    set_float_columns = [
        "gap_lower_x",
        "gap_upper_x",
        "gap_n_groups",
        "n_hidden_outside_training_range",
        *[column for column in sets.columns if column.startswith("rank_correlation_with_")],
    ]
    sets[set_float_columns] = sets[set_float_columns].astype(float)
    if per_group:
        errors = pd.concat(per_group, ignore_index=True)
    else:
        errors = pd.DataFrame(
            columns=[
                *CURVE_SET_KEY,
                "group_key",
                "n_touches",
                "x",
                "y",
                "n_training_groups",
                "x_outside_training_range",
                "baseline_squared_error",
                "shape",
                "status",
                "reason",
                "prediction",
                "squared_error",
            ]
        )
    return sets, shapes, errors


def write_fit_stage_tables(
    output_dir: Path, curve_sets: pd.DataFrame, shapes: pd.DataFrame, errors: pd.DataFrame
) -> None:
    """Write the fit step's tables, from which the naming step can be run again with no refit."""
    output_dir = Path(output_dir)
    curve_sets.to_parquet(output_dir / FIT_STAGE_CURVE_SETS_FILENAME, index=False, engine="pyarrow")
    shapes.to_parquet(output_dir / FIT_STAGE_SHAPES_FILENAME, index=False, engine="pyarrow")
    errors.to_parquet(output_dir / HELD_OUT_PER_GROUP_FILENAME, index=False, engine="pyarrow")


def _shape_status(
    shape_row: Mapping[str, Any], hidden: pd.DataFrame, n_groups: int
) -> tuple[str, str, Optional[np.ndarray]]:
    """Return a shape's status, reason and errors. Errors are None if it leaves the comparison.

    A shape takes part only with a fit on all groups and a representable error on every hidden
    group. Otherwise the shape leaves this curve set's comparison, and its per-group rows stay stored.
    """
    if shape_row["all_groups_fit_status"] != FitStatus.CONVERGED.value:
        return shape_row["all_groups_fit_status"], shape_row["all_groups_fit_reason"], None
    if len(hidden) != n_groups:
        raise ValueError(f"Shape {shape_row['shape']} has {len(hidden)} hidden-group rows, expected {n_groups}")
    for status in (FitStatus.NOT_COMPUTABLE.value, FitStatus.DID_NOT_CONVERGE.value):
        failed = hidden[hidden["status"] == status]
        if not failed.empty:
            return status, f"{len(failed)} of {n_groups} hidden groups: {failed['reason'].iloc[0]}", None
    errors = hidden["squared_error"].to_numpy(dtype=float)
    if not errors_are_representable(errors):
        return (
            FitStatus.DID_NOT_CONVERGE.value,
            "held-out error too large to represent as a finite score",
            None,
        )
    return FitStatus.CONVERGED.value, "", errors


def _rank_correlation_with_size(n_touches: np.ndarray, residuals: np.ndarray) -> Optional[float]:
    return _rank_correlation(pd.Series(n_touches), pd.Series(residuals))


def _name_one_curve_set(
    curve_set: Mapping[str, Any], shape_rows: pd.DataFrame, hidden: Optional[pd.DataFrame]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare the shapes of one curve set. Returns its summary row and its shape rows."""
    summary: dict[str, Any] = dict(curve_set)
    fits: list[dict[str, Any]] = []
    empty_summary = {
        "is_scored": False,
        "best_shape": None,
        "best_shape_is_flat": False,
        "highest_scoring_shape": None,
        "tied_shapes": None,
        "n_tied_shapes": 0,
        "best_shape_prediction_training_average": None,
        "best_shape_prediction_overall_average": None,
        "best_shape_difference_to_highest_training_average": None,
        "best_shape_difference_to_highest_overall_average": None,
        "best_shape_difference_standard_error_training_average": None,
        "best_shape_difference_standard_error_overall_average": None,
        "best_shape_fitted_r2": None,
        "highest_prediction_training_average": None,
        "highest_prediction_overall_average": None,
        "highest_fitted_r2": None,
        "closest_shape": None,
        "closest_shape_fitted_r2": None,
        "closest_shape_prediction_training_average": None,
        "closest_shape_prediction_overall_average": None,
        "shapes_did_not_converge": "",
        "shapes_not_computable": "",
        "words": None,
        "curve_total_change": None,
        "curve_first_quarter_share": None,
        "curve_last_quarter_share": None,
        "sigmoid_transition_inside_x_range": False,
        "sigmoid_plateaus_inside_outcome_range": False,
        "sigmoid_name_shown": False,
        "gap_holds_largest_change": False,
        "gap_mentioned": False,
        "size_rank_correlation_signed_residual": None,
        "size_rank_correlation_absolute_residual": None,
        "size_rank_correlation_outcome": None,
        "baseline_over_total_variation": None,
    }
    summary.update(empty_summary)
    n_groups = int(curve_set["n_groups"])

    statuses: dict[str, tuple[str, str]] = {}
    errors_by_shape: dict[str, np.ndarray] = {}
    hidden_counts: dict[str, Counter] = {}
    computed_scores: dict[str, tuple[Optional[float], Optional[float]]] = {}
    is_scored_status = curve_set["status"] == GroupCurveSetStatus.SCORED.value
    baseline = None
    variation = None
    if is_scored_status:
        if hidden is None:
            raise ValueError(f"Curve set {curve_set['neuron_id']} {curve_set['outcome']} has no hidden-group rows")
        baseline_by_group = hidden[hidden["shape"] == FLAT_SHAPE_NAME]
        baseline = baseline_by_group["baseline_squared_error"].to_numpy(dtype=float)
        all_y = baseline_by_group["y"].to_numpy(dtype=float)
        variation = total_variation(all_y)
        for row in shape_rows.to_dict("records"):
            of_shape = hidden[hidden["shape"] == row["shape"]]
            status, reason, errors = _shape_status(row, of_shape, n_groups)
            statuses[row["shape"]] = (status, reason)
            hidden_counts[row["shape"]] = Counter(of_shape["status"])
            computed = of_shape["status"] == FitStatus.CONVERGED.value
            computed_scores[row["shape"]] = (None, None)
            if computed.any():
                computed_y = of_shape.loc[computed, "y"].to_numpy(dtype=float)
                computed_variation = float(np.sum((computed_y - np.mean(all_y)) ** 2))
                with np.errstate(over="ignore", invalid="ignore"):
                    computed_error = float(of_shape.loc[computed, "squared_error"].sum())
                if computed_variation > 0 and np.isfinite(computed_error):
                    computed_baseline = float(of_shape.loc[computed, "baseline_squared_error"].sum())
                    computed_scores[row["shape"]] = (
                        1.0 - computed_error / computed_baseline,
                        1.0 - computed_error / computed_variation,
                    )
            if errors is not None:
                errors_by_shape[row["shape"]] = errors

    comparison = compare_shapes(errors_by_shape, baseline) if is_scored_status else None
    # The comparison's numbers are against the training average. This moves them onto the overall
    # average. Names and ties do not change: the tie test depends on neither average.
    denominator_ratio = float(np.sum(baseline)) / variation if is_scored_status else None

    for row in shape_rows.to_dict("records"):
        name = row["shape"]
        status, reason = statuses.get(name, (FitStatus.NOT_COMPUTABLE.value, row["all_groups_fit_reason"]))
        counts = hidden_counts.get(name, Counter())
        in_comparison = comparison is not None and name in comparison.held_out_r2
        fits.append(
            {
                **row,
                "n_groups": n_groups,
                "status": status,
                "reason": reason,
                "hidden_groups_converged": counts[FitStatus.CONVERGED.value],
                "hidden_groups_did_not_converge": counts[FitStatus.DID_NOT_CONVERGE.value],
                "hidden_groups_not_computable": counts[FitStatus.NOT_COMPUTABLE.value],
                "hidden_groups_total": n_groups if is_scored_status else 0,
                "prediction_training_average": comparison.held_out_r2[name] if in_comparison else None,
                "prediction_overall_average": (
                    1.0 - float(np.sum(errors_by_shape[name])) / variation if in_comparison else None
                ),
                "prediction_training_average_on_computed_groups": computed_scores.get(name, (None, None))[0],
                "prediction_overall_average_on_computed_groups": computed_scores.get(name, (None, None))[1],
                "difference_to_highest_training_average": (
                    comparison.difference_to_highest[name] if in_comparison else None
                ),
                "difference_to_highest_overall_average": (
                    comparison.difference_to_highest[name] * denominator_ratio if in_comparison else None
                ),
                "difference_standard_error_training_average": (
                    comparison.difference_standard_error[name] if in_comparison else None
                ),
                "difference_standard_error_overall_average": (
                    comparison.difference_standard_error[name] * denominator_ratio if in_comparison else None
                ),
                "is_named_shape": in_comparison and name == comparison.named_shape,
                "is_highest_scoring_shape": in_comparison and name == comparison.highest_shape,
                "is_tied_shape": in_comparison and name in comparison.tied_shapes,
            }
        )
    if comparison is None:
        return summary, fits

    fit_by_shape = {row["shape"]: row for row in fits}
    named = fit_by_shape[comparison.named_shape]
    highest = fit_by_shape[comparison.highest_shape]
    summary.update(
        is_scored=True,
        best_shape=comparison.named_shape,
        best_shape_is_flat=comparison.named_shape == FLAT_SHAPE_NAME,
        highest_scoring_shape=comparison.highest_shape,
        tied_shapes=";".join(comparison.tied_shapes),
        n_tied_shapes=len(comparison.tied_shapes),
        best_shape_prediction_training_average=named["prediction_training_average"],
        best_shape_prediction_overall_average=named["prediction_overall_average"],
        baseline_over_total_variation=denominator_ratio,
        best_shape_difference_to_highest_training_average=named["difference_to_highest_training_average"],
        best_shape_difference_to_highest_overall_average=named["difference_to_highest_overall_average"],
        best_shape_difference_standard_error_training_average=named["difference_standard_error_training_average"],
        best_shape_difference_standard_error_overall_average=named["difference_standard_error_overall_average"],
        best_shape_fitted_r2=named["fitted_r2"],
        highest_prediction_training_average=highest["prediction_training_average"],
        highest_prediction_overall_average=highest["prediction_overall_average"],
        highest_fitted_r2=highest["fitted_r2"],
        shapes_did_not_converge=";".join(
            name for name, (status, _) in statuses.items() if status == FitStatus.DID_NOT_CONVERGE.value
        ),
        shapes_not_computable=";".join(
            name for name, (status, _) in statuses.items() if status == FitStatus.NOT_COMPUTABLE.value
        ),
        words=named["words"],
        curve_total_change=named["curve_total_change"],
        curve_first_quarter_share=named["curve_first_quarter_share"],
        curve_last_quarter_share=named["curve_last_quarter_share"],
        sigmoid_transition_inside_x_range=named["sigmoid_transition_inside_x_range"],
        sigmoid_plateaus_inside_outcome_range=named["sigmoid_plateaus_inside_outcome_range"],
        sigmoid_name_shown=named["sigmoid_name_shown"],
        gap_holds_largest_change=named["gap_holds_largest_change"],
        gap_mentioned=named["gap_holds_largest_change"],
    )
    if summary["best_shape_is_flat"]:
        others = [
            row
            for row in fits
            if row["shape"] != FLAT_SHAPE_NAME and row["shape"] in comparison.held_out_r2
        ]
        if others:
            closest = max(others, key=lambda row: row["fitted_r2"])
            summary.update(
                closest_shape=closest["shape"],
                closest_shape_fitted_r2=closest["fitted_r2"],
                closest_shape_prediction_training_average=closest["prediction_training_average"],
                closest_shape_prediction_overall_average=closest["prediction_overall_average"],
            )
    of_named = hidden[hidden["shape"] == comparison.named_shape]
    residuals = of_named["y"].to_numpy(dtype=float) - of_named["prediction"].to_numpy(dtype=float)
    sizes = of_named["n_touches"].to_numpy(dtype=int)
    summary.update(
        size_rank_correlation_signed_residual=_rank_correlation_with_size(sizes, residuals),
        size_rank_correlation_absolute_residual=_rank_correlation_with_size(sizes, np.abs(residuals)),
        size_rank_correlation_outcome=_rank_correlation_with_size(sizes, of_named["y"].to_numpy(dtype=float)),
    )
    return summary, fits


_SUMMARY_FLOAT_COLUMNS = (
    "best_shape_prediction_training_average",
    "best_shape_prediction_overall_average",
    "best_shape_difference_to_highest_training_average",
    "best_shape_difference_to_highest_overall_average",
    "best_shape_difference_standard_error_training_average",
    "best_shape_difference_standard_error_overall_average",
    "best_shape_fitted_r2",
    "highest_prediction_training_average",
    "highest_prediction_overall_average",
    "highest_fitted_r2",
    "closest_shape_fitted_r2",
    "closest_shape_prediction_training_average",
    "closest_shape_prediction_overall_average",
    "curve_total_change",
    "curve_first_quarter_share",
    "curve_last_quarter_share",
    "size_rank_correlation_signed_residual",
    "size_rank_correlation_absolute_residual",
    "size_rank_correlation_outcome",
    "baseline_over_total_variation",
)
_FITS_FLOAT_COLUMNS = (
    "prediction_training_average",
    "prediction_overall_average",
    "prediction_training_average_on_computed_groups",
    "prediction_overall_average_on_computed_groups",
    "difference_to_highest_training_average",
    "difference_to_highest_overall_average",
    "difference_standard_error_training_average",
    "difference_standard_error_overall_average",
)


def name_curve_sets(
    curve_sets: pd.DataFrame, shapes: pd.DataFrame, errors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the summary and fit tables from the fit step's tables alone, with no fitting."""
    hidden_by_key = dict(tuple(errors.groupby(CURVE_SET_KEY, sort=False))) if len(errors) else {}
    shapes_by_key = dict(tuple(shapes.groupby(CURVE_SET_KEY, sort=False)))
    summaries = []
    fits: list[dict[str, Any]] = []
    for curve_set in curve_sets.to_dict("records"):
        key = tuple(curve_set[column] for column in CURVE_SET_KEY)
        summary, fit_rows = _name_one_curve_set(curve_set, shapes_by_key[key], hidden_by_key.get(key))
        summaries.append(summary)
        fits.extend(fit_rows)
    summary_table = pd.DataFrame(summaries)
    summary_table[list(_SUMMARY_FLOAT_COLUMNS)] = summary_table[list(_SUMMARY_FLOAT_COLUMNS)].astype(float)
    fits_table = pd.DataFrame(fits)
    fits_table[list(_FITS_FLOAT_COLUMNS)] = fits_table[list(_FITS_FLOAT_COLUMNS)].astype(float)
    return summary_table, fits_table


def group_size_relation_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the median rank correlation with group size, per outcome and dimension, across neuron × contact types.

    One rank correlation per curve set, between its groups' touch counts and the signed and
    absolute held-out residuals of its named curve, and the outcome values themselves. Rows
    labelled "all" take the median across every curve set of the outcome.
    """
    rows = []
    scored = summary[summary["is_scored"]]
    for outcome, of_outcome in scored.groupby("outcome", sort=False):
        for dimension, part in [*of_outcome.groupby("dimension", sort=False), (_ALL_DIMENSIONS_LABEL, of_outcome)]:
            rows.append(
                {
                    "outcome": outcome,
                    "dimension": dimension,
                    "n_curve_sets": len(part),
                    "median_rank_correlation_size_outcome": part["size_rank_correlation_outcome"].median(),
                    "median_rank_correlation_size_signed_residual": part["size_rank_correlation_signed_residual"].median(),
                    "median_rank_correlation_size_absolute_residual": part["size_rank_correlation_absolute_residual"].median(),
                    "lowest_rank_correlation_size_signed_residual": part["size_rank_correlation_signed_residual"].min(),
                    "highest_rank_correlation_size_signed_residual": part["size_rank_correlation_signed_residual"].max(),
                }
            )
    return pd.DataFrame(rows)


def write_named_tables(output_dir: Path, summary: pd.DataFrame, fits: pd.DataFrame) -> None:
    """Write the naming step's tables, and the group-size relation that reads them."""
    output_dir = Path(output_dir)
    fits.to_parquet(output_dir / CURVE_FITS_FILENAME, index=False, engine="pyarrow")
    summary.to_csv(output_dir / CURVE_SUMMARY_FILENAME, index=False, encoding="utf-8", lineterminator="\n")
    group_size_relation_table(summary).to_csv(
        output_dir / GROUP_SIZE_RELATION_FILENAME, index=False, encoding="utf-8", lineterminator="\n"
    )


def name_from_stored_fit_tables(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the naming step on a folder's fit-step tables. Nothing is fitted or written."""
    output_dir = Path(output_dir)
    return name_curve_sets(
        pd.read_parquet(output_dir / FIT_STAGE_CURVE_SETS_FILENAME),
        pd.read_parquet(output_dir / FIT_STAGE_SHAPES_FILENAME),
        pd.read_parquet(output_dir / HELD_OUT_PER_GROUP_FILENAME),
    )


def excluded_groups_table(
    groups: pd.DataFrame, expectation: GroupTableExpectation, columns: GroupCurveColumns
) -> pd.DataFrame:
    """Return one row per group × outcome with no value, and why. They are in no curve of that outcome."""
    rows = []
    for outcome in columns.outcomes:
        blank = groups[groups[outcome.column].isna()]
        for _, row in blank.iterrows():
            rows.append(
                {
                    "group_key": row[expectation.group_key_column],
                    "neuron_id": row[expectation.neuron_column],
                    "contact_type": row[expectation.contact_type_column],
                    "n_touches": row[expectation.n_touches_column],
                    "left_out_of": f"{outcome.key} curves",
                    "status": row[f"{expectation.outcome_status_prefix}{outcome.column}"],
                    "reason": row["reason"],
                }
            )
    return pd.DataFrame(
        rows, columns=["group_key", "neuron_id", "contact_type", "n_touches", "left_out_of", "status", "reason"]
    )


def _status_counts(summary: pd.DataFrame, fits: pd.DataFrame) -> dict:
    return {
        "curve_sets": {key: int(value) for key, value in sorted(Counter(summary["status"]).items())},
        "shapes": {
            shape: {key: int(value) for key, value in sorted(Counter(group["status"]).items())}
            for shape, group in fits.groupby("shape", sort=True)
        },
    }


def write_run_meta(
    output_dir: Path,
    summary: pd.DataFrame,
    fits: pd.DataFrame,
    input_hashes: Mapping[str, str],
    input_records: Mapping[str, Any],
    n_groups_read: int,
    config_as_plain_data: Mapping,
) -> Path:
    """Write run_meta.json. Its presence means the fit tables are complete."""
    meta = {
        "input_sha256": input_hashes["groups_outcomes"],
        "input_hashes": dict(input_hashes),
        "input_records": dict(input_records),
        "config": config_as_plain_data,
        "status_counts": _status_counts(summary, fits),
        "n_curve_sets": len(summary),
        "n_groups_read": n_groups_read,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = Path(output_dir) / RUN_META_FILENAME
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    return path


def update_run_meta_after_naming(
    output_dir: Path, summary: pd.DataFrame, fits: pd.DataFrame, config_as_plain_data: Mapping
) -> None:
    """Record, in the finished run's meta file, that its tables were named again with no refit."""
    path = Path(output_dir) / RUN_META_FILENAME
    with open(path, encoding="utf-8") as handle:
        meta = json.load(handle)
    meta.update(
        config=config_as_plain_data,
        status_counts=_status_counts(summary, fits),
        named_again_with_no_refit_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


def write_excluded_groups(output_dir: Path, excluded: pd.DataFrame) -> None:
    excluded.to_csv(Path(output_dir) / EXCLUDED_GROUPS_FILENAME, index=False, encoding="utf-8", lineterminator="\n")
