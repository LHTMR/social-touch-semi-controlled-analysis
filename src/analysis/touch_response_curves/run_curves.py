"""Fit every curve set and write the fit tables and run metadata.

One curve set is one neuron × contact type × outcome × dimension. Each is seeded from its
position in the config and in the sorted neuron list, so results do not depend on run
order or worker count. A failed or non-computable fit is a recorded status. Corrupt input
raises and names the curve set.

The named curve (the researcher's decision 12) is the one described in words. Depth and area stay
two separate dimensions, and no block or order term enters any fit.

This module must not know about plotting.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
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
import threadpoolctl

from analysis.touch_response_curves.curve_description import (
    BehaviourThresholds,
    CoverageSettings,
    CoverageStatus,
    check_sigmoid_features,
    describe_curve_behaviour,
    find_coverage_gap,
    gap_holds_largest_change,
)
from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    EXCLUDED_TOUCHES_FILENAME,
    RUN_META_FILENAME,
)
from analysis.touch_response_curves.curve_scoring import (
    CurveSetScores,
    CurveSetStatus,
    ShapeScore,
    SplitSettings,
    curve_set_seed_sequence,
    score_curve_set,
)
from analysis.touch_response_curves.curve_shapes import (
    FLAT_SHAPE_NAME,
    SIGMOID_SHAPE_NAME,
    FitStatus,
    SolverSettings,
    select_curve_shapes,
)

_WINDOWS_IDLE_PRIORITY_CLASS = 0x40
_POSIX_LOWEST_PRIORITY_INCREMENT = 19
_PROGRESS_EVERY_N_CURVE_SETS = 50


@dataclass(frozen=True)
class OutcomeColumn:
    key: str
    column: str


@dataclass(frozen=True)
class DimensionColumns:
    """One touch dimension. ``columns`` gives its column per contact type."""

    key: str
    unit: str
    columns: Mapping[str, str]


@dataclass(frozen=True)
class CurveFitSettings:
    """Everything one curve set needs, sent to each worker."""

    shape_names: tuple[str, ...]
    splits: SplitSettings
    solver: SolverSettings
    seed: int
    thresholds: BehaviourThresholds
    coverage: CoverageSettings
    coverage_points_per_bin: int
    sigmoid_transition_half_widths: float


@dataclass(frozen=True)
class ComputeSettings:
    n_workers: int
    idle_priority: bool
    blas_threads_per_worker: int

    def __post_init__(self) -> None:
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}")
        if self.blas_threads_per_worker < 1:
            raise ValueError(f"blas_threads_per_worker must be >= 1, got {self.blas_threads_per_worker}")


@dataclass(frozen=True)
class CurveTableColumns:
    """How the table names its touches, and the curve sets the run must end up with."""

    touch_id: str
    neuron: str
    contact_type: str
    outcomes: tuple[OutcomeColumn, ...]
    dimensions: tuple[DimensionColumns, ...]
    contact_types: tuple[str, ...]
    n_curve_sets: int


@dataclass(frozen=True)
class CurveSetTask:
    """The touches of one curve set, ready for fitting, and its left-out counts."""

    neuron_id: str
    contact_type: str
    outcome: str
    outcome_column: str
    dimension: str
    x_column: str
    x_unit: str
    seed_key: tuple[int, ...]
    x: np.ndarray
    y: np.ndarray
    n_touches_of_neuron_contact: int
    n_no_outcome_value: int
    n_no_x_value: int
    n_x_not_positive: int
    rank_correlations: Mapping[str, Optional[float]]


def _rank_correlation(first: pd.Series, second: pd.Series) -> Optional[float]:
    """Return the Spearman correlation, or None if undefined (constant or too few values)."""
    if len(first) < 2 or first.nunique() < 2 or second.nunique() < 2:
        return None
    return float(np.corrcoef(first.rank(), second.rank())[0, 1])


def _valid_x_mask(values: pd.Series) -> pd.Series:
    """A touch enters a dimension's curves only with a measured value above 0 (P1, P3)."""
    return values.notna() & (values > 0)


def build_curve_set_tasks(table: pd.DataFrame, columns: CurveTableColumns) -> list[CurveSetTask]:
    """Return one task per neuron × contact type × outcome × dimension, or raise on a wrong count."""
    tasks = []
    neurons = sorted(table[columns.neuron].unique())
    for neuron_index, neuron in enumerate(neurons):
        for contact_index, contact_type in enumerate(columns.contact_types):
            touches = table[(table[columns.neuron] == neuron) & (table[columns.contact_type] == contact_type)]
            for outcome_index, outcome in enumerate(columns.outcomes):
                outcome_values = touches[outcome.column]
                has_outcome = outcome_values.notna()
                for dimension_index, dimension in enumerate(columns.dimensions):
                    x_column = dimension.columns[contact_type]
                    x_values = touches[x_column]
                    valid = has_outcome & _valid_x_mask(x_values)
                    correlations = {}
                    for other in columns.dimensions:
                        if other.key == dimension.key:
                            continue
                        other_values = touches[other.columns[contact_type]]
                        both = valid & _valid_x_mask(other_values)
                        correlations[other.key] = _rank_correlation(x_values[both], other_values[both])
                    tasks.append(
                        CurveSetTask(
                            neuron_id=neuron,
                            contact_type=contact_type,
                            outcome=outcome.key,
                            outcome_column=outcome.column,
                            dimension=dimension.key,
                            x_column=x_column,
                            x_unit=dimension.unit,
                            seed_key=(neuron_index, contact_index, outcome_index, dimension_index),
                            x=x_values[valid].to_numpy(dtype=float),
                            y=outcome_values[valid].to_numpy(dtype=float),
                            n_touches_of_neuron_contact=len(touches),
                            n_no_outcome_value=int((~has_outcome).sum()),
                            n_no_x_value=int(x_values.isna().sum()),
                            n_x_not_positive=int((x_values <= 0).sum()),
                            rank_correlations=correlations,
                        )
                    )
    if len(tasks) != columns.n_curve_sets:
        raise ValueError(f"Built {len(tasks)} curve sets, expected {columns.n_curve_sets}")
    return tasks


def _named_score(scores: CurveSetScores) -> ShapeScore:
    return next(score for score in scores.shape_scores if score.shape_name == scores.best_shape)


def _highest_score(scores: CurveSetScores) -> ShapeScore:
    return next(score for score in scores.shape_scores if score.shape_name == scores.highest_scoring_shape)


def _score_of_empty_curve_set(task: CurveSetTask, settings: CurveFitSettings) -> tuple[str, str, list[dict]]:
    """A curve set with no touches is recorded by status; the scorer takes no empty input."""
    reason = (
        f"0 touches cannot fill {settings.splits.n_folds} folds: "
        f"{task.n_no_outcome_value} of {task.n_touches_of_neuron_contact} touches have no value for this outcome"
    )
    fit_rows = [
        {
            "shape": shape.name,
            "n_parameters": shape.n_parameters,
            "status": FitStatus.NOT_COMPUTABLE.value,
            "reason": reason,
            "converged_folds": 0,
            "total_folds": settings.splits.total_folds,
            "fitted_r2": None,
            "held_out_r2_mean": None,
            "held_out_r2_standard_error": None,
            "is_named_shape": False,
            "is_highest_scoring_shape": False,
            "is_tied_shape": False,
            "parameters": {},
        }
        for shape in select_curve_shapes(settings.shape_names)
    ]
    return CurveSetStatus.TOO_FEW_TOUCHES_FOR_FOLDS.value, reason, fit_rows


def _fit_rows_of(scores: CurveSetScores) -> list[dict]:
    return [
        {
            "shape": score.shape_name,
            "n_parameters": score.n_parameters,
            "status": score.status.value,
            "reason": score.reason,
            "converged_folds": score.converged_folds,
            "total_folds": score.total_folds,
            "fitted_r2": score.fitted_r2,
            "held_out_r2_mean": score.held_out_r2_mean,
            "held_out_r2_standard_error": score.held_out_r2_standard_error,
            "is_named_shape": score.shape_name == scores.best_shape,
            "is_highest_scoring_shape": score.shape_name == scores.highest_scoring_shape,
            "is_tied_shape": score.shape_name in scores.tied_shapes,
            "parameters": score.parameters or {},
        }
        for score in scores.shape_scores
    ]


def _describe_coverage(task: CurveSetTask, settings: CurveFitSettings, named: Optional[ShapeScore]) -> dict:
    """Return the gap columns. The gap is mentioned only if a non-flat curve changes most in it."""
    empty = {
        "gap_status": None,
        "gap_lower_x": None,
        "gap_upper_x": None,
        "gap_n_touches": None,
        "gap_holds_largest_change": False,
        "gap_mentioned": False,
    }
    if task.x.size == 0:
        return empty
    coverage = find_coverage_gap(task.x, settings.coverage)
    result = {**empty, "gap_status": coverage.status.value}
    if coverage.status is not CoverageStatus.GAP_FOUND:
        return result
    result.update(
        gap_lower_x=coverage.gap.lower_x,
        gap_upper_x=coverage.gap.upper_x,
        gap_n_touches=coverage.gap.n_touches,
    )
    if named is not None and named.shape_name != FLAT_SHAPE_NAME:
        holds = gap_holds_largest_change(named.curve.predict, coverage, settings.coverage_points_per_bin)
        result.update(gap_holds_largest_change=holds, gap_mentioned=holds)
    return result


def _describe_sigmoid_name(task: CurveSetTask, settings: CurveFitSettings, named: ShapeScore) -> dict:
    """Return whether the sigmoid's features are visible; all False for any other named shape."""
    if named.shape_name != SIGMOID_SHAPE_NAME:
        return {
            "sigmoid_transition_inside_x_range": False,
            "sigmoid_plateaus_inside_outcome_range": False,
            "sigmoid_name_shown": False,
        }
    parameters = named.parameters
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


def _fit_curve_set(task: CurveSetTask, settings: CurveFitSettings) -> tuple[dict, list[dict]]:
    """Score, describe and summarise one curve set. Returns its summary row and fit rows."""
    identity = {
        "neuron_id": task.neuron_id,
        "contact_type": task.contact_type,
        "outcome": task.outcome,
        "dimension": task.dimension,
    }
    summary: dict[str, Any] = {
        **identity,
        "outcome_column": task.outcome_column,
        "x_column": task.x_column,
        "x_unit": task.x_unit,
        "n_touches": int(task.x.size),
        "n_touches_of_neuron_contact": task.n_touches_of_neuron_contact,
        "n_no_outcome_value": task.n_no_outcome_value,
        "n_no_x_value": task.n_no_x_value,
        "n_x_not_positive": task.n_x_not_positive,
    }

    if task.x.size == 0:
        status, reason, fit_rows = _score_of_empty_curve_set(task, settings)
        scores = None
    else:
        scores = score_curve_set(
            task.x,
            task.y,
            select_curve_shapes(settings.shape_names),
            settings.splits,
            settings.solver,
            curve_set_seed_sequence(settings.seed, task.seed_key),
        )
        status, reason, fit_rows = scores.status.value, scores.reason, _fit_rows_of(scores)

    is_scored = status == CurveSetStatus.SCORED.value
    named = _named_score(scores) if is_scored else None
    highest = _highest_score(scores) if is_scored else None
    did_not_converge = [row["shape"] for row in fit_rows if row["status"] == FitStatus.DID_NOT_CONVERGE.value]
    not_computable = [row["shape"] for row in fit_rows if row["status"] == FitStatus.NOT_COMPUTABLE.value]
    summary.update(
        status=status,
        reason=reason,
        is_scored=is_scored,
        best_shape=named.shape_name if is_scored else None,
        best_shape_is_flat=is_scored and named.shape_name == FLAT_SHAPE_NAME,
        highest_scoring_shape=highest.shape_name if is_scored else None,
        tied_shapes=";".join(scores.tied_shapes) if is_scored else None,
        n_tied_shapes=len(scores.tied_shapes) if is_scored else 0,
        best_shape_held_out_r2=named.held_out_r2_mean if is_scored else None,
        best_shape_held_out_r2_standard_error=named.held_out_r2_standard_error if is_scored else None,
        best_shape_fitted_r2=named.fitted_r2 if is_scored else None,
        highest_held_out_r2=highest.held_out_r2_mean if is_scored else None,
        highest_held_out_r2_standard_error=highest.held_out_r2_standard_error if is_scored else None,
        highest_fitted_r2=highest.fitted_r2 if is_scored else None,
        shapes_did_not_converge=";".join(did_not_converge),
        shapes_not_computable=";".join(not_computable),
    )

    if task.x.size > 0:
        lower, upper = np.percentile(
            task.x, (settings.thresholds.lower_percentile, settings.thresholds.upper_percentile)
        )
        summary.update(x_percentile_lower=float(lower), x_percentile_upper=float(upper))
    else:
        summary.update(x_percentile_lower=None, x_percentile_upper=None)

    if is_scored:
        description = describe_curve_behaviour(
            named.curve.predict, named.shape_name, task.x, settings.thresholds
        )
        summary.update(
            words=description.words,
            curve_total_change=description.total_change,
            curve_first_quarter_share=description.first_quarter_share,
            curve_last_quarter_share=description.last_quarter_share,
            **_describe_sigmoid_name(task, settings, named),
        )
    else:
        summary.update(
            words=None,
            curve_total_change=None,
            curve_first_quarter_share=None,
            curve_last_quarter_share=None,
            sigmoid_transition_inside_x_range=False,
            sigmoid_plateaus_inside_outcome_range=False,
            sigmoid_name_shown=False,
        )
    summary.update(_describe_coverage(task, settings, named))
    summary.update({f"rank_correlation_with_{key}": value for key, value in task.rank_correlations.items()})

    identified_fit_rows = [{**identity, "n_touches": int(task.x.size), **row} for row in fit_rows]
    return summary, identified_fit_rows


def _fit_curve_set_naming_it_on_failure(job: tuple[CurveSetTask, CurveFitSettings]) -> tuple[dict, list[dict]]:
    task, settings = job
    try:
        return _fit_curve_set(task, settings)
    except Exception as error:
        raise RuntimeError(
            f"Curve set {task.neuron_id} {task.contact_type} {task.outcome} {task.dimension} "
            f"failed with {type(error).__name__}: {error}"
        ) from error


def _lower_own_priority_to_idle() -> None:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _WINDOWS_IDLE_PRIORITY_CLASS):
            raise ctypes.WinError()
    else:
        os.nice(_POSIX_LOWEST_PRIORITY_INCREMENT)


def _set_up_worker(compute: ComputeSettings) -> None:
    """Limit BLAS threads and lower priority. Runs once in each worker process."""
    threadpoolctl.threadpool_limits(limits=compute.blas_threads_per_worker)
    if compute.idle_priority:
        _lower_own_priority_to_idle()


def fit_all_curve_sets(
    tasks: list[CurveSetTask], settings: CurveFitSettings, compute: ComputeSettings
) -> tuple[list[dict], list[dict]]:
    """Fit all tasks in worker processes. Results keep the tasks' order, whatever the workers do."""
    jobs = [(task, settings) for task in tasks]
    summaries: list[dict] = []
    fit_rows: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=compute.n_workers, initializer=_set_up_worker, initargs=(compute,)
    ) as pool:
        for done, (summary, rows) in enumerate(
            pool.map(_fit_curve_set_naming_it_on_failure, jobs, chunksize=1), start=1
        ):
            summaries.append(summary)
            fit_rows.extend(rows)
            if done % _PROGRESS_EVERY_N_CURVE_SETS == 0 or done == len(jobs):
                print(f"[touch response curves] {done} of {len(jobs)} curve sets done", flush=True)
    return summaries, fit_rows


def _curve_fits_table(fit_rows: list[dict]) -> pd.DataFrame:
    """Return the long fit table, one column per parameter name, in order of first appearance."""
    parameter_names = list(dict.fromkeys(name for row in fit_rows for name in row["parameters"]))
    flattened = []
    for row in fit_rows:
        flat = {key: value for key, value in row.items() if key != "parameters"}
        for name in parameter_names:
            flat[f"parameter_{name}"] = row["parameters"].get(name)
        flattened.append(flat)
    table = pd.DataFrame(flattened)
    float_columns = [
        "fitted_r2",
        "held_out_r2_mean",
        "held_out_r2_standard_error",
        *[f"parameter_{name}" for name in parameter_names],
    ]
    table[float_columns] = table[float_columns].astype(float)
    return table


def excluded_touches_table(
    table: pd.DataFrame, no_contact: pd.DataFrame, columns: CurveTableColumns
) -> pd.DataFrame:
    """Return one row per touch left out of whole dimensions, and why.

    A touch blank for one outcome only is not listed here: it is absent for that outcome,
    counted per curve set in ``n_no_outcome_value``.
    """
    rows = [
        pd.DataFrame(
            {
                "touch_id": no_contact[columns.touch_id],
                "neuron_id": no_contact[columns.neuron],
                "contact_type": no_contact[columns.contact_type],
                "left_out_of": "all curves",
                "x_column": "",
                "x_value": np.nan,
                "reason": no_contact["reason"],
            }
        )
    ]
    for dimension in columns.dimensions:
        for contact_type in columns.contact_types:
            x_column = dimension.columns[contact_type]
            touches = table[table[columns.contact_type] == contact_type]
            for mask, reason in (
                (touches[x_column].isna(), "no value for this dimension"),
                (touches[x_column] <= 0, "value at or below 0, which every shape must be compared without"),
            ):
                selected = touches[mask]
                if selected.empty:
                    continue
                rows.append(
                    pd.DataFrame(
                        {
                            "touch_id": selected[columns.touch_id],
                            "neuron_id": selected[columns.neuron],
                            "contact_type": contact_type,
                            "left_out_of": f"{dimension.key} curves",
                            "x_column": x_column,
                            "x_value": selected[x_column],
                            "reason": reason,
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def _status_counts(summary: pd.DataFrame, fits: pd.DataFrame) -> dict:
    return {
        "curve_sets": {key: int(value) for key, value in sorted(Counter(summary["status"]).items())},
        "shapes": {
            shape: {key: int(value) for key, value in sorted(Counter(group["status"]).items())}
            for shape, group in fits.groupby("shape", sort=True)
        },
    }


def run_curve_fits(
    table: pd.DataFrame,
    no_contact: pd.DataFrame,
    columns: CurveTableColumns,
    settings: CurveFitSettings,
    compute: ComputeSettings,
    input_sha256: str,
    config_as_plain_data: Mapping,
    output_dir: Path,
) -> list[Path]:
    """Fit all curve sets and write the tables into an existing folder.

    ``run_meta.json`` is written last, so its presence means the fit tables are complete.
    """
    tasks = build_curve_set_tasks(table, columns)
    summaries, fit_rows = fit_all_curve_sets(tasks, settings, compute)
    summary = pd.DataFrame(summaries)
    fits = _curve_fits_table(fit_rows)
    excluded = excluded_touches_table(table, no_contact, columns)

    output_dir = Path(output_dir)
    fits_path = output_dir / CURVE_FITS_FILENAME
    summary_path = output_dir / CURVE_SUMMARY_FILENAME
    excluded_path = output_dir / EXCLUDED_TOUCHES_FILENAME
    meta_path = output_dir / RUN_META_FILENAME
    fits.to_parquet(fits_path, index=False, engine="pyarrow")
    summary.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    excluded.to_csv(excluded_path, index=False, encoding="utf-8", lineterminator="\n")

    meta = {
        "input_sha256": input_sha256,
        "config": config_as_plain_data,
        "seed": settings.seed,
        "status_counts": _status_counts(summary, fits),
        "n_curve_sets": len(summary),
        "n_touches_read": len(table),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(meta_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    return [fits_path, summary_path, excluded_path, meta_path]
