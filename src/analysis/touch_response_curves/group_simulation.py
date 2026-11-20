"""Simulate the scoring on real groupings, to measure how much overlap inflates strength.

Each run draws one value per touch on the real touches of one neuron × contact type. A group's
value is the mean of its members' values, and its x is its real median. Both hiding rules score
the same simulated values, so the two columns of a run differ only by the rule:

- leave out every group sharing a touch with the hidden group;
- use all other groups, overlapping ones included.

Conditions: pure noise, and a known shape per touch for each of the six shapes, at given shares of
per-touch variation. The group values are means of touches, unlike real map outcomes, so this
measures the overlap and not the outcomes' own behaviour.

This module must not know about files beyond what its caller hands it.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from analysis.touch_response_curves.curve_shapes import (
    FLAT_SHAPE_NAME,
    SolverSettings,
    select_curve_shapes,
)
from analysis.touch_response_curves.group_scoring import (
    HidingRule,
    baseline_squared_errors,
    compare_shapes,
    errors_are_representable,
    explain_why_curve_set_has_no_score,
    held_out_errors_of_shape,
    total_variation,
    training_masks,
)
from analysis.touch_response_curves.run_curves import ComputeSettings, _set_up_worker

NOISE_CONDITION = "noise"
_PROGRESS_EVERY_N_RUNS = 100


@dataclass(frozen=True)
class SimulationStopRule:
    """Set before any result was seen. Crossing either stops the real run."""

    noise_median_top_score_above: float
    noise_flat_named_share_below: float


@dataclass(frozen=True)
class SimulationSettings:
    units: tuple[tuple[str, str], ...]
    seed: int
    n_noise_runs: int
    n_shape_runs: int
    signal_shares: tuple[float, ...]
    dimensions_per_run: int
    exponential_exponent_span: float
    sigmoid_width_as_share_of_central_range: float
    stop_rule: SimulationStopRule

    def __post_init__(self) -> None:
        if self.dimensions_per_run not in (1, 3):
            raise ValueError(f"dimensions_per_run must be 1 or 3, got {self.dimensions_per_run}")
        if not all(0 < share < 1 for share in self.signal_shares):
            raise ValueError(f"Signal shares must lie in (0, 1): {self.signal_shares}")


@dataclass(frozen=True, eq=False)
class SimulationUnit:
    """One real neuron × contact type: its groups, and its touches on one dimension."""

    neuron: str
    contact_type: str
    dimension: str
    touch_x: np.ndarray
    group_x: np.ndarray
    # Groups × touches: 1 where the touch belongs to the group.
    membership: np.ndarray
    overlap: np.ndarray

    def __post_init__(self) -> None:
        if self.membership.shape != (self.group_x.size, self.touch_x.size):
            raise ValueError(f"Membership {self.membership.shape} disagrees with {self.group_x.size} groups")

    def group_values(self, touch_values: np.ndarray) -> np.ndarray:
        return (self.membership @ touch_values) / self.membership.sum(axis=1)


def known_shape_values(shape_name: str, touch_x: np.ndarray, settings: SimulationSettings) -> np.ndarray:
    """Return a known curve's values at the touches, before scaling to its signal share."""
    if shape_name == FLAT_SHAPE_NAME:
        return np.zeros(touch_x.shape)
    if shape_name == "linear":
        return touch_x.copy()
    if shape_name == "logarithmic":
        return np.log(touch_x)
    median = float(np.median(touch_x))
    if shape_name == "quadratic":
        return -((touch_x - median) ** 2)
    if shape_name == "exponential":
        position = (touch_x - touch_x.min()) / np.ptp(touch_x)
        return np.exp(settings.exponential_exponent_span * position)
    if shape_name == "sigmoid":
        lower, upper = np.percentile(touch_x, (5.0, 95.0))
        width = settings.sigmoid_width_as_share_of_central_range * (upper - lower)
        if not width > 0:
            raise ValueError(f"Touch values have no spread between their percentiles: {lower}, {upper}")
        return expit((touch_x - median) / width)
    raise ValueError(f"Unknown shape {shape_name}")


def simulated_touch_values(
    condition: str, signal_share: float, unit: SimulationUnit, rng: np.random.Generator, settings: SimulationSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-touch values and the noiseless curve under them, with noise of variance 1.

    The curve is scaled so that it holds the given share of the per-touch variation.
    """
    noise = rng.standard_normal(unit.touch_x.size)
    if condition == NOISE_CONDITION or condition == FLAT_SHAPE_NAME:
        return noise, np.zeros(noise.shape)
    curve = known_shape_values(condition, unit.touch_x, settings)
    spread = float(np.std(curve))
    if not spread > 0:
        raise ValueError(f"Curve {condition} does not vary on {unit.neuron} {unit.contact_type}")
    scaled = (curve - np.mean(curve)) / spread * np.sqrt(signal_share / (1.0 - signal_share))
    return scaled + noise, scaled


@dataclass(frozen=True)
class SimulationJob:
    unit_index: int
    dimension_index: int
    condition_index: int
    run: int
    condition: str
    signal_share: float


def _score_one_rule(
    rule: HidingRule,
    unit: SimulationUnit,
    y: np.ndarray,
    shape_names: tuple[str, ...],
    solver: SolverSettings,
) -> dict[str, Any]:
    masks = training_masks(unit.overlap, rule)
    no_score = explain_why_curve_set_has_no_score(unit.group_x, y, masks)
    if no_score is not None:
        raise ValueError(f"Simulated curve set of {unit.neuron} has no score: {no_score}")
    baseline = baseline_squared_errors(y, masks)
    errors_by_shape: dict[str, np.ndarray] = {}
    left: list[str] = []
    for shape in select_curve_shapes(shape_names):
        errors = held_out_errors_of_shape(shape, unit.group_x, y, masks, solver)
        if errors.all_converged and errors_are_representable(errors.squared_errors):
            errors_by_shape[shape.name] = errors.squared_errors
        else:
            left.append(shape.name)
    comparison = compare_shapes(errors_by_shape, baseline)
    variation = total_variation(y)
    scores = {name: 1.0 - float(np.sum(errors)) / variation for name, errors in errors_by_shape.items()}
    return {
        "rule": rule.value,
        "top_score": scores[comparison.highest_shape],
        "highest_shape": comparison.highest_shape,
        "named_shape": comparison.named_shape,
        "named_score": scores[comparison.named_shape],
        "tied_shapes": ";".join(comparison.tied_shapes),
        "shapes_left_comparison": ";".join(left),
        "baseline_over_total_variation": float(np.sum(baseline)) / variation,
        **{f"score_{name}": value for name, value in scores.items()},
    }


def _simulated_group_values(
    job: SimulationJob, unit: SimulationUnit, settings: SimulationSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Return a run's group values and the noiseless curve under them. They depend on the job alone."""
    seed = np.random.SeedSequence(
        entropy=settings.seed, spawn_key=(job.unit_index, job.dimension_index, job.condition_index, job.run)
    )
    rng = np.random.default_rng(seed)
    touch_values, curve = simulated_touch_values(job.condition, job.signal_share, unit, rng, settings)
    return unit.group_values(touch_values), unit.group_values(curve)


def _run_job(
    job: SimulationJob,
    unit: SimulationUnit,
    settings: SimulationSettings,
    shape_names: tuple[str, ...],
    solver: SolverSettings,
) -> list[dict[str, Any]]:
    y, group_curve = _simulated_group_values(job, unit, settings)
    deviation = y - np.mean(y)
    true_group_share = 1.0 - float(np.sum((y - group_curve) ** 2) / np.sum(deviation**2))
    identity = {
        "neuron": unit.neuron,
        "contact_type": unit.contact_type,
        "n_groups": unit.group_x.size,
        "dimension": unit.dimension,
        "condition": job.condition,
        "signal_share": job.signal_share,
        "run": job.run,
        "true_curve_share_of_group_variation": true_group_share,
    }
    return [
        {**identity, **_score_one_rule(rule, unit, y, shape_names, solver)}
        for rule in (HidingRule.LEAVE_OUT_OVERLAPPING, HidingRule.ALL_OTHER_GROUPS)
    ]


def _run_job_naming_it_on_failure(payload: tuple) -> list[dict[str, Any]]:
    job, unit, settings, shape_names, solver = payload
    try:
        return _run_job(job, unit, settings, shape_names, solver)
    except Exception as error:
        raise RuntimeError(
            f"Simulation {unit.neuron} {unit.contact_type} {unit.dimension} {job.condition} "
            f"{job.signal_share} run {job.run} failed with {type(error).__name__}: {error}"
        ) from error


def simulation_jobs(settings: SimulationSettings, shape_names: tuple[str, ...], n_dimensions: int) -> list[SimulationJob]:
    """Return every run. Noise runs first; each shape runs at each signal share."""
    conditions: list[tuple[str, float, int]] = [(NOISE_CONDITION, 0.0, settings.n_noise_runs)]
    conditions.extend(
        (name, share, settings.n_shape_runs) for name in shape_names for share in settings.signal_shares
    )
    jobs = []
    for unit_index in range(len(settings.units)):
        for condition_index, (condition, share, n_runs) in enumerate(conditions):
            for run in range(n_runs):
                if settings.dimensions_per_run == 1:
                    dimensions = [run % n_dimensions]
                else:
                    dimensions = list(range(n_dimensions))
                for dimension_index in dimensions:
                    jobs.append(SimulationJob(unit_index, dimension_index, condition_index, run, condition, share))
    return jobs


def run_simulation(
    units: list[list[SimulationUnit]],
    jobs: list[SimulationJob],
    settings: SimulationSettings,
    shape_names: tuple[str, ...],
    solver: SolverSettings,
    compute: ComputeSettings,
) -> pd.DataFrame:
    """Run the jobs. ``units[unit_index][dimension_index]`` gives a job its groups and touches."""
    payloads = [(job, units[job.unit_index][job.dimension_index], settings, shape_names, solver) for job in jobs]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=compute.n_workers, initializer=_set_up_worker, initargs=(compute,)) as pool:
        for done, job_rows in enumerate(pool.map(_run_job_naming_it_on_failure, payloads, chunksize=1), start=1):
            rows.extend(job_rows)
            if done % _PROGRESS_EVERY_N_RUNS == 0 or done == len(payloads):
                print(f"[group curve simulation] {done} of {len(payloads)} runs done", flush=True)
    return pd.DataFrame(rows)


def rescore_training_mean_runs_on_overall_average(
    runs: pd.DataFrame, units: list[list[SimulationUnit]], jobs: list[SimulationJob], settings: SimulationSettings
) -> pd.DataFrame:
    """Return runs stored with the training-mean score, moved onto the overall-average score, with no fit.

    Each run's group values are drawn again from its seed, which gives its two denominators. Scores
    move by ``1 - (1 - score) * ratio``. Names and ties do not change: they do not depend on the denominator.
    """
    ratios: dict[tuple, float] = {}
    for job in jobs:
        unit = units[job.unit_index][job.dimension_index]
        y, _ = _simulated_group_values(job, unit, settings)
        variation = total_variation(y)
        for rule in HidingRule:
            baseline = baseline_squared_errors(y, training_masks(unit.overlap, rule))
            key = (unit.neuron, unit.dimension, job.condition, job.signal_share, job.run, rule.value)
            ratios[key] = float(np.sum(baseline)) / variation
    identity = ["neuron", "dimension", "condition", "signal_share", "run", "rule"]
    rescored = runs.copy()
    rescored["baseline_over_total_variation"] = [ratios[tuple(row)] for row in runs[identity].itertuples(index=False)]
    score_columns = ["top_score", "named_score", *[column for column in runs.columns if column.startswith("score_")]]
    for column in score_columns:
        rescored[column] = 1.0 - (1.0 - runs[column]) * rescored["baseline_over_total_variation"]
    return rescored


def _true_shape(condition: pd.Series) -> pd.Series:
    """Return the shape behind each condition: noise has no relation to x, so flat is its truth."""
    return condition.where(condition != NOISE_CONDITION, FLAT_SHAPE_NAME)


def _true_shape_is_tied(row: pd.Series) -> bool:
    return row["true_shape"] in row["tied_shapes"].split(";")


def summarise_simulation(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per neuron × contact type × condition × signal share × hiding rule."""
    with_truth = runs.assign(true_shape=_true_shape(runs["condition"]))
    with_truth = with_truth.assign(
        flat_named=with_truth["named_shape"] == FLAT_SHAPE_NAME,
        true_best_or_tied=with_truth.apply(_true_shape_is_tied, axis=1),
        true_named=with_truth["named_shape"] == with_truth["true_shape"],
        true_highest=with_truth["highest_shape"] == with_truth["true_shape"],
    )
    rows = []
    keys = ["neuron", "contact_type", "n_groups", "condition", "signal_share", "rule"]
    for key, group in with_truth.groupby(keys, sort=False):
        rows.append(
            {
                **dict(zip(keys, key)),
                "n_runs": len(group),
                "median_top_score": group["top_score"].median(),
                "p90_top_score": group["top_score"].quantile(0.9),
                "median_named_score": group["named_score"].median(),
                "share_flat_named": group["flat_named"].mean(),
                "share_true_best_or_tied": group["true_best_or_tied"].mean(),
                "share_true_named": group["true_named"].mean(),
                "share_true_highest": group["true_highest"].mean(),
                "median_true_curve_share_of_group_variation": group["true_curve_share_of_group_variation"].median(),
                "share_runs_where_a_shape_left": (group["shapes_left_comparison"] != "").mean(),
            }
        )
    return pd.DataFrame(rows)


def overlap_inflation_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the median paired gap in top score: all other groups minus leaving out overlapping groups."""
    keys = ["neuron", "contact_type", "n_groups", "dimension", "condition", "signal_share", "run"]
    leave_out = runs[runs["rule"] == HidingRule.LEAVE_OUT_OVERLAPPING.value].set_index(keys)["top_score"]
    all_others = runs[runs["rule"] == HidingRule.ALL_OTHER_GROUPS.value].set_index(keys)["top_score"]
    gap = (all_others - leave_out).rename("gap").reset_index()
    if gap["gap"].isna().any():
        raise ValueError("A run lacks one of the two hiding rules")
    rows = []
    for key, group in gap.groupby(["neuron", "contact_type", "n_groups", "condition", "signal_share"], sort=False):
        rows.append(
            {
                "neuron": key[0],
                "contact_type": key[1],
                "n_groups": key[2],
                "condition": key[3],
                "signal_share": key[4],
                "n_runs": len(group),
                "median_gap_in_top_score": group["gap"].median(),
                "lowest_gap": group["gap"].min(),
                "highest_gap": group["gap"].max(),
            }
        )
    return pd.DataFrame(rows)


def stop_rule_verdict(summary: pd.DataFrame, rule: SimulationStopRule) -> dict[str, Any]:
    """Return, per neuron × contact type, whether noise crosses the stop rule under the chosen hiding rule."""
    noise = summary[
        (summary["condition"] == NOISE_CONDITION) & (summary["rule"] == HidingRule.LEAVE_OUT_OVERLAPPING.value)
    ]
    if noise.empty:
        raise ValueError("The summary holds no noise runs")
    rows = [
        {
            "neuron": row["neuron"],
            "contact_type": row["contact_type"],
            "median_top_score": float(row["median_top_score"]),
            "share_flat_named": float(row["share_flat_named"]),
            "score_crosses": bool(row["median_top_score"] > rule.noise_median_top_score_above),
            "flat_crosses": bool(row["share_flat_named"] < rule.noise_flat_named_share_below),
        }
        for row in noise.to_dict("records")
    ]
    return {"stop": any(item["score_crosses"] or item["flat_crosses"] for item in rows), "per_unit": rows}
