"""Tests for the simulation on real groupings: its truth, its reproducibility and its verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves.curve_shapes import SolverSettings
from analysis.touch_response_curves.group_scoring import HidingRule
from analysis.touch_response_curves.group_simulation import (
    NOISE_CONDITION,
    SimulationJob,
    SimulationSettings,
    SimulationStopRule,
    SimulationUnit,
    _run_job,
    rescore_training_mean_runs_on_overall_average,
    known_shape_values,
    overlap_inflation_table,
    simulated_touch_values,
    simulation_jobs,
    stop_rule_verdict,
    summarise_simulation,
)
from analysis.touch_response_curves.group_table import overlap_matrix

SHAPES = ("flat", "linear", "logarithmic", "quadratic", "exponential", "sigmoid")
SOLVER = SolverSettings(max_evaluations=1000, relative_tolerance=1e-6)
SETTINGS = SimulationSettings(
    units=(("N", "tap"),),
    seed=5,
    n_noise_runs=50,
    n_shape_runs=30,
    signal_shares=(0.8, 0.2),
    dimensions_per_run=1,
    exponential_exponent_span=3.0,
    sigmoid_width_as_share_of_central_range=0.125,
    stop_rule=SimulationStopRule(noise_median_top_score_above=0.05, noise_flat_named_share_below=0.5),
)


def small_unit() -> SimulationUnit:
    rng = np.random.default_rng(1)
    touch_x = np.sort(rng.uniform(5, 200, 60))
    members = [tuple(range(first, first + 6)) for first in range(0, 55, 3)]
    membership = np.zeros((len(members), 60))
    for index, group in enumerate(members):
        membership[index, list(group)] = 1.0
    return SimulationUnit(
        neuron="N",
        contact_type="tap",
        dimension="velocity",
        touch_x=touch_x,
        group_x=np.array([np.median(touch_x[list(group)]) for group in members]),
        membership=membership,
        overlap=overlap_matrix(members),
    )


def test_jobs_hold_the_requested_runs_per_neuron_contact_type():
    jobs = simulation_jobs(SETTINGS, SHAPES, 3)
    assert sum(job.condition == NOISE_CONDITION for job in jobs) == 50
    for shape in SHAPES:
        for share in SETTINGS.signal_shares:
            assert sum(job.condition == shape and job.signal_share == share for job in jobs) == 30
    assert len(jobs) == 50 + 6 * 2 * 30
    assert {job.dimension_index for job in jobs} == {0, 1, 2}


@pytest.mark.parametrize("shape", SHAPES[1:])
@pytest.mark.parametrize("share", [0.8, 0.2])
def test_known_curve_holds_its_share_of_the_touch_variation(shape, share):
    unit = small_unit()
    values, curve = simulated_touch_values(shape, share, unit, np.random.default_rng(0), SETTINGS)
    assert np.var(curve) / (np.var(curve) + 1.0) == pytest.approx(share)
    assert values.shape == curve.shape


def test_noise_and_flat_have_no_curve():
    unit = small_unit()
    for condition in (NOISE_CONDITION, "flat"):
        _, curve = simulated_touch_values(condition, 0.8, unit, np.random.default_rng(0), SETTINGS)
        assert np.all(curve == 0)


def test_unknown_shape_raises():
    with pytest.raises(ValueError, match="Unknown shape"):
        known_shape_values("cubic", np.arange(1.0, 9.0), SETTINGS)


def test_group_value_is_the_mean_of_its_members():
    unit = small_unit()
    values = np.arange(60.0)
    assert unit.group_values(values)[0] == pytest.approx(np.mean(values[:6]))


def test_a_run_is_reproducible_and_reports_both_rules():
    unit = small_unit()
    job = SimulationJob(0, 0, 0, 0, "linear", 0.8)
    first = _run_job(job, unit, SETTINGS, ("flat", "linear"), SOLVER)
    second = _run_job(job, unit, SETTINGS, ("flat", "linear"), SOLVER)
    assert first == second
    assert {row["rule"] for row in first} == {rule.value for rule in HidingRule}


def test_rescoring_stored_runs_reaches_the_score_a_fresh_run_gets():
    unit = small_unit()
    job = SimulationJob(0, 0, 0, 0, "linear", 0.8)
    fresh = pd.DataFrame(_run_job(job, unit, SETTINGS, ("flat", "linear"), SOLVER))
    assert (fresh["score_flat"] < 0).all()
    assert np.allclose(fresh["score_flat"], 1.0 - fresh["baseline_over_total_variation"])
    stored = fresh.drop(columns="baseline_over_total_variation").copy()
    for column in ("top_score", "named_score", "score_flat", "score_linear"):
        stored[column] = 1.0 - (1.0 - fresh[column]) / fresh["baseline_over_total_variation"]
    rescored = rescore_training_mean_runs_on_overall_average(stored, [[unit]], [job], SETTINGS)
    for column in ("top_score", "named_score", "score_flat", "score_linear", "baseline_over_total_variation"):
        assert np.allclose(rescored[column], fresh[column])


def _fake_runs() -> pd.DataFrame:
    rows = []
    for run, named in enumerate(["flat", "flat", "linear", "flat"]):
        for rule, score in (("leave_out_overlapping", 0.0), ("all_other_groups", 0.4)):
            rows.append(
                {
                    "neuron": "N",
                    "contact_type": "tap",
                    "n_groups": 10,
                    "dimension": "depth",
                    "condition": NOISE_CONDITION,
                    "signal_share": 0.0,
                    "run": run,
                    "rule": rule,
                    "top_score": score,
                    "named_score": score,
                    "highest_shape": named,
                    "named_shape": named,
                    "tied_shapes": named if named != "flat" else "flat;linear",
                    "shapes_left_comparison": "",
                    "true_curve_share_of_group_variation": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_summary_counts_flat_as_the_truth_of_noise():
    summary = summarise_simulation(_fake_runs())
    row = summary[summary["rule"] == "leave_out_overlapping"].iloc[0]
    assert row["share_flat_named"] == 0.75
    assert row["share_true_best_or_tied"] == 0.75
    assert row["n_runs"] == 4


def test_gap_is_all_others_minus_leaving_out():
    gap = overlap_inflation_table(_fake_runs())
    assert gap.iloc[0]["median_gap_in_top_score"] == pytest.approx(0.4)


def test_stop_rule_verdict_crosses_on_either_limit():
    rule = SimulationStopRule(noise_median_top_score_above=0.05, noise_flat_named_share_below=0.5)
    summary = pd.DataFrame(
        [
            {
                "neuron": "N",
                "contact_type": "tap",
                "condition": NOISE_CONDITION,
                "rule": "leave_out_overlapping",
                "median_top_score": score,
                "share_flat_named": flat,
            }
            for score, flat in [(0.01, 0.9)]
        ]
    )
    assert stop_rule_verdict(summary, rule)["stop"] is False
    summary.loc[0, "median_top_score"] = 0.2
    assert stop_rule_verdict(summary, rule)["stop"] is True
    summary.loc[0, ["median_top_score", "share_flat_named"]] = [0.01, 0.3]
    assert stop_rule_verdict(summary, rule)["stop"] is True
