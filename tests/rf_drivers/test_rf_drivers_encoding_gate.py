"""Tests of the simulation gate: planting, replicates, reference chunks, summary and criteria.

The gate runs here on a synthetic session, whose generator spikes play the part
of the real spikes (they place the planted field and set the spike totals).
"""
import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.encoding_gate import (
    SCENARIO_VARIANTS,
    ZERO_SLOPE_SCENARIOS,
    Scenario,
    binomial_se,
    draw_replicate,
    evaluate_criteria,
    field_centre,
    nominal_upper_bound,
    plant,
    pooled_null_rejection,
    reference_intervals,
    replicate_rng,
    restored_fit,
    run_reference,
    run_replicate,
    summarise_gate,
)
from analysis.rf_drivers.encoding_inference import REPORTED_PARAMETERS
from analysis.rf_drivers.encoding_model import FitStatus, SmearMode, driven_rate, predicted_counts
from rf_drivers_encoding_fixtures import encoding_case  # noqa: F401


# ----------------------------------------------------------------- planting
def test_scenarios_are_those_of_the_design():
    assert [s.value for s in Scenario] == [
        "G-null", "G-rec", "G-time", "G-block", "G-dir", "G-shape", "G-across"]
    assert set(SCENARIO_VARIANTS) == set(Scenario)
    assert all(SmearMode.ZERO in variants for variants in SCENARIO_VARIANTS.values())
    assert SCENARIO_VARIANTS[Scenario.SMEAR] == (SmearMode.ZERO, SmearMode.FREE)
    assert Scenario.RECOVERY not in ZERO_SLOPE_SCENARIOS and Scenario.ACROSS not in ZERO_SLOPE_SCENARIOS


@pytest.mark.parametrize("scenario, name, value", [
    (Scenario.NULL, "gamma_u", 0.0), (Scenario.NULL, "gamma_v", 0.0), (Scenario.RECOVERY, "gamma_u", 0.1),
    (Scenario.SMEAR, "smear_ms", 15.0), (Scenario.SMEAR, "gamma_u", 0.0), (Scenario.BLOCK, "gamma_u", 0.0),
    (Scenario.DIRECTION, "kappa_mm", 4.0), (Scenario.DIRECTION, "lag_ms", 35.0), (Scenario.NULL, "lag_ms", 20.0),
    (Scenario.SHAPE, "gamma_u", 0.0), (Scenario.ACROSS, "gamma_v", 0.3), (Scenario.NULL, "s_u0_mm", 8.0),
    (Scenario.NULL, "s_v0_mm", 5.0), (Scenario.NULL, "baseline_hz", 0.5),
])
def test_planted_values_follow_the_design(encoding_case, scenario, name, value):
    settings = encoding_case.settings
    if scenario is Scenario.DIRECTION:
        from dataclasses import replace
        settings = replace(settings, model=replace(settings.model, lag_grid_ms=(0, 10, 20, 30, 35, 40)))
        from analysis.rf_drivers.encoding_model import build_encoding_data
        data = build_encoding_data(encoding_case.frames, settings.model.lag_grid_ms)
    else:
        data = encoding_case.data
    planted = plant(data, settings, scenario)
    assert planted.values[name] == pytest.approx(value)
    assert set(planted.values) == set(REPORTED_PARAMETERS)
    assert planted.n_gain_cells_floored == 0
    assert (planted.second_hotspot == (12.0, 0.6)) == (scenario is Scenario.SHAPE)


def test_planted_gains_reproduce_the_real_spike_totals(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    planted = plant(data, settings, Scenario.NULL)
    design = data.design(planted.lag_ms)
    cell = data.covariates.cell[design.stroke]
    driven = data.dt_s * driven_rate(planted.x, planted.layout, data.covariates, design)
    expected = np.bincount(cell, weights=driven, minlength=planted.layout.n_cells)
    real = np.bincount(cell, weights=data.counts[design.bin_index], minlength=planted.layout.n_cells)
    baseline = data.dt_s * 0.5 * np.bincount(cell, minlength=planted.layout.n_cells)
    np.testing.assert_allclose(expected, np.maximum(real - baseline, 1.0), rtol=1e-10)
    centre = field_centre(data, 20, settings.gate.min_spikes_for_centre)
    assert planted.values["mu_u_mm"] == centre[0] and planted.values["mu_v_mm"] == centre[1]


def test_field_centre_needs_spikes(encoding_case):
    silent = encoding_case.data.with_counts(np.zeros_like(encoding_case.data.counts))
    with pytest.raises(ValueError, match="no field centre"):
        field_centre(silent, 20, 20)


def test_replicates_are_reproducible_and_independent(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    planted = plant(data, settings, Scenario.NULL)
    first = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, Scenario.NULL, 3))
    again = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, Scenario.NULL, 3))
    other = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, Scenario.NULL, 4))
    session = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 1, Scenario.NULL, 3))
    stream = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, Scenario.NULL, 3, stream=1))
    np.testing.assert_array_equal(first, again)
    for different in (other, session, stream):
        assert not np.array_equal(first, different)
    # Spike totals stay near the real ones (trial and block gains have mean zero on the log scale).
    assert 0.5 * data.counts.sum() < first.sum() < 2.0 * data.counts.sum()


def test_block_scenario_lets_the_gain_fall_within_blocks(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    cov = data.covariates
    first_trials = np.isin(cov.trial, [np.unique(cov.trial[cov.block == b]).min() for b in range(3)])
    last_trials = np.isin(cov.trial, [np.unique(cov.trial[cov.block == b]).max() for b in range(3)])
    ratios = {}
    for scenario in (Scenario.NULL, Scenario.BLOCK):
        planted = plant(data, settings, scenario)
        expected = predicted_counts(planted.x, planted.layout, data, planted.lag_ms)
        totals = np.zeros(cov.n_strokes)
        for replicate in range(60):
            counts = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, scenario, replicate))
            totals += np.bincount(data.bin_stroke, weights=counts, minlength=cov.n_strokes)
        per_stroke = np.bincount(data.bin_stroke, weights=expected, minlength=cov.n_strokes)
        ratios[scenario] = (totals[last_trials].sum() / per_stroke[last_trials].sum()) / (
            totals[first_trials].sum() / per_stroke[first_trials].sum())
    # Last trial against first: about 1 without the planted fall, about 0.8 with it.
    assert ratios[Scenario.BLOCK] < 0.9 * ratios[Scenario.NULL]
    assert 0.65 < ratios[Scenario.BLOCK] / ratios[Scenario.NULL] < 0.95


# ----------------------------------------------------------------- one replicate, one reference chunk
@pytest.fixture(scope="module")
def null_rows(encoding_case):
    return run_replicate(encoding_case.data, encoding_case.settings, Scenario.NULL, 0, 0)


def test_run_replicate_returns_one_row_per_variant(encoding_case, null_rows):
    assert [row["smear"] for row in null_rows] == ["zero", "free"]
    for row in null_rows:
        assert row["scenario"] == "G-null" and row["replicate"] == 0
        assert row["status"] in {status.value for status in FitStatus}
        assert set(REPORTED_PARAMETERS) <= set(row)
        for key in ("verdict_gamma_u", "verdict_gamma_v", "verdict_ln_su0", "verdict_ln_sv0", "verdict_lag",
                    "se_gamma_u", "residual_patch_mm2", "parametric_field_inadequate", "trial_log_gain_sd",
                    "n_simulated_spikes", "median_spikes_fastest_strokes", "seconds", "x", "at_bound"):
            assert key in row
        assert row["lag_ms"] == 20.0
        assert abs(row["s_u0_mm"] - 8.0) < 2.0
    assert null_rows[0]["smear_ms"] == 0.0 and null_rows[1]["smear_ms"] > 0.0
    again = run_replicate(encoding_case.data, encoding_case.settings, Scenario.NULL, 0, 0)
    assert again[0]["x"] == null_rows[0]["x"] and again[1]["x"] == null_rows[1]["x"]


def test_restored_fit_reproduces_the_stored_optimum(encoding_case, null_rows):
    data, settings = encoding_case.data, encoding_case.settings
    row = null_rows[0]
    planted = plant(data, settings, Scenario.NULL)
    counts = draw_replicate(planted, data, settings, replicate_rng(settings.seed, 0, Scenario.NULL, 0))
    fit = restored_fit(data.with_counts(counts), settings, SmearMode.ZERO, np.array(row["x"]), int(row["lag_ms"]))
    assert fit.status is FitStatus.CONVERGED
    assert fit.objective == pytest.approx(row["objective"], rel=1e-12)
    assert fit.log_likelihood == pytest.approx(row["log_likelihood"], rel=1e-12)
    with pytest.raises(ValueError, match="shape"):
        restored_fit(data, settings, SmearMode.FREE, np.array(row["x"]), 20)


def test_run_reference_chunk(encoding_case, null_rows):
    row = null_rows[0]
    if row["status"] != FitStatus.CONVERGED.value:
        pytest.fail(f"the anchor replicate did not converge: {row['status_detail']}")
    arguments = (encoding_case.data, encoding_case.settings, Scenario.NULL, SmearMode.ZERO, 0,
                 np.array(row["x"]), int(row["lag_ms"]))
    table = run_reference(*arguments, chunk=0, n_replicates=2, session_index=0)
    again = run_reference(*arguments, chunk=0, n_replicates=2, session_index=0)
    other = run_reference(*arguments, chunk=1, n_replicates=2, session_index=0)
    assert table["gamma_u"].tolist() == again["gamma_u"].tolist()
    assert table["gamma_u"].tolist() != other["gamma_u"].tolist()
    assert list(table.columns[:5]) == ["session_id", "scenario", "smear", "anchor_replicate", "chunk"]
    assert (table["anchor_trial_log_gain_sd"] >= 0).all() and len(table) == 2


# ----------------------------------------------------------------- summary on hand-made tables
def test_monte_carlo_error_of_a_rate():
    assert binomial_se(0.05, 200) == pytest.approx(np.sqrt(0.05 * 0.95 / 200))
    assert nominal_upper_bound(0.05, 200) == pytest.approx(0.0802, abs=1e-4)      # design 9.2
    assert nominal_upper_bound(0.05, 1800) == pytest.approx(0.0601, abs=1e-4)
    assert nominal_upper_bound(0.05, 100) == pytest.approx(0.0927, abs=1e-4)      # design 9.3
    with pytest.raises(ValueError, match="n must be"):
        binomial_se(0.05, 0)


def _fit_rows(session, scenario, smear, gamma_u, status="converged", inadequate=False, **values):
    base = {"mu_u_mm": 0.0, "mu_v_mm": 0.0, "s_u0_mm": 8.0, "s_v0_mm": 5.0, "gamma_v": 0.0, "theta_deg": 0.0,
            "baseline_hz": 0.5, "kappa_mm": 0.0, "lag_ms": 20.0, "smear_ms": 0.0}
    base.update(values)
    return [{"session_id": session, "scenario": scenario, "smear": smear, "replicate": k, "status": status,
             "gamma_u": float(g), "parametric_field_inadequate": inadequate, "verdict_gamma_u": "identified",
             "verdict_gamma_v": "not_identified", "verdict_ln_su0": "identified", "verdict_ln_sv0": "identified",
             "verdict_lag": "identified", **base} for k, g in enumerate(gamma_u)]


def _reference_rows(session, scenario, smear, anchor, values):
    return [{"session_id": session, "scenario": scenario, "smear": smear, "anchor_replicate": anchor,
             "chunk": 0, "replicate": k, "status": "converged", "gamma_u": float(v), "gamma_v": float(v)}
            for k, v in enumerate(values)]


@pytest.fixture(scope="module")
def gate_tables(encoding_case):
    settings = encoding_case.settings
    grid = np.linspace(-0.039, 0.039, 39)                        # reference interval [-0.039, 0.039]
    null = np.concatenate([np.linspace(-0.03, 0.03, 36), [0.05, 0.06, -0.07, 0.08]])     # 4 of 40 outside
    fits = pd.DataFrame(
        _fit_rows("A", "G-null", "zero", null)
        + _fit_rows("A", "G-null", "zero", [9.0], status="optimiser_failed")
        + _fit_rows("B", "G-null", "zero", np.linspace(-0.03, 0.03, 40))                 # 0 of 40 outside
        + _fit_rows("A", "G-rec", "zero", np.linspace(0.08, 0.12, 20))
        + _fit_rows("A", "G-time", "zero", np.full(20, 0.045) + np.linspace(-0.001, 0.001, 20))
        + _fit_rows("A", "G-time", "free", np.linspace(-0.02, 0.02, 20), smear_ms=15.0)
        + _fit_rows("A", "G-block", "zero", np.linspace(-0.1, 0.1, 20))
        + _fit_rows("A", "G-dir", "zero", np.linspace(-0.03, 0.03, 20), lag_ms=35.0, kappa_mm=6.0)
        + _fit_rows("A", "G-shape", "zero", np.linspace(-0.03, 0.03, 20), inadequate=True)
        + _fit_rows("A", "G-across", "zero", np.zeros(20) + np.linspace(-0.01, 0.01, 20), gamma_v=0.3))
    reference = pd.DataFrame(
        _reference_rows("A", "G-null", "zero", 0, grid) + _reference_rows("A", "G-null", "zero", 1, 2 * grid)
        + _reference_rows("B", "G-null", "zero", 0, grid) + _reference_rows("A", "G-time", "zero", 0, grid)
        + _reference_rows("A", "G-block", "zero", 0, grid) + _reference_rows("A", "G-dir", "zero", 0, grid)
        + _reference_rows("A", "G-time", "free", 0, grid) + _reference_rows("A", "G-shape", "zero", 0, grid))
    planted = pd.DataFrame([
        {"session_id": s, "scenario": scenario.value, "mu_u_mm": 0.0, "mu_v_mm": 0.0, "s_u0_mm": 8.0,
         "s_v0_mm": 5.0, "gamma_u": 0.1 if scenario is Scenario.RECOVERY else 0.0,
         "gamma_v": 0.3 if scenario is Scenario.ACROSS else 0.0, "theta_deg": 0.0, "baseline_hz": 0.5,
         "kappa_mm": 4.0 if scenario is Scenario.DIRECTION else 0.0,
         "lag_ms": 35.0 if scenario is Scenario.DIRECTION else 20.0,
         "smear_ms": 15.0 if scenario is Scenario.SMEAR else 0.0}
        for s in ("A", "B") for scenario in Scenario])
    intervals = reference_intervals(reference, 0.95)
    summary = summarise_gate(fits, intervals, settings, planted)
    return {"fits": fits, "intervals": intervals, "summary": summary, "settings": settings,
            "criteria": evaluate_criteria(summary, settings.gate.criteria)}


def test_reference_intervals_per_anchor(gate_tables):
    intervals = gate_tables["intervals"].set_index(["session_id", "scenario", "smear", "anchor_replicate"])
    first = intervals.loc[("A", "G-null", "zero", 0)]
    second = intervals.loc[("A", "G-null", "zero", 1)]
    assert (first["gamma_u_low"], first["gamma_u_high"]) == pytest.approx((-0.039, 0.039))
    assert (second["gamma_u_low"], second["gamma_u_high"]) == pytest.approx((-0.078, 0.078))
    assert first["n_reference_used"] == 39


def test_summary_reports_bias_spread_and_rejection_with_its_error(gate_tables):
    summary = gate_tables["summary"]
    row = summary.loc[(summary["session_id"] == "A") & (summary["scenario"] == "G-null")
                      & (summary["quantity"] == "gamma_u") & (summary["anchor_replicate"] == 0)].iloc[0]
    assert (row["n_replicates"], row["n_converged"], row["n_not_converged"]) == (41, 40, 1)
    assert row["planted"] == 0.0
    assert row["rejection_rate"] == pytest.approx(4 / 40)
    assert row["rejection_mc_se"] == pytest.approx(np.sqrt(0.1 * 0.9 / 40))
    assert row["rejection_bound_if_nominal"] == pytest.approx(0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 40))
    assert row["identified_share"] == 1.0
    assert abs(row["bias"]) < 0.01 and row["spread_sd"] > 0 and row["bias_mc_se"] > 0
    wider = summary.loc[(summary["session_id"] == "A") & (summary["scenario"] == "G-null")
                        & (summary["quantity"] == "gamma_u") & (summary["anchor_replicate"] == 1)].iloc[0]
    assert wider["rejection_rate"] == pytest.approx(1 / 40)       # only 0.08 lies outside +-0.078
    recovery = summary.loc[(summary["scenario"] == "G-rec") & (summary["quantity"] == "gamma_u")]
    assert set(recovery["reference_scenario"]) == {"G-null"}      # no own reference: that of G-null
    assert recovery["bias"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    width = summary.loc[(summary["session_id"] == "A") & (summary["scenario"] == "G-null")
                        & (summary["quantity"] == "s_u0_mm")]
    assert len(width) == 1 and width["planted"].iloc[0] == 8.0


def test_criteria_follow_the_design_rules(gate_tables):
    criteria = gate_tables["criteria"]

    def find(session, name, anchor=None):
        rows = criteria.loc[(criteria["session_id"] == session) & (criteria["criterion"] == name)]
        if anchor is not None:
            rows = rows.loc[rows["anchor_replicate"] == anchor]
        assert len(rows) == 1, (session, name, anchor, len(rows))
        return rows.iloc[0]

    # No per-neuron pass / fail on a null rate: it depends on the anchor (0.100 against 0.025 here).
    assert find("A", "null_rejection_rate_gamma_u", 0)["passed"] is None
    assert find("A", "null_rejection_rate_gamma_u", 0)["value"] == pytest.approx(0.1)
    assert find("A", "null_rejection_rate_gamma_u", 1)["value"] == pytest.approx(0.025)
    assert find("B", "null_rejection_rate_gamma_u", 0)["value"] == 0.0
    assert find("A", "recovery_median_gamma_u", 0)["passed"] == True           # noqa: E712
    detectable = find("A", "minimum_detectable_slope", 0)
    assert detectable["value"] == pytest.approx(2.8 * np.linspace(0.08, 0.12, 20).std(ddof=1))
    assert detectable["passed"] is None
    assert find("A", "smear_median_gamma_u_with_free_smear")["passed"] == True  # noqa: E712
    # Without the smear term every estimate (0.045) is outside +-0.039: reported, not judged.
    assert find("A", "smear_rejection_rate_gamma_u_smear_zero")["value"] == 1.0
    assert find("A", "smear_rejection_rate_gamma_u_smear_zero")["passed"] is None
    block = find("A", "block_rejection_rate_gamma_u")
    assert block["value"] > 0.10 and block["passed"] == False                  # noqa: E712
    assert find("A", "direction_median_lag_error_ms")["passed"] == True        # noqa: E712
    offset = find("A", "direction_median_offset_error_mm")
    assert offset["value"] == pytest.approx(2.0) and offset["passed"] == False  # noqa: E712
    assert find("A", "shape_inadequate_flag_rate")["passed"] == True           # noqa: E712
    assert find("A", "null_inadequate_flag_rate", 0)["value"] == 0.0
    across = find("A", "across_detection_rate_gamma_v", 0)
    assert across["value"] == 1.0 and across["passed"] is None                 # 0.3 is outside +-0.039


def test_summary_also_counts_unusable_fits_as_rejections(gate_tables):
    summary = gate_tables["summary"]
    row = summary.loc[(summary["session_id"] == "A") & (summary["scenario"] == "G-null")
                      & (summary["quantity"] == "gamma_u") & (summary["anchor_replicate"] == 0)].iloc[0]
    assert row["rejection_rate_unusable_as_rejections"] == pytest.approx((4 + 1) / 41)


def test_pooled_null_rejection_reports_every_anchor_and_their_spread(gate_tables):
    pooled = pooled_null_rejection(gate_tables["fits"], gate_tables["intervals"],
                                   gate_tables["settings"].gate.criteria, 0.05)
    assert pooled[["smear", "anchor_rank"]].values.tolist() == [["zero", 0], ["zero", 1]]
    first, second = pooled.iloc[0], pooled.iloc[1]
    assert (first["n_sessions"], first["n_fits"], first["n_converged"]) == (2, 81, 80)
    assert first["rejection_rate"] == pytest.approx(4 / 80)
    assert first["rejection_rate_unusable_as_rejections"] == pytest.approx(5 / 81)
    assert first["bound_if_nominal"] == pytest.approx(0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 80))
    # Only session A has a second anchor (interval twice as wide: 1 of 40 outside).
    assert (second["n_sessions"], second["n_converged"]) == (1, 40)
    assert second["rejection_rate"] == pytest.approx(1 / 40)
    assert first["n_sessions_with_two_anchors"] == 1
    assert first["between_anchor_difference_max_abs"] == pytest.approx(4 / 40 - 1 / 40)
    assert (pooled["verdict"] == "pooled null rejection within its limit for every anchor").all()


def test_pooled_verdict_is_not_calibrated_when_unusable_fits_push_a_rate_over_the_limit(gate_tables):
    fits = gate_tables["fits"].copy()
    failed = pd.DataFrame(_fit_rows("B", "G-null", "zero", np.zeros(6), status="optimiser_failed"))
    pooled = pooled_null_rejection(pd.concat([fits, failed], ignore_index=True), gate_tables["intervals"],
                                   gate_tables["settings"].gate.criteria, 0.05)
    first = pooled.iloc[0]
    assert first["rejection_rate"] == pytest.approx(4 / 80)                    # unchanged: 0.05 <= 0.065
    assert first["rejection_rate_unusable_as_rejections"] == pytest.approx(11 / 87)
    assert (pooled["verdict"] == "speed-slope not calibrated").all()
    with pytest.raises(ValueError, match="needs G-null"):
        pooled_null_rejection(fits.loc[fits["scenario"] != "G-null"], gate_tables["intervals"],
                              gate_tables["settings"].gate.criteria, 0.05)
