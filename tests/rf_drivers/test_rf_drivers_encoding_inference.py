"""Tests of the block-level uncertainty, the reference distribution and the misfit diagnostics."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.encoding_diagnostics import residual_map, trial_dispersion
from analysis.rf_drivers.encoding_inference import (
    REPORTED_PARAMETERS,
    IntervalKind,
    block_bootstrap,
    interval_kind,
    leave_one_block_out,
    null_parameters,
    outside_reference,
    reference_distribution,
    reference_interval,
    select_blocks,
    summarise_refits,
    usable_reference_size,
)
from analysis.rf_drivers.encoding_model import (
    FitStatus,
    SmearMode,
    build_encoding_data,
    driven_rate,
    fit_encoding_model,
    predicted_counts,
    simulate_counts,
)
from rf_drivers_encoding_fixtures import encoding_case, layout_of, planted_vector  # noqa: F401

TRUE_LAG_MS = 20


@pytest.fixture(scope="module")
def fitted(encoding_case):
    """Frames whose counts are drawn from the model (slope 0.15), and their fit."""
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data, gamma_u=0.15)
    counts = simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(11))
    frames = replace(encoding_case.frames, counts=counts)
    simulated = data.with_counts(counts)
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(12))
    assert fit.status is FitStatus.CONVERGED, fit.status_detail
    return {"frames": frames, "data": simulated, "fit": fit, "settings": settings, "layout": layout, "x": x}


# ----------------------------------------------------------------- interval kind
@pytest.mark.parametrize("n_blocks, kind", [
    (8, IntervalKind.BLOCK_BOOTSTRAP), (7, IntervalKind.BLOCK_BOOTSTRAP),
    (6, IntervalKind.LEAVE_ONE_BLOCK_OUT), (3, IntervalKind.LEAVE_ONE_BLOCK_OUT),
    (2, IntervalKind.NONE), (1, IntervalKind.NONE),
])
def test_interval_kind_follows_the_block_count(encoding_case, n_blocks, kind):
    assert interval_kind(n_blocks, encoding_case.settings.inference) is kind


def test_interval_kind_rejects_zero_blocks(encoding_case):
    with pytest.raises(ValueError, match="n_blocks"):
        interval_kind(0, encoding_case.settings.inference)


# ----------------------------------------------------------------- block selection
def test_select_blocks_duplicates_a_block_as_a_new_block(fitted):
    frames = fitted["frames"]
    drawn = select_blocks(frames, [3, 1, 3])
    per_block = frames.strokes.groupby("block_order_id").size()
    assert sorted(drawn.strokes["block_order_id"].unique()) == [1, 2, 3]
    assert len(drawn.strokes) == 2 * per_block[3] + per_block[1]
    assert drawn.strokes["trial"].nunique() == 9
    assert set(drawn.strokes.loc[drawn.strokes["block_order_id"] == 2, "contactor_instructed"]) == {"one finger tip"}
    assert len(drawn.counts) == drawn.strokes["n_bins"].sum()
    first_three = frames.strokes.loc[frames.strokes["block_order_id"] == 3].iloc[0]
    np.testing.assert_array_equal(
        drawn.counts[:first_three["n_bins"]],
        frames.counts[first_three["bin_start"]:first_three["bin_start"] + first_three["n_bins"]])
    data = build_encoding_data(drawn, (0, 20))
    assert data.covariates.block_labels == (1, 2, 3)
    assert len(data.covariates.cell_labels) == 3                 # the whole-hand block was not drawn


def test_select_blocks_rejects_unknown_or_empty(fitted):
    with pytest.raises(ValueError, match="not in the frame table"):
        select_blocks(fitted["frames"], [1, 9])
    with pytest.raises(ValueError, match="at least one block"):
        select_blocks(fitted["frames"], [])


# ----------------------------------------------------------------- refits
def test_leave_one_block_out_refits_each_block_once(fitted):
    refits = leave_one_block_out(fitted["frames"], fitted["fit"], fitted["settings"], np.random.default_rng(3))
    assert refits["left_out_block"].tolist() == [1, 2, 3]
    assert set(REPORTED_PARAMETERS) <= set(refits.columns)
    # The lag is profiled again in every refit (a refit at the fit's lag gives the lag no interval).
    assert (refits["n_lags_profiled"] == len(fitted["settings"].model.lag_grid_ms)).all()
    assert {"at_bound", "lag_on_grid_edge"} <= set(refits.columns)
    converged = refits.loc[refits["status"] == FitStatus.CONVERGED.value]
    assert len(converged) >= 2
    assert (converged["s_u0_mm"].between(6.0, 10.0)).all()
    summary = summarise_refits(refits, IntervalKind.LEAVE_ONE_BLOCK_OUT, 0.95, 0.8).set_index("parameter")
    if len(converged) == 3 and not converged["at_bound"].str.contains("ln_su0").any():
        assert summary.loc["s_u0_mm", "low"] == converged["s_u0_mm"].min()
        assert summary.loc["s_u0_mm", "high"] == converged["s_u0_mm"].max()
    else:
        assert summary.loc["s_u0_mm", "interval_kind"] == "too_few_usable_refits"
    assert summary.loc["gamma_u", "interval_kind"] == "not_calibrated"


def test_block_bootstrap_needs_enough_blocks(fitted):
    with pytest.raises(ValueError, match="allow only leave_one_block_out_range"):
        block_bootstrap(fitted["frames"], fitted["fit"], fitted["settings"], np.random.default_rng(0), 2)


def test_block_bootstrap_is_deterministic_and_records_its_draws(fitted):
    settings = replace(fitted["settings"], inference=replace(
        fitted["settings"].inference, block_bootstrap_min_blocks=3, leave_one_block_out_min_blocks=2))
    first = block_bootstrap(fitted["frames"], fitted["fit"], settings, np.random.default_rng(4), 2)
    second = block_bootstrap(fitted["frames"], fitted["fit"], settings, np.random.default_rng(4), 2)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 2 and first["blocks"].str.count("/").eq(2).all()
    assert (first["n_lags_profiled"] > 1).all()
    with pytest.raises(ValueError, match="n_replicates"):
        block_bootstrap(fitted["frames"], fitted["fit"], settings, np.random.default_rng(4), 0)


def test_refits_need_a_converged_fit(fitted):
    failed = replace(fitted["fit"], status=FitStatus.NOT_SINGLE_OPTIMUM)
    for call in (lambda: leave_one_block_out(fitted["frames"], failed, fitted["settings"], np.random.default_rng(0)),
                 lambda: reference_distribution(failed, fitted["data"], fitted["settings"],
                                                np.random.default_rng(0), 2, 0.3)):
        with pytest.raises(ValueError, match="not usable"):
            call()


def _refit_table(n, overrides=None):
    rows = [{"status": "converged", "at_bound": "", "lag_on_grid_edge": False,
             **{name: float(k) for name in REPORTED_PARAMETERS}} for k in range(1, n + 1)]
    for index, changes in (overrides or {}).items():
        rows[index].update(changes)
    return pd.DataFrame(rows)


def test_summarise_refits_uses_converged_rows_only():
    table = _refit_table(41, {40: {"status": "optimiser_failed", "s_u0_mm": 1e6, "lag_ms": 1e6}})
    bootstrap = summarise_refits(table, IntervalKind.BLOCK_BOOTSTRAP, 0.95, 0.8).set_index("parameter")
    low, high = np.percentile(np.arange(1.0, 41.0), [2.5, 97.5])
    assert bootstrap.loc["s_u0_mm", "low"] == pytest.approx(low)
    assert bootstrap.loc["s_u0_mm", "high"] == pytest.approx(high)
    assert bootstrap.loc["s_u0_mm", "n_refits"] == 41 and bootstrap.loc["s_u0_mm", "n_refits_used"] == 40
    with pytest.raises(ValueError, match="IntervalKind.NONE"):
        summarise_refits(table, IntervalKind.NONE, 0.95, 0.8)
    with pytest.raises(ValueError, match="no interval"):
        summarise_refits(table.iloc[[0]], IntervalKind.BLOCK_BOOTSTRAP, 0.95, 0.8)
    with pytest.raises(ValueError, match="lacks column"):
        summarise_refits(table.drop(columns=["at_bound"]), IntervalKind.BLOCK_BOOTSTRAP, 0.95, 0.8)


def test_no_interval_is_written_for_the_width_slopes():
    summary = summarise_refits(_refit_table(40), IntervalKind.BLOCK_BOOTSTRAP, 0.95, 0.8).set_index("parameter")
    for name in ("gamma_u", "gamma_v"):
        assert summary.loc[name, "interval_kind"] == "not_calibrated"
        assert np.isnan(summary.loc[name, "low"]) and np.isnan(summary.loc[name, "high"])
        assert summary.loc[name, "n_refits_used"] == 0


def test_a_value_on_a_bound_never_enters_an_interval():
    on_bound = {k: {"at_bound": "ln_sv0/theta", "s_v0_mm": 60.0, "theta_deg": 45.0} for k in (0, 1, 2)}
    edge = {5: {"lag_on_grid_edge": True, "lag_ms": 60.0}}
    summary = summarise_refits(_refit_table(40, {**on_bound, **edge}), IntervalKind.BLOCK_BOOTSTRAP, 0.95,
                               0.8).set_index("parameter")
    assert summary.loc["s_v0_mm", "n_refits_used"] == 37 and summary.loc["s_v0_mm", "high"] < 60.0
    assert summary.loc["theta_deg", "n_refits_used"] == 37 and summary.loc["theta_deg", "high"] < 45.0
    assert summary.loc["s_u0_mm", "n_refits_used"] == 40                  # its own parameter is not on a bound
    assert summary.loc["lag_ms", "n_refits_used"] == 39 and summary.loc["lag_ms", "high"] < 60.0


def test_too_few_usable_refits_give_a_label_and_no_bounds():
    # Bootstrap: 31 of 40 usable is below the 0.8 share (32 needed).
    failed = {k: {"status": "not_converged_to_a_single_optimum"} for k in range(9)}
    short = summarise_refits(_refit_table(40, failed), IntervalKind.BLOCK_BOOTSTRAP, 0.95, 0.8).set_index("parameter")
    assert short.loc["s_u0_mm", "interval_kind"] == "too_few_usable_refits"
    assert np.isnan(short.loc["s_u0_mm", "low"]) and short.loc["s_u0_mm", "n_refits_used"] == 31
    enough = summarise_refits(_refit_table(40, {k: failed[k] for k in range(8)}), IntervalKind.BLOCK_BOOTSTRAP,
                              0.95, 0.8).set_index("parameter")
    assert enough.loc["s_u0_mm", "interval_kind"] == "block_bootstrap_percentile_interval"
    # Leave-one-block-out: every refit is needed; a range from 3 of 4 values is not given.
    loo = summarise_refits(_refit_table(4, {0: {"at_bound": "kappa"}}), IntervalKind.LEAVE_ONE_BLOCK_OUT, 0.95,
                           0.8).set_index("parameter")
    assert loo.loc["kappa_mm", "interval_kind"] == "too_few_usable_refits"
    assert loo.loc["s_u0_mm", "interval_kind"] == "leave_one_block_out_range"
    assert (loo.loc["s_u0_mm", "low"], loo.loc["s_u0_mm", "high"]) == (1.0, 4.0)


# ----------------------------------------------------------------- reference distribution
def test_reference_interval_is_an_exact_prediction_interval():
    values = np.arange(1.0, 200.0)                               # n = 199: k = 5
    interval = reference_interval(values[::-1], 0.95)
    assert (interval.low, interval.high, interval.order, interval.n_used) == (5.0, 195.0, 5, 199)
    assert interval.expected_coverage == pytest.approx(0.95)
    smallest = reference_interval(np.arange(39.0), 0.95)
    assert (smallest.low, smallest.high, smallest.order) == (0.0, 38.0, 1)
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(40000, 40))
    reference, new = np.sort(draws[:, :39], axis=1), draws[:, 39]
    covered = ((new >= reference[:, 0]) & (new <= reference[:, -1])).mean()
    assert abs(covered - 0.95) < 4 * np.sqrt(0.95 * 0.05 / 40000)


@pytest.mark.parametrize("values, message", [
    (np.arange(100.0), "whole number"), (np.arange(10.0), "whole number"),
    (np.array([1.0, np.nan] + [0.0] * 37), "finite"),
])
def test_reference_interval_rejects_sizes_that_are_not_exact(values, message):
    with pytest.raises(ValueError, match=message):
        reference_interval(values, 0.95)


@pytest.mark.parametrize("n_converged, expected", [(39, 39), (45, 39), (79, 79), (198, 159), (199, 199), (250, 239)])
def test_usable_reference_size(n_converged, expected):
    assert usable_reference_size(n_converged, 0.95) == expected


def test_usable_reference_size_needs_enough_fits():
    with pytest.raises(ValueError, match="too few"):
        usable_reference_size(38, 0.95)


def test_outside_reference():
    interval = reference_interval(np.arange(39.0), 0.95)
    assert not outside_reference(0.0, interval) and not outside_reference(38.0, interval)
    assert outside_reference(-0.1, interval) and outside_reference(38.1, interval)
    with pytest.raises(ValueError, match="not finite"):
        outside_reference(float("nan"), interval)


def test_null_parameters_zero_both_slopes_only(fitted):
    fit = fitted["fit"]
    null = null_parameters(fit)
    changed = np.flatnonzero(null != fit.x)
    assert set(changed) <= {fit.layout.index["gamma_u"], fit.layout.index["gamma_v"]}
    assert null[fit.layout.index["gamma_u"]] == 0.0 and null[fit.layout.index["gamma_v"]] == 0.0


def test_reference_distribution_is_centred_on_zero_and_deterministic(fitted):
    arguments = (fitted["fit"], fitted["data"], fitted["settings"])
    first = reference_distribution(*arguments, np.random.default_rng(5), 3, 0.3)
    second = reference_distribution(*arguments, np.random.default_rng(5), 3, 0.3)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 3 and (first["lag_ms"] == fitted["fit"].lag_ms).all()
    converged = first.loc[first["status"] == FitStatus.CONVERGED.value]
    assert len(converged) >= 2
    # The fit's own slope is 0.15; the reference is drawn with the slope at zero.
    assert (converged["gamma_u"].abs() < 0.12).all()
    assert converged["gamma_u"].mean() < fitted["fit"].parameters["gamma_u"]
    with pytest.raises(ValueError, match="trial_log_gain_sd"):
        reference_distribution(*arguments, np.random.default_rng(5), 3, -0.1)
    with pytest.raises(ValueError, match="n_replicates"):
        reference_distribution(*arguments, np.random.default_rng(5), 0, 0.3)


def test_reference_distribution_refuses_a_slope_fixed_away_from_zero(fitted):
    fit = replace(fitted["fit"], fixed={"gamma_u": 0.1})
    with pytest.raises(ValueError, match="the null sets it to 0"):
        reference_distribution(fit, fitted["data"], fitted["settings"], np.random.default_rng(5), 2, 0.3)


# ----------------------------------------------------------------- diagnostics
def test_residual_map_of_a_well_specified_fit_is_clean(fitted):
    residuals = residual_map(fitted["fit"], fitted["data"], fitted["settings"].diagnostics)
    design = fitted["data"].design(fitted["fit"].lag_ms)
    assert residuals.observed.sum() == pytest.approx(fitted["data"].counts[design.bin_index].sum())
    assert residuals.predicted.sum() == pytest.approx(
        predicted_counts(fitted["fit"].x, fitted["fit"].layout, fitted["data"], fitted["fit"].lag_ms)
        [design.bin_index].sum())
    assert np.diff(residuals.u_edges) == pytest.approx(2.0) and np.diff(residuals.v_edges) == pytest.approx(2.0)
    tested = ~np.isnan(residuals.z)
    assert residuals.n_tested_cells == tested.sum() > 20
    assert (residuals.predicted[tested] >= 5.0).all() and (residuals.predicted[~tested] < 5.0).all()
    assert residuals.share_beyond_threshold < 0.15
    assert not residuals.parametric_field_inadequate
    assert residuals.largest_patch_mm2 <= 50.0


def test_residual_map_flags_a_second_hotspot(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data, ln_su0=np.log(3.0), ln_sv0=np.log(4.0))
    x[layout.index["mu_u"]] -= 9.0
    x[layout.span("g", layout.n_cells)] = np.log(400.0)
    counts = simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(13), second_hotspot=(18.0, 0.8))
    simulated = data.with_counts(counts)
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(14),
                             fixed_lag_ms=TRUE_LAG_MS)
    residuals = residual_map(fit, simulated, settings.diagnostics)
    assert residuals.parametric_field_inadequate
    assert residuals.largest_patch_mm2 > 50.0
    assert residuals.largest_patch_sign in (-1, 1)
    assert np.isfinite(residuals.largest_patch_centre_mm).all()
    assert residuals.share_beyond_threshold > 0.15


def test_residual_map_needs_predicted_spikes(fitted):
    strict = replace(fitted["settings"].diagnostics, residual_min_expected=1e9)
    with pytest.raises(ValueError, match="no cell of the residual map"):
        residual_map(fitted["fit"], fitted["data"], strict)


def test_dispersion_is_zero_for_expected_counts_and_measures_a_trial_gain(fitted):
    fit, data = fitted["fit"], fitted["data"]
    exact = data.with_counts(predicted_counts(fit.x, fit.layout, data, fit.lag_ms))
    clean = trial_dispersion(fit, exact)
    assert clean.n_trials == 9
    assert clean.pearson_variance == pytest.approx(0.0, abs=1e-12)
    assert clean.trial_log_gain_sd == 0.0

    # Alternate the gain of the trials by exp(+-0.4), noise-free: the estimate is known in closed form.
    trial = data.covariates.trial
    sign = np.where(trial % 2 == 0, 1.0, -1.0)
    design = data.design(fit.lag_ms)
    boosted = np.full(len(data.counts), data.dt_s * fit.parameters["baseline_hz"])
    boosted[design.bin_index] += data.dt_s * driven_rate(fit.x, fit.layout, data.covariates, design,
                                                         stroke_log_gain=0.4 * sign)
    result = trial_dispersion(fit, data.with_counts(boosted))
    used = np.ones(len(boosted), dtype=bool)
    used[design.excluded_bin_index] = False
    bin_trial = trial[data.bin_stroke][used]
    expected = np.bincount(bin_trial, weights=predicted_counts(fit.x, fit.layout, data, fit.lag_ms)[used])
    observed = np.bincount(bin_trial, weights=boosted[used])
    closed_form = np.sqrt(np.mean(((observed - expected) ** 2 - expected) / expected ** 2))
    assert result.trial_log_gain_sd == pytest.approx(closed_form, rel=1e-12)
    assert 0.3 < result.trial_log_gain_sd < 0.5
    assert result.pearson_variance > 10.0


def test_poisson_counts_show_no_large_trial_gain(fitted):
    fit, data = fitted["fit"], fitted["data"]
    result = trial_dispersion(fit, data)
    assert result.trial_log_gain_sd < 0.1
