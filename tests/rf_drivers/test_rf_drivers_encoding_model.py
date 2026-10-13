"""Tests of the encoding model: rate, likelihood, gradient, fit statuses, identifiability."""
from dataclasses import replace

import numpy as np
import pytest

from analysis.rf_drivers import encoding_model as em
from analysis.rf_drivers.encoding_model import (
    FitStatus,
    ParameterVerdict,
    SmearMode,
    assess_identifiability,
    build_layout,
    driven_rate,
    fit_encoding_model,
    negative_log_likelihood,
    objective,
    penalty,
    predicted_counts,
    profile_parameter,
    simulate_counts,
    start_vector,
)
from rf_drivers_encoding_fixtures import (  # noqa: F401
    GENERATOR_LAG_MS,
    LEVELS,
    build_case,
    encoding_case,
    encoding_spec,
    encoding_trials,
    layout_of,
    light_settings,
    planted_vector,
)

TRUE_LAG_MS = 20


def _random_interior(layout, rng):
    """A point strictly inside the bounds with every term active."""
    centre = 0.5 * (layout.lower + layout.upper)
    x = centre + rng.uniform(-0.2, 0.2, layout.size) * (layout.upper - layout.lower)
    ix = layout.index
    x[ix["ln_su0"]], x[ix["ln_sv0"]] = np.log(7.0), np.log(4.5)
    x[ix["gamma_u"]], x[ix["gamma_v"]] = 0.2, -0.15
    x[ix["ln_b"]] = np.log(2.0)
    x[layout.span("g", layout.n_cells)] = np.log(40.0) + rng.normal(0.0, 0.3, layout.n_cells)
    if layout.smear is SmearMode.FREE:
        x[ix["ln_T"]] = np.log(0.02)
    return x


def _finite_difference(function, x, step=1e-6):
    gradient = np.zeros(len(x))
    for j in range(len(x)):
        shift = np.zeros(len(x))
        shift[j] = step
        gradient[j] = (function(x + shift) - function(x - shift)) / (2.0 * step)
    return gradient


@pytest.fixture(scope="module")
def planted(encoding_case):
    """Counts drawn from the model with a planted along-axis slope, direction offset and tilt."""
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data, gamma_u=0.15, kappa=1.5, theta=0.1)
    counts = simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(1))
    simulated = data.with_counts(counts)
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(2))
    return {"layout": layout, "x": x, "data": simulated, "fit": fit, "settings": settings}


# ----------------------------------------------------------------- layout
def test_layout_lists_the_terms_the_data_support(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    zero, free = (layout_of(data, settings, mode) for mode in (SmearMode.ZERO, SmearMode.FREE))
    # 9 core + 6 level x contactor gains + 2 force + h + r + 3 block gains + 2 x 2 block offsets.
    assert (zero.n_cells, zero.n_forces, zero.n_blocks) == (6, 3, 3)
    assert zero.size == 9 + 6 + 2 + 2 + 3 + 4 and free.size == zero.size + 1
    assert "ln_T" in free.index and "ln_T" not in zero.index
    assert (zero.lower < zero.upper).all()
    assert np.exp(zero.lower[zero.index["ln_su0"]]) == pytest.approx(0.5)
    assert np.exp(zero.upper[zero.index["ln_sv0"]]) == pytest.approx(60.0)
    np.testing.assert_allclose(1000 * np.exp([free.lower[free.index["ln_T"]], free.upper[free.index["ln_T"]]]),
                               [0.1, 200.0])
    assert zero.precision[zero.index["gamma_u"]] == pytest.approx(1 / 0.5 ** 2)
    assert zero.precision[zero.index["eta[0]"]] == pytest.approx(1 / 0.3 ** 2)
    assert zero.precision[zero.index["h"]] == pytest.approx(1.0)
    for name in ("mu_u", "ln_su0", "theta", "ln_b", "kappa", "g[0]"):
        assert zero.precision[zero.index[name]] == 0.0
    assert zero.block_offset_precision == pytest.approx(1 / 2.0 ** 2)


def test_single_block_layout_has_no_block_terms(tmp_path_factory):
    case = build_case("one_block", tmp_path_factory.mktemp("one_block"),
                      encoding_spec(session_id="2030-02-01_ST93-03", trials=encoding_trials(n_blocks=1), seed=22),
                      light_settings())
    layout = layout_of(case.data, case.settings, SmearMode.ZERO)
    assert layout.n_blocks == 1
    assert not any(name.startswith(("eta", "delta")) for name in layout.names)
    x = planted_vector(layout, case.data)
    value, gradient = objective(x, layout, case.data, 10)
    numeric = _finite_difference(lambda p: objective(p, layout, case.data, 10)[0], x)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-4)


def test_layout_rejects_a_non_enum_smear(encoding_case):
    with pytest.raises(ValueError, match="SmearMode"):
        build_layout(encoding_case.data.covariates, encoding_case.settings.model,
                     encoding_case.data.position_box, "free")


# ----------------------------------------------------------------- rate
@pytest.mark.parametrize("smear", [SmearMode.ZERO, SmearMode.FREE])
def test_driven_rate_matches_the_model_equation(encoding_case, smear):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, smear)
    x = _random_interior(layout, np.random.default_rng(4))
    p = layout.as_dict(x)
    cov, design = data.covariates, data.design(TRUE_LAG_MS)
    rate = driven_rate(x, layout, cov, design)
    delta_u = [p["delta_u[0]"], p["delta_u[1]"], -p["delta_u[0]"] - p["delta_u[1]"]]
    delta_v = [p["delta_v[0]"], p["delta_v[1]"], -p["delta_v[0]"] - p["delta_v[1]"]]
    force = [0.0, p["f[0]"], p["f[1]"]]
    for k in (0, len(rate) // 3, len(rate) - 1):
        i = design.stroke[k]
        block = cov.block[i]
        du = design.u[k] - p["mu_u"] - delta_u[block] - p["kappa"] * cov.motion_u[i]
        dv = design.v[k] - p["mu_v"] - delta_v[block] - p["kappa"] * cov.motion_v[i]
        a = np.cos(p["theta"]) * du + np.sin(p["theta"]) * dv
        c = -np.sin(p["theta"]) * du + np.cos(p["theta"]) * dv
        s_u = np.exp(p["ln_su0"]) * 2.0 ** (p["gamma_u"] * cov.z[i])
        s_v = np.exp(p["ln_sv0"]) * 2.0 ** (p["gamma_v"] * cov.z[i])
        smear_mm = cov.speed_mm_s[i] * np.exp(p["ln_T"]) if smear is SmearMode.FREE else 0.0
        q = a ** 2 / (s_u ** 2 + design.rho2[k] + smear_mm ** 2) + c ** 2 / (s_v ** 2 + design.rho2[k])
        log_gain = (p[f"g[{cov.cell[i]}]"] + force[cov.force[i]] + p["h"] * cov.score[i]
                    + p["r"] * cov.direction[i] + p[f"eta[{block}]"])
        assert rate[k] == pytest.approx(np.exp(log_gain - 0.5 * q), rel=1e-10)


def test_likelihood_is_the_poisson_sum_over_all_bins(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data)
    expected = predicted_counts(x, layout, data, TRUE_LAG_MS)
    assert expected.shape == data.counts.shape and (expected > 0).all()
    design = data.design(TRUE_LAG_MS)
    used = np.ones(len(expected), dtype=bool)
    used[design.excluded_bin_index] = False          # bins whose lagged row lies before the stroke
    assert (~used).sum() == (max(data.designs) // 5) * data.covariates.n_strokes
    direct = float(np.sum(expected[used] - data.counts[used] * np.log(expected[used])))
    assert negative_log_likelihood(x, layout, data, TRUE_LAG_MS)[0] == pytest.approx(direct, rel=1e-12)
    # A spike in an excluded bin does not move the likelihood.
    moved = data.counts.copy()
    moved[design.excluded_bin_index[0]] += 3.0
    assert negative_log_likelihood(x, layout, data.with_counts(moved), TRUE_LAG_MS)[0] == pytest.approx(
        direct, rel=1e-12)
    np.testing.assert_allclose(expected[design.off_bin_index], data.dt_s * 1.0)


# ----------------------------------------------------------------- gradient
@pytest.mark.parametrize("smear", [SmearMode.ZERO, SmearMode.FREE])
@pytest.mark.parametrize("lag", [0, TRUE_LAG_MS])
def test_analytic_gradient_matches_finite_differences(encoding_case, smear, lag):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, smear)
    x = _random_interior(layout, np.random.default_rng(3))
    for function in (negative_log_likelihood, objective):
        value, gradient = function(x, layout, data, lag)
        numeric = _finite_difference(lambda p: function(p, layout, data, lag)[0], x)
        assert np.isfinite(value)
        np.testing.assert_allclose(gradient, numeric, rtol=2e-6, atol=2e-5 * np.abs(numeric).max())
        assert np.abs(numeric).min() > 0, "every parameter must move the objective at the test point"


def test_penalty_value_and_gradient(encoding_case):
    layout = layout_of(encoding_case.data, encoding_case.settings, SmearMode.ZERO)
    x = np.zeros(layout.size)
    x[layout.index["gamma_u"]] = 0.5                  # one prior SD: 0.5
    value, gradient = penalty(x, layout)
    assert value == pytest.approx(0.5)
    x[layout.index["delta_u[0]"]], x[layout.index["delta_u[1]"]] = 1.0, 2.0   # third block: -3
    value, gradient = penalty(x, layout)
    assert value == pytest.approx(0.5 + 0.5 * (1 + 4 + 9) / 4.0)
    numeric = _finite_difference(lambda p: penalty(p, layout)[0], x)
    np.testing.assert_allclose(gradient, numeric, atol=1e-7)
    unpenalised = np.zeros(layout.size)
    unpenalised[[layout.index["mu_u"], layout.index["ln_sv0"], layout.index["g[2]"]]] = 3.0
    assert penalty(unpenalised, layout)[0] == 0.0


# ----------------------------------------------------------------- simulation
def test_simulated_counts_follow_the_predicted_rate(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data)
    expected = predicted_counts(x, layout, data, TRUE_LAG_MS)
    rng = np.random.default_rng(8)
    total = np.array([simulate_counts(x, layout, data, TRUE_LAG_MS, rng).sum() for _ in range(40)])
    assert abs(total.mean() - expected.sum()) < 4 * np.sqrt(expected.sum() / 40)
    one = simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(8))
    again = simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(8))
    np.testing.assert_array_equal(one, again)
    assert (one == np.round(one)).all() and (one >= 0).all()


def test_stroke_gain_and_second_hotspot_enter_the_driven_rate(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data)
    cov, design = data.covariates, data.design(TRUE_LAG_MS)
    base = driven_rate(x, layout, cov, design)
    doubled = driven_rate(x, layout, cov, design, stroke_log_gain=np.full(cov.n_strokes, np.log(2.0)))
    np.testing.assert_allclose(doubled, 2.0 * base, rtol=1e-12)
    shifted = x.copy()
    shifted[layout.index["mu_u"]] += 12.0
    two = driven_rate(x, layout, cov, design, second_hotspot=(12.0, 0.6))
    np.testing.assert_allclose(two, base + 0.6 * driven_rate(shifted, layout, cov, design), rtol=1e-10)


# ----------------------------------------------------------------- recovery
def test_noise_free_recovery_is_exact(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data, kappa=1.5, theta=0.1)      # penalised terms at 0: truth is the optimum
    exact = data.with_counts(predicted_counts(x, layout, data, TRUE_LAG_MS))
    fit = fit_encoding_model(exact, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(0))
    assert fit.status is FitStatus.CONVERGED, fit.status_detail
    assert fit.lag_ms == TRUE_LAG_MS
    assert fit.at_bound == ()
    np.testing.assert_allclose(fit.x, x, atol=2e-3)
    parameters = fit.parameters
    assert parameters["s_u0_mm"] == pytest.approx(8.0, abs=0.01)
    assert parameters["s_v0_mm"] == pytest.approx(5.0, abs=0.01)
    assert parameters["kappa_mm"] == pytest.approx(1.5, abs=0.01)
    assert parameters["smear_ms"] == 0.0
    assert fit.lag_profile["objective"].idxmin() == list(fit.lag_profile["lag_ms"]).index(TRUE_LAG_MS)


def test_poisson_recovery_of_a_planted_slope(planted):
    fit, truth, layout = planted["fit"], planted["x"], planted["layout"]
    assert fit.status is FitStatus.CONVERGED, fit.status_detail
    assert fit.lag_ms == TRUE_LAG_MS
    report = assess_identifiability(fit, planted["data"], planted["settings"])
    assert report.hessian_positive_definite
    for name in ("mu_u", "mu_v", "ln_su0", "ln_sv0", "gamma_u", "gamma_v", "theta", "kappa"):
        j = layout.index[name]
        error = report.standard_errors[name]
        assert 0 < error < 1.0
        assert abs(fit.x[j] - truth[j]) < 4.0 * error, name
    assert report.standard_errors["gamma_u"] < 0.06
    assert abs(fit.x[layout.index["gamma_u"]] - 0.15) < 0.1
    for name in ("ln_su0", "ln_sv0", "gamma_u", "lag"):
        assert report.verdicts[name] is ParameterVerdict.IDENTIFIED, name
    assert report.lag_loglik_drop > 10


def test_zero_effect_is_estimated_as_zero(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data)                             # both slopes are zero
    estimates, errors = [], []
    for seed in range(4):
        simulated = data.with_counts(simulate_counts(x, layout, data, TRUE_LAG_MS, np.random.default_rng(seed)))
        fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(seed))
        assert fit.status is FitStatus.CONVERGED, fit.status_detail
        report = assess_identifiability(fit, simulated, settings)
        estimates.append([fit.parameters["gamma_u"], fit.parameters["gamma_v"]])
        errors.append([report.standard_errors["gamma_u"], report.standard_errors["gamma_v"]])
    estimates, errors = np.array(estimates), np.array(errors)
    assert (np.abs(estimates) < 4.0 * errors).all()
    assert abs(estimates[:, 0].mean()) < 4.0 * errors[:, 0].mean() / 2.0     # mean of 4: SE / 2


def test_fit_is_deterministic_under_a_fixed_seed(planted):
    again = fit_encoding_model(planted["data"], planted["settings"], smear=SmearMode.ZERO,
                               rng=np.random.default_rng(2))
    np.testing.assert_array_equal(again.x, planted["fit"].x)
    assert again.objective == planted["fit"].objective
    assert again.starts.equals(planted["fit"].starts)


def test_generator_spikes_recover_the_generator_field(encoding_case):
    """The package generator's own Poisson spikes: centre, lag and extent of its field."""
    data, settings, frames = encoding_case.data, encoding_case.settings, encoding_case.frames
    fit = fit_encoding_model(data, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(5))
    assert fit.status is FitStatus.CONVERGED, fit.status_detail
    assert fit.lag_ms == GENERATOR_LAG_MS
    centre = (np.zeros(3) - frames.plane_origin) @ frames.plane_axes.T    # chart (0, 0)
    parameters = fit.parameters
    assert abs(parameters["mu_u_mm"] - centre[0]) < 1.0
    assert abs(parameters["mu_v_mm"] - centre[1]) < 1.0
    # The generator's field is 8 x 5 mm in contactor-centre space: s^2 + rho^2 with rho between 2 and 3.5.
    assert 6.5 < parameters["s_u0_mm"] < 8.2
    assert 3.0 < parameters["s_v0_mm"] < 5.2
    assert abs(parameters["kappa_mm"]) < 1.0


# ----------------------------------------------------------------- temporal smear
def test_temporal_smear_is_recovered_and_mimics_a_slope_when_left_out(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    free = layout_of(data, settings, SmearMode.FREE)
    x = planted_vector(free, data, ln_T=np.log(0.040))           # 40 ms: 7.2 mm at 180 mm/s, no slope
    simulated = data.with_counts(simulate_counts(x, free, data, TRUE_LAG_MS, np.random.default_rng(6)))
    with_smear = fit_encoding_model(simulated, settings, smear=SmearMode.FREE, rng=np.random.default_rng(7))
    without = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(7))
    assert with_smear.status is FitStatus.CONVERGED and without.status is FitStatus.CONVERGED
    assert 20.0 < with_smear.parameters["smear_ms"] < 60.0
    assert with_smear.log_likelihood >= without.log_likelihood - 0.5
    # Without the smear term the same data return a positive along-axis slope: the caveat of design 4.6.
    assert without.parameters["gamma_u"] > 0.05
    assert without.parameters["gamma_u"] > with_smear.parameters["gamma_u"]


# ----------------------------------------------------------------- non-identifiable data
def test_single_speed_level_cannot_identify_the_slope(tmp_path_factory):
    case = build_case(
        "one_level", tmp_path_factory.mktemp("one_level"),
        encoding_spec(session_id="2030-02-01_ST93-04", seed=23,
                      trials=encoding_trials(levels=((9.0, 90.0, 12),))), light_settings())
    data, settings = case.data, case.settings
    assert len(np.unique(data.covariates.z)) == 1
    layout = layout_of(data, settings, SmearMode.ZERO)
    simulated = data.with_counts(simulate_counts(planted_vector(layout, data), layout, data, TRUE_LAG_MS,
                                                 np.random.default_rng(1)))
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(1))
    report = assess_identifiability(fit, simulated, settings)
    # The width and its slope are confounded; only the prior holds the slope (SE = prior SD 0.5).
    assert report.verdicts["gamma_u"] is ParameterVerdict.NOT_IDENTIFIED
    assert report.verdicts["gamma_v"] is ParameterVerdict.NOT_IDENTIFIED
    if report.hessian_positive_definite:
        assert report.standard_errors["gamma_u"] > settings.identifiability.max_se_width_slope


def test_paths_on_one_line_cannot_identify_the_across_axis_width(tmp_path_factory):
    case = build_case(
        "one_line", tmp_path_factory.mktemp("one_line"),
        encoding_spec(session_id="2030-02-01_ST93-05", seed=24, touch_position_sd_mm=0.0,
                      trials=encoding_trials(n_blocks=1)), light_settings())
    data, settings = case.data, case.settings
    assert case.frames.strokes["mean_v_mm"].std() < 1e-6
    layout = layout_of(data, settings, SmearMode.ZERO)
    simulated = data.with_counts(simulate_counts(planted_vector(layout, data), layout, data, TRUE_LAG_MS,
                                                 np.random.default_rng(1)))
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(1))
    report = assess_identifiability(fit, simulated, settings)
    explicit = (fit.status is not FitStatus.CONVERGED
                or report.verdicts["ln_sv0"] in (ParameterVerdict.NOT_IDENTIFIED, ParameterVerdict.AT_BOUND))
    assert explicit, "an across-axis width without across-axis spread must not come back as identified"
    assert report.verdicts["gamma_v"] is not ParameterVerdict.IDENTIFIED
    if fit.status is not FitStatus.CONVERGED:
        with pytest.raises(ValueError, match="not usable"):
            fit.require_converged()


# ----------------------------------------------------------------- statuses
def test_disagreeing_starts_give_an_explicit_status(planted):
    strict = replace(planted["settings"], fit=replace(
        planted["settings"].fit, max_loglik_gap_between_starts=1e-15, max_width_relative_gap=1e-15))
    fit = fit_encoding_model(planted["data"], strict, smear=SmearMode.ZERO, rng=np.random.default_rng(2),
                             fixed_lag_ms=TRUE_LAG_MS)
    assert fit.status is FitStatus.NOT_SINGLE_OPTIMUM
    assert "differ" in fit.status_detail or "not at the best optimum" in fit.status_detail
    with pytest.raises(ValueError, match="not_converged_to_a_single_optimum"):
        fit.require_converged()


def test_exhausted_iterations_give_an_explicit_status(planted):
    short = replace(planted["settings"], fit=replace(planted["settings"].fit, max_iterations=2))
    fit = fit_encoding_model(planted["data"], short, smear=SmearMode.ZERO, rng=np.random.default_rng(2),
                             fixed_lag_ms=TRUE_LAG_MS)
    assert fit.status is FitStatus.OPTIMISER_FAILED
    assert not fit.starts["terminated_normally"].all()
    with pytest.raises(ValueError, match="optimiser_failed"):
        fit.require_converged()


def test_statuses_and_verdicts_are_closed_enums():
    assert {s.value for s in FitStatus} == {
        "converged", "not_converged_to_a_single_optimum", "optimiser_failed"}
    assert {v.value for v in ParameterVerdict} == {
        "identified", "not_identified", "at_bound", "fixed", "conditional_on_bound"}


# ----------------------------------------------------------------- fixed parameters, lag, profiles
def test_fixed_parameter_is_held_and_reported(planted):
    fit = fit_encoding_model(planted["data"], planted["settings"], smear=SmearMode.ZERO,
                             rng=np.random.default_rng(2), fixed={"gamma_v": 0.0}, fixed_lag_ms=TRUE_LAG_MS)
    assert fit.x[fit.layout.index["gamma_v"]] == 0.0
    assert "gamma_v" not in fit.at_bound
    report = assess_identifiability(fit, planted["data"], planted["settings"])
    assert report.verdicts["gamma_v"] is ParameterVerdict.FIXED
    assert report.verdicts["lag"] is ParameterVerdict.FIXED
    assert np.isnan(report.standard_errors["gamma_v"])
    assert len(fit.lag_profile) == 1 and fit.lag_ms == TRUE_LAG_MS
    assert fit.objective >= planted["fit"].objective - 1e-6


@pytest.mark.parametrize("kwargs, message", [
    ({"fixed": {"nonsense": 0.0}}, "not a parameter"),
    ({"fixed": {"gamma_u": 99.0}}, "outside its bounds"),
    ({"fixed_lag_ms": 7}, "not among the designs"),
    ({"warm_start": np.zeros(3)}, "shape"),
])
def test_invalid_fit_arguments_raise(planted, kwargs, message):
    with pytest.raises(ValueError, match=message):
        fit_encoding_model(planted["data"], planted["settings"], smear=SmearMode.ZERO,
                           rng=np.random.default_rng(0), **kwargs)


def test_lag_on_the_edge_of_the_grid_is_flagged(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    edge = max(data.designs)
    simulated = data.with_counts(simulate_counts(planted_vector(layout, data), layout, data, edge,
                                                 np.random.default_rng(1)))
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(1))
    assert fit.lag_ms == edge
    report = assess_identifiability(fit, simulated, settings)
    assert report.verdicts["lag"] is ParameterVerdict.AT_BOUND


def test_parameter_at_a_bound_is_flagged(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.FREE)
    x = planted_vector(layout, data, ln_T=np.log(1e-4))          # no smear: the estimate goes to its lower bound
    simulated = data.with_counts(predicted_counts(x, layout, data, TRUE_LAG_MS))
    fit = fit_encoding_model(simulated, settings, smear=SmearMode.FREE, rng=np.random.default_rng(1),
                             fixed_lag_ms=TRUE_LAG_MS, fixed={"ln_su0": float(np.log(8.5))})
    assert "ln_T" in fit.at_bound                                 # a too-wide fixed width leaves no room for a smear
    assert fit.parameters["smear_ms"] == pytest.approx(0.1, rel=1e-3)
    report = assess_identifiability(fit, simulated, settings)
    assert np.isnan(report.standard_errors["ln_T"])
    # A verdict reached with another parameter held on a bound is conditional, never 'identified'.
    assert report.verdicts["ln_sv0"] is ParameterVerdict.CONDITIONAL_ON_BOUND
    assert report.verdicts["gamma_u"] is ParameterVerdict.CONDITIONAL_ON_BOUND
    assert report.verdicts["ln_su0"] is ParameterVerdict.FIXED
    assert ParameterVerdict.IDENTIFIED not in set(report.verdicts.values()) - {report.verdicts["lag"]}


@pytest.mark.parametrize("smear", [SmearMode.ZERO, SmearMode.FREE])
def test_analytic_gradient_on_the_bounds(encoding_case, smear):
    """Gradient at points where bounded parameters sit exactly on a bound (one-sided differences)."""
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, smear)
    x = _random_interior(layout, np.random.default_rng(9))
    ix = layout.index
    on_lower = ["ln_su0", "theta", "eta[0]", "delta_v[1]"] + (["ln_T"] if smear is SmearMode.FREE else [])
    on_upper = ["ln_sv0", "gamma_u", "h", "delta_u[0]"]
    for name in on_lower:
        x[ix[name]] = layout.lower[ix[name]]
    for name in on_upper:
        x[ix[name]] = layout.upper[ix[name]]
    x[ix["ln_su0"]] = np.log(2.0)                 # 0.5 mm would leave no spike under the field
    value, gradient = objective(x, layout, data, TRUE_LAG_MS)
    step = 1e-6
    for j, name in enumerate(layout.names):
        shift = np.zeros(layout.size)
        shift[j] = step
        if name in on_upper:
            numeric = (value - objective(x - shift, layout, data, TRUE_LAG_MS)[0]) / step
        else:
            numeric = (objective(x + shift, layout, data, TRUE_LAG_MS)[0] - value) / step
        assert gradient[j] == pytest.approx(numeric, rel=2e-4, abs=2e-4 * np.abs(gradient).max()), name


def test_lag_profile_is_at_full_tolerance_around_its_optimum(planted):
    profile = planted["fit"].lag_profile
    lags = list(profile["lag_ms"])
    best = int(profile["objective"].idxmin())
    assert lags[best] == planted["fit"].lag_ms
    assert profile["refined"].iloc[max(best - 1, 0):best + 2].all()


def test_baseline_start_does_not_need_bins_without_contact(encoding_case):
    """Real strokes are segmented from contact to contact: the start must work with no off bin at all."""
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    design = data.design(TRUE_LAG_MS)
    no_off = replace(design, off_bin_index=design.off_bin_index[:0], off_stroke=design.off_stroke[:0])
    without = replace(data, designs={TRUE_LAG_MS: no_off})
    start = start_vector(layout, without, TRUE_LAG_MS, settings, None)
    y = data.counts[design.bin_index]
    centre = np.array([np.dot(y, design.u), np.dot(y, design.v)]) / y.sum()
    distance = np.hypot(design.u - centre[0], design.v - centre[1])
    far = distance >= np.quantile(distance, 0.9)
    expected = (y[far].sum() + 0.5) / (data.dt_s * (far.sum() + 1.0))
    assert np.exp(start[layout.index["ln_b"]]) == pytest.approx(expected)
    value, gradient = objective(start, layout, without, TRUE_LAG_MS)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    fit = fit_encoding_model(without, settings, smear=SmearMode.ZERO, rng=np.random.default_rng(0),
                             fixed_lag_ms=TRUE_LAG_MS)
    assert fit.status in (FitStatus.CONVERGED, FitStatus.NOT_SINGLE_OPTIMUM)


def test_profile_of_a_parameter_has_its_minimum_at_the_estimate(planted):
    fit = planted["fit"]
    estimate = fit.x[fit.layout.index["gamma_u"]]
    grid = estimate + np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    profile = profile_parameter(fit, planted["data"], planted["settings"], "gamma_u", grid)
    assert list(profile.columns) == ["value", "objective", "drop"]
    assert (profile["drop"] > -1e-4).all()
    assert abs(profile["drop"].iloc[2]) < 1e-3
    assert profile["drop"].iloc[0] > profile["drop"].iloc[1] > 0.5
    assert profile["drop"].iloc[4] > profile["drop"].iloc[3] > 0.5


def test_profile_rejects_invalid_requests(planted):
    fit, data, settings = planted["fit"], planted["data"], planted["settings"]
    with pytest.raises(ValueError, match="not a parameter"):
        profile_parameter(fit, data, settings, "ln_T", np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="two distinct"):
        profile_parameter(fit, data, settings, "gamma_u", np.array([0.1]))
    with pytest.raises(ValueError, match="not usable"):
        profile_parameter(replace(fit, status=FitStatus.OPTIMISER_FAILED), data, settings, "gamma_u",
                          np.array([0.0, 0.1]))
    with pytest.raises(ValueError, match="already fixed"):
        profile_parameter(replace(fit, fixed={"gamma_u": 0.0}), data, settings, "gamma_u", np.array([0.0, 0.1]))


# ----------------------------------------------------------------- fail-fast
def test_invalid_parameter_vectors_raise(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data)
    with pytest.raises(ValueError, match="shape"):
        negative_log_likelihood(x[:-1], layout, data, TRUE_LAG_MS)
    broken = x.copy()
    broken[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        objective(broken, layout, data, TRUE_LAG_MS)
    with pytest.raises(ValueError, match="No bin design"):
        negative_log_likelihood(x, layout, data, 7)


@pytest.mark.parametrize("make, message", [
    (lambda counts: counts[:-1], "shape"),
    (lambda counts: -counts - 1.0, "non-negative"),
    (lambda counts: np.where(np.arange(len(counts)) == 0, np.nan, counts), "finite"),
])
def test_invalid_counts_raise(encoding_case, make, message):
    with pytest.raises(ValueError, match=message):
        encoding_case.data.with_counts(make(encoding_case.data.counts))


def test_start_needs_spikes(encoding_case):
    data, settings = encoding_case.data, encoding_case.settings
    layout = layout_of(data, settings, SmearMode.ZERO)
    silent = data.with_counts(np.zeros_like(data.counts))
    with pytest.raises(ValueError, match="a start cannot be placed"):
        start_vector(layout, silent, TRUE_LAG_MS, settings, None)
    start = start_vector(layout, data, TRUE_LAG_MS, settings, None)
    assert ((start >= layout.lower) & (start <= layout.upper)).all()
    jittered = start_vector(layout, data, TRUE_LAG_MS, settings, np.random.default_rng(0))
    assert not np.array_equal(start, jittered)


def test_every_lag_uses_the_same_bins(encoding_case):
    """The likelihood at each lag is a sum over one common set of bins, or lags could not be compared."""
    data = encoding_case.data
    sets = []
    for lag in sorted(data.designs):
        design = data.designs[lag]
        sets.append(np.sort(np.concatenate([design.bin_index, design.off_bin_index])))
        assert len(set(design.bin_index) & set(design.off_bin_index)) == 0
    for other in sets[1:]:
        np.testing.assert_array_equal(other, sets[0])
    longest = max(data.designs)
    # The bins whose lagged row would lie before the stroke at the longest lag are out at every lag.
    assert len(data.designs[0].excluded_bin_index) == (longest // 5) * data.covariates.n_strokes
    # An empty session-wide spike train therefore has the same likelihood at every lag for the same rate.
    layout = layout_of(data, encoding_case.settings, SmearMode.ZERO)
    x = planted_vector(layout, data)
    x[layout.span("g", layout.n_cells)] = -12.0                      # no driven rate: baseline everywhere
    values = [negative_log_likelihood(x, layout, data, lag)[0] for lag in sorted(data.designs)]
    np.testing.assert_allclose(values, values[0], rtol=1e-6)


def test_encoding_data_holds_one_design_per_lag(encoding_case):
    data = encoding_case.data
    assert sorted(data.designs) == list(encoding_case.settings.model.lag_grid_ms)
    assert data.dt_s == 0.005
    assert len(data.bin_stroke) == len(data.counts) == encoding_case.frames.n_bins
    assert data.covariates.n_strokes == len(encoding_case.frames.strokes)
    assert data.covariates.cell_labels == tuple(
        (level, contactor) for level in (3.0, 9.0, 18.0) for contactor in ("one finger tip", "whole hand"))
    assert em._LN2 == pytest.approx(np.log(2.0))
