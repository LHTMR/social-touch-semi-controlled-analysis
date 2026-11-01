"""Tests for the shape registry and multi-start fitting, on seeded simulated data."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from analysis.touch_response_curves.curve_shapes import (
    CURVE_SHAPES,
    FitStatus,
    SolverSettings,
    fit_shape_with_multiple_starts,
    order_simplest_first,
    refit_shape_from_warm_start,
    select_curve_shapes,
)

SOLVER = SolverSettings(max_evaluations=1000, relative_tolerance=1e-6)


def shape(name: str):
    return select_curve_shapes((name,))[0]


def noisy_x_y(function, seed: int, noise_sd: float, n: int = 2000, low: float = 5.0, high: float = 200.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(low, high, n)
    return x, function(x) + rng.normal(0.0, noise_sd, n)


@pytest.mark.parametrize(
    "name, truth, relative_tolerance",
    [
        ("flat", {"a": 3.5}, 0.01),
        ("linear", {"a": 2.0, "b": 0.05}, 0.02),
        ("logarithmic", {"a": 1.0, "b": 2.0}, 0.02),
        ("quadratic", {"a": -10.0, "b": 0.2, "c": -0.001}, 0.03),
        ("exponential", {"a": 10.0, "b": -8.0, "c": -1.0 / 30.0}, 0.05),
        ("exponential", {"a": 1.0, "b": 0.5, "c": 1.0 / 40.0}, 0.05),
        ("sigmoid", {"L": 2.0, "U": 10.0, "x0": 100.0, "s": 12.0}, 0.05),
        ("sigmoid", {"L": 10.0, "U": 2.0, "x0": 100.0, "s": 12.0}, 0.05),
    ],
)
def test_shape_recovers_known_parameters_in_raw_units(name, truth, relative_tolerance):
    candidate = shape(name)
    x, y = noisy_x_y(lambda v: candidate.raw_function(v, **truth), seed=11, noise_sd=0.2)
    fit = fit_shape_with_multiple_starts(candidate, x, y, SOLVER)
    assert fit.status is FitStatus.CONVERGED
    recovered = fit.curve.raw_parameters()
    for parameter, value in truth.items():
        assert recovered[parameter] == pytest.approx(value, rel=relative_tolerance), parameter


@pytest.mark.parametrize("name", [candidate.name for candidate in CURVE_SHAPES])
def test_prediction_matches_the_raw_unit_formula(name):
    candidate = shape(name)
    x, y = noisy_x_y(lambda v: 3.0 + np.sqrt(v), seed=12, noise_sd=0.3)
    curve = fit_shape_with_multiple_starts(candidate, x, y, SOLVER).curve
    grid = np.linspace(5.0, 200.0, 50)
    assert candidate.raw_function(grid, **curve.raw_parameters()) == pytest.approx(curve.predict(grid), rel=1e-7)


def test_exponential_recovers_both_levelling_off_and_speeding_up():
    candidate = shape("exponential")
    x, y = noisy_x_y(lambda v: 10.0 - 8.0 * np.exp(-v / 30.0), seed=13, noise_sd=0.2)
    assert fit_shape_with_multiple_starts(candidate, x, y, SOLVER).curve.raw_parameters()["c"] < 0
    x, y = noisy_x_y(lambda v: 1.0 + 0.5 * np.exp(v / 40.0), seed=14, noise_sd=0.2)
    assert fit_shape_with_multiple_starts(candidate, x, y, SOLVER).curve.raw_parameters()["c"] > 0


def test_exponential_on_straight_data_stays_accurate_near_the_linear_limit():
    candidate = shape("exponential")
    x, y = noisy_x_y(lambda v: 2.0 + 0.05 * v, seed=15, noise_sd=0.01)
    fit = fit_shape_with_multiple_starts(candidate, x, y, SOLVER)
    assert fit.status is FitStatus.CONVERGED
    assert fit.curve.predict(np.array([100.0]))[0] == pytest.approx(7.0, abs=0.01)


@pytest.mark.parametrize("name", [candidate.name for candidate in CURVE_SHAPES])
def test_fit_does_not_depend_on_the_units_of_x_or_y(name):
    candidate = shape(name)
    x, y = noisy_x_y(lambda v: 2.0 + 8.0 * expit((v - 100.0) / 20.0), seed=16, noise_sd=0.3, n=300)
    reference = fit_shape_with_multiple_starts(candidate, x, y, SOLVER).curve.predict(x)
    rescaled = fit_shape_with_multiple_starts(candidate, x * 1000.0, y * 1000.0, SOLVER).curve
    assert rescaled.predict(x * 1000.0) / 1000.0 == pytest.approx(reference, rel=1e-3, abs=1e-3)


def test_registry_lists_six_shapes_simplest_first():
    assert [candidate.name for candidate in CURVE_SHAPES] == [
        "flat", "linear", "logarithmic", "quadratic", "exponential", "sigmoid",
    ]
    counts = [candidate.n_parameters for candidate in CURVE_SHAPES]
    assert counts == sorted(counts)
    assert counts == [1, 2, 2, 3, 3, 4]
    assert order_simplest_first(tuple(reversed(CURVE_SHAPES))) == CURVE_SHAPES


def test_selecting_an_unknown_or_repeated_shape_raises():
    with pytest.raises(ValueError, match="Unknown"):
        select_curve_shapes(("linear", "cubic"))
    with pytest.raises(ValueError, match="Repeated"):
        select_curve_shapes(("linear", "linear"))


def test_failed_fit_is_a_status_with_no_curve_never_a_number():
    x, y = noisy_x_y(lambda v: 2.0 + 8.0 * expit((v - 100.0) / 12.0), seed=17, noise_sd=0.5, n=200)
    starved = SolverSettings(max_evaluations=1, relative_tolerance=1e-12)
    for name in ("exponential", "sigmoid"):
        fit = fit_shape_with_multiple_starts(shape(name), x, y, starved)
        assert fit.status is FitStatus.DID_NOT_CONVERGE
        assert fit.curve is None
        assert "converge" in fit.reason


def test_solver_settings_do_not_affect_closed_form_shapes():
    x, y = noisy_x_y(lambda v: 2.0 + 0.05 * v, seed=18, noise_sd=0.2, n=100)
    starved = SolverSettings(max_evaluations=1, relative_tolerance=1e-12)
    for name in ("flat", "linear", "logarithmic", "quadratic"):
        assert fit_shape_with_multiple_starts(shape(name), x, y, starved).status is FitStatus.CONVERGED


@pytest.mark.parametrize(
    "name, n_touches, status",
    [
        ("flat", 1, FitStatus.NOT_COMPUTABLE),
        ("flat", 2, FitStatus.CONVERGED),
        ("linear", 2, FitStatus.NOT_COMPUTABLE),
        ("linear", 3, FitStatus.CONVERGED),
        ("quadratic", 3, FitStatus.NOT_COMPUTABLE),
        ("quadratic", 4, FitStatus.CONVERGED),
        ("exponential", 3, FitStatus.NOT_COMPUTABLE),
        ("sigmoid", 4, FitStatus.NOT_COMPUTABLE),
    ],
)
def test_no_more_touches_than_parameters_is_not_computable(name, n_touches, status):
    rng = np.random.default_rng(19)
    x = rng.uniform(5.0, 200.0, n_touches)
    y = rng.normal(0.0, 1.0, n_touches)
    assert fit_shape_with_multiple_starts(shape(name), x, y, SOLVER).status is status


@pytest.mark.parametrize(
    "name, n_distinct, status",
    [
        ("linear", 1, FitStatus.NOT_COMPUTABLE),
        ("linear", 2, FitStatus.CONVERGED),
        ("quadratic", 2, FitStatus.NOT_COMPUTABLE),
        ("quadratic", 3, FitStatus.CONVERGED),
        ("sigmoid", 3, FitStatus.NOT_COMPUTABLE),
    ],
)
def test_too_few_distinct_x_values_is_not_computable(name, n_distinct, status):
    rng = np.random.default_rng(20)
    x = rng.choice(np.arange(1.0, n_distinct + 1.0), 100)
    x[: n_distinct] = np.arange(1.0, n_distinct + 1.0)
    y = rng.normal(0.0, 1.0, 100)
    assert fit_shape_with_multiple_starts(shape(name), x, y, SOLVER).status is status


def test_flat_does_not_need_x_to_vary():
    x = np.full(10, 3.0)
    y = np.arange(10.0)
    fit = fit_shape_with_multiple_starts(shape("flat"), x, y, SOLVER)
    assert fit.curve.raw_parameters()["a"] == pytest.approx(4.5)


def test_logarithmic_raises_on_non_positive_x():
    x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="x <= 0"):
        fit_shape_with_multiple_starts(shape("logarithmic"), x, np.arange(5.0), SOLVER)


def test_logarithmic_handles_depth_values_near_zero():
    # Real depth reaches 0.010 mm.
    rng = np.random.default_rng(21)
    x = rng.uniform(0.010, 8.0, 300)
    x[0] = 0.010
    y = 1.0 + 2.0 * np.log(x) + rng.normal(0.0, 0.3, 300)
    fit = fit_shape_with_multiple_starts(shape("logarithmic"), x, y, SOLVER)
    assert fit.curve.raw_parameters()["b"] == pytest.approx(2.0, rel=0.05)
    assert np.all(np.isfinite(fit.curve.predict(x)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_corrupt_values_raise(bad):
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="x holds"):
        fit_shape_with_multiple_starts(shape("linear"), np.where(x == 3.0, bad, x), x, SOLVER)
    with pytest.raises(ValueError, match="y holds"):
        fit_shape_with_multiple_starts(shape("linear"), x, np.where(x == 3.0, bad, x), SOLVER)


def test_unequal_lengths_raise():
    with pytest.raises(ValueError, match="equal-length"):
        fit_shape_with_multiple_starts(shape("linear"), np.arange(5.0), np.arange(4.0), SOLVER)


def test_warm_start_reaches_the_same_answer_as_a_full_multi_start_fit():
    for name in ("exponential", "sigmoid"):
        candidate = shape(name)
        x, y = noisy_x_y(lambda v: 2.0 + 8.0 * expit((v - 100.0) / 20.0), seed=22, noise_sd=0.3, n=400)
        all_touches = fit_shape_with_multiple_starts(candidate, x, y, SOLVER).curve
        subset = np.arange(320)
        warm = refit_shape_from_warm_start(all_touches, x[subset], y[subset], SOLVER).curve
        full = fit_shape_with_multiple_starts(candidate, x[subset], y[subset], SOLVER).curve
        assert warm.predict(x) == pytest.approx(full.predict(x), rel=1e-3, abs=1e-3)
