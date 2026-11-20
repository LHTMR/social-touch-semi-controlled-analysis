"""Counting of skipped grid points of the equation search (analysis.equation_search.terms.skipped_grid_points)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.equation_search import settings
from analysis.equation_search import terms as T
from analysis.equation_search.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml"


@pytest.fixture()
def real_fit_fixed():
    settings.activate(load_config(CONFIG))
    original = T.fit_fixed
    T.reset_skipped_grid_points()
    yield original
    T.fit_fixed = original
    T.reset_skipped_grid_points()


def data(n=40, seed=3):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(20, 200, n), rng.uniform(0.5, 4, n), rng.uniform(40, 400, n)])
    y = np.exp(0.002 * X[:, 0] + 0.1 * X[:, 1]) * rng.gamma(20, 1 / 20, n)
    return X, y


def test_counter_starts_at_zero_and_a_clean_search_counts_nothing(real_fit_fixed):
    X, y = data()
    T.grid_fit_term(T.flat_spec(), 0, "power", X, T.constants_of(X), y, "gamma", refine=False)
    assert T.skipped_grid_points() == 0


def test_failures_inside_grid_fit_term_are_counted_and_the_search_goes_on(real_fit_fixed):
    X, y = data()
    K = T.constants_of(X)
    real = real_fit_fixed
    calls = {"n": 0}

    def fails_on_the_first_two(spec, X_, K_, y_, family, want_cov=False):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("synthetic: GLM did not converge")
        return real(spec, X_, K_, y_, family, want_cov)

    T.fit_fixed = fails_on_the_first_two
    fit = T.grid_fit_term(T.flat_spec(), 0, "power", X, K, y, "gamma", refine=False)
    assert T.skipped_grid_points() == 2
    assert fit.deviance > 0


def test_reset_sets_the_count_to_zero(real_fit_fixed):
    X, y = data()
    K = T.constants_of(X)

    def fails_once(spec, X_, K_, y_, family, want_cov=False):
        T.fit_fixed = real_fit_fixed
        raise np.linalg.LinAlgError("synthetic")

    T.fit_fixed = fails_once
    T.grid_fit_term(T.flat_spec(), 0, "power", X, K, y, "gamma", refine=False)
    assert T.skipped_grid_points() == 1
    T.reset_skipped_grid_points()
    assert T.skipped_grid_points() == 0


def test_a_failure_outside_grid_fit_term_is_not_counted_and_still_raises(real_fit_fixed):
    def always_fails(*a, **k):
        raise RuntimeError("synthetic")

    T.fit_fixed = always_fails
    with pytest.raises(RuntimeError, match="synthetic"):
        T.fit_fixed(None, None, None, None, "gamma")
    assert T.skipped_grid_points() == 0


def test_no_admissible_grid_point_still_raises(real_fit_fixed):
    X, y = data()
    K = T.constants_of(X)

    def always_fails(*a, **k):
        raise np.linalg.LinAlgError("synthetic")

    T.fit_fixed = always_fails
    with pytest.raises(RuntimeError, match="no admissible grid point"):
        T.grid_fit_term(T.flat_spec(), 0, "power", X, K, y, "gamma", refine=False)
    assert T.skipped_grid_points() > 0
