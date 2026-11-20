"""Counting of skipped grid points of the equation search (analysis.feature_outcomes.skip_counter)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.equation_search import settings
from analysis.equation_search import terms as T
from analysis.equation_search.config import load_config
from analysis.feature_outcomes import skip_counter as SK

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml"


@pytest.fixture()
def counter():
    settings.activate(load_config(CONFIG))
    original = T.fit_fixed
    SK.uninstall()
    SK._state["count"] = 0
    yield original
    SK.uninstall()
    T.fit_fixed = original


def data(n=40, seed=3):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(20, 200, n), rng.uniform(0.5, 4, n), rng.uniform(40, 400, n)])
    y = np.exp(0.002 * X[:, 0] + 0.1 * X[:, 1]) * rng.gamma(20, 1 / 20, n)
    return X, y


def test_count_needs_an_installed_counter(counter):
    with pytest.raises(RuntimeError, match="not installed"):
        SK.count()


def test_failures_inside_grid_fit_term_are_counted_and_the_search_goes_on(counter):
    X, y = data()
    K = T.constants_of(X)
    real = counter
    calls = {"n": 0}

    def fails_on_the_first_two(spec, X_, K_, y_, family, want_cov=False):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("synthetic: GLM did not converge")
        return real(spec, X_, K_, y_, family, want_cov)

    T.fit_fixed = fails_on_the_first_two
    SK.install()
    SK.reset()
    fit = T.grid_fit_term(T.flat_spec(), 0, "power", X, K, y, "gamma", refine=False)
    assert SK.count() == 2
    assert fit.deviance > 0


def test_the_same_failure_outside_grid_fit_term_is_not_counted_and_still_raises(counter):
    def always_fails(*a, **k):
        raise RuntimeError("synthetic")

    T.fit_fixed = always_fails
    SK.install()
    SK.reset()
    with pytest.raises(RuntimeError, match="synthetic"):
        T.fit_fixed(None, None, None, None, "gamma")
    assert SK.count() == 0


def test_no_admissible_grid_point_still_raises(counter):
    X, y = data()
    K = T.constants_of(X)

    def always_fails(*a, **k):
        raise np.linalg.LinAlgError("synthetic")

    T.fit_fixed = always_fails
    SK.install()
    SK.reset()
    with pytest.raises(RuntimeError, match="no admissible grid point"):
        T.grid_fit_term(T.flat_spec(), 0, "power", X, K, y, "gamma", refine=False)
    assert SK.count() > 0


def test_install_is_idempotent_and_reversible(counter):
    SK.install()
    wrapped = T.fit_fixed
    SK.install()
    assert T.fit_fixed is wrapped
    SK.uninstall()
    assert T.fit_fixed is counter
