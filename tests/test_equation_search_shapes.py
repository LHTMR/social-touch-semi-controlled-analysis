"""Unit tests of the equation-search shapes, grids and tie rule (one test group per production shape)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from analysis.equation_search import settings
from analysis.equation_search.config import PRODUCTION_SHAPES, load_config
from analysis.equation_search.grids import grid_numbers, number_bounds, pair_factor_entries
from analysis.equation_search.shapes import (CATALOGUE_ORDER, GRID_SHAPES_IN_ORDER, PAIR_FACTOR_NUMBERS, SINGLE_NUMBERS,
                                             ShapeConstants, active_shapes, single_columns, unit_shape)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml"


@pytest.fixture(scope="module")
def cfg():
    c = load_config(CONFIG_PATH)
    settings.activate(c)
    return c


def constants(x: np.ndarray) -> ShapeConstants:
    lx = np.log(x)
    return ShapeConstants(mean=float(x.mean()), sd=float(x.std(ddof=1)), log_mean=float(lx.mean()), log_sd=float(lx.std(ddof=1)),
                          lo=float(x.min()), hi=float(x.max()), log_lo=float(lx.min()), log_hi=float(lx.max()),
                          log_range=float(lx.max() - lx.min()))


X = np.linspace(5.0, 95.0, 40)
K = constants(X)


def test_production_shape_list_is_nine_plus_flat_without_hinge(cfg):
    assert tuple(cfg.shapes) == PRODUCTION_SHAPES
    assert len(PRODUCTION_SHAPES) == 10 and PRODUCTION_SHAPES[0] == "flat"
    assert "hinge" not in CATALOGUE_ORDER and "hinge_log" not in CATALOGUE_ORDER
    assert set(SINGLE_NUMBERS) == set(PRODUCTION_SHAPES)
    assert set(PAIR_FACTOR_NUMBERS) == set(PRODUCTION_SHAPES) - {"flat"}
    with pytest.raises(ValueError, match="unknown shape"):
        active_shapes(["flat", "linear", "hinge"])


def test_family_and_link_are_gamma_log(cfg):
    assert (cfg.family, cfg.link, cfg.max_pair_terms) == ("gamma", "log", 1)


def test_shape_linear():
    v = unit_shape("linear", (), X, K)
    assert np.allclose(v, (X - X.mean()) / X.std(ddof=1))


def test_shape_log():
    v = unit_shape("log", (), X, K)
    assert np.allclose(v, (np.log(X) - np.log(X).mean()) / np.log(X).std(ddof=1))


@pytest.mark.parametrize("kind,transform", [("quadratic", lambda x: x), ("quadratic_log", np.log)])
def test_shape_quadratic_pair_of_columns_and_angle_mix(kind, transform):
    cols = single_columns(kind, (), X, K)
    z = (transform(X) - transform(X).mean()) / transform(X).std(ddof=1)
    assert cols.shape == (len(X), 2)
    assert np.allclose(cols[:, 0], z) and np.allclose(cols[:, 1], z ** 2)
    angle = math.pi / 3
    mix = unit_shape(kind, (angle,), X, K)
    assert np.allclose(mix, math.cos(angle) * z + math.sin(angle) * z ** 2)


def test_shape_power():
    v = unit_shape("power", (2.0,), X, K)
    assert np.allclose(v, (X / X.max()) ** 2.0)
    assert v.max() == pytest.approx(1.0)


def test_shape_bell():
    v = unit_shape("bell", (50.0, 10.0), X, K)
    assert np.allclose(v, np.exp(-(X - 50.0) ** 2 / (2 * 100.0)))
    assert v.max() <= 1.0


def test_shape_bell_log():
    v = unit_shape("bell_log", (math.log(30.0), 0.5), X, K)
    assert np.allclose(v, np.exp(-(np.log(X) - math.log(30.0)) ** 2 / (2 * 0.25)))


def test_shape_sigmoid():
    v = unit_shape("sigmoid", (50.0, 0.2), X, K)
    assert np.allclose(v, 1.0 / (1.0 + np.exp(-0.2 * (X - 50.0))))
    assert np.all(np.diff(v) > 0)


def test_shape_sigmoid_log():
    v = unit_shape("sigmoid_log", (math.log(30.0), 3.0), X, K)
    assert np.allclose(v, 1.0 / (1.0 + np.exp(-3.0 * (np.log(X) - math.log(30.0)))))


def test_unit_shape_rejects_hinge_and_unknown():
    with pytest.raises(ValueError, match="no unit formula"):
        unit_shape("hinge", (20.0,), X, K)


def test_grid_sizes_and_bounds(cfg):
    g = cfg.grids
    assert len(grid_numbers("power", K, X, g)) == g.power_points
    for shape in ("bell", "bell_log", "sigmoid", "sigmoid_log"):
        nums = grid_numbers(shape, K, X, g)
        assert len(nums) == g.centre_points * g.width_points
        bounds = number_bounds(shape, K, X, g)
        arr = np.array(nums)
        for j in range(2):
            assert arr[:, j].min() >= bounds[j][0] - 1e-12 and arr[:, j].max() <= bounds[j][1] + 1e-12
    assert number_bounds("power", K, X, g) == [tuple(g.power_exponent_range)]
    assert number_bounds("linear", K, X, g) == []
    with pytest.raises(ValueError, match="no grid"):
        grid_numbers("hinge", K, X, g)


def test_pair_factor_entries_cover_all_nine_shapes(cfg):
    entries = pair_factor_entries(K, X, cfg.active, cfg.grids)
    assert {e.shape for e in entries} == set(PRODUCTION_SHAPES) - {"flat"}
    g = cfg.grids
    expected = 2 + 2 * (g.quadratic_angle_steps - 1) + g.power_points + 4 * g.centre_points * g.width_points
    assert len(entries) == expected
    assert [s for s in GRID_SHAPES_IN_ORDER] == ["power", "bell", "bell_log", "sigmoid", "sigmoid_log"]
