"""Unit tests of the equation-search GLM, folds, tie rule, configuration, fit task and chance test."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.equation_search import chance_test, cv as C, glm, selection as SEL, settings, terms as T, tie_rule
from analysis.equation_search import fit_task as FT
from analysis.equation_search.config import load_config, parse_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml"


@pytest.fixture(scope="module")
def cfg():
    c = load_config(CONFIG_PATH)
    settings.activate(c)
    return c


def raw_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        return YAML(typ="rt").load(fh)


# ---------------------------------------------------------------- configuration
def test_config_loads_with_production_values(cfg):
    assert cfg.chance_test.n_shuffles == 19
    assert cfg.nested.repeats_tier_b == 2 and cfg.nested.repeats_tier_c == 1
    assert (cfg.tiers.a_below, cfg.tiers.b_below) == (20, 100)
    assert len(cfg.outcomes) == 7 and [f.name for f in cfg.features] == ["velocity", "depth", "area"]


def test_config_missing_key_raises():
    raw = raw_config()
    del raw["chance_test"]
    with pytest.raises(ValueError, match="missing keys"):
        parse_config(raw)


def test_config_unknown_key_raises():
    raw = raw_config()
    raw["grids"]["threshold_points"] = 25
    with pytest.raises(ValueError, match="unknown keys"):
        parse_config(raw)


def test_config_hinge_is_rejected():
    raw = raw_config()
    raw["shapes"] = list(raw["shapes"]) + ["hinge"]
    with pytest.raises(ValueError, match="no hinge"):
        parse_config(raw)


def test_config_other_family_is_rejected():
    raw = raw_config()
    raw["family"] = "tweedie"
    with pytest.raises(ValueError, match="gamma"):
        parse_config(raw)


def test_inactive_settings_raise():
    old = settings._ACTIVE
    settings._ACTIVE = None
    try:
        with pytest.raises(RuntimeError, match="no equation-search configuration"):
            settings.active()
    finally:
        settings._ACTIVE = old


# ---------------------------------------------------------------- GLM
def test_glm_recovers_gamma_log_truth():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    mu = np.exp(1.0 + 0.5 * x)
    y = rng.gamma(shape=20.0, scale=mu / 20.0)
    f = glm.fit_glm(np.column_stack([np.ones(400), x]), y, "gamma")
    assert f.beta == pytest.approx([1.0, 0.5], abs=0.05)
    assert f.family == "gamma"


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_check_family_raises_on_non_positive_or_non_finite(bad):
    with pytest.raises(ValueError):
        glm.check_family(np.array([1.0, 2.0, bad]))


def test_unknown_family_raises():
    with pytest.raises(ValueError, match="only gamma"):
        glm.unit_deviance(np.ones(3), np.ones(3), "tweedie")


# ---------------------------------------------------------------- folds and tie rule
def test_folds_leave_one_out_below_threshold_and_ten_fold_above():
    folds, scheme, parts = C.make_folds(12, 1, repeats=5, loo_below=30, parts=10)
    assert scheme == "leave-one-out" and len(folds) == 1 and len(folds[0]) == 12 and parts == 12
    folds, scheme, parts = C.make_folds(40, 1, repeats=5, loo_below=30, parts=10)
    assert scheme == "10-fold x5" and len(folds) == 5 and all(len(r) == 10 for r in folds)
    for rep in folds:
        assert sorted(np.concatenate(rep).tolist()) == list(range(40))


def test_folds_are_seeded_and_independent_of_global_rng():
    np.random.seed(1)
    a, _, _ = C.make_folds(40, 7, repeats=2, loo_below=30, parts=10)
    np.random.seed(999)
    b, _, _ = C.make_folds(40, 7, repeats=2, loo_below=30, parts=10)
    assert all(np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def test_tie_rule_picks_simplest_within_margin():
    rng = np.random.default_rng(0)
    base = rng.normal(1.0, 0.1, 50)
    errors = {"flat": base + 0.01, "linear": base, "power": base - 0.001}
    numbers = {"flat": 0, "linear": 1, "power": 2}
    pick = tie_rule.pick_simplest_within_margin(errors, numbers, tie_rule.correction_factor(50, 10), 0.0)
    assert pick.best == "power"
    assert pick.chosen in ("flat", "linear", "power")
    far = {"flat": base + 5.0 + rng.normal(0, 1e-3, 50), "linear": base}
    pick2 = tie_rule.pick_simplest_within_margin(far, {"flat": 0, "linear": 1}, 0.2, 0.0)
    assert pick2.chosen == "linear"


def test_tie_rule_prefers_fewest_numbers_when_all_within_margin():
    e = np.linspace(1.0, 1.2, 30)
    errors = {"a": e, "b": e + 1e-12, "c": e + 2e-12}
    pick = tie_rule.pick_simplest_within_margin(errors, {"a": 3, "b": 1, "c": 2}, 0.2, 1e-9)
    assert pick.chosen == "b"


def test_tie_rule_rejects_mismatched_candidates_and_nan():
    with pytest.raises(ValueError, match="do not match"):
        tie_rule.pick_simplest_within_margin({"a": np.ones(5)}, {"b": 1}, 0.2, 0.0)
    with pytest.raises(ValueError, match="missing"):
        tie_rule.pick_simplest_within_margin({"a": np.array([1.0, np.nan, 1.0])}, {"a": 1}, 0.2, 0.0)


def test_correction_factor():
    assert tie_rule.correction_factor(50, 10) == pytest.approx(1 / 50 + 1 / 9)


# ---------------------------------------------------------------- selection on synthetic data
def synthetic(n=40, seed=3, truth="log_area"):
    rng = np.random.default_rng(seed)
    v = rng.uniform(50, 250, n)
    d = rng.uniform(0.5, 3.0, n)
    a = np.exp(rng.uniform(np.log(80), np.log(600), n))
    mu = np.exp(1.0 + 1.2 * (np.log(a) - np.log(a).mean())) if truth == "log_area" else np.full(n, 3.0)
    y = rng.gamma(shape=60.0, scale=mu / 60.0)
    return np.column_stack([v, d, a]), y


def test_selection_finds_area_effect_with_at_most_one_pair_term(cfg):
    X, y = synthetic()
    raw = np.column_stack([X[:, 0], X[:, 1], np.log10(X[:, 2])])
    Z = (raw - raw.mean(0)) / raw.std(0, ddof=1)
    K = T.constants_of(X)
    folds, _, parts = C.make_folds(len(y), cfg.cv.seed, cfg.cv.repeats, cfg.cv.loo_below, cfg.cv.parts)
    sel = SEL.select_equation(X, y, Z, K, "gamma", folds, parts)
    spec = sel["spec"]
    assert spec.terms[2].kind != "flat"
    assert spec.terms[0].kind == "flat" and spec.terms[1].kind == "flat"
    assert spec.pair is None or isinstance(spec.pair, T.Pair)
    assert sel["choice"] in ("none", "pair")
    assert sum(r["step"] == "pair" for r in sel["tried"]) == 2   # candidates: none, pair (never two pair terms)


def test_constants_of_rejects_non_positive_inputs():
    X = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 3.0], [3.0, 1.0, 2.0]])
    with pytest.raises(ValueError, match="positive"):
        T.constants_of(X)


def test_with_vector_roundtrip_and_length_check():
    spec = T.Spec((T.Term("power", (1.5,)), T.Term("flat"), T.Term("bell", (2.0, 1.0))), None)
    v = T.free_vector(spec)
    assert v == [1.5, 2.0, 1.0]
    assert T.with_vector(spec, v) == spec
    with pytest.raises(ValueError, match="length"):
        T.with_vector(spec, v + [1.0])


def test_nested_repeats_by_tier(cfg):
    assert SEL.nested_repeats("B") == 2 and SEL.nested_repeats("C") == 1
    with pytest.raises(ValueError):
        SEL.nested_repeats("A")


# ---------------------------------------------------------------- fit task and chance test
def groups_frame(n=25, zero_outcome=False) -> pd.DataFrame:
    X, y = synthetic(n)
    if zero_outcome:
        y = y.copy()
        y[0] = 0.0
    df = pd.DataFrame({"unit": "U1 stroke", "neuron": "U1", "contact": "stroke", "group_id": range(n),
                       "mean_velocity_mm_s": X[:, 0], "mean_depth_mm": X[:, 1], "geomean_area_mm2": X[:, 2]})
    for o in load_config(CONFIG_PATH).outcomes:
        df[o.column] = y
    return df


def test_tier_of(cfg):
    assert [FT.tier_of(n) for n in (19, 20, 99, 100)] == ["A", "B", "B", "C"]


def test_fit_task_raises_on_non_positive_outcome(cfg):
    df = groups_frame(25, zero_outcome=True)
    with pytest.raises(ValueError, match="non-positive"):
        FT.run_task(df, "U1 stroke", "area_core_mm2", log=lambda s: None, save_p1=lambda r: None)


def test_fit_task_tier_a_is_descriptive_only(cfg):
    df = groups_frame(15)
    r = FT.run_task(df, "U1 stroke", "area_core_mm2", log=lambda s: None, save_p1=lambda r: None)
    assert r["tier"] == "A" and r["final"] is None and r["family"] == "gamma"
    assert "tier A: descriptive, not an equation" in r["flags"]


def test_shuffle_seed_is_deterministic_and_distinct(cfg):
    a = chance_test.shuffle_seed("U1 tap", "area_core_mm2", 0)
    assert a == chance_test.shuffle_seed("U1 tap", "area_core_mm2", 0)
    assert a != chance_test.shuffle_seed("U1 tap", "area_core_mm2", 1)
    assert a != chance_test.shuffle_seed("U1 stroke", "area_core_mm2", 0)
    assert a[:2] == [cfg.cv.seed, cfg.chance_test.seed_tag]


def test_shuffle_index_out_of_range_and_tier_a_raise(cfg):
    df = groups_frame(25)
    with pytest.raises(ValueError, match="outside"):
        chance_test.run_shuffle(df, "U1 stroke", "area_core_mm2", 19)
    with pytest.raises(ValueError, match="tier A"):
        chance_test.run_shuffle(groups_frame(15), "U1 stroke", "area_core_mm2", 0)


def test_p_value_formula_and_completeness(cfg):
    nulls = [0.0] * 19
    r = chance_test.p_value(0.5, nulls)
    assert r["perm_p"] == pytest.approx(1 / 20) and r["perm_pass"] is True
    r = chance_test.p_value(0.0, nulls)
    assert r["perm_p"] == pytest.approx(20 / 20) and r["perm_pass"] is False
    with pytest.raises(ValueError, match="expected 19"):
        chance_test.p_value(0.5, nulls[:18])
