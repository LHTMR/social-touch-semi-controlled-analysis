"""Equivalence of the ported equation search with the sandbox code (2026-11-19 groups-of-5 run).

Run with: pytest -m equivalence tests/test_equation_search_equivalence.py
Needs the environment variable GROUPS5_REFERENCE_DIR = the sandbox run folder (holds tables/groups.csv,
tables/group_outcomes.csv, rf_fits_rank1/cache and rf_fits_rank1/cache_perm). When the marker is selected and the
variable is missing the tests FAIL (they never skip).

One neuron x contact type per tier, each fitted with the production configuration (configs/equation_search.yaml):
  tier A  ST16-03 stroke  core area           (descriptive only)
  tier B  ST18-04 stroke  foot area           (26 groups; log term; plus shuffle 00 of its chance test)
  tier C  ST14-02 stroke  mean core firing    (101 groups; sigmoid term)
Required: identical chosen shapes, pair term and shape-selection table; coefficients, scores and p-quantities within
RTOL (relative, with ATOL absolute floor). The achieved maximum deviation is printed.
BLAS must use one thread, as in the sandbox run (OMP_NUM_THREADS=1 etc. in the calling shell).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from analysis.equation_search import chance_test, settings
from analysis.equation_search import fit_task as FT
from analysis.equation_search.config import load_config

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml"
RTOL = 1e-9
ATOL = 1e-12
CASES = {
    "A": ("ST16-03 stroke", "area_core_mm2"),
    "B": ("ST18-04 stroke", "area_foot_mm2"),
    "C": ("ST14-02 stroke", "fix__mean_core_iff_hz__basic__own"),
}


def reference_dir() -> Path:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    p = Path(v)
    if not (p / "tables" / "groups.csv").exists():
        pytest.fail(f"{p} does not contain tables/groups.csv")
    return p


@pytest.fixture(scope="module")
def frame():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"{k} must be 1 (sandbox fits ran with one BLAS thread)"
    settings.activate(load_config(CONFIG_PATH))
    ref = reference_dir()
    return FT.load_all(ref / "tables" / "groups.csv", ref / "tables" / "group_outcomes.csv")


def stored(unit: str, outcome: str) -> dict:
    p = reference_dir() / "rf_fits_rank1" / "cache" / f"{unit.replace(' ', '_')}__{outcome}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def worst(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    if a.size == 0:
        return 0.0
    np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), ATOL)))


def compare_fit(new: dict, old: dict) -> float:
    dev = 0.0
    assert new["tier"] == old["tier"] and new["family"] == old["family"] == "gamma"
    assert new["n_used"] == old["n_used"] and new["cv_scheme"] == old["cv_scheme"]
    assert new["flags"] == old["flags"]
    dev = max(dev, worst(new["cv_null_mean_dev"], old["cv_null_mean_dev"]))
    for key in ("singles",):
        for a, b in zip(new[key], old[key]):
            for k in ("slope_per_sd", "lo", "hi", "intercept", "dev_r2_in_sample", "cv_r2", "pct_change_p5_to_p95"):
                dev = max(dev, worst(a[k], b[k]))
    if new["final"] is None:
        assert old["final"] is None and new["chosen_equation"] == old["chosen_equation"]
        return dev
    nf, of = new["final"], old["final"]
    assert [t[0] for t in nf["terms"]] == [t[0] for t in of["terms"]], "chosen shape per input differs"
    assert nf["pair"] is None if of["pair"] is None else (nf["pair"]["i"], nf["pair"]["j"], nf["pair"]["u"][0], nf["pair"]["w"][0]) == (
        of["pair"]["i"], of["pair"]["j"], of["pair"]["u"][0], of["pair"]["w"][0])
    assert nf["equation"] == of["equation"], "equation text differs"
    assert nf["names"] == of["names"]
    assert new["interaction_chosen"] == old["interaction_chosen"]
    dev = max(dev, worst(nf["estimate"], of["estimate"]))
    for k in ("cv_r2", "cv_mean_dev", "dev_r2_in_sample", "cv_r2_nested"):
        dev = max(dev, worst(nf[k], of[k]))
    assert len(new["tried"]) == len(old["tried"])
    for a, b in zip(new["tried"], old["tried"]):
        assert (a["step"], a["sweep"], a["input"], a["candidate"], a["chosen"], a["best"], a["eligible"]) == (
            b["step"], b["sweep"], b["input"], b["candidate"], b["chosen"], b["best"], b["eligible"])
        dev = max(dev, worst(a["mean_dev"], b["mean_dev"]))
    dev = max(dev, worst(new["nested"]["r2_equation"], old["nested"]["r2_equation"]))
    dev = max(dev, worst(new["nested"]["r2_linear"], old["nested"]["r2_linear"]))
    dev = max(dev, worst(new["nested"]["r2_gp_log"], old["nested"]["r2_gp_log"]))
    assert new["nested"]["selection_matches_all_data_pct"] == old["nested"]["selection_matches_all_data_pct"]
    dev = max(dev, worst(nf["boot_lo"], of["boot_lo"]))
    dev = max(dev, worst(nf["boot_hi"], of["boot_hi"]))
    assert nf["boot_ok"] == of["boot_ok"] and nf["boot_failed"] == of["boot_failed"]
    dev = max(dev, worst(new["gp"]["cv_r2"], old["gp"]["cv_r2"]))
    return dev


@pytest.mark.parametrize("tier", ["A", "B", "C"])
def test_fit_matches_stored_sandbox_fit(frame, tier, capsys):
    unit, outcome = CASES[tier]
    new = FT.run_task(frame, unit, outcome, log=lambda s: None, save_p1=lambda r: None)
    old = stored(unit, outcome)
    assert new["tier"] == tier
    dev = compare_fit(json.loads(json.dumps(new)), old)
    with capsys.disabled():
        print(f"\n[equivalence] tier {tier} {unit} | {outcome}: max relative deviation {dev:.3e} (tolerance {RTOL:.0e})")


def test_shuffle_matches_stored_chance_test(frame, capsys):
    unit, outcome = CASES["B"]
    k = 0
    new = chance_test.run_shuffle(frame, unit, outcome, k)
    p = reference_dir() / "rf_fits_rank1" / "cache_perm" / f"{unit.replace(' ', '_')}__{outcome}__{k:02d}.json"
    old = json.loads(p.read_text(encoding="utf-8"))
    assert new["shuffle_seed"] == old["shuffle_seed"] and new["repeats"] == old["repeats"] and new["n_used"] == old["n_used"]
    dev = worst(new["r2_nested_null"], old["r2_nested_null"])
    with capsys.disabled():
        print(f"\n[equivalence] shuffle {k} of {unit} | {outcome}: r2 {new['r2_nested_null']!r} vs {old['r2_nested_null']!r}, max relative deviation {dev:.3e}")
