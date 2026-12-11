"""Equivalence of the ported equation search with the sandbox code (2026-11-19 groups-of-5 run).

Run with: pytest -m equivalence tests/test_equation_search_equivalence.py (run the process at Idle priority:
the all-fits tests start 6 worker processes).
Needs the environment variable GROUPS5_REFERENCE_DIR = the sandbox run folder (holds tables/groups.csv,
tables/group_outcomes.csv, rf_fits_rank1/cache and rf_fits_rank1/cache_perm). When the marker is selected and the
variable is missing the tests FAIL (they never skip).

Single fits, each compared on EVERY stored key (compare_all_keys; only the wall-clock keys are checked for presence):
  tier A  ST16-03 stroke  core area           (descriptive only)
  tier B  ST18-04 stroke  foot area           (26 groups; log term; plus shuffle 00 of its chance test)
  tier C  ST14-02 stroke  mean core firing    (101 groups; sigmoid term)
  depth-area block   ST13-01 stroke core area (tier B; stored key 'da_block', no 'shares')
  variance shares    ST16-02 stroke core area (tier C; stored keys 'da_block' and 'shares')
All stored fits: test_all_stored_fits_* refit every one of the 154 stored fits (6 worker processes), check the
top-level key set of each and then every value. Tolerance: relative 1e-9 (absolute floor 1e-12).
BLAS must use one thread, as in the sandbox run (OMP_NUM_THREADS=1 etc. in the calling process).
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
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
TIMING_KEYS = {"seconds", "stage_seconds"}   # wall-clock of the sandbox run: checked for presence, not value
ALL_FITS_WORKERS = 6
N_STORED_FITS = 154
# name: (unit, outcome, tier, stored key 'da_block' present, stored key 'shares' present)
CASES = {
    "A": ("ST16-03 stroke", "area_core_mm2", "A", False, False),
    "B": ("ST18-04 stroke", "area_foot_mm2", "B", True, False),
    "C": ("ST14-02 stroke", "fix__mean_core_iff_hz__basic__own", "C", False, True),
    "da_block": ("ST13-01 stroke", "area_core_mm2", "B", True, False),
    "shares": ("ST16-02 stroke", "area_core_mm2", "C", True, True),
}


def reference_dir() -> Path:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    p = Path(v)
    if not (p / "tables" / "groups.csv").exists():
        pytest.fail(f"{p} does not contain tables/groups.csv")
    return p


def check_blas_threads() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"{k} must be 1 (sandbox fits ran with one BLAS thread)"


@pytest.fixture(scope="module")
def frame():
    check_blas_threads()
    settings.activate(load_config(CONFIG_PATH))
    ref = reference_dir()
    return FT.load_all(ref / "tables" / "groups.csv", ref / "tables" / "group_outcomes.csv")


def stored(unit: str, outcome: str) -> dict:
    p = reference_dir() / "rf_fits_rank1" / "cache" / f"{unit.replace(' ', '_')}__{outcome}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def stored_fit_keys() -> list[tuple[str, str]]:
    keys = []
    for p in sorted((reference_dir() / "rf_fits_rank1" / "cache").glob("*.json")):
        if p.name.endswith(".p1.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        keys.append((d["unit"], d["outcome"]))
    if len(keys) != N_STORED_FITS or len(set(keys)) != N_STORED_FITS:
        raise AssertionError(f"expected {N_STORED_FITS} distinct stored fits, found {len(keys)} ({len(set(keys))} distinct)")
    return keys


def worst(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    if a.size == 0:
        return 0.0
    np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), ATOL)))


def compare_all_keys(new, old) -> tuple[float, list[str]]:
    """Walks every key of the stored fit. Returns (max relative deviation over numbers, list of problems).
    A problem is a missing or extra key, a length or type difference, a text or flag difference, a NaN that is not
    NaN in both, or a number deviating by more than RTOL relative to max(|stored|, ATOL)."""
    problems: list[str] = []
    dev = 0.0

    def walk(a, b, path: str) -> None:
        nonlocal dev
        if isinstance(b, dict):
            if not isinstance(a, dict):
                problems.append(f"{path}: dict expected, got {type(a).__name__}")
                return
            if set(a) != set(b):
                problems.append(f"{path}: keys differ, only new {sorted(set(a) - set(b))}, only stored {sorted(set(b) - set(a))}")
            for k in sorted(set(a) & set(b)):
                if k not in TIMING_KEYS:
                    walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                problems.append(f"{path}: list of length {len(b)} expected")
                return
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif b is None or isinstance(b, (str, bool)):
            if a != b:
                problems.append(f"{path}: {a!r} != stored {b!r}")
        else:
            if isinstance(a, bool) or not isinstance(a, (int, float)):
                problems.append(f"{path}: number expected, got {a!r}")
                return
            x, y = float(a), float(b)
            if math.isnan(x) or math.isnan(y):
                if not (math.isnan(x) and math.isnan(y)):
                    problems.append(f"{path}: {x!r} vs stored {y!r}")
                return
            d = abs(x - y) / max(abs(y), ATOL)
            dev = max(dev, d)
            if d > RTOL:
                problems.append(f"{path}: {x!r} vs stored {y!r} (relative {d:.3e})")

    walk(new, old, "")
    return dev, problems


def check_presence(new: dict, old: dict, da: bool, shares: bool) -> None:
    assert ("da_block" in old) == da and ("da_block" in new) == da, "depth-area block presence differs"
    assert ("shares" in old) == shares and ("shares" in new) == shares, "variance shares presence differs"


@pytest.mark.parametrize("case", list(CASES))
def test_fit_matches_stored_sandbox_fit(frame, case, capsys):
    unit, outcome, tier, da, shares = CASES[case]
    new = json.loads(json.dumps(FT.run_task(frame, unit, outcome, log=lambda s: None, save_p1=lambda r: None)))
    old = stored(unit, outcome)
    assert new["tier"] == tier == old["tier"]
    check_presence(new, old, da, shares)
    dev, problems = compare_all_keys(new, old)
    assert not problems, "\n".join(problems[:30])
    with capsys.disabled():
        print(f"\n[equivalence] {case}: tier {tier} {unit} | {outcome}: {len(old)} keys, max relative deviation {dev:.3e} (tolerance {RTOL:.0e})")


def test_shuffle_matches_stored_chance_test(frame, capsys):
    unit, outcome = CASES["B"][:2]
    k = 0
    new = chance_test.run_shuffle(frame, unit, outcome, k)
    p = reference_dir() / "rf_fits_rank1" / "cache_perm" / f"{unit.replace(' ', '_')}__{outcome}__{k:02d}.json"
    old = json.loads(p.read_text(encoding="utf-8"))
    assert new["shuffle_seed"] == old["shuffle_seed"] and new["repeats"] == old["repeats"] and new["n_used"] == old["n_used"]
    dev = worst(new["r2_nested_null"], old["r2_nested_null"])
    with capsys.disabled():
        print(f"\n[equivalence] shuffle {k} of {unit} | {outcome}: r2 {new['r2_nested_null']!r} vs {old['r2_nested_null']!r}, max relative deviation {dev:.3e}")


# ------------------------------------------------------------------ all 154 stored fits
def _set_idle_priority() -> None:
    if sys.platform != "win32":
        raise RuntimeError("the worker priority is set with the Windows API only")
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00000040):   # IDLE_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())


_WORKER_FRAME = None


def _worker_init(groups_csv: str, outcomes_csv: str) -> None:
    global _WORKER_FRAME
    _set_idle_priority()
    check_blas_threads()
    settings.activate(load_config(CONFIG_PATH))
    _WORKER_FRAME = FT.load_all(Path(groups_csv), Path(outcomes_csv))


def _worker_fit(key: tuple[str, str]):
    unit, outcome = key
    new = FT.run_task(_WORKER_FRAME, unit, outcome, log=lambda s: None, save_p1=lambda r: None)
    return key, json.loads(json.dumps(new))


@pytest.fixture(scope="module")
def all_fits():
    check_blas_threads()
    ref = reference_dir()
    keys = stored_fit_keys()
    with ProcessPoolExecutor(
        max_workers=ALL_FITS_WORKERS,
        initializer=_worker_init,
        initargs=(str(ref / "tables" / "groups.csv"), str(ref / "tables" / "group_outcomes.csv")),
    ) as pool:
        refits = dict(pool.map(_worker_fit, keys))
    return {k: (refits[k], stored(*k)) for k in keys}


def test_all_stored_fits_have_the_stored_top_level_keys(all_fits, capsys):
    bad = {k: sorted(set(new) ^ set(old)) for k, (new, old) in all_fits.items() if set(new) != set(old)}
    with capsys.disabled():
        print(f"\n[equivalence] top-level key sets equal for {len(all_fits) - len(bad)} of {len(all_fits)} stored fits")
    assert not bad, bad


def test_all_stored_fits_match_every_value(all_fits, capsys):
    failures, n_equal, worst_dev, worst_key = {}, 0, 0.0, None
    for k, (new, old) in all_fits.items():
        dev, problems = compare_all_keys(new, old)
        if problems:
            failures[k] = problems[:5]
        else:
            n_equal += 1
        if dev > worst_dev:
            worst_dev, worst_key = dev, k
    with capsys.disabled():
        where = f"at {worst_key}" if worst_key is not None else "(no value deviates)"
        print(f"\n[equivalence] all stored fits: {n_equal} of {len(all_fits)} match every key within {RTOL:.0e}; "
              f"max relative deviation {worst_dev:.3e} {where}")
    assert not failures, failures
