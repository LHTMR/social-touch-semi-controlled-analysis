"""Chance test: the nested held-out R2 of the equation is compared with the same score computed on shuffled outcomes.

Per neuron x contact type x outcome of tier B or C: n_shuffles shuffles of the outcome among the unit's groups
(seeded; the seed is stored), each running the full nested pipeline exactly as the real fit (same outer folds,
inner CV, eligibility guard, one-SE rule, pair step); only the equation's nested R2 is scored.
p = (1 + number of shuffles with R2 >= real) / (n_shuffles + 1); the test passes when no shuffle reaches the real score.
Ported from the sandbox module rf_fits_rank1/code/perm.py and perm_aggregate.py.
"""
from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd

from analysis.equation_search import fit_task as FT
from analysis.equation_search import glm, settings
from analysis.equation_search import selection as SEL


def shuffle_seed(unit: str, outcome: str, k: int) -> list[int]:
    cfg = settings.active()
    return [cfg.cv.seed, cfg.chance_test.seed_tag, k, zlib.crc32(unit.encode()), zlib.crc32(outcome.encode())]


def run_shuffle(df: pd.DataFrame, unit: str, outcome: str, k: int) -> dict:
    """One shuffle k of one fit; returns the record the stage stores (one file per shuffle)."""
    cfg = settings.active()
    if not 0 <= k < cfg.chance_test.n_shuffles:
        raise ValueError(f"shuffle index {k} outside 0..{cfg.chance_test.n_shuffles - 1}")
    t = time.time()
    d = df[df.unit == unit]
    keep = d[outcome].notna().values
    y = d[outcome].values[keep].astype(float)
    X = np.column_stack([d[f.column].values[keep] for f in cfg.features])
    tier = FT.tier_of(len(y))
    if tier == "A":
        raise ValueError(f"{unit} | {outcome}: tier A fits are descriptive and have no chance test")
    family = glm.check_family(y)
    seed = shuffle_seed(unit, outcome, k)
    ys = np.random.default_rng(seed).permutation(y)
    repeats = SEL.nested_repeats(tier)
    r2 = SEL.nested_score(X, ys, family, cfg.cv.seed, None, repeats, True)["r2_equation"]
    return {"unit": unit, "outcome": outcome, "shuffle": k, "shuffle_seed": seed, "r2_nested_null": r2,
            "n_used": len(y), "repeats": repeats, "seconds": round(time.time() - t, 1)}


def p_value(real_r2: float, null_r2: list[float]) -> dict:
    """Permutation p and pass flag from the real nested R2 and every shuffle's R2 (all n_shuffles must be present)."""
    n = settings.active().chance_test.n_shuffles
    if len(null_r2) != n:
        raise ValueError(f"expected {n} shuffles, got {len(null_r2)}")
    ge = int(np.sum(np.array(null_r2) >= real_r2))
    return {"null_p95": float(np.quantile(null_r2, 0.95)), "perm_p": (1 + ge) / (n + 1), "perm_pass": ge == 0}
