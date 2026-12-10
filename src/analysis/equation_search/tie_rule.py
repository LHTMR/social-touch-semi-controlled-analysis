"""The tie rule: among candidates whose held-out miss is within a corrected one-standard-error
margin of the best, the simplest wins (fewest fitted numbers; then lower mean miss; then the
first in the candidate list).
Ported from the sandbox package eqsearch (tie_rule.py). Margin: Nadeau-Bengio correction of the variance of a mean over repeated
splits, se = sqrt((1/J + n_test/n_train) * var(difference per split)), with J the number of
splits and n_test/n_train = 1/(parts - 1). Variance uses n - 1 (R: var).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np



def correction_factor(n_splits: int, parts: int) -> float:
    return 1.0 / n_splits + 1.0 / (parts - 1)


def _var(d: np.ndarray) -> float:
    if d.shape[0] < 2:
        raise ValueError("a variance needs at least two splits")
    return float(np.var(d, ddof=1))


@dataclass(frozen=True)
class MarginRow:
    candidate: str
    mean_miss: float
    diff_to_best: float
    margin: float
    within: bool
    numbers: int


@dataclass(frozen=True)
class PickResult:
    """Outcome of the tie rule."""

    best: str
    chosen: str
    table: tuple[MarginRow, ...]
    errors: Mapping[str, np.ndarray]   # candidate -> held-out miss on every split (the selection record)


def pick_simplest_within_margin(errors: Mapping[str, np.ndarray], numbers: Mapping[str, int], factor: float,
                                relative_tolerance: float) -> PickResult:
    """errors: candidate -> one miss per split; numbers: candidate -> fitted numbers.
    Candidate order (insertion order of `errors`) is the tie-break of last resort."""
    names = list(errors)
    if list(numbers) != names:
        raise ValueError("candidates and fitted numbers do not match")
    for name in names:
        if np.isnan(errors[name]).any():
            raise ValueError(f"candidate {name} has a missing held-out miss")
    mean_miss = {name: float(np.mean(errors[name])) for name in names}
    best = min(names, key=lambda name: mean_miss[name])   # first minimum, as which.min
    rows = []
    for name in names:
        d = errors[name] - errors[best]
        margin = float(np.sqrt(factor * _var(d)))
        within = bool(np.mean(d) <= margin + relative_tolerance * abs(mean_miss[best]))
        rows.append(MarginRow(candidate=name, mean_miss=mean_miss[name], diff_to_best=float(np.mean(d)),
                              margin=margin, within=within, numbers=int(numbers[name])))
    kept = [r for r in rows if r.within]
    # stable sort: fewest numbers, then lower mean miss, then candidate order
    kept.sort(key=lambda r: (r.numbers, r.mean_miss))
    return PickResult(best=best, chosen=kept[0].candidate, table=tuple(rows),
                      errors={name: np.asarray(errors[name], dtype=np.float64).copy() for name in names})
