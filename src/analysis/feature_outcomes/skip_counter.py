"""Count the grid points of the equation search that are skipped because their GLM cannot be fitted.

analysis.equation_search.terms.grid_fit_term catches RuntimeError / LinAlgError of one grid point and goes on with the next one (it raises when no point works).
That skip must never be silent: this module wraps terms.fit_fixed and counts every failure that is raised to grid_fit_term. The count goes into the output file
of every fit and shuffle, and verify.json compares it with the declared list (configs/feature_outcomes.yaml expected.skipped_grid_points).

The wrapper re-raises unchanged, so the numerics are untouched. A native counter inside terms.grid_fit_term would make this module unnecessary; the
equation_search package is owned by another change, so the counter lives here (see the port report).
"""
from __future__ import annotations

import inspect
import sys

import numpy as np

from analysis.equation_search import terms as T

CALLER = "grid_fit_term"
_state = {"count": 0, "installed": False, "original": None}


def _check_target() -> None:
    src = inspect.getsource(T.grid_fit_term)
    if "fit_fixed(" not in src or "continue" not in src or "except (RuntimeError, np.linalg.LinAlgError)" not in src:
        raise RuntimeError("terms.grid_fit_term no longer has the skip structure the counter was written for; update skip_counter.py")


def install() -> None:
    """Wrap terms.fit_fixed once per process."""
    if _state["installed"]:
        return
    _check_target()
    original = T.fit_fixed
    _state["original"] = original

    def counting_fit_fixed(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except (RuntimeError, np.linalg.LinAlgError):
            if sys._getframe(1).f_code.co_name == CALLER:
                _state["count"] += 1
            raise

    T.fit_fixed = counting_fit_fixed
    _state["installed"] = True


def uninstall() -> None:
    if _state["installed"]:
        T.fit_fixed = _state["original"]
        _state["installed"] = False


def reset() -> None:
    _state["count"] = 0


def count() -> int:
    if not _state["installed"]:
        raise RuntimeError("skip counter is not installed")
    return int(_state["count"])
