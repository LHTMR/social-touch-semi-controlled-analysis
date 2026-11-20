"""Worker cap and priority limits of the heavy stages (analysis.pipeline.compute_limits)."""
from __future__ import annotations

import os
import sys

import pytest

from analysis.pipeline import compute_limits as CL


def test_the_cap_is_a_config_value_without_a_built_in_ceiling():
    assert not hasattr(CL, "HARD_MAX_WORKERS")
    assert CL.ComputeLimits(max_workers=16, idle_priority=False).check_workers(16) == 16
    with pytest.raises(ValueError, match="limit is 16"):
        CL.ComputeLimits(max_workers=16, idle_priority=False).check_workers(17)


@pytest.mark.parametrize("value", [0, -1, True, 2.5, "6", None])
def test_max_workers_that_is_not_a_positive_integer_raises(value):
    with pytest.raises(ValueError, match="max_workers"):
        CL.ComputeLimits(max_workers=value, idle_priority=False)


def test_idle_priority_must_be_a_bool():
    with pytest.raises(ValueError, match="idle_priority"):
        CL.ComputeLimits(max_workers=6, idle_priority="yes")


def test_more_workers_than_the_cap_raises_and_is_not_clamped():
    lim = CL.ComputeLimits(max_workers=6, idle_priority=False)
    assert lim.check_workers(6) == 6
    with pytest.raises(ValueError, match="limit is 6"):
        lim.check_workers(7)
    for bad in (0, -2, True, 1.5, None):
        with pytest.raises(ValueError):
            lim.check_workers(bad)


def test_idle_priority_required_on_a_non_windows_platform_raises(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(OSError, match="Windows only"):
        CL.ComputeLimits(max_workers=6, idle_priority=True)
    CL.ComputeLimits(max_workers=6, idle_priority=False)   # not required: allowed
    with pytest.raises(OSError, match="Windows only"):
        CL.apply_idle_priority()


def test_limits_block_has_exactly_two_keys():
    assert CL.limits_from_mapping({"max_workers": 4, "idle_priority": False}) == CL.ComputeLimits(4, False)
    for bad in ({"max_workers": 4}, {"max_workers": 4, "idle_priority": False, "extra": 1}, [], None):
        with pytest.raises(ValueError):
            CL.limits_from_mapping(bad)


def test_blas_threads_are_set_to_one(monkeypatch):
    for v in CL.BLAS_VARIABLES:
        monkeypatch.setenv(v, "8")
    CL.set_blas_single_thread()
    assert all(os.environ[v] == "1" for v in CL.BLAS_VARIABLES)


def test_prepare_parent_checks_the_count_and_sets_blas(monkeypatch):
    lim = CL.ComputeLimits(max_workers=3, idle_priority=False)
    for v in CL.BLAS_VARIABLES:
        monkeypatch.setenv(v, "8")
    assert CL.prepare_parent(lim, 3) == 3
    assert os.environ["OMP_NUM_THREADS"] == "1"
    with pytest.raises(ValueError):
        CL.prepare_parent(lim, 4)
