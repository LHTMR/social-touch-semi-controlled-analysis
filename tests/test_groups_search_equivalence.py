"""Equivalence of the ported group search with the 2026-11-19 sandbox run.

Run with: pytest -m equivalence tests/test_groups_search_equivalence.py
Needs GROUPS5_REFERENCE_DIR = the sandbox run folder (holds tables/groups.csv). When the marker is selected and the variable is missing
the tests FAIL (they never skip). Every one of the 22 neuron x contact type units is searched from the frozen input tables with the production
configuration (configs/groups_search.yaml, 50,000 steps) and its groups must equal the stored groups row for row: same groups in the same order,
same single touches in the same order. WORKERS (environment, optional, at most 6) sets the pool size; the pool runs at Idle priority.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from analysis.receptive_field_mapping.groups import config as C
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups import search_stage as SS

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "legacy" / "groups_search_2026-11-19.yaml"
MAX_TEST_WORKERS = 6


def reference_groups() -> pd.DataFrame:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    p = Path(v) / "tables" / "groups.csv"
    if not p.is_file():
        pytest.fail(f"{p} does not exist")
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def idle_priority() -> None:
    import ctypes
    import sys
    if sys.platform != "win32":
        raise RuntimeError("Idle priority is only implemented for Windows")
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not k.SetPriorityClass(k.GetCurrentProcess(), 0x40):
        raise OSError("could not set Idle priority")


def test_all_units_reproduce_stored_groups():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"{k} must be 1"
    workers = int(os.environ["WORKERS"]) if "WORKERS" in os.environ else MAX_TEST_WORKERS
    assert 1 <= workers <= MAX_TEST_WORKERS
    cfg = C.load_config(CONFIG_PATH)
    ref = reference_groups()
    units = list(FI.unit_tables(cfg))
    assert sorted(ref.unit.unique()) == sorted(units) and len(units) == 22
    got = SS.search_units(cfg, units, workers, initializer=idle_priority)
    identical = 0
    for u in units:
        a = got[got.unit == u].reset_index(drop=True)
        b = ref[ref.unit == u].reset_index(drop=True)
        assert len(a) == len(b), f"{u}: {len(a)} groups, stored {len(b)}"
        for col in ("group_id", "row_indices", "touch_ids", "touches"):
            assert a[col].astype(str).tolist() == b[col].tolist(), f"{u}: column {col} differs"
        identical += 1
    print(f"units compared {len(units)}, identical {identical}, groups {len(got)}")
    assert identical == 22 and len(got) == len(ref)
