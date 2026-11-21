"""Equivalence of the ported group outcomes with the 2026-11-19 sandbox run (tables/group_outcomes.csv, footseed_groups.csv, missing_zone_values_footseed.csv).

Run with: pytest -m equivalence tests/test_groups_outcomes_equivalence.py
Needs GROUPS5_REFERENCE_DIR = the sandbox run folder (tables/, maps/_cache of the group maps). The unit outlines come from the ported global RF stage
(configs/global_rf.yaml), the single-touch maps and tables from configs/group_outcomes.yaml. When the marker is selected and the variable is missing the
tests FAIL (they never skip). Optional: WORKERS (at most 6, default 6).

  test_outcomes_from_stored_group_maps_reproduce_all_groups: ALL 1365 groups, group maps read from the stored sandbox pickles (their equality with the repo
      maps is proven in test_groups_maps_equivalence.py), unit outlines from the ported global RF stage.
  test_outcomes_from_repo_group_maps_reproduce_smoke_units: ST16-03 tap (no small-contact outline: legacy unrestricted start, tests/legacy_unrestricted_start.py), ST18-01 tap (reprocessed scan) and ST13-03 stroke with
      the group maps built by the repo as well.
Compared: statuses and counts exactly, floats to relative 1e-9 (largest deviation printed), outline info (changed, moved, areas) as well.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import legacy_coverage
import legacy_unrestricted_start
from analysis.receptive_field_mapping.global_rf import stage as GST
from analysis.receptive_field_mapping.global_rf.config import load_config as load_global
from analysis.receptive_field_mapping.groups import map_stage as MS
from analysis.receptive_field_mapping.groups import outcome_stage as OS
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups.outcome_config import load_config
from legacy_frozen_inputs import frozen_outcomes

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "group_outcomes.yaml"
SMOKE_UNITS = ("ST16-03 tap", "ST18-01 tap", "ST13-03 stroke")
MAX_TEST_WORKERS = 6
RTOL = 1e-9
NUMERIC = ["mean_velocity_mm_s", "mean_depth_mm", "geomean_area_mm2", "area_core_mm2", "area_mid_mm2", "area_foot_mm2", "own__max_iff_raw_hz",
           "fix__mean_core_iff_hz__basic__own", "fix__mean_ring_mid_iff_hz__basic__own", "fix__mean_ring_foot_iff_hz__basic__own"]
COUNTS = ["n_finite__own__max_iff_raw_hz", "n_finite__fix__mean_core_iff_hz__basic__own", "n_finite__fix__mean_ring_mid_iff_hz__basic__own",
          "n_finite__fix__mean_ring_foot_iff_hz__basic__own"]
EXACT = ["unit", "neuron", "contact", "group_id", "touch_ids", "row_indices", "touches", "map_status", "footseed_status"]


def reference_dir() -> Path:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    p = Path(v)
    for sub in ("tables/groups.csv", "tables/group_outcomes.csv", "tables/footseed_groups.csv", "tables/missing_zone_values_footseed.csv", "maps/_cache"):
        if not (p / sub).exists():
            pytest.fail(f"{p / sub} does not exist")
    return p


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


def map_worker_init(memoise: bool) -> None:
    idle_priority()
    legacy_coverage.install()   # these equivalence tests assert the 2026-11-19 numbers, which were made under the pinned legacy coverage rule
    MS.init_worker(memoise)


def outcome_worker_init() -> None:
    idle_priority()
    legacy_coverage.install()             # pinned 2026-11-19 inputs (float32 single-touch basic maps), the zone firings were made on them
    legacy_unrestricted_start.install()   # 2026-11-19: ST16-03 tap (no small-contact outline) was grown from an unrestricted start; production blanks it (phase 6b)


def workers() -> int:
    w = int(os.environ["WORKERS"]) if "WORKERS" in os.environ else MAX_TEST_WORKERS
    assert 1 <= w <= MAX_TEST_WORKERS
    return w


@pytest.fixture(scope="module")
def cfg():
    return frozen_outcomes(load_config(CONFIG_PATH))


_RFS: dict = {}


def rfs_for(cfg, units: list[str]) -> dict:
    """Global small / large outlines of the units, built by the ported stage (each unit once per test session)."""
    need = [u for u in units if u not in _RFS]
    if need:
        _RFS.update(zip(need, GST.build_unit_rfs(cfg.global_rf, need, workers(), initializer=map_worker_init)))
    return {u: _RFS[u] for u in units}


def stored_tables(ref: Path):
    text = {"touch_ids": str, "row_indices": str, "touches": str}
    g = pd.read_csv(ref / "tables" / "groups.csv", dtype=text)
    go = pd.read_csv(ref / "tables" / "group_outcomes.csv", dtype=text)
    fg = pd.read_csv(ref / "tables" / "footseed_groups.csv")
    mz = pd.read_csv(ref / "tables" / "missing_zone_values_footseed.csv")
    return g, go, fg, mz


def record_from_stored(ref: Path, unit: str, group_id: int, key: str) -> MS.GroupRecord:
    with open(ref / "maps" / "_cache" / f"{key}.pkl", "rb") as f:
        o = pickle.load(f)
    with open(ref / "maps" / "_rows" / f"{key}.pkl", "rb") as f:
        row = pickle.load(f)
    return MS.GroupRecord(unit=unit, group_id=group_id, key=key, n=5, z=o["map"], valid=o["valid"], masks={}, peaks=(),
                          area_mm2={}, vertex_count=np.zeros(0, np.int64), map_status=row["status"])


def compare(out: pd.DataFrame, inf: pd.DataFrame, go: pd.DataFrame, fg: pd.DataFrame, mz: pd.DataFrame) -> dict:
    assert out[["unit", "group_id"]].values.tolist() == go[["unit", "group_id"]].values.tolist()
    for c in EXACT:
        assert out[c].tolist() == go[c].tolist(), f"column {c} differs"
    for c in COUNTS:
        assert out[c].tolist() == go[c].tolist(), f"column {c} differs"
    worst = 0.0
    for c in NUMERIC:
        a, b = out[c].to_numpy(float), go[c].to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{c}: blank pattern differs"
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], rtol=RTOL, atol=0.0), f"{c}: values differ, worst relative {np.max(np.abs(a[ok] - b[ok]) / np.abs(b[ok]))}"
        if ok.any():
            worst = max(worst, float(np.max(np.abs(a[ok] - b[ok]) / np.where(b[ok] == 0, 1, np.abs(b[ok])))))
    assert inf[["unit", "group_id"]].values.tolist() == fg[["unit", "group_id"]].values.tolist()
    assert inf.status.tolist() == fg.status.tolist()
    # same message; the sandbox reports the class ValueError, the repo's area-curve raises its subclass AreaCurveUnavailable
    assert [r.split(": ", 1)[-1] for r in inf.reason.fillna("")] == [r.split(": ", 1)[-1] for r in fg.reason.fillna("")]
    assert all(m.startswith(("AreaCurveUnavailable: ", "ValueError: ")) for m in inf.reason.fillna("x: ") if m != "")
    assert inf.outline_changed.tolist() == fg.outline_changed.tolist() and inf.seed_moved.tolist() == fg.seed_moved.tolist()
    for c in ("move_mm", "area_core_new", "area_mid_new", "area_foot_new"):
        a, b = inf[c].to_numpy(float), fg[c].to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], rtol=RTOL, atol=1e-12), c
    mine = OS.missing_zone_values(out)
    assert mine[["unit", "group_id"]].values.tolist() == mz[["unit", "group_id"]].values.tolist(), "missing-zone group list differs"
    for c in [c for c in mz.columns if c.startswith("missing__")]:
        assert mine[c].tolist() == mz[c].tolist(), c
    return dict(groups=len(out), statuses=OS.outcome_status_counts(inf), missing_zone_rows=len(mine), worst_relative_deviation=worst)


def test_outcomes_from_stored_group_maps_reproduce_all_groups(cfg):
    ref = reference_dir()
    g, go, fg, mz = stored_tables(ref)
    unit_rfs = rfs_for(cfg, sorted(g.unit.unique()))
    assert len(g) == len(go) == 1365
    recs = {(r.unit, int(r.group_id)): record_from_stored(ref, r.unit, int(r.group_id), r.group_key) for r in go.itertuples()}
    out, inf = OS.build_group_outcomes(cfg, g, recs, unit_rfs, workers(), initializer=outcome_worker_init)
    # the sandbox keys name its own cache files: only the declared rule column and the key differ in meaning
    assert set(out.start_rule) == {OS.START_SMALL_FOOT, OS.START_NONE}
    assert out[out.start_rule == OS.START_NONE].unit.unique().tolist() == ["ST16-03 tap"]
    res = compare(out, inf, go, fg, mz)
    print(f"all groups: {res}")
    assert res["groups"] == 1365


def test_outcomes_from_repo_group_maps_reproduce_smoke_units(cfg):
    ref = reference_dir()
    g, go, fg, mz = stored_tables(ref)
    unit_rfs = rfs_for(cfg, list(SMOKE_UNITS))
    sel = g.unit.isin(SMOKE_UNITS)
    gs, gos = g[sel].reset_index(drop=True), go[sel].reset_index(drop=True)
    fgs = fg[fg.unit.isin(SMOKE_UNITS)].reset_index(drop=True)
    mzs = mz[mz.unit.isin(SMOKE_UNITS)].reset_index(drop=True)
    maps = MS.build_group_maps(cfg.global_rf.maps, gs, workers(), initializer=map_worker_init)
    recs = {(r.unit, r.group_id): r for r in maps}
    out, inf = OS.build_group_outcomes(cfg, gs, recs, unit_rfs, workers(), initializer=outcome_worker_init)
    res = compare(out, inf, gos, fgs, mzs)
    assert out.group_key.is_unique and not (out.group_key == gos.group_key).any()    # repo keys, not the sandbox cache names
    print(f"smoke units {SMOKE_UNITS}: {res}")
