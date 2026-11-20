"""Equivalence of the ported group maps and area-curve outlines with the 2026-11-19 sandbox run.

Run with: pytest -m equivalence tests/test_groups_maps_equivalence.py
Needs GROUPS5_REFERENCE_DIR = the sandbox run folder (holds tables/groups.csv, tables/group_outcomes.csv, maps/_cache, maps/_rows); the sandbox
module scratchpad_modules/rfb/methods/area_curve.py is read from the sibling folder of the run folder. When the marker is selected and the variable is
missing the tests FAIL (they never skip). The single-touch inputs come from configs/groups_maps.yaml.
Optional: GROUPS5_MAP_UNITS = comma list of units or 'all' (default: ST16-03 tap, ST18-01 tap, ST13-03 stroke); WORKERS (at most 6, default 6).

Per group the stored pickle is compared: valid mask and the three outline masks exactly, peaks exactly, map to rtol 1e-6 (both float32; the largest absolute
deviation is printed), zone areas exactly equal to the stored _rows areas. The stored maps were made under the legacy coverage rule (2 of 5), pinned in tests/legacy_coverage.py.
"""
from __future__ import annotations

import importlib.util
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import legacy_coverage
from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import map_stage as MS
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups.map_config import load_config

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "groups_maps.yaml"
DEFAULT_UNITS = ("ST16-03 tap", "ST18-01 tap", "ST13-03 stroke")
MAX_TEST_WORKERS = 6
RTOL = 1e-6


def reference_dir() -> Path:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    p = Path(v)
    for sub in ("tables/groups.csv", "tables/group_outcomes.csv", "maps/_cache", "maps/_rows"):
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


def worker_init(memoise: bool) -> None:
    idle_priority()
    legacy_coverage.install()   # these equivalence tests assert the 2026-11-19 numbers, which were made under the pinned legacy coverage rule
    MS.init_worker(memoise)


def selected_units(all_units: list[str]) -> list[str]:
    v = os.environ.get("GROUPS5_MAP_UNITS")
    if v is None:
        return list(DEFAULT_UNITS)
    if v.strip() == "all":
        return sorted(all_units)
    units = [u.strip() for u in v.split(",") if u.strip()]
    unknown = sorted(set(units) - set(all_units))
    if unknown:
        pytest.fail(f"GROUPS5_MAP_UNITS names unknown units {unknown}")
    return units


def workers() -> int:
    w = int(os.environ["WORKERS"]) if "WORKERS" in os.environ else MAX_TEST_WORKERS
    assert 1 <= w <= MAX_TEST_WORKERS
    return w


def stored(ref: Path, key: str) -> tuple[dict, dict]:
    with open(ref / "maps" / "_cache" / f"{key}.pkl", "rb") as f:
        o = pickle.load(f)
    with open(ref / "maps" / "_rows" / f"{key}.pkl", "rb") as f:
        row = pickle.load(f)
    return o, row


def load_tables(ref: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(ref / "tables" / "groups.csv", dtype=str, keep_default_na=False)
    go = pd.read_csv(ref / "tables" / "group_outcomes.csv", dtype=str, keep_default_na=False)
    if not (g.unit.tolist() == go.unit.tolist() and g.group_id.tolist() == go.group_id.tolist()):
        pytest.fail("groups.csv and group_outcomes.csv differ in unit / group order")
    return g, go


def compare_group(rec: MS.GroupRecord, o: dict, row: dict) -> float:
    """Raises AssertionError on any difference; returns the largest absolute deviation of the map."""
    where = f"{rec.unit} group {rec.group_id}"
    assert rec.n == 5 and rec.n == o["n"] , where
    assert np.array_equal(OL.unpack_mask(rec.valid), GM_unpack(o["valid"])), f"{where}: valid mask differs"
    st = o["results"]["area_curve"]
    assert st["status"] == "ok", where
    for L in OL.LEVELS:
        assert np.array_equal(OL.unpack_mask(rec.masks[L]), GM_unpack(st["masks"][L])), f"{where}: {L} mask differs"
    assert [list(p) for p in rec.peaks] == [list(p) for p in st["peaks"]], f"{where}: peaks differ"
    a, b = rec.z, o["map"]
    assert a.dtype == b.dtype == np.float32 and a.shape == b.shape, where
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{where}: NaN pattern differs"
    assert np.allclose(a, b, rtol=RTOL, atol=0.0, equal_nan=True), f"{where}: map differs"
    for L in OL.LEVELS:
        assert rec.area_mm2[L] == row[f"area_{L}_mm2"], f"{where}: {L} area {rec.area_mm2[L]!r} != stored {row[f'area_{L}_mm2']!r}"
    assert row["status"] == "ok" and row["status_area_curve"] == "ok", where
    return float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def GM_unpack(p):
    bits, shp = p
    return np.unpackbits(bits, count=int(np.prod(shp))).reshape(shp).astype(bool)


def test_group_maps_reproduce_stored_maps():
    ref = reference_dir()
    cfg = load_config(CONFIG_PATH)
    g, go = load_tables(ref)
    units = selected_units(sorted(g.unit.unique()))
    assert "ST16-03 tap" in units or os.environ.get("GROUPS5_MAP_UNITS") is not None
    sub = g[g.unit.isin(units)].reset_index(drop=True)
    keys = go[go.unit.isin(units)].group_key.tolist()
    recs = MS.build_group_maps(cfg, sub, workers(), initializer=worker_init)
    assert len(recs) == len(sub) == len(keys)
    max_dev, n_exact = 0.0, 0
    for rec, key in zip(recs, keys):
        o, row = stored(ref, key)
        d = compare_group(rec, o, row)
        max_dev = max(max_dev, d)
        n_exact += d == 0.0
    print(f"units {len(units)} {units}: groups compared {len(recs)}, maps bit-identical {n_exact}, largest |map deviation| {max_dev!r}")


def test_unpatched_process_reproduces_stored_maps(monkeypatch):
    """First groups of the default units computed in this process, where matplotlib is NOT patched (the memoisation is installed only in pool workers)."""
    monkeypatch.setattr(GM, "build_group_map", legacy_coverage.legacy_group_map)   # the stored maps were made under the pinned legacy coverage rule
    ref = reference_dir()
    cfg = load_config(CONFIG_PATH)
    g, go = load_tables(ref)
    n = 0
    for u in DEFAULT_UNITS:
        idx = g.index[g.unit == u][:2]
        for i in idx:
            r = g.loc[i]
            rec = MS.compute_group((cfg, r.unit, int(r.group_id), r.touches))
            o, row = stored(ref, go.loc[i, "group_key"])
            assert compare_group(rec, o, row) == 0.0
            n += 1
    assert n == 2 * len(DEFAULT_UNITS)


def sandbox_area_curve():
    p = reference_dir().parent / "scratchpad_modules" / "rfb" / "methods" / "area_curve.py"
    if not p.is_file():
        pytest.fail(f"{p} does not exist")
    spec = importlib.util.spec_from_file_location("sandbox_rfb_area_curve", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repo_area_curve_is_bit_identical_to_sandbox_area_curve_on_stored_maps():
    """Repo compute_area_curve vs sandbox rfb/methods/area_curve.py compute on the stored maps: exact masks, peaks and levels, and the stored masks."""
    ref = reference_dir()
    cfg = load_config(CONFIG_PATH)
    g, go = load_tables(ref)
    units = selected_units(sorted(g.unit.unique()))
    sbx = sandbox_area_curve()
    n_cmp = n_stored = 0
    for i in go.index[go.unit.isin(units)]:
        r = go.loc[i]
        o, _ = stored(ref, r.group_key)
        session = GM.load_session(cfg.results_dir_of(r.neuron), r.neuron, r.contact)
        z = o["map"].astype(float)
        res = OL.area_curve_outline(z, (float(session["cell_mm"][0]), float(session["cell_mm"][1])), cfg.area_curve)
        st = o["results"]["area_curve"]
        for L in OL.LEVELS:
            assert np.array_equal(res.masks[L], GM_unpack(st["masks"][L])), f"{r.unit} group {r.group_id}: repo {L} mask differs from the stored mask"
        n_stored += 1
        if i % 3 == 0:   # the sandbox function on every third map of the selected units
            out = sbx.compute(dict(map=z, valid_mask=np.isfinite(z), cell_mm=session["cell_mm"]), False)
            for L in OL.LEVELS:
                assert np.array_equal(res.masks[L], out["masks"][L]), f"{r.unit} group {r.group_id}: repo {L} mask differs from the sandbox function"
            assert [tuple(p) for p in res.peaks] == [tuple(p) for p in out["peaks"]]
            assert res.levels == out["levels"]
            n_cmp += 1
    print(f"area-curve parity: repo vs stored masks {n_stored} maps, repo vs sandbox function {n_cmp} maps, all masks, peaks and levels identical")
    assert n_stored > 0 and n_cmp > 0
