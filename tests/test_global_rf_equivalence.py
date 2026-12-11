"""Equivalence of the ported small / large contact outlines with the cached outlines of the 2026-11-19 run.

Run with: pytest -m equivalence tests/test_global_rf_equivalence.py
Needs GROUPS5_TOUCHLEVEL_CACHE_DIR = the sandbox folder whole_rf_comparison_2026-11-13/touch_level_rfs/cache (unit_<neuron>.pkl and seeded_<neuron>.pkl).
When the marker is selected and the variable is missing the tests FAIL (they never skip). The single-touch inputs come from configs/global_rf.yaml.
Optional: GROUPS5_GLOBAL_UNITS = comma list of units or 'all' (default all 22); WORKERS (at most 6, default 6).

Compared per unit: status ('ok' <-> ok, 'n/a' / no-outline text <-> no_outline), single-touch indices of both halves, the three outline masks (exact),
the start cell (exact), the large-half start centre (1e-9), the small map (float32 rtol 1e-6, the sandbox stored float32), the grid axes and cell size.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

import legacy_coverage
from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.global_rf import stage as ST
from analysis.receptive_field_mapping.global_rf.config import load_config
from legacy_frozen_inputs import frozen_global

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "global_rf.yaml"
MAX_TEST_WORKERS = 6


def cache_dir() -> Path:
    v = os.environ.get("GROUPS5_TOUCHLEVEL_CACHE_DIR")
    if not v:
        pytest.fail("GROUPS5_TOUCHLEVEL_CACHE_DIR is not set; the equivalence tests need the sandbox touch_level_rfs/cache folder")
    p = Path(v)
    if not (p / "unit_ST13-01.pkl").is_file():
        pytest.fail(f"{p} does not hold unit_ST13-01.pkl")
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
    ST.init_worker(memoise)


def workers() -> int:
    w = int(os.environ["WORKERS"]) if "WORKERS" in os.environ else MAX_TEST_WORKERS
    assert 1 <= w <= MAX_TEST_WORKERS
    return w


def all_units(cfg) -> list[str]:
    from analysis.receptive_field_mapping.groups import frozen_inputs as FI
    return sorted(FI.unit_tables(cfg.search))


def selected(cfg) -> list[str]:
    v = os.environ.get("GROUPS5_GLOBAL_UNITS", "all")
    units = all_units(cfg)
    if v.strip() == "all":
        return units
    want = [u.strip() for u in v.split(",") if u.strip()]
    unknown = sorted(set(want) - set(units))
    if unknown:
        pytest.fail(f"GROUPS5_GLOBAL_UNITS names unknown units {unknown}")
    return want


def same_masks(a: dict, b: dict) -> bool:
    return all(np.array_equal(np.asarray(a[L], bool), np.asarray(b[L], bool)) for L in SL.OL.LEVELS)


def test_small_and_large_outlines_reproduce_the_cached_ones():
    cdir = cache_dir()
    cfg = frozen_global(load_config(CONFIG_PATH))
    units = selected(cfg)
    res = ST.build_unit_rfs(cfg, units, workers(), initializer=worker_init)
    n_masks = n_no_outline = n_map = 0
    max_map = max_centre = 0.0
    for u, r in zip(units, res):
        neuron, g = u.split()
        U = pickle.load(open(cdir / f"unit_{neuron}.pkl", "rb"))[g]
        S = pickle.load(open(cdir / f"seeded_{neuron}.pkl", "rb"))[g]
        assert r.cell_mm == tuple(U["cell_mm"]) and np.array_equal(r.u_mm, U["u_mm"]) and np.array_equal(r.v_mm, U["v_mm"]), f"{u}: grid differs"
        sm, lg = U["subsets"]["small"], U["subsets"]["large"]
        assert np.array_equal(r.small.touches, np.sort(sm["touch_idx"])) and np.array_equal(r.large.touches, np.sort(lg["touch_idx"])), f"{u}: halves differ"
        # small: the outline without the 40 percent seed rule ('alt')
        alt = sm["alt"]
        if alt["status"] == "ok":
            assert r.small.status == SL.STATUS_OK, f"{u}: small status {r.small.status} {r.small.reason}"
            assert same_masks(r.small.masks, alt["masks"]), f"{u}: small masks differ"
            assert r.small.start == tuple(alt["peak"]), f"{u}: small start differs"
            n_masks += 1
            a, b = np.float32(r.small.z), np.asarray(sm["map"], np.float32)
            assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=1e-6, atol=0.0, equal_nan=True), f"{u}: small map differs"
            n_map += 1
            max_map = max(max_map, float(np.nanmax(np.abs(a.astype(float) - b.astype(float)))))
        else:
            assert alt["status"] == "n/a" and r.small.status == SL.STATUS_NO_OUTLINE, f"{u}: small status {r.small.status}"
            n_no_outline += 1
        # large: seeded at the centre of the small core
        if S["status"] == "ok":
            assert r.large.status == SL.STATUS_OK, f"{u}: large status {r.large.status} {r.large.reason}"
            assert same_masks(r.large.masks, S["masks"]), f"{u}: large masks differ"
            assert r.large.start == tuple(S["seed"]), f"{u}: large start differs"
            assert S["centroid_outside"] is False
            max_centre = max(max_centre, float(np.abs(np.asarray(r.large.centre_mm) - np.asarray(S["centroid_uv"])).max()))
            n_masks += 1
        else:
            assert S["status"].startswith(("large group has no outline", "no small seed")), f"{u}: sandbox large status {S['status']}"
            assert r.large.status == SL.STATUS_NO_OUTLINE, f"{u}: large status {r.large.status}"
            n_no_outline += 1
    assert max_centre < 1e-9
    print(f"units {len(units)}: outline sets compared exactly {n_masks} (small + large), no_outline halves {n_no_outline}, small maps compared {n_map} "
          f"(largest |deviation| {max_map!r}), largest start-centre deviation {max_centre!r}")


def test_production_half_map_equals_the_pinned_legacy_rule_at_25_percent():
    """The production neuron-level rule (global_rf.yaml coverage.half_share_pct, reinstated 2026-11-23) builds the same half maps as legacy_coverage.legacy_half_map(share_pct=25),
    on both halves of real units. GROUPS5_GLOBAL_UNITS selects the units (default: ST16-05 stroke, the unit whose blank groups motivated the rule, and ST13-03 stroke)."""
    from analysis.receptive_field_mapping.groups import frozen_inputs as FI
    from analysis.receptive_field_mapping.groups import single_touch_inputs as SI
    from analysis.receptive_field_mapping.global_rf import split as SPLIT
    from analysis.receptive_field_mapping.global_rf import unit_map as UM

    cfg = frozen_global(load_config(CONFIG_PATH))
    assert cfg.half_share_pct == 25
    if "GROUPS5_GLOBAL_UNITS" in os.environ:
        units = selected(cfg)
    else:
        units = ["ST16-05 stroke", "ST13-03 stroke"]
        unknown = sorted(set(units) - set(all_units(cfg)))
        assert not unknown, f"default units {unknown} are not in the frozen tables"
    changed = False
    for u in units:
        neuron, contact = u.split()
        _, tab = FI.unit_tables(cfg.search)[u]
        session = SI.load_session(cfg.maps.inputs, neuron, contact)
        touch = SI.load_touch_data(cfg.maps.inputs, neuron)
        idx, area = tab["touch"].to_numpy(), tab["touch_area"].to_numpy(float)
        small = SPLIT.small_mask(area, cfg.split_threshold_mm2)
        for half, members in (("small", idx[small]), ("large", idx[~small])):
            if len(members) < 1:
                continue
            new = UM.build_half_map(session, touch, members, cfg.half_share_pct)
            old = legacy_coverage.legacy_half_map(session, touch, members, 25)
            assert new.n == old.n and np.array_equal(new.vertex_count, old.vertex_count), f"{u} {half}"
            assert np.array_equal(np.isnan(new.z), np.isnan(old.z)) and np.array_equal(new.z[~np.isnan(new.z)], old.z[~np.isnan(old.z)]), f"{u} {half}: map differs"
            bare = UM.half_map_from_fields(session, *_fields(touch, session, members), len(members))
            changed |= not (np.array_equal(np.isnan(bare.z), np.isnan(new.z)) and np.array_equal(bare.z[~np.isnan(bare.z)], new.z[~np.isnan(new.z)]))
    assert changed, "the 25 % rule changed no half map of the tested units (the test would prove nothing)"


def _fields(touch, session, members):
    from analysis.receptive_field_mapping.groups import group_map as GM
    from analysis.receptive_field_mapping.global_rf import unit_map as UM
    m = UM.check_members(touch, session["gesture"], members)
    w = np.zeros(touch["n_touches"])
    w[m] = 1
    return GM.single_touch_fields(touch, w)
