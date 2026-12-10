"""Unit tests of the global receptive field layer (small / large contact halves): split, neuron-level coverage rule (25 %, halves only), outline start rules, status rules, config."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.global_rf import split as SPLIT
import legacy_coverage
from analysis.receptive_field_mapping.global_rf import unit_map as UM
from analysis.receptive_field_mapping.global_rf.config import load_config, parse_config
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "global_rf.yaml"


def cone(n: int = 61, cx: float = 30.0, cy: float = 30.0, peak: float = 10.0, radius: float = 22.0) -> np.ndarray:
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    z = np.clip(peak * (1 - np.hypot(ii - cx, jj - cy) / radius), 0, None) + 0.01
    z[np.hypot(ii - cx, jj - cy) > radius] = np.nan
    return z


def test_split_boundary_349_99_small_350_large():
    m = SPLIT.small_mask(np.array([349.99, 350.0, 350.01, 10.0]), 350.0)
    assert m.tolist() == [True, False, False, True]


@pytest.mark.parametrize("bad", [np.nan, 0.0, -1.0, np.inf])
def test_split_raises_on_unusable_area(bad):
    with pytest.raises(ValueError):
        SPLIT.small_mask(np.array([100.0, bad]), 350.0)


def test_pinned_legacy_threshold_is_python_round_of_share():
    # only the pinned legacy fixture knows the 2026-11-19 rule; production code has none
    assert [legacy_coverage.half_threshold(n) for n in (1, 2, 5, 6, 10, 30, 156)] == [1, 1, 1, 2, 2, 8, 39]   # round(0.25 n), half to even
    with pytest.raises(ValueError):
        legacy_coverage.half_threshold(0)
    assert not hasattr(UM.HalfMap, "threshold") and not hasattr(UM, "LegacyRoundedShareRule")


def test_config_loads_and_rejects_unknown_and_missing_keys():
    cfg = load_config(CONFIG)
    assert cfg.split_threshold_mm2 == 350.0 and cfg.min_single_touches == 30
    assert cfg.maps.area_curve.multi_peak is False and cfg.search.inputs.expected_units == 22
    from ruamel.yaml import YAML
    raw = YAML(typ="rt").load(CONFIG.read_text(encoding="utf-8"))
    bad = dict(raw)
    bad["extra"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        parse_config(bad, CONFIG.parent)
    bad = {k: v for k, v in raw.items() if k != "split"}
    with pytest.raises(ValueError, match="missing keys"):
        parse_config(bad, CONFIG.parent)
    assert cfg.half_share_pct == 25
    # the coverage block is required, strict and range-checked
    bad = {k: v for k, v in raw.items() if k != "coverage"}
    with pytest.raises(ValueError, match="missing keys"):
        parse_config(bad, CONFIG.parent)
    for block, msg in (({"half_share_pct": 25, "x": 1}, "unknown keys"), ({}, "missing keys"), ({"half_share_pct": 0}, "1..100"), ({"half_share_pct": 101}, "1..100"),
                       ({"half_share_pct": 25.0}, "1..100"), ({"half_share_pct": True}, "1..100"), ({"half_share_pct": "25"}, "1..100")):
        bad = dict(raw)
        bad["coverage"] = block
        with pytest.raises(ValueError, match=msg):
            parse_config(bad, CONFIG.parent)
    # the group-level coverage keys stay forbidden, here and at any depth
    for key, value in (("min_overlap_pct", 25), ("vertex_threshold_ratio", 0.25), ("minimum_share", 1), ("share_pct", 25)):
        bad = dict(raw)
        bad[key] = value
        with pytest.raises(ValueError, match="coverage rule was removed"):
            parse_config(bad, CONFIG.parent)
    bad = dict(raw)
    bad["coverage"] = {"half_share_pct": 25, "legacy_share_pct": 25}
    with pytest.raises(ValueError, match="coverage rule was removed"):
        parse_config(bad, CONFIG.parent)


def test_half_threshold_arithmetic_matches_the_pinned_rule():
    assert [UM.half_threshold(n, 25) for n in (677, 65, 1, 2, 5, 6, 10, 30, 156)] == [169, 16, 1, 1, 1, 2, 2, 8, 39]
    assert UM.half_threshold(10, 25) == 2 and UM.half_threshold(6, 25) == 2     # 2.5 -> 2 (half to even), 1.5 -> 2
    assert UM.half_threshold(14, 25) == 4 and UM.half_threshold(10, 15) == 2    # 3.5 -> 4, 1.5 -> 2
    assert UM.half_threshold(1, 100) == 1 and UM.half_threshold(7, 100) == 7 and UM.half_threshold(3, 1) == 1
    for n in range(1, 400):
        for share in (1, 10, 25, 50, 100):
            assert UM.half_threshold(n, share) == legacy_coverage.half_threshold(n, share)
    for n, share in ((0, 25), (-1, 25), (5, 0), (5, 101), (5, 25.0), (5.0, 25), (True, 25), (5, True)):
        with pytest.raises(ValueError):
            UM.half_threshold(n, share)


def test_blank_below_threshold_blanks_only_pressed_vertices_below_the_threshold():
    pre = np.array([5.0, 6.0, 7.0, 0.0, 8.0])
    cnt = np.array([1, 3, 5, 0, 2])
    out = UM.blank_below_threshold(pre, cnt, 3)
    assert out.tolist() == [-1.0, 6.0, 7.0, 0.0, -1.0] and pre.tolist() == [5.0, 6.0, 7.0, 0.0, 8.0]    # unpressed vertex (count 0) is not blanked; input untouched
    assert UM.blank_below_threshold(pre, cnt, 1).tolist() == pre.tolist()
    assert np.array_equal(UM.blank_below_threshold(pre, cnt, 4), legacy_coverage.blank_below(pre, cnt, 4))


def test_grow_default_start_is_the_highest_smoothed_cell():
    prm = load_config(CONFIG).maps.area_curve
    z = cone()
    g = OL.grow(z, (1.0, 1.0), prm)
    assert g.status == "ok" and g.seed == g.global_seed
    assert abs(g.seed[0] - 30) <= 1 and abs(g.seed[1] - 30) <= 1
    assert g.masks["core"].any() and (g.masks["core"] & ~g.masks["mid"]).sum() == 0 and (g.masks["mid"] & ~g.masks["foot"]).sum() == 0


def test_grow_with_allowed_mask_starts_at_the_highest_cell_inside_it():
    prm = load_config(CONFIG).maps.area_curve
    z = cone()
    allowed = np.zeros(z.shape, bool)
    allowed[30:50, 40:55] = True        # excludes the peak cell (30, 30)
    g = OL.grow(z, (1.0, 1.0), prm, allowed=allowed)
    assert g.status in ("ok", "outline_failed")
    assert g.global_seed != g.seed and allowed[g.seed]
    none = np.zeros(z.shape, bool)
    none[0:3, 0:3] = True               # no map value there
    g2 = OL.grow(z, (1.0, 1.0), prm, allowed=none)
    assert g2.status == "no_value_inside_reference" and g2.seed is None and g2.masks is None


def test_grow_at_seed_without_value_reports_status_and_wrong_arguments_raise():
    prm = load_config(CONFIG).maps.area_curve
    z = cone()
    assert OL.grow(z, (1.0, 1.0), prm, seed=(0, 0)).status == "no_value_inside_reference"
    with pytest.raises(ValueError):
        OL.grow(z, (1.0, 1.0), prm, seed=(100, 0))
    with pytest.raises(ValueError):
        OL.grow(z, (1.0, 1.0), prm, seed=(30, 30), allowed=np.ones(z.shape, bool))
    with pytest.raises(ValueError):
        OL.grow(np.full((5, 5), np.nan), (1.0, 1.0), prm)
    with pytest.raises(ValueError, match="main hill only"):
        OL.grow(z, (1.0, 1.0), AreaCurveParams(multi_peak=True))


def test_core_centre_start_is_the_core_centre_and_raises_when_outside_the_core():
    u = np.arange(20, dtype=float)
    v = np.arange(20, dtype=float)
    core = np.zeros((20, 20), bool)
    core[8:12, 8:12] = True
    cell, centre = SL.core_centre_start(core, u, v)
    assert core[cell] and centre == (9.5, 9.5) and cell in ((9, 9), (10, 10), (9, 10), (10, 9))
    ring = np.zeros((20, 20), bool)      # C shape: its mean position lies in the hole
    ring[5:15, 5:7] = True
    ring[5:7, 5:15] = True
    ring[13:15, 5:15] = True
    with pytest.raises(ValueError, match="outside the core"):
        SL.core_centre_start(ring, u, v)
    with pytest.raises(ValueError, match="empty"):
        SL.core_centre_start(np.zeros((20, 20), bool), u, v)


class _Dummy(dict):
    pass


def _session():
    gu, gv = np.meshgrid(np.arange(4.0), np.arange(4.0), indexing="ij")
    return {"grid_u": gu, "grid_v": gv, "uv_to_mm": 2.0, "cell_mm": (1.0, 1.0), "gesture": "tap"}


def test_halves_below_the_minimum_get_no_outline_and_large_follows_small():
    cfg = load_config(CONFIG)
    idx = np.arange(40)
    area = np.r_[np.full(25, 100.0), np.full(15, 400.0)]       # 25 small, 15 large: both below 30
    r = SL.build_unit_rf(cfg, "X tap", _session(), {}, idx, area)
    assert (r.small.status, r.large.status) == (SL.STATUS_NO_OUTLINE, SL.STATUS_NO_OUTLINE)
    assert "25 < 30" in r.small.reason and "15 < 30" in r.large.reason
    assert r.small.masks is None and r.large.masks is None and r.small.n == 25 and r.large.n == 15
    area = np.r_[np.full(10, 100.0), np.full(30, 400.0)]       # 10 small, 30 large: large has enough, its small half has no outline
    r = SL.build_unit_rf(cfg, "X tap", _session(), {}, idx, area)
    assert r.large.status == SL.STATUS_NO_OUTLINE and "small half has no outline" in r.large.reason
    assert np.array_equal(r.u_mm, np.arange(4.0) * 2.0) and np.array_equal(r.v_mm, np.arange(4.0) * 2.0)


def test_unit_inputs_must_match():
    cfg = load_config(CONFIG)
    with pytest.raises(ValueError, match="areas"):
        SL.build_unit_rf(cfg, "X tap", _session(), {}, np.arange(5), np.ones(4))


def test_feature_outcomes_config_with_coverage_block_raises():
    from analysis.feature_outcomes import config as FC

    path = CONFIG.parent / "feature_outcomes.yaml"
    from ruamel.yaml import YAML
    raw = YAML(typ="rt").load(path.read_text(encoding="utf-8"))
    raw["coverage"] = {"threshold_count": 1}
    with pytest.raises(ValueError, match="coverage rule was removed"):
        FC.parse_config(raw, path, path.read_text(encoding="utf-8"))


# ---- large half whose start cell has no value under the coverage rule (frame-placement rerun, 2026-12-08)
def _large_inputs(monkeypatch, hole_at_start: bool):
    n = 61
    gu, gv = np.meshgrid(np.arange(float(n)), np.arange(float(n)), indexing="ij")
    session = {"grid_u": gu, "grid_v": gv, "uv_to_mm": 1.0, "cell_mm": (1.0, 1.0), "gesture": "tap"}
    core = np.zeros((n, n), bool)
    core[28:33, 28:33] = True                                   # centre (30, 30)
    small = SL.HalfOutline("small", 40, np.arange(40), SL.STATUS_OK, "", cone(), {"core": core, "mid": core, "foot": core}, (30, 30), None)
    z = cone()
    if hole_at_start:
        z[27:34, 27:34] = np.nan                                # the neighbourhood of the start cell is blanked, the hill is elsewhere
        z[40:45, 40:45] = 9.0
    monkeypatch.setattr(SL.UM, "build_half_map", lambda *a, **k: type("HM", (), {"z": z})())
    return load_config(CONFIG), session, small


def test_large_start_without_value_raises_unless_declared(monkeypatch):
    cfg, session, small = _large_inputs(monkeypatch, hole_at_start=True)
    with pytest.raises(ValueError, match="no_value_inside_reference"):
        SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap")
    h = SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap", "start cell uncovered")
    assert h.status == SL.STATUS_NO_OUTLINE and h.masks is None and h.reason.startswith(SL.REASON_START_UNCOVERED) and h.n == 40


def test_large_start_declared_but_covered_raises(monkeypatch):
    cfg, session, small = _large_inputs(monkeypatch, hole_at_start=False)
    h = SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap")
    assert h.status == SL.STATUS_OK
    with pytest.raises(ValueError, match="declared as start uncovered"):
        SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap", "start cell uncovered")


def test_large_outline_failed_raises_unless_declared(monkeypatch):
    cfg, session, small = _large_inputs(monkeypatch, hole_at_start=False)
    failed = type("G", (), {"status": "outline_failed", "reason": "AreaCurveUnavailable: range too short", "masks": None, "seed": None})()
    monkeypatch.setattr(SL.OL, "grow", lambda *a, **k: failed)
    with pytest.raises(ValueError, match="outline_failed"):
        SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap")
    h = SL.large_outline(cfg, session, {}, np.arange(40), small, "X tap", "area curve range too short")
    assert h.status == SL.STATUS_NO_OUTLINE and h.masks is None and h.reason.startswith(SL.REASON_OUTLINE_FAILED) and h.n == 40
