"""Unit tests of the group outcomes: zone definitions, restricted start, statuses, blanks counted (never filled), start-rule declaration, config."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.groups import outcome_stage as OS
from analysis.receptive_field_mapping.groups import outcomes as OC
from analysis.receptive_field_mapping.groups.outcome_config import load_config, parse_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "group_outcomes.yaml"
N = 61
AXIS = np.arange(N, dtype=float)


def cone() -> np.ndarray:
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    r = np.hypot(ii - 30.0, jj - 30.0)
    z = np.clip(10.0 * (1 - r / 22.0), 0, None) + 0.01
    z[r > 22.0] = np.nan
    return z.astype(np.float32)


def touch_map(value: float, z: np.ndarray) -> np.ndarray:
    m = np.full(z.shape, np.nan)
    m[np.isfinite(z)] = value
    return m


@pytest.fixture(scope="module")
def prm():
    return load_config(CONFIG).global_rf.maps.area_curve


def test_zone_regions_are_core_mid_minus_core_foot_minus_mid():
    core = np.zeros((6, 6), bool); core[2:4, 2:4] = True
    mid = np.zeros((6, 6), bool); mid[1:5, 1:5] = True
    foot = np.ones((6, 6), bool)
    r = OC.zone_regions(dict(core=core, mid=mid, foot=foot))
    assert r["core"].sum() == 4 and r["ring_mid"].sum() == 12 and r["ring_foot"].sum() == 20
    assert not (r["core"] & r["ring_mid"]).any() and not (r["ring_mid"] & r["ring_foot"]).any()


def test_zone_means_use_finite_cells_only_and_blank_zone_is_nan():
    z = np.full((6, 6), np.nan)
    z[2, 2], z[2, 3] = 4.0, 8.0
    core = np.zeros((6, 6), bool); core[2:4, 2:4] = True
    mid = core.copy(); mid[1, 1] = True
    m = OC.zone_means(z, dict(core=core, mid=mid, foot=mid))
    assert m["core"] == 6.0 and np.isnan(m["ring_mid"]) and np.isnan(m["ring_foot"])


def test_outcome_with_start_inside_the_foot_gives_all_seven_outcomes(prm):
    z = cone()
    allowed = np.isfinite(z)
    maps = [touch_map(v, z) for v in (10.0, 20.0, 30.0, 40.0, 50.0)]
    o = OC.compute_outcome(z, (1.0, 1.0), prm, allowed, AXIS, AXIS, maps, np.array([100.0, 110, 120, 130, 140]), "t")
    assert o.status == "ok" and o.reason == ""
    assert o.zone_mean == {"core": 30.0, "ring_mid": 30.0, "ring_foot": 30.0} and o.zone_n_finite == {"core": 5, "ring_mid": 5, "ring_foot": 5}
    assert o.max_raw_iff == 120.0
    assert 0 < o.area_mm2["core"] < o.area_mm2["mid"] < o.area_mm2["foot"]
    assert not o.outline_changed and not o.seed_moved and o.move_mm == 0.0


def test_blank_zone_values_are_counted_not_filled(prm):
    z = cone()
    allowed = np.isfinite(z)
    full = touch_map(10.0, z)
    blank_core = full.copy()
    blank_core[20:41, 20:41] = np.nan              # one single touch did not press the centre
    o = OC.compute_outcome(z, (1.0, 1.0), prm, allowed, AXIS, AXIS, [full, full, full, full, blank_core], np.full(5, 7.0), "t")
    assert o.zone_n_finite["core"] == 4 and o.zone_mean["core"] == 10.0
    none = touch_map(10.0, z)
    none[:] = np.nan
    o2 = OC.compute_outcome(z, (1.0, 1.0), prm, allowed, AXIS, AXIS, [none] * 5, np.full(5, 7.0), "t")
    assert o2.zone_n_finite == {"core": 0, "ring_mid": 0, "ring_foot": 0} and all(np.isnan(v) for v in o2.zone_mean.values())


def test_no_value_inside_the_allowed_foot_keeps_the_status_and_blanks_the_outline_outcomes(prm):
    z = cone()
    allowed = np.zeros(z.shape, bool)
    allowed[0:3, 0:3] = True
    o = OC.compute_outcome(z, (1.0, 1.0), prm, allowed, AXIS, AXIS, [touch_map(1.0, z)] * 5, np.full(5, 7.0), "t")
    assert o.status == "no_value_inside_reference" and o.seed_moved and np.isnan(o.move_mm) and o.outline_changed
    assert all(np.isnan(v) for v in o.area_mm2.values()) and all(np.isnan(v) for v in o.zone_mean.values()) and set(o.zone_n_finite.values()) == {0}
    assert o.max_raw_iff == 7.0       # the outline-free outcome stays


def test_blank_raw_maximum_raises_and_a_unit_without_reference_outline_keeps_only_the_raw_maximum(prm):
    z = cone()
    with pytest.raises(ValueError, match="raw IFF"):
        OC.compute_outcome(z, (1.0, 1.0), prm, None, AXIS, AXIS, [touch_map(1.0, z)] * 5, np.array([1, 2, np.nan, 4, 5.0]), "t")
    o = OC.compute_outcome(z, (1.0, 1.0), prm, None, AXIS, AXIS, [touch_map(1.0, z)] * 5, np.full(5, 7.0), "t")
    assert o.status == OC.STATUS_NO_REFERENCE_OUTLINE == "no_reference_outline"
    assert all(np.isnan(v) for v in o.area_mm2.values()) and all(np.isnan(v) for v in o.zone_mean.values()) and set(o.zone_n_finite.values()) == {0}
    assert o.max_raw_iff == 7.0       # the outline-free outcome stays


def test_map_shape_mismatch_raises(prm):
    z = cone()
    with pytest.raises(ValueError, match="shape"):
        OC.compute_outcome(z, (1.0, 1.0), prm, np.isfinite(z), AXIS, AXIS, [np.zeros((5, 5))] * 5, np.full(5, 7.0), "t")


def test_start_rule_is_checked_in_both_directions():
    cfg = load_config(CONFIG)
    assert OS.check_start_rule(cfg, "ST16-03 tap", SL.STATUS_NO_OUTLINE) == OS.START_NONE
    assert OS.check_start_rule(cfg, "ST13-01 tap", SL.STATUS_OK) == OS.START_SMALL_FOOT
    with pytest.raises(ValueError, match="not declared"):
        OS.check_start_rule(cfg, "ST13-01 tap", SL.STATUS_NO_OUTLINE)
    with pytest.raises(ValueError, match="declared"):
        OS.check_start_rule(cfg, "ST16-03 tap", SL.STATUS_OK)


def test_config_has_a_reason_for_every_unit_without_outline_and_rejects_bad_files():
    cfg = load_config(CONFIG)
    assert list(cfg.no_small_outline_units) == ["ST16-03 tap"] and "25 small single touches" in cfg.no_small_outline_units["ST16-03 tap"]
    from ruamel.yaml import YAML
    raw = YAML(typ="rt").load(CONFIG.read_text(encoding="utf-8"))
    bad = dict(raw)
    bad["no_small_outline_units"] = [{"unit": "ST16-03 tap", "reason": ""}]
    with pytest.raises(ValueError, match="non-empty"):
        parse_config(bad, CONFIG.parent)
    bad = dict(raw)
    bad["extra"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        parse_config(bad, CONFIG.parent)
    bad = dict(raw)
    bad["no_small_outline_units"] = [{"unit": "A tap", "reason": "x"}, {"unit": "A tap", "reason": "y"}]
    with pytest.raises(ValueError, match="twice"):
        parse_config(bad, CONFIG.parent)


def test_groups_per_job_is_required_and_positive():
    from ruamel.yaml import YAML
    raw = YAML(typ="rt").load(CONFIG.read_text(encoding="utf-8"))
    assert parse_config(raw, CONFIG.parent).groups_per_job >= 1
    for bad_value in (0, -3, 2.5, True, "20"):
        bad = dict(raw)
        bad["groups_per_job"] = bad_value
        with pytest.raises(ValueError, match="groups_per_job"):
            parse_config(bad, CONFIG.parent)
    missing = dict(raw)
    del missing["groups_per_job"]
    with pytest.raises(ValueError, match="missing keys"):
        parse_config(missing, CONFIG.parent)


def test_missing_zone_table_lists_groups_with_a_blank_zone():
    import pandas as pd
    o = pd.DataFrame(dict(unit=["a", "a"], group_id=[0, 1], group_key=["k0", "k1"], touch_ids=["x", "y"], mean_velocity_mm_s=[1.0, 2.0], mean_depth_mm=[1.0, 1.0],
                          geomean_area_mm2=[1.0, 1.0], **{OS.MEAN_COLUMN["core"]: [1.0, np.nan], OS.MEAN_COLUMN["ring_mid"]: [1.0, 1.0], OS.MEAN_COLUMN["ring_foot"]: [1.0, 1.0]}))
    m = OS.missing_zone_values(o)
    assert m.group_id.tolist() == [1] and m["missing__mean_core"].tolist() == [True] and m["missing__mean_ring_mid"].tolist() == [False]
