"""The 25 % coverage run: its config and DAG, and the reduced check script."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.feature_outcomes import config as FC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_cov25_outcomes as C  # noqa: E402


def test_cov25_config_equals_production_config_except_suffix_and_worker_cap():
    prod = FC.load_config(ROOT / "configs" / "feature_outcomes.yaml")
    c = FC.load_config(ROOT / "configs" / "feature_outcomes_cov25.yaml")
    assert c.scope.is_complete and c.scope.units == prod.scope.units and c.scope.output_suffix == "_cov25" and prod.scope.output_suffix == ""
    assert c.expected == prod.expected and c.compute.max_workers == 8 and c.compute.idle_priority
    assert c.sub_config_paths == prod.sub_config_paths


def test_cov25_dag_runs_only_the_stages_up_to_the_group_outcomes():
    tasks = YAML(typ="rt").load((ROOT / "configs" / "analyse_workflow_processing_cov25.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(tasks) == ["touch_build_touch_table", "spatial_build_global_rf", "cross_feature_outcomes_inputs", "cross_search_groups", "cross_build_group_maps",
                           "cross_build_group_outcomes"]
    for t in tasks.values():
        assert t["enabled"] is True and t["options"]["config_path"] == "configs/feature_outcomes_cov25.yaml" and t["options"]["force_processing"] is False
        assert t["options"]["workers"] <= 8


def test_cov25_fit_dags_add_only_the_equation_fits():
    y = YAML(typ="rt")
    base = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25.yaml").read_text(encoding="utf-8"))["tasks"]
    fits = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_fits.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(fits) == list(base) + ["cross_fit_equations"]
    for name in base:
        assert fits[name]["options"] == base[name]["options"] and list(fits[name]["depends_on"]) == list(base[name]["depends_on"])
    f = fits["cross_fit_equations"]
    assert f["enabled"] is True and list(f["depends_on"]) == ["cross_build_group_outcomes"] and f["options"]["force_processing"] is False
    assert f["options"]["config_path"] == "configs/feature_outcomes_cov25.yaml" and f["options"]["workers"] <= 8
    smoke = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_smoke_fits.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(smoke) == ["cross_fit_equations"] and smoke["cross_fit_equations"]["options"]["config_path"] == "configs/feature_outcomes_smoke_cov25.yaml"
    assert smoke["cross_fit_equations"]["options"]["workers"] <= 2


def test_cov25_chance_dags_run_chance_collect_verify_without_the_report_page():
    y = YAML(typ="rt")
    fits = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_fits.yaml").read_text(encoding="utf-8"))["tasks"]
    ch = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_chance.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(ch) == list(fits) + ["cross_test_chance", "cross_collect_feature_outcomes", "cross_verify_feature_outcomes"]
    for name in fits:
        assert ch[name]["options"] == fits[name]["options"] and list(ch[name]["depends_on"]) == list(fits[name]["depends_on"])
    chain = ["cross_fit_equations", "cross_test_chance", "cross_collect_feature_outcomes", "cross_verify_feature_outcomes"]
    for prev, name in zip(chain, chain[1:]):
        assert list(ch[name]["depends_on"]) == [prev] and ch[name]["enabled"] is True
        assert ch[name]["options"]["config_path"] == "configs/feature_outcomes_cov25.yaml" and ch[name]["options"]["force_processing"] is False
        assert ch[name]["options"]["workers"] <= 8
    smoke = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_smoke_chance.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(smoke) == ["cross_test_chance"] and smoke["cross_test_chance"]["options"]["config_path"] == "configs/feature_outcomes_smoke_cov25.yaml"


def test_cov25_report_dag_is_the_chance_dag_plus_the_report_node():
    y = YAML(typ="rt")
    ch = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_chance.yaml").read_text(encoding="utf-8"))["tasks"]
    rp = y.load((ROOT / "configs" / "analyse_workflow_processing_cov25_report.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(rp) == list(ch) + ["cross_report_feature_outcomes"]
    for name in ch:
        assert rp[name]["options"] == ch[name]["options"] and list(rp[name]["depends_on"]) == list(ch[name]["depends_on"]) and rp[name]["enabled"] is True
    r = rp["cross_report_feature_outcomes"]
    assert list(r["depends_on"]) == ["cross_verify_feature_outcomes"] and r["enabled"] is True and r["options"]["force_processing"] is False
    assert r["options"]["config_path"] == "configs/feature_outcomes_cov25.yaml" and r["options"]["workers"] <= 2


def test_cov25_expected_groups_per_unit_are_the_measured_25_percent_counts():
    import json
    root = Path("4_analysed/4_cross/50_search_groups_cov25/stage_info.json")
    if not root.exists():
        pytest.skip("25 % run folder not on this machine")
    c = FC.load_config(ROOT / "configs" / "feature_outcomes_cov25.yaml")
    assert dict(c.expected.groups_per_unit) == json.loads(root.read_text(encoding="utf-8"))["groups_per_unit"]


def _frames(status_new):
    g = pd.DataFrame({"unit": ["A tap"] * 3, "group_id": [0, 1, 2], "touch_ids": ["a b", "c d", "e f"]})
    base = pd.DataFrame({"unit": g.unit, "footseed_status": ["ok", "no_value_inside_reference", "no_value_inside_reference"], "map_status": ["ok"] * 3})
    new = base.assign(footseed_status=status_new)
    return g, base, new


def test_compare_runs_counts_blank_groups_and_requires_the_same_groups():
    g, base, new = _frames(["ok", "ok", "ok"])
    t = C.compare_runs(g, g, base, new)
    assert t.blank_0pct.tolist() == [2] and t.blank_25pct.tolist() == [0] and t.groups.tolist() == [3]
    with pytest.raises(ValueError, match="different groups"):
        C.compare_runs(g, g.assign(touch_ids=["a b", "c d", "e g"]), base, new)


# ---------------------------------------------------------------- comparison of the run with the independent 25 % recomputation
import numpy as np  # noqa: E402

from analysis.receptive_field_mapping.global_rf import small_large as SL  # noqa: E402

CELL = (1.0, 2.0)


def _masks(n=3):
    core = np.zeros((6, 6), bool)
    core[2:3, 2:3] = True
    mid = core.copy()
    mid[1:4, 1:4] = True
    foot = mid.copy()
    foot[0:5, 0:5] = True
    return {"core": core, "mid": mid, "foot": foot}


def _half(masks, start=(2, 2), status=SL.STATUS_OK):
    return SL.HalfOutline("small", 40, np.arange(40), status, "", None, masks if status == SL.STATUS_OK else None, start if status == SL.STATUS_OK else None, None)


def _expected(masks, start=(2, 2)):
    return {"status": "ok", "start": start, "masks": masks}


def test_compare_half_accepts_identical_and_names_each_kind_of_difference():
    m = _masks()
    C.compare_half("U tap", "small", _half(m), _expected({k: v.copy() for k, v in m.items()}), CELL)
    with pytest.raises(ValueError, match="start cell"):
        C.compare_half("U tap", "small", _half(m), _expected(m, start=(2, 3)), CELL)
    other = {k: v.copy() for k, v in m.items()}
    other["foot"][5, 5] = True
    with pytest.raises(ValueError, match="foot mask differs"):
        C.compare_half("U tap", "small", _half(m), _expected(other), CELL)
    with pytest.raises(ValueError, match="status"):
        C.compare_half("U tap", "small", _half(None, status=SL.STATUS_NO_OUTLINE), _expected(m), CELL)
    C.compare_half("U tap", "small", _half(None, status=SL.STATUS_NO_OUTLINE), {"status": "no_outline", "start": None, "masks": None}, CELL)


def _row(**kw):
    r = {"status": "ok", "seed_moved": True, "move_mm": 12.5, "area_core_new": 10.0, "area_mid_new": 40.0, "area_foot_new": 100.0}
    r.update(kw)
    return r


def test_compare_group_tolerances_and_exact_fields():
    areas = {"core": 10.0, "mid": 40.0, "foot": 100.0}
    C.compare_group("g", _row(), "ok", True, 12.5, areas)
    C.compare_group("g", _row(area_foot_new=100.0 + 1e-8), "ok", True, 12.5, areas)                  # 1e-8 mm2 is inside rtol 1e-9 x 100 + atol 1e-9 = 1.01e-7
    with pytest.raises(ValueError, match="foot area"):
        C.compare_group("g", _row(area_foot_new=100.1), "ok", True, 12.5, areas)
    with pytest.raises(ValueError, match="status"):
        C.compare_group("g", _row(status="no_value_inside_reference"), "ok", True, 12.5, areas)
    with pytest.raises(ValueError, match="seed_moved"):
        C.compare_group("g", _row(seed_moved=False), "ok", True, 12.5, areas)
    with pytest.raises(ValueError, match="start moved"):
        C.compare_group("g", _row(move_mm=12.6), "ok", True, 12.5, areas)
    nan3 = {k: float("nan") for k in areas}
    C.compare_group("g", _row(status="no_reference_outline", seed_moved=False, move_mm=np.nan, area_core_new=np.nan, area_mid_new=np.nan, area_foot_new=np.nan),
                    "no_reference_outline", False, float("nan"), nan3)
    with pytest.raises(ValueError, match="core area"):
        C.compare_group("g", _row(area_core_new=np.nan), "ok", True, 12.5, areas)
