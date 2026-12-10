"""The 25 % coverage run: its config and DAG."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.feature_outcomes import config as FC
from analysis.pipeline.data_root_paths import resolve_under_data_root

ROOT = Path(__file__).resolve().parents[1]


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
    root = resolve_under_data_root("4_analysed/4_cross/50_search_groups_cov25/stage_info.json")
    if not root.exists():
        pytest.skip("25 % run folder not on this machine")
    c = FC.load_config(ROOT / "configs" / "feature_outcomes_cov25.yaml")
    assert dict(c.expected.groups_per_unit) == json.loads(root.read_text(encoding="utf-8"))["groups_per_unit"]
