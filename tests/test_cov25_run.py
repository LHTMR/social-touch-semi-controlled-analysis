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
    assert c.expected == prod.expected and c.compute.max_workers == 4 and c.compute.idle_priority
    assert c.sub_config_paths == prod.sub_config_paths


def test_cov25_dag_runs_only_the_stages_up_to_the_group_outcomes():
    tasks = YAML(typ="rt").load((ROOT / "configs" / "analyse_workflow_processing_cov25.yaml").read_text(encoding="utf-8"))["tasks"]
    assert list(tasks) == ["touch_build_touch_table", "spatial_build_global_rf", "cross_feature_outcomes_inputs", "cross_search_groups", "cross_build_group_maps",
                           "cross_build_group_outcomes"]
    for t in tasks.values():
        assert t["enabled"] is True and t["options"]["config_path"] == "configs/feature_outcomes_cov25.yaml" and t["options"]["force_processing"] is False
        assert t["options"]["workers"] <= 4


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
