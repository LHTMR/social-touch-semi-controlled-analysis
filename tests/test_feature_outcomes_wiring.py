"""DAG, registry, layout and flow wiring of the groups-of-5 feature-outcome chain."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.pipeline import output_dirs as OD
from analysis.pipeline.dag_plan import DagPlan
from analysis.pipeline.task_registry import get_task_meta

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MAIN_DAG = CONFIGS / "analyse_workflow_processing_dag.yaml"
SMOKE_DAG = CONFIGS / "analyse_workflow_processing_feature_outcomes_smoke.yaml"

#: node -> (LAYOUT constant, folder)
CHAIN = {
    "touch_build_touch_table": ("TOUCH_BUILD_TOUCH_TABLE", "0_foundation/30_build_touch_table"),
    "spatial_build_global_rf": ("SPATIAL_BUILD_GLOBAL_RF", "2_spatial/70_build_global_rf"),
    "cross_feature_outcomes_inputs": ("CROSS_FEATURE_OUTCOMES_INPUTS", "4_cross/40_feature_outcomes_inputs"),
    "cross_search_groups": ("CROSS_SEARCH_GROUPS", "4_cross/50_search_groups"),
    "cross_build_group_maps": ("CROSS_BUILD_GROUP_MAPS", "4_cross/60_build_group_maps"),
    "cross_build_group_outcomes": ("CROSS_BUILD_GROUP_OUTCOMES", "4_cross/70_build_group_outcomes"),
    "cross_fit_equations": ("CROSS_FIT_EQUATIONS", "4_cross/80_fit_equations"),
    "cross_test_chance": ("CROSS_TEST_CHANCE", "4_cross/90_test_chance"),
    "cross_collect_feature_outcomes": ("CROSS_COLLECT_FEATURE_OUTCOMES", "4_cross/95_collect_feature_outcomes"),
    "cross_verify_feature_outcomes": ("CROSS_VERIFY_FEATURE_OUTCOMES", "4_cross/96_verify_feature_outcomes"),
    "cross_report_feature_outcomes": ("CROSS_REPORT_FEATURE_OUTCOMES", "4_cross/97_report_feature_outcomes"),
}


def tasks(path: Path) -> dict:
    return YAML(typ="rt").load(path.read_text(encoding="utf-8"))["tasks"]


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(ROOT / "scripts"))
    import analysis_workflow_processing as m
    return m


@pytest.mark.parametrize("dag", [MAIN_DAG, SMOKE_DAG])
def test_every_chain_node_is_in_the_dag_with_required_options(dag):
    t = tasks(dag)
    for node in CHAIN:
        assert node in t, node
        opts = t[node]["options"]
        assert set(opts) == {"force_processing", "config_path", "workers"}, node
        assert isinstance(opts["workers"], int) and 1 <= opts["workers"] <= 12
        assert (ROOT / opts["config_path"]).is_file()
    DagPlan.from_tasks(t)   # acyclic, every dependency named


def test_the_main_dag_runs_the_chain_in_the_planned_order_and_is_disabled_by_default():
    t = tasks(MAIN_DAG)
    assert all(t[n]["enabled"] is False for n in CHAIN)
    order = list(CHAIN)
    names = list(t)
    assert [n for n in names if n in CHAIN] == order
    dep = {n: list(t[n]["depends_on"]) for n in CHAIN}
    assert dep["touch_build_touch_table"] == ["touch_compute_series"]
    assert dep["cross_search_groups"] == ["cross_feature_outcomes_inputs"]
    assert dep["cross_build_group_maps"] == ["cross_search_groups"]
    assert set(dep["cross_build_group_outcomes"]) == {"cross_build_group_maps", "spatial_build_global_rf"}
    for a, b in zip(order[6:], order[7:]):
        assert dep[b] == [a]


def test_the_smoke_dag_holds_only_the_chain_and_enables_all_of_it():
    t = tasks(SMOKE_DAG)
    assert set(t) == set(CHAIN)
    assert all(t[n]["enabled"] is True for n in CHAIN)
    assert all(t[n]["options"]["workers"] <= 6 for n in CHAIN)
    assert all(t[n]["options"]["config_path"] == "configs/feature_outcomes_smoke.yaml" for n in CHAIN)


def test_layout_rows_and_registry_entries_exist():
    for node, (const, folder) in CHAIN.items():
        assert getattr(OD, const) == folder
        row = next(e for e in OD.LAYOUT if e.constant == const)
        assert row.nodes == (node,)
        meta = get_task_meta(node)
        assert meta.label and meta.description


def test_layout_sidecar_has_a_position_for_every_node():
    nodes = json.loads((CONFIGS / "analyse_workflow_processing_dag.layout.json").read_text(encoding="utf-8"))["nodes"]
    for n in CHAIN:
        assert n in nodes


def test_flows_and_runners_cover_exactly_the_chain(script):
    assert set(script.FEATURE_OUTCOME_FLOWS) == set(CHAIN) == set(script.FEATURE_OUTCOME_NODES)
    import importlib
    for node, (module, function) in script.FEATURE_OUTCOME_NODES.items():
        assert callable(getattr(importlib.import_module(module), function)), node


def test_stage_descriptors_carry_config_path_and_workers_without_defaults(script):
    from _vendor import DagConfigHandler
    handler = DagConfigHandler(SMOKE_DAG)
    stages = {s["name"]: s for s in script._build_pipeline_stages(handler, [])}
    for node in CHAIN:
        assert stages[node]["func"] is script.FEATURE_OUTCOME_FLOWS[node]
        assert stages[node]["params"]() == {"config_path": "configs/feature_outcomes_smoke.yaml", "workers": 6}


def test_a_flow_without_its_options_raises(script):
    with pytest.raises(ValueError, match="required"):
        script._run_feature_outcome_node("cross_search_groups", [(Path("a.csv"), Path("db"))], None, None, False)
    with pytest.raises(ValueError, match="no input item"):
        script._run_feature_outcome_node("cross_search_groups", [], "configs/feature_outcomes.yaml", 6, False)
