"""The DAG node of the RF driver analysis: registry, DAG config, layout and the shipped config agree."""
import json
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.pipeline.task_registry import get_task_meta
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NODE = "cross_rf_drivers"
STAGES = ("location", "descriptors", "descriptive", "neurons", "iff_statistics", "stationarity", "figures",
          "sensitivity", "predictor_outcome")


def _dag() -> dict:
    path = PROJECT_ROOT / "configs" / "analyse_workflow_processing_dag.yaml"
    return YAML(typ="safe").load(path.read_text(encoding="utf-8"))["tasks"]


def test_node_is_registered_with_a_label_and_a_description():
    meta = get_task_meta(NODE)
    assert meta.label == "RF Driver Analysis" and len(meta.description) > 100


def test_node_declares_every_option_and_opens_no_window():
    tasks = _dag()
    node = tasks[NODE]
    assert list(tasks)[-1] == NODE                                    # registered last
    assert list(node)[:3] == ["category", "enabled", "bypass"]
    assert node["enabled"] is False and node["bypass"] is False
    options = node["options"]
    assert set(options) == {"force_processing", "config_path", "stages", "block_intervals", "workers",
                            "interactive", "predictor_outcome_config_path"}
    assert options["interactive"] is False and options["force_processing"] is False
    assert tuple(options["stages"]) == STAGES
    assert isinstance(options["workers"], int) and options["workers"] >= 1
    assert all(name in tasks for name in node["depends_on"])
    assert {"touch_prepare_sessions", "touch_compute_series", "spatial_map_single_touch",
            "spatial_precompute_slim_uv"} == set(node["depends_on"])


def test_node_config_is_the_shipped_one_with_explicit_input_and_output_paths():
    options = _dag()[NODE]["options"]
    config_path = PROJECT_ROOT / options["config_path"]
    assert config_path == DEFAULT_CONFIG_PATH and config_path.is_file()
    config = load_config(config_path)
    for path in (config.input_analysed_dir, config.merged_dir, config.output_analysed_dir):
        assert path.is_absolute()
    assert config.output_analysed_dir.name == "4_analysed - rf_drivers"
    assert config.input_analysed_dir not in config.output_analysed_dir.parents
    assert config.output_analysed_dir != config.input_analysed_dir


def test_node_has_a_position_on_the_grid():
    path = PROJECT_ROOT / "configs" / "analyse_workflow_processing_dag.layout.json"
    nodes = json.loads(path.read_text(encoding="utf-8"))["nodes"]
    x, y = nodes[NODE]
    assert x % 20 == 0 and y % 20 == 0
    assert [x, y] not in [position for name, position in nodes.items() if name != NODE]


def test_flow_is_declared_in_the_workflow_script_with_the_same_stages():
    source = (PROJECT_ROOT / "scripts" / "analysis_workflow_processing.py").read_text(encoding="utf-8")
    assert '@flow(name="cross_rf_drivers")' in source and '"func": cross_rf_drivers_flow' in source
    declared = source.split("RF_DRIVER_STAGES: Tuple[str, ...] = (", 1)[1].split(")", 1)[0]
    assert tuple(name.strip().strip('"') for name in declared.split(",") if name.strip()) == STAGES


def test_manifest_names_the_commit_the_dirty_state_and_hashes_every_input(tmp_path):
    import dataclasses
    import hashlib

    from analysis.rf_drivers import flows

    config = dataclasses.replace(load_config(DEFAULT_CONFIG_PATH), data_root=tmp_path)
    big = tmp_path / "input.bin"
    big.write_bytes(b"x" * 100_000)
    path = flows.write_manifest(tmp_path, config, {"group": [big]}, {"stage": "test"})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert len(manifest["code"]["commit"]) == 40 and isinstance(manifest["code"]["working_tree_modified"], bool)
    assert isinstance(manifest["code"]["changed_paths"], list)
    entry = manifest["inputs"]["group"][0]
    assert entry["sha256"] == hashlib.sha256(b"x" * 100_000).hexdigest() and entry["size_bytes"] == 100_000
    assert len(manifest["config_sha256"]) == 64 and manifest["stage"] == "test"


def test_untracked_files_make_the_checkout_dirty(monkeypatch):
    from analysis.rf_drivers import flows

    class Done:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(command, **_):
        return Done("a" * 40 + "\n") if command[1] == "rev-parse" else Done("?? src/new_module.py\n")

    monkeypatch.setattr(flows.subprocess, "run", fake_run)
    state = flows.code_commit()
    assert state["working_tree_modified"] and state["changed_paths"] == ["?? src/new_module.py"]
    with pytest.raises(ValueError, match="only written from a committed tree"):
        flows.require_clean_checkout()

    monkeypatch.setattr(flows.subprocess, "run",
                        lambda command, **_: Done("a" * 40 + "\n") if command[1] == "rev-parse" else Done(""))
    assert flows.require_clean_checkout() == "a" * 40


def test_flow_refuses_an_empty_input_and_reaches_every_stage():
    source = (PROJECT_ROOT / "scripts" / "analysis_workflow_processing.py").read_text(encoding="utf-8")
    body = source.split("def cross_rf_drivers_flow(", 1)[1].split("@flow(", 1)[0]
    assert "raise ValueError(\"cross_rf_drivers: no input item" in body and "return []" not in body
    assert "require_clean_checkout()" in body
    for stage in STAGES:
        assert f'stage == "{stage}"' in body or stage == "sensitivity"
