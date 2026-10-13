"""The DAG node of the RF driver analysis: registry, DAG config, layout and the shipped config agree."""
import json
from pathlib import Path

from ruamel.yaml import YAML

from analysis.pipeline.task_registry import get_task_meta
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NODE = "cross_rf_drivers"
STAGES = ("descriptive", "neurons", "iff_statistics", "figures", "sensitivity")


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
                            "interactive"}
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
    assert f"RF_DRIVER_STAGES: Tuple[str, ...] = {json.dumps(list(STAGES)).replace('[', '(').replace(']', ')')}" in source
