"""The removed vertex-coverage rule: every configuration that still names it raises, in every place a configuration is read."""
from __future__ import annotations

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from _vendor._vendor_pipeline_config_manager import DagConfigHandler
from utils.pipeline.coverage_guard import FORBIDDEN_COVERAGE_KEYS, reject_coverage_keys
from utils.pipeline.dag_config_model import DagConfigModel

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DAG_FILES = sorted(CONFIGS.glob("analyse_workflow_processing*.yaml"))


@pytest.mark.parametrize("key", sorted(FORBIDDEN_COVERAGE_KEYS))
def test_every_forbidden_key_raises_at_any_depth(key):
    with pytest.raises(ValueError, match="coverage rule was removed"):
        reject_coverage_keys({key: 1}, "x")
    with pytest.raises(ValueError, match=key):
        reject_coverage_keys({"tasks": {"t": {"options": [{key: 1}]}}}, "x")


def test_extra_keys_are_forbidden_only_where_asked():
    reject_coverage_keys({"coverage": {"lower_percentile": 1.0}}, "touch response curves")   # a different, unrelated meaning
    with pytest.raises(ValueError, match="coverage"):
        reject_coverage_keys({"coverage": {}}, "groups_maps", extra_keys=("coverage",))


def test_clean_mapping_passes():
    reject_coverage_keys({"tasks": {"a": {"options": {"iff_metric": "mean", "median_filter_size": 1}}}}, "x")


def test_the_checked_in_dag_files_hold_no_coverage_key():
    assert len(DAG_FILES) >= 3
    for path in DAG_FILES:
        DagConfigHandler(path)   # raises on a coverage key
        DagConfigModel(path)


@pytest.mark.parametrize("key,value", [("min_overlap_pct", 25), ("vertex_threshold_ratio", 0.25), ("vertex_threshold", 0.05)])
def test_dag_files_with_a_coverage_key_raise(tmp_path, key, value):
    text = (CONFIGS / "analyse_workflow_processing_dag.yaml").read_text(encoding="utf-8")
    yaml = YAML(typ="rt")
    data = yaml.load(text)
    data["tasks"]["spatial_tune_rf_contours"]["options"][key] = value
    bad = tmp_path / "dag.yaml"
    with open(bad, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)
    with pytest.raises(ValueError, match=key):
        DagConfigHandler(bad)
    with pytest.raises(ValueError, match=key):
        DagConfigModel(bad)

