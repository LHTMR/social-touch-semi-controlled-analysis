"""scripts/run_feature_outcomes_p7.py: the gates and the node lists of the P7 run (nothing is started here)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_feature_outcomes_p7", ROOT / "scripts" / "run_feature_outcomes_p7.py")
P7 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = P7
spec.loader.exec_module(P7)


def test_dag_files_hold_exactly_the_planned_nodes():
    P7.check_dag_files(16)
    assert len(P7.CHAIN_NODES) == 11 and len(P7.UPSTREAM_NODES) == 4


def test_chain_node_order_follows_the_dependencies():
    tasks = P7._tasks(P7.CHAIN_DAG)
    seen = set()
    for name in P7.CHAIN_NODES:
        assert set(tasks[name]["depends_on"]) <= seen | set(), (name, list(tasks[name]["depends_on"]), seen)
        seen.add(name)


def test_run_config_is_the_complete_production_run():
    assert P7.check_run_config() == 16


def test_log_folder_must_exist_and_lie_outside_the_repository(tmp_path):
    P7.check_log_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        P7.check_log_dir(tmp_path / "missing")
    with pytest.raises(ValueError, match="outside"):
        P7.check_log_dir(ROOT / "docs")


def test_child_environment_pins_one_blas_thread_and_this_worktree():
    env = P7.child_environment()
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["PYTHONPATH"] == str(ROOT / "src")


def test_a_tampered_chain_dag_is_refused(tmp_path, monkeypatch):
    text = P7.CHAIN_DAG.read_text(encoding="utf-8").replace("workers: 16", "workers: 17", 1)
    bad = tmp_path / "chain.yaml"
    bad.write_text(text, encoding="utf-8")
    monkeypatch.setattr(P7, "CHAIN_DAG", bad)
    with pytest.raises(ValueError, match="workers"):
        P7.check_dag_files(16)


def test_upstream_feature_extraction_has_its_input_providers_without_forcing():
    up = P7._tasks(P7.UPSTREAM_DAG)
    assert list(up["stimulus_extract_features"]["depends_on"]) == ["touch_compute_series"]
    assert list(up["touch_compute_series"]["depends_on"]) == ["touch_prepare_sessions"]
    for name in ("touch_prepare_sessions", "touch_compute_series", "spatial_extract_boundary__radial"):
        assert up[name]["options"]["force_processing"] is False
    assert up["stimulus_extract_features"]["options"]["force_processing"] is True


def test_upstream_provider_forced_is_refused(tmp_path, monkeypatch):
    bad = tmp_path / "up.yaml"
    bad.write_text(P7.UPSTREAM_DAG.read_text(encoding="utf-8").replace("force_processing: false", "force_processing: true", 1), encoding="utf-8")
    monkeypatch.setattr(P7, "UPSTREAM_DAG", bad)
    with pytest.raises(ValueError, match="force_processing"):
        P7.check_dag_files(16)
