"""inputs_manifest.json: everything that determines the result of this run, recorded before the heavy stages start.

Versions of Python and the numerical libraries, the git commit and whether the working tree was clean, SHA-256 of every input file the chain reads
(frozen single-touch tables, the single-touch maps and sessions of every unit in scope, the frozen single-touch list), the text of every config file
(config snapshot), the coverage rule (none: share_rules = 0, a vertex pressed by one single touch keeps its value), the worker cap and the finished upstream stages. Nothing is guessed: a missing file raises.
"""
from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import scipy
import sklearn

from analysis.feature_outcomes.common import StageFolders, StepConfigs, sha_of_files, split_unit
from analysis.feature_outcomes.config import FeatureOutcomesConfig
from analysis.pipeline.stage_state import file_sha256, read_info
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups.config import TABLE_SOURCE_REPO


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def git_state() -> dict:
    root = repo_root()

    def run(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
        return r.stdout.strip()
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "working_tree_clean": status == "",
            "changed_files": [ln[3:] for ln in status.splitlines()]}


def unit_input_files(steps: StepConfigs, unit: str) -> dict[str, Path]:
    """Every file one unit reads: its published session, its single-touch matrices, its single-touch maps (and, for the reprocessed neuron, the raw-max file)."""
    neuron, contact = split_unit(unit)
    results = steps.maps.results_dir_of(neuron)
    files = {f"session::{unit}": results / "_sessions" / f"{neuron}_{contact}.pkl", f"single_touch_matrices::{neuron}": results / "_touch" / f"{neuron}.pkl"}
    m = steps.outcomes.maps
    if neuron == steps.search.inputs.reprocessed_neuron:
        files[f"single_touch_maps::{unit}"] = Path(m.reprocessed_file.format(neuron=neuron, contact=contact))
        files[f"raw_max_iff::{neuron}"] = Path(steps.outcomes.raw_max.reprocessed_vertex_file.format(neuron=neuron))
    else:
        _, tab = FI.unit_tables(steps.search)[unit]
        for source in sorted(tab.source.unique()):
            if source not in m.file_by_source:
                raise ValueError(f"{unit}: single-touch map source {source!r} is not in group_outcomes.single_touch_maps.file_by_source")
            files[f"single_touch_maps::{unit}::{source}"] = m.sandbox_cache_dir / m.file_by_source[source].format(neuron=neuron, contact=contact)
    return files


def single_touch_table_files(steps: StepConfigs) -> dict[str, str]:
    """SHA-256 of the single-touch table(s) the units are read from: the repo-built table, or (LEGACY source) the two frozen tables of the 2026-11-19 run."""
    inp = steps.search.inputs
    if inp.table_source == TABLE_SOURCE_REPO:
        return {"repo_single_touch_table": file_sha256(inp.repo_table)}
    return {"frozen_table_old": file_sha256(inp.frozen_table_old), "frozen_table_st1801": file_sha256(inp.frozen_table_st1801)}


def all_input_files(cfg: FeatureOutcomesConfig, steps: StepConfigs) -> dict[str, Path]:
    inp = steps.search.inputs
    files: dict[str, Path] = {"frozen_single_touch_list": steps.table.frozen_touch_list.path}
    if inp.table_source == TABLE_SOURCE_REPO:
        files["repo_single_touch_table"] = inp.repo_table
    else:
        files.update({"frozen_table_old": inp.frozen_table_old, "frozen_table_st1801": inp.frozen_table_st1801})
    for u in cfg.scope.units:
        files.update(unit_input_files(steps, u))
    missing = [k for k, p in files.items() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"input files missing: {missing}")
    return files


def upstream_keys(folders: StageFolders) -> dict[str, str]:
    """Keys of the finished stages the manifest depends on (the repo-built single-touch table and the global receptive fields)."""
    return {"touch_table": read_info(folders.table)["input_key"], "global_rf": read_info(folders.global_rf)["input_key"]}


def manifest_key_parts(cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders) -> dict:
    """What decides the manifest key: scope, input file hashes, library versions, upstream keys. Configs are not part of it (each stage keys on its own configs)."""
    return {"scope": {"units": list(cfg.scope.units), "chance_shuffles": cfg.scope.chance_shuffles, "suffix": cfg.scope.output_suffix},
            "inputs": sha_of_files(all_input_files(cfg, steps)), "versions": versions(), "upstream": upstream_keys(folders)}


def versions() -> dict:
    import ruamel.yaml
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "ruamel.yaml": ruamel.yaml.__version__}


def build_manifest(cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders, workers: int, key_parts: Mapping) -> dict:
    return {
        "run": {"config_file": str(cfg.path), "config_text_sha256": cfg.text_sha256, "scope_units": list(cfg.scope.units), "scope_is_complete": cfg.scope.is_complete,
                "chance_shuffles_in_this_run": cfg.scope.chance_shuffles, "chance_shuffles_complete": steps.equation.chance_test.n_shuffles,
                "output_suffix": cfg.scope.output_suffix},
        "versions": key_parts["versions"], "git": git_state(),
        "compute": {"max_workers_config": cfg.compute.max_workers, "idle_priority": cfg.compute.idle_priority, "workers_this_run": workers, "blas_threads_per_worker": 1},
        "coverage": {"rule": "none: a vertex pressed by at least one single touch keeps its value", "min_single_touches_per_vertex": 1, "share_rules": 0},
        "input_files_sha256": key_parts["inputs"],
        "upstream_stage_keys": key_parts["upstream"],
        "config_snapshot": {"feature_outcomes": cfg.path.read_text(encoding="utf-8"), **{n: cfg.sub_config_text(n) for n in cfg.sub_config_paths}},
        "config_files_sha256": {n: file_sha256(p) for n, p in cfg.sub_config_paths.items()},
    }
