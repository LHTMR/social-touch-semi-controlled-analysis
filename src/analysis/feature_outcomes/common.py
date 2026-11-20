"""Shared helpers of the stage glue: output folders, loaded step configs, input keys, atomic writes, unit and file names."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from analysis.equation_search.config import EquationSearchConfig, load_config as load_equation_config
from analysis.feature_outcomes.config import FeatureOutcomesConfig
from analysis.pipeline import output_dirs as OD
from analysis.pipeline.stage_state import canonical_hash, file_sha256
from analysis.receptive_field_mapping.global_rf.config import GlobalRfConfig, load_config as load_global_config
from analysis.receptive_field_mapping.groups.config import TABLE_SOURCE_REPO, GroupsSearchConfig, load_config as load_search_config, with_repo_table
from analysis.receptive_field_mapping.groups.map_config import GroupMapConfig, load_config as load_map_config
from analysis.receptive_field_mapping.groups.outcome_config import GroupOutcomesConfig, load_config as load_outcome_config
from analysis.touch_analytics.single_touch.config import SingleTouchTableConfig, load_config as load_table_config

TEXT_COLUMNS = {"touch_ids": str, "row_indices": str, "touches": str}


@dataclass(frozen=True)
class StageFolders:
    table: Path
    global_rf: Path
    inputs: Path
    search: Path
    maps: Path
    outcomes: Path
    fits: Path
    chance: Path
    collect: Path
    verify: Path
    report: Path


def folders_for(cfg: FeatureOutcomesConfig, database_path: Path) -> StageFolders:
    """Output folders of this run: the LAYOUT folder of each node plus the scope's output suffix."""
    def of(rel: str) -> Path:
        p = OD.analysed_dir(database_path, rel)
        return p.with_name(p.name + cfg.scope.output_suffix)
    return StageFolders(of(OD.TOUCH_BUILD_TOUCH_TABLE), of(OD.SPATIAL_BUILD_GLOBAL_RF), of(OD.CROSS_FEATURE_OUTCOMES_INPUTS), of(OD.CROSS_SEARCH_GROUPS),
                        of(OD.CROSS_BUILD_GROUP_MAPS), of(OD.CROSS_BUILD_GROUP_OUTCOMES), of(OD.CROSS_FIT_EQUATIONS), of(OD.CROSS_TEST_CHANCE),
                        of(OD.CROSS_COLLECT_FEATURE_OUTCOMES), of(OD.CROSS_VERIFY_FEATURE_OUTCOMES), of(OD.CROSS_REPORT_FEATURE_OUTCOMES))


@dataclass(frozen=True)
class StepConfigs:
    table: SingleTouchTableConfig
    global_rf: GlobalRfConfig
    search: GroupsSearchConfig
    maps: GroupMapConfig
    outcomes: GroupOutcomesConfig
    equation: EquationSearchConfig


def load_steps(cfg: FeatureOutcomesConfig, folders: StageFolders) -> StepConfigs:
    """The step configs of this run. With inputs.table_source repo_built the group search, the global RF and the group outcomes read the table of the
    table stage of THIS run (folders.table / touch_table_all.csv)."""
    p = cfg.sub_config_paths
    steps = StepConfigs(load_table_config(p["single_touch_table"]), load_global_config(p["global_rf"]), load_search_config(p["groups_search"]),
                       load_map_config(p["groups_maps"]), load_outcome_config(p["group_outcomes"]), load_equation_config(p["equation_search"]))
    if steps.search.inputs.table_source != TABLE_SOURCE_REPO:
        return steps
    table = folders.table / "touch_table_all.csv"
    return replace(steps, search=with_repo_table(steps.search, table),
                   global_rf=replace(steps.global_rf, search=with_repo_table(steps.global_rf.search, table)),
                   outcomes=replace(steps.outcomes, global_rf=replace(steps.outcomes.global_rf, search=with_repo_table(steps.outcomes.global_rf.search, table))))


def unit_name(unit: str) -> str:
    return unit.replace(" ", "_")


def split_unit(unit: str) -> tuple[str, str]:
    neuron, contact = unit.split()
    return neuron, contact


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def write_csv_new(df: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    df.to_csv(path, index=False)


def read_groups(folder: Path) -> pd.DataFrame:
    return pd.read_csv(Path(folder) / "groups.csv", dtype=TEXT_COLUMNS)


def sub_text(cfg: FeatureOutcomesConfig, *names: str) -> dict[str, str]:
    return {n: cfg.sub_config_text(n) for n in names}


def stat_key(path: Path) -> list:
    st = Path(path).stat()
    return [Path(path).name, st.st_size, st.st_mtime_ns]


def key_of(stage: str, **parts: Any) -> str:
    return canonical_hash({"stage": stage, **parts})


def sha_of_files(paths: Mapping[str, Path]) -> dict[str, str]:
    return {k: file_sha256(Path(v)) for k, v in sorted(paths.items())}
