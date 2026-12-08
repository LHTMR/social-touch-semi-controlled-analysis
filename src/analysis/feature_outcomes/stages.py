"""The stages of the feature-outcome chain up to the group outcomes. Each function takes the run config and the data root, decides through
analysis.pipeline.stage_state whether to run, resume or skip, writes only into its own output folder and finishes with stage_info.json (input key, counts,
statuses, hashes of what it wrote). Anything unexpected raises; nothing is filled in or silently dropped.
"""
from __future__ import annotations

import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.feature_outcomes import inputs_manifest as IM
from analysis.feature_outcomes.common import (StageFolders, StepConfigs, folders_for, key_of, load_steps, read_groups, split_unit, stat_key, sub_text,
                                              write_csv_new, write_json_atomic)
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.pipeline import compute_limits as CL
from analysis.pipeline import stage_state as SS
from analysis.receptive_field_mapping.global_rf import stage as GST
from analysis.receptive_field_mapping.global_rf.small_large import STATUS_OK, UnitRf
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups import map_stage as MS
from analysis.receptive_field_mapping.groups import outcome_stage as OS
from analysis.receptive_field_mapping.groups import search_stage as SST
from analysis.touch_analytics.single_touch import validity as VAL
from analysis.touch_analytics.single_touch.build import build_tables
from analysis.touch_analytics.single_touch.session_io import resolve_data_root, session_files


# ---------------------------------------------------------------- worker initialisers (module level so that they pickle)
def _init_idle(idle: bool) -> None:
    if idle:
        CL.apply_idle_priority()


def _init_idle_memo(idle: bool, memoise: bool) -> None:
    _init_idle(idle)
    MS.init_worker(memoise)


def _setup(cfg: FeatureOutcomesConfig, workers: int) -> int:
    return CL.prepare_parent(cfg.compute, workers)


def _hash_tree_files(folder: Path, names: list[str]) -> dict[str, str]:
    return {n: SS.file_sha256(folder / n) for n in names}


# ---------------------------------------------------------------- stage: single-touch table
def table_key(cfg: FeatureOutcomesConfig, steps: StepConfigs, data_root: Path) -> str:
    files = [session_files(steps.table, data_root, n) for n in cfg.scope.neurons]
    return key_of("touch_build_touch_table", config=sub_text(cfg, "single_touch_table"), neurons=list(cfg.scope.neurons),
                  files=[[stat_key(f.series), stat_key(f.summary)] for f in files])


def run_table(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    """Single-touch table of the neurons in scope (tap fall speed, stroke contact speed, depth, area, validity) from the repo's series and Kinect data."""
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    data_root = resolve_data_root(steps.table)
    key = table_key(cfg, steps, data_root)
    if SS.begin(folders.table, key, force) is SS.Decision.SKIP:
        print(f"[touch_build_touch_table] up to date: {folders.table}", flush=True)
        return folders.table
    t0 = time.time()
    full = set(cfg.scope.neurons) == set(steps.table.neurons)
    res = build_tables(steps.table, folders.table, workers, data_root, neurons=None if full else cfg.scope.neurons)
    t = res.table
    SS.finish(folders.table, key, {
        "scope_neurons": list(cfg.scope.neurons), "complete": full, "seconds": round(time.time() - t0, 1),
        "single_touches": int(len(t)), "valid": int(t.valid.sum()), "invalid_by_contact_type_and_reason": VAL.count_by_reason(res.invalid),
        "by_neuron_and_contact": {f"{n} {c}": {"single_touches": int(len(d)), "valid": int(d.valid.sum())} for (n, c), d in t.groupby(["neuron_id", "contact_type"])},
        "excluded_single_touches": [{"touch_id": x.touch_id, "reason": x.reason} for x in steps.table.excluded_single_touches if x.touch_id.split("_")[0] in cfg.scope.neurons],
        "files_sha256": {Path(v[0]).name: v[1] for v in res.written.values()}})
    return folders.table


# ---------------------------------------------------------------- stage: global receptive field (small / large contact)
def global_rf_key(cfg: FeatureOutcomesConfig, steps: StepConfigs) -> str:
    declared = _large_start_uncovered(cfg)
    extra = {"large_start_uncovered": declared} if declared else {}      # absent when empty, so the keys of finished runs without a declaration stay the same
    return key_of("spatial_build_global_rf", config=sub_text(cfg, "global_rf", "groups_maps", "groups_search"), units=list(cfg.scope.units),
                  tables=IM.single_touch_table_files(steps), **extra)


def _large_start_uncovered(cfg: FeatureOutcomesConfig) -> dict[str, str]:
    """unit -> reason, the declared units of this run whose large-contact half has no outline because its start cell has no value under the coverage rule."""
    return {d.unit: d.reason for d in cfg.expected.large_start_uncovered_units if d.unit in cfg.scope.units}


def _half_row(unit: str, h) -> dict:
    return {"unit": unit, "half": h.half, "single_touches": int(h.n), "status": h.status, "reason": h.reason,
            **({f"cells_{k}": int(h.masks[k].sum()) for k in ("core", "mid", "foot")} if h.masks is not None else {f"cells_{k}": None for k in ("core", "mid", "foot")})}


def run_global_rf(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    """Small- and large-contact outlines of every unit in scope (single touch area below / at least the split threshold)."""
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    key = global_rf_key(cfg, steps)
    if SS.begin(folders.global_rf, key, force) is SS.Decision.SKIP:
        print(f"[spatial_build_global_rf] up to date: {folders.global_rf}", flush=True)
        return folders.global_rf
    t0 = time.time()
    units = list(cfg.scope.units)
    rfs = GST.build_unit_rfs(steps.global_rf, units, workers, initializer=partial(_init_idle_memo, cfg.compute.idle_priority),
                         large_start_uncovered=_large_start_uncovered(cfg))
    rows = []
    for ur in rfs:
        neuron, contact = split_unit(ur.unit)
        with open(folders.global_rf / f"unit_{neuron}_{contact}.pkl", "xb") as f:
            pickle.dump(ur, f, protocol=4)
        rows += [_half_row(ur.unit, ur.small) | {"cell_area_mm2": float(np.prod(ur.cell_mm))}, _half_row(ur.unit, ur.large) | {"cell_area_mm2": float(np.prod(ur.cell_mm))}]
    summary = pd.DataFrame(rows)
    write_csv_new(summary, folders.global_rf / "unit_summary.csv")
    SS.finish(folders.global_rf, key, {"units": units, "seconds": round(time.time() - t0, 1), "workers": workers,
                                       "status_counts": {f"{h}:{s}": int(n) for (h, s), n in summary.groupby(["half", "status"]).size().items()},
                                       "units_without_small_outline": sorted(summary[(summary.half == "small") & (summary.status != STATUS_OK)].unit),
                                       "files_sha256": _hash_tree_files(folders.global_rf, ["unit_summary.csv"])})
    return folders.global_rf


def load_unit_rfs(folders: StageFolders, units: list[str]) -> dict[str, UnitRf]:
    out = {}
    for u in units:
        neuron, contact = split_unit(u)
        with open(folders.global_rf / f"unit_{neuron}_{contact}.pkl", "rb") as f:
            out[u] = pickle.load(f)
        if out[u].unit != u:
            raise ValueError(f"{u}: pickle holds {out[u].unit}")
    return out


# ---------------------------------------------------------------- stage: inputs manifest
def run_inputs(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    parts = IM.manifest_key_parts(cfg, steps, folders)
    key = key_of("cross_feature_outcomes_inputs", **parts)
    if SS.begin(folders.inputs, key, force) is SS.Decision.SKIP:
        print(f"[cross_feature_outcomes_inputs] up to date: {folders.inputs}", flush=True)
        return folders.inputs
    manifest = IM.build_manifest(cfg, steps, folders, workers, parts)
    write_json_atomic(folders.inputs / "inputs_manifest.json", manifest)
    SS.finish(folders.inputs, key, {"scope_units": list(cfg.scope.units), "n_input_files": len(manifest["input_files_sha256"]),
                                    "git_commit": manifest["git"]["commit"], "git_working_tree_clean": manifest["git"]["working_tree_clean"],
                                    "files_sha256": _hash_tree_files(folders.inputs, ["inputs_manifest.json"])})
    return folders.inputs


def manifest_key(folders: StageFolders) -> str:
    return SS.read_info(folders.inputs)["input_key"]


# ---------------------------------------------------------------- stage: group search
def run_search(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    """Groups of 5 single touches of every unit in scope: deterministic search with a fixed step budget, every unit alone."""
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    key = key_of("cross_search_groups", config=sub_text(cfg, "groups_search"), manifest=manifest_key(folders), units=list(cfg.scope.units))
    if SS.begin(folders.search, key, force) is SS.Decision.SKIP:
        print(f"[cross_search_groups] up to date: {folders.search}", flush=True)
        return folders.search
    t0 = time.time()
    s = steps.search
    tabs = FI.unit_tables(s)
    units = list(cfg.scope.units)
    unknown = [u for u in units if u not in tabs]
    if unknown:
        raise ValueError(f"units not in the single-touch table: {unknown}")
    order = sorted(units, key=lambda u: -len(tabs[u][1]))
    with ProcessPoolExecutor(workers, initializer=partial(_init_idle, cfg.compute.idle_priority)) as ex:
        res = {u: (g, info) for u, g, info in ex.map(SST.search_one_unit, [(s, u) for u in order], chunksize=1)}
    parts = [SST.groups_frame(s, u, res[u][0]) for u in sorted(units)]
    groups = pd.concat(parts, ignore_index=True)
    allt = [t for x in groups.touch_ids for t in x.split()]
    if not (len(allt) == len(set(allt)) == 5 * len(groups)):
        raise ValueError("single touches are not distinct across groups")
    write_csv_new(groups, folders.search / "groups.csv")
    per_unit = {u: {"groups": len(res[u][0]), "bound": int(res[u][1]["bound"]), "start": str(res[u][1]["start"]), "start_count": int(res[u][1]["start_count"]),
                    "last_improvement_iteration": int(res[u][1]["trajectory"][-1][0]), "seed": int(res[u][1]["seed"])} for u in sorted(units)}
    write_json_atomic(folders.search / "s1_summary.json", {"iterations": s.search_steps, "units": len(units), "groups": len(groups), "per_unit": per_unit})
    write_json_atomic(folders.search / "search_budget.json", {"iterations": s.search_steps, "seed_rule": s.seed_rule,
                                                                "spread_limits": {"velocity_mm_s": s.spread_velocity_mm_s, "depth_mm": s.spread_depth_mm, "log10_area": s.spread_log10_area}})
    SS.finish(folders.search, key, {"units": units, "groups": int(len(groups)), "groups_per_unit": {u: per_unit[u]["groups"] for u in sorted(units)},
                                    "seconds": round(time.time() - t0, 1), "workers": workers,
                                    "files_sha256": _hash_tree_files(folders.search, ["groups.csv", "s1_summary.json", "search_budget.json"])})
    return folders.search


# ---------------------------------------------------------------- stage: group maps
def run_maps(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    """Map and area-curve outline of every group of 5 single touches (every group alone)."""
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    search_info = SS.read_info(folders.search)
    key = key_of("cross_build_group_maps", config=sub_text(cfg, "groups_maps"), manifest=manifest_key(folders), search=search_info["input_key"])
    if SS.begin(folders.maps, key, force) is SS.Decision.SKIP:
        print(f"[cross_build_group_maps] up to date: {folders.maps}", flush=True)
        return folders.maps
    t0 = time.time()
    groups = read_groups(folders.search)
    records = MS.build_group_maps(steps.maps, groups, workers, initializer=partial(_init_idle_memo, cfg.compute.idle_priority))
    (folders.maps / "_cache").mkdir(exist_ok=True)
    (folders.maps / "_rows").mkdir(exist_ok=True)
    for r in records:
        with open(folders.maps / "_cache" / f"{r.key}.pkl", "xb") as f:
            pickle.dump(r, f, protocol=4)
        write_json_atomic(folders.maps / "_rows" / f"{r.key}.json", {"unit": r.unit, "group_id": r.group_id, "status": r.map_status, "n": r.n,
                                                                  "area_mm2": r.area_mm2})
    SS.finish(folders.maps, key, {"groups": len(records), "map_status_counts": {s: int(sum(1 for r in records if r.map_status == s)) for s in sorted({r.map_status for r in records})},
                                  "seconds": round(time.time() - t0, 1), "workers": workers})
    return folders.maps


def load_records(folders: StageFolders, groups: pd.DataFrame) -> dict:
    """Every group record of the maps folder, indexed by (unit, group_id); must be exactly the groups of the table."""
    out = {}
    for p in sorted((folders.maps / "_cache").glob("*.pkl")):
        with open(p, "rb") as f:
            rec = pickle.load(f)
        out[(rec.unit, rec.group_id)] = rec
    need = {(r.unit, int(r.group_id)) for r in groups.itertuples()}
    if set(out) != need:
        raise ValueError(f"group maps on disk differ from the groups table: {len(set(out) - need)} extra, {len(need - set(out))} missing")
    return out


# ---------------------------------------------------------------- stage: group outlines and outcomes
def run_outcomes(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    """Outlines grown inside the unit's small-contact foot, zone firing and areas of every group (7 outcomes with the raw maximum)."""
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = _setup(cfg, workers)
    key = key_of("cross_build_group_outcomes", config=sub_text(cfg, "group_outcomes", "global_rf", "groups_maps", "groups_search"), manifest=manifest_key(folders),
                 maps=SS.read_info(folders.maps)["input_key"], global_rf=SS.read_info(folders.global_rf)["input_key"])
    if SS.begin(folders.outcomes, key, force) is SS.Decision.SKIP:
        print(f"[cross_build_group_outcomes] up to date: {folders.outcomes}", flush=True)
        return folders.outcomes
    t0 = time.time()
    groups = read_groups(folders.search)
    records = load_records(folders, groups)
    rfs = load_unit_rfs(folders, list(cfg.scope.units))
    out, infos = OS.build_group_outcomes(steps.outcomes, groups, records, rfs, workers, initializer=partial(_init_idle, cfg.compute.idle_priority))
    write_csv_new(out, folders.outcomes / "group_outcomes.csv")
    write_csv_new(infos, folders.outcomes / "footseed_groups.csv")
    missing = OS.missing_zone_values(out)
    write_csv_new(missing, folders.outcomes / "missing_zone_values.csv")
    SS.finish(folders.outcomes, key, {
        "groups": int(len(out)), "outline_status_counts": OS.outcome_status_counts(infos), "start_rule_counts": {str(k): int(v) for k, v in out.start_rule.value_counts().items()},
        "units_without_reference_outline": sorted(out[out.start_rule == OS.START_NONE].unit.unique()),
        "blank_outcomes": {c: int(out[c].isna().sum()) for c in [*OS.OUTCOME_COLUMNS, "area_core_mm2", "area_mid_mm2", "area_foot_mm2"] if not c.startswith("n_finite")},
        "groups_with_missing_zone_value": int(len(missing)), "seconds": round(time.time() - t0, 1), "workers": workers,
        "files_sha256": _hash_tree_files(folders.outcomes, ["group_outcomes.csv", "footseed_groups.csv", "missing_zone_values.csv"])})
    return folders.outcomes
