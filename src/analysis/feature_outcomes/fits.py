"""Stages cross_fit_equations and cross_test_chance: one file per fit and per shuffle, a process pool of at most the configured workers.

Every file carries `grid_points_skipped`, the number of grid points of the equation search whose GLM could not be fitted and were skipped
(analysis.equation_search.terms.skipped_grid_points). A task that raises stops the stage (the other tasks are cancelled); no placeholder file is written.
The stages are resumable: a task whose file exists is not repeated (the input key of stage_state guards against stale files).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from pathlib import Path

import pandas as pd

from analysis.equation_search import chance_test as CT
from analysis.equation_search import fit_task as FT
from analysis.equation_search import settings as ES_SETTINGS
from analysis.equation_search import terms as ES_TERMS
from analysis.equation_search.config import load_config as load_equation_config
from analysis.feature_outcomes.common import folders_for, key_of, load_steps, sub_text, unit_name, write_json_atomic
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.pipeline import compute_limits as CL
from analysis.pipeline import stage_state as SS

_W: dict = {}


def fit_path(folder: Path, unit: str, outcome: str) -> Path:
    return folder / "cache" / f"{unit_name(unit)}__{outcome}.json"


def shuffle_path(folder: Path, unit: str, outcome: str, k: int) -> Path:
    return folder / "cache_perm" / f"{unit_name(unit)}__{outcome}__{k:02d}.json"


def _init(eq_config_path: str, groups_csv: str, outcomes_csv: str, idle: bool, out_folder: str) -> None:
    if idle:
        CL.apply_idle_priority()
    ES_SETTINGS.activate(load_equation_config(eq_config_path))
    _W["df"] = FT.load_all(groups_csv, outcomes_csv)
    _W["out"] = Path(out_folder)


def _log_to_file(line: str) -> None:
    with open(_W["out"] / "logs" / f"progress_{os.getpid()}.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")


def fit_one(task: tuple[str, str]) -> tuple[str, str, int, float]:
    unit, outcome = task
    target = fit_path(_W["out"], unit, outcome)
    if target.exists():
        return unit, outcome, json.loads(target.read_text(encoding="utf-8"))["grid_points_skipped"], 0.0
    t0 = time.time()
    ES_TERMS.reset_skipped_grid_points()
    phase1 = _W["out"] / "cache_phase1" / f"{unit_name(unit)}__{outcome}.p1.json"
    result = FT.run_task(_W["df"], unit, outcome, _log_to_file, lambda r1: write_json_atomic(phase1, r1))
    result["grid_points_skipped"] = ES_TERMS.skipped_grid_points()
    write_json_atomic(target, result)
    return unit, outcome, result["grid_points_skipped"], time.time() - t0


def shuffle_one(task: tuple[str, str, int]) -> tuple[str, str, int, int, float]:
    unit, outcome, k = task
    target = shuffle_path(_W["out"], unit, outcome, k)
    if target.exists():
        return unit, outcome, k, json.loads(target.read_text(encoding="utf-8"))["grid_points_skipped"], 0.0
    t0 = time.time()
    ES_TERMS.reset_skipped_grid_points()
    result = CT.run_shuffle(_W["df"], unit, outcome, k)
    result["grid_points_skipped"] = ES_TERMS.skipped_grid_points()
    write_json_atomic(target, result)
    return unit, outcome, k, result["grid_points_skipped"], time.time() - t0


def _run_pool(workers: int, init_args: tuple, fn, tasks: list, what: str) -> list:
    done, total, t0 = [], len(tasks), time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=init_args) as ex:
        futures = [ex.submit(fn, t) for t in tasks]
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, timeout=300, return_when=FIRST_EXCEPTION)
            for f in finished:
                if f.exception() is not None:
                    for p in pending:
                        p.cancel()
                    raise RuntimeError(f"{what}: a task failed") from f.exception()
                done.append(f.result())
            print(f"[{what}] {len(done)}/{total} done, {time.time() - t0:.0f} s", flush=True)
    return done


def fit_tasks(cfg: FeatureOutcomesConfig, outcomes: pd.DataFrame, eq_outcomes: list[str]) -> list[tuple[str, str, int]]:
    """(unit, outcome, groups with a value) of every fit of this run: all units in scope x all outcomes, minus the declared exclusions."""
    excluded = cfg.expected.excluded_pairs(eq_outcomes)
    unknown = [e for e in excluded if e[0] not in cfg.expected.units or e[1] not in eq_outcomes]
    if unknown:
        raise ValueError(f"expected.excluded_fits names unknown units or outcomes: {unknown}")
    tasks = []
    for u in cfg.scope.units:
        d = outcomes[outcomes.unit == u]
        if len(d) == 0:
            raise ValueError(f"{u}: no group outcomes")
        for o in eq_outcomes:
            if (u, o) not in excluded:
                tasks.append((u, o, int(d[o].notna().sum())))
    return sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))


def run_fits(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = CL.prepare_parent(cfg.compute, workers)
    out_info = SS.read_info(folders.outcomes)
    key = key_of("cross_fit_equations", config=sub_text(cfg, "equation_search"), outcomes=out_info["input_key"], excluded=sorted(map(list, cfg.expected.excluded_pairs([o.column for o in steps.equation.outcomes]))))
    dec = SS.begin(folders.fits, key, force, resumable=True)
    if dec is SS.Decision.SKIP:
        print(f"[cross_fit_equations] up to date: {folders.fits}", flush=True)
        return folders.fits
    for sub in ("cache", "cache_phase1", "logs"):
        (folders.fits / sub).mkdir(exist_ok=True)
    t0 = time.time()
    ES_SETTINGS.activate(steps.equation)
    outcomes = pd.read_csv(folders.outcomes / "group_outcomes.csv")
    eq_outcomes = [o.column for o in steps.equation.outcomes]
    tasks = fit_tasks(cfg, outcomes, eq_outcomes)
    init = (str(cfg.sub_config_paths["equation_search"]), str(folders.search / "groups.csv"), str(folders.outcomes / "group_outcomes.csv"),
            cfg.compute.idle_priority, str(folders.fits))
    res = _run_pool(workers, init, fit_one, [(u, o) for u, o, _ in tasks], "cross_fit_equations")
    skipped = {f"{u}||{o}": int(n) for u, o, n, _ in res if n}
    tiers = {}
    for u, o, n in tasks:
        tiers.setdefault(FT.tier_of(n), 0)
        tiers[FT.tier_of(n)] += 1
    SS.finish(folders.fits, key, {"fits": len(tasks), "tier_counts": tiers, "excluded_fits": sorted(map(list, cfg.expected.excluded_pairs([o.column for o in steps.equation.outcomes]))),
                                  "grid_points_skipped_total": int(sum(skipped.values())), "grid_points_skipped_by_fit": skipped,
                                  "seconds": round(time.time() - t0, 1), "workers": workers, "resumed": dec.value == "resume"})
    return folders.fits


def run_chance(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    workers = CL.prepare_parent(cfg.compute, workers)
    n_full = steps.equation.chance_test.n_shuffles
    if cfg.scope.chance_shuffles > n_full:
        raise ValueError(f"scope.chance_shuffles {cfg.scope.chance_shuffles} exceeds equation_search.chance_test.n_shuffles {n_full}")
    if cfg.scope.is_complete and cfg.scope.chance_shuffles != n_full:
        raise ValueError(f"a complete run needs scope.chance_shuffles = {n_full}, got {cfg.scope.chance_shuffles}")
    key = key_of("cross_test_chance", config=sub_text(cfg, "equation_search"), fits=SS.read_info(folders.fits)["input_key"], shuffles=cfg.scope.chance_shuffles)
    dec = SS.begin(folders.chance, key, force, resumable=True)
    if dec is SS.Decision.SKIP:
        print(f"[cross_test_chance] up to date: {folders.chance}", flush=True)
        return folders.chance
    for sub in ("cache_perm", "logs"):
        (folders.chance / sub).mkdir(exist_ok=True)
    t0 = time.time()
    ES_SETTINGS.activate(steps.equation)
    outcomes = pd.read_csv(folders.outcomes / "group_outcomes.csv")
    eq_outcomes = [o.column for o in steps.equation.outcomes]
    fits = [t for t in fit_tasks(cfg, outcomes, eq_outcomes) if FT.tier_of(t[2]) != "A"]
    # tier B first, then C (smaller fits first), as the sandbox did
    fits.sort(key=lambda t: (FT.tier_of(t[2]), t[0], t[1]))
    tasks = [(u, o, k) for u, o, _ in fits for k in range(cfg.scope.chance_shuffles)]
    init = (str(cfg.sub_config_paths["equation_search"]), str(folders.search / "groups.csv"), str(folders.outcomes / "group_outcomes.csv"),
            cfg.compute.idle_priority, str(folders.chance))
    res = _run_pool(workers, init, shuffle_one, tasks, "cross_test_chance") if tasks else []
    skipped = {f"{u}||{o}||{k}": int(n) for u, o, k, n, _ in res if n}
    SS.finish(folders.chance, key, {"fits_tested": len(fits), "shuffles_per_fit": cfg.scope.chance_shuffles, "shuffles_per_fit_complete_run": n_full,
                                    "complete": cfg.scope.chance_shuffles == n_full, "shuffle_files": len(tasks),
                                    "grid_points_skipped_total": int(sum(skipped.values())), "grid_points_skipped_by_shuffle": skipped,
                                    "seconds": round(time.time() - t0, 1), "workers": workers, "resumed": dec.value == "resume"})
    return folders.chance
