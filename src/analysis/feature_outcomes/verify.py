"""Stage cross_verify_feature_outcomes: final checks of the whole chain. Any failed check raises (nothing is written then); verify.json records what was checked.

Ported from the sandbox s9_verify.py with the additions of the plan: declared-versus-actual lists in both directions (units without a small-contact outline,
excluded fits, skipped grid points), input hashes and config snapshot compared with the inputs manifest, the repo-built single-touch table compared with the frozen
tables, the counted skipped grid points of every fit and shuffle, and the scope of the run (a partial run is labelled partial, never passed off as complete).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.equation_search import fit_task as FT
from analysis.equation_search import settings as ES_SETTINGS
from analysis.equation_search import terms as ES_TERMS
from analysis.feature_outcomes import fits as FITS
from analysis.feature_outcomes import inputs_manifest as IM
from analysis.feature_outcomes.common import StageFolders, StepConfigs, folders_for, key_of, load_steps, read_groups, sha_of_files, split_unit, write_json_atomic
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.pipeline import stage_state as SS
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups.config import TABLE_SOURCE_REPO
from analysis.receptive_field_mapping.groups import outcome_stage as OS
from analysis.receptive_field_mapping.groups import outcomes as OC
from analysis.receptive_field_mapping.groups import search as K

TABLE_COLUMNS = ("tap_fall_speed", "stroke_contact_speed", "touch_depth_along_normal", "touch_area")
TABLE_RTOL = 1e-9


class Check:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, ok: bool, message: str) -> None:
        self.n += 1
        if not ok:
            raise ValueError(f"verify failed: {message}")


def check_stage_hashes(chk: Check, folders: StageFolders) -> dict:
    """Every stage folder is finished and the files its stage_info.json lists still have the recorded SHA-256."""
    out = {}
    for name in ("table", "global_rf", "inputs", "search", "maps", "outcomes", "fits", "chance", "collect"):
        folder = getattr(folders, name)
        info = SS.read_info(folder)
        chk(not (folder / SS.PROGRESS_NAME).exists(), f"{name}: unfinished work marker present")
        for rel, want in info.get("files_sha256", {}).items():
            chk(SS.file_sha256(folder / rel) == want, f"{name}: {rel} changed since the stage finished")
        out[name] = info["input_key"]
    return out


def check_groups(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders, groups: pd.DataFrame) -> dict:
    tabs = FI.unit_tables(steps.search)
    summ = json.loads((folders.search / "s1_summary.json").read_text(encoding="utf-8"))
    lim = steps.search.spread_limits
    chk(sorted(groups.unit.unique()) == sorted(cfg.scope.units), "units in groups.csv differ from the units in scope")
    reproc = steps.search.inputs.reprocessed_neuron
    ids_new = set(FI.load_reprocessed(steps.search).touch_id)
    counts = {}
    for u in cfg.scope.units:
        src, d = tabs[u]
        neuron, contact = split_unit(u)
        P = FI.features(d, contact)
        pos = {t: i for i, t in enumerate(d.touch_id)}
        gg = groups[groups.unit == u]
        members = [[pos[t] for t in s.split()] for s in gg.touch_ids]     # KeyError = not a valid single touch of the unit
        chk(K.validate(members, P, lim) == 5 * len(gg), f"{u}: group validation")
        chk(len(gg) == summ["per_unit"][u]["groups"] and len(gg) <= summ["per_unit"][u]["bound"], f"{u}: group count against the summary and its upper bound")
        chk(len(gg) == cfg.expected.groups_per_unit[u], f"{u}: {len(gg)} groups, expected.groups_per_unit says {cfg.expected.groups_per_unit[u]}")
        if neuron == reproc:
            chk(all(t in ids_new for s in gg.touch_ids for t in s.split()), f"{u}: group member outside the reprocessed-scan table")
        counts[u] = int(len(gg))
    return counts


def check_determinism(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, groups: pd.DataFrame) -> list[str]:
    tabs = FI.unit_tables(steps.search)
    small = sorted(cfg.scope.units, key=lambda u: (len(tabs[u][1]), u))[: cfg.verify.determinism_rerun_units]
    for u in small:
        neuron, contact = split_unit(u)
        _, d = tabs[u]
        gl, _ = K.search_unit(FI.features(d, contact), steps.search.spread_limits, neuron, contact, steps.search.search_steps)
        chk([" ".join(d.iloc[x].touch_id) for x in gl] == list(groups[groups.unit == u].touch_ids), f"{u}: the search repeated now gives different groups")
    return small


def check_outcomes(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders, groups: pd.DataFrame, out: pd.DataFrame) -> dict:
    chk(len(out) == len(groups) and (out.unit.values == groups.unit.values).all() and (out.group_id.values == groups.group_id.values).all(), "outcome rows differ from the groups table")
    outcome_cols = [o.column for o in steps.equation.outcomes]
    for c in outcome_cols:
        chk(c in out.columns, f"outcome column {c} missing")
    chk(bool(np.isfinite(out["own__max_iff_raw_hz"]).all()), "maximum raw IFF is blank in some group")
    # units without a small-contact outline: declared (feature_outcomes.yaml), configured (group_outcomes.yaml), actual (global RF) and used (groups with status no_reference_outline) agree, in both directions
    summary = pd.read_csv(folders.global_rf / "unit_summary.csv")
    actual_no_small = sorted(summary[(summary.half == "small") & (summary.status != "ok")].unit)
    declared = sorted(d.unit for d in cfg.expected.no_small_outline_units if d.unit in cfg.scope.units)
    configured = sorted(u for u in steps.outcomes.no_small_outline_units if u in cfg.scope.units)
    used = sorted(out[out.start_rule == OS.START_NONE].unit.unique())
    status_units = sorted(out[out.footseed_status == OC.STATUS_NO_REFERENCE_OUTLINE].unit.unique())
    chk(used == status_units, f"start rule none {used} and outline status no_reference_outline {status_units} differ")
    blank_cols = [c for c in outcome_cols if c not in cfg.expected.outline_free_outcomes]
    chk(bool(out.loc[out.unit.isin(declared), blank_cols].isna().all().all()), "an outline outcome of a unit without a small-contact outline is not blank")
    chk(actual_no_small == declared == configured == used, f"units without a small-contact outline: actual {actual_no_small}, declared {declared}, configured {configured}, start rule used {used}")
    return {"map_status": {str(k): int(v) for k, v in out.map_status.value_counts().items()}, "outline_status": {str(k): int(v) for k, v in out.footseed_status.value_counts().items()},
            "start_rule": {str(k): int(v) for k, v in out.start_rule.value_counts().items()}, "blank_outcomes": {c: int(out[c].isna().sum()) for c in outcome_cols},
            "units_without_small_outline_actual": actual_no_small, "units_without_small_outline_declared": declared}


def check_fits(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders, out: pd.DataFrame) -> dict:
    eq_outcomes = [o.column for o in steps.equation.outcomes]
    n_full = steps.equation.chance_test.n_shuffles
    tasks = FITS.fit_tasks(cfg, out, eq_outcomes)
    want_fits = {(u, o) for u, o, _ in tasks}
    all_possible = {(u, o) for u in cfg.scope.units for o in eq_outcomes}
    on_disk = {p.name for p in (folders.fits / "cache").glob("*.json")}
    expect_names = {FITS.fit_path(folders.fits, u, o).name for u, o in want_fits}
    chk(on_disk == expect_names, f"fit files on disk differ from the fits expected (extra {sorted(on_disk - expect_names)[:3]}, missing {sorted(expect_names - on_disk)[:3]})")
    declared_excl = {p for p in cfg.expected.excluded_pairs(eq_outcomes) if p[0] in cfg.scope.units}
    chk(all_possible - want_fits == declared_excl, "excluded fits: declared and actual differ")
    skipped_actual, tiers = {}, {}
    shuffle_names = set()
    for u, o, n in tasks:
        r = json.loads(FITS.fit_path(folders.fits, u, o).read_text(encoding="utf-8"))
        chk(r["phase"] == 2 and r["unit"] == u and r["outcome"] == o and r["n_used"] == n, f"{u} {o}: fit file identity or group count differs")
        chk(isinstance(r["grid_points_skipped"], int) and r["grid_points_skipped"] >= 0, f"{u} {o}: grid_points_skipped missing or invalid")
        if r["grid_points_skipped"]:
            skipped_actual[(u, o, -1)] = r["grid_points_skipped"]
        tier = FT.tier_of(n)
        chk(r["tier"] == tier, f"{u} {o}: tier {r['tier']} but {n} groups give tier {tier}")
        tiers[tier] = tiers.get(tier, 0) + 1
        if tier != "A":
            for k in range(cfg.scope.chance_shuffles):
                p = FITS.shuffle_path(folders.chance, u, o, k)
                chk(p.is_file(), f"shuffle missing: {p.name}")
                shuffle_names.add(p.name)
                s = json.loads(p.read_text(encoding="utf-8"))
                chk(s["shuffle"] == k and isinstance(s["grid_points_skipped"], int) and s["grid_points_skipped"] >= 0, f"{p.name}: identity or skip count invalid")
                if s["grid_points_skipped"]:
                    skipped_actual[(u, o, k)] = s["grid_points_skipped"]
    disk_perm = {p.name for p in (folders.chance / "cache_perm").glob("*.json")}
    chk(disk_perm == shuffle_names, f"shuffle files on disk differ from the shuffles expected (extra {sorted(disk_perm - shuffle_names)[:3]})")
    declared_skip = {(d.unit, d.outcome, d.shuffle): d.count for d in cfg.expected.skipped_grid_points if d.unit in cfg.scope.units}
    chk(skipped_actual == declared_skip, f"skipped grid points: actual {skipped_actual}, declared {declared_skip}")
    tables = folders.collect / "tables"
    ft = pd.read_csv(tables / "fits_per_unit_outcome.csv")
    chk(len(ft) == len(tasks), "fits table rows")
    pf = json.loads((tables / "page_fits.json").read_text(encoding="utf-8"))
    chk(len(pf) == len(tasks), "page_fits rows")
    return {"fits": len(tasks), "tier_counts": tiers, "shuffle_files": len(shuffle_names), "shuffles_per_fit_in_this_run": cfg.scope.chance_shuffles, "shuffles_per_fit_complete_run": n_full,
            "excluded_fits_declared": sorted(map(list, declared_excl)), "skipped_grid_points_actual": [[*k, v] for k, v in sorted(skipped_actual.items())],
            "skipped_grid_points_declared": [[*k, v] for k, v in sorted(declared_skip.items())]}


def check_refits(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders, df: pd.DataFrame, out: pd.DataFrame) -> list[dict]:
    eq_outcomes = [o.column for o in steps.equation.outcomes]
    cand = sorted((n, u, o) for u, o, n in FITS.fit_tasks(cfg, out, eq_outcomes) if FT.tier_of(n) == "B")
    done = []
    for n, u, o in cand[: cfg.verify.refit_count]:
        t0 = time.time()
        ES_TERMS.reset_skipped_grid_points()
        r = FT.run_task(df, u, o, lambda s: None, lambda r1: None)
        c = json.loads(FITS.fit_path(folders.fits, u, o).read_text(encoding="utf-8"))
        chk(r["final"]["equation"] == c["final"]["equation"], f"{u} {o}: refit equation differs")
        chk(abs(float(r["final"]["cv_r2_nested"]) - float(c["final"]["cv_r2_nested"])) <= cfg.verify.refit_tolerance, f"{u} {o}: refit nested score differs")
        chk(ES_TERMS.skipped_grid_points() == c["grid_points_skipped"], f"{u} {o}: refit skipped {ES_TERMS.skipped_grid_points()} grid points, stored {c['grid_points_skipped']}")
        done.append({"unit": u, "outcome": o, "n": n, "seconds": round(time.time() - t0)})
    chk(len(done) == min(cfg.verify.refit_count, len(cand)), "refits not done")
    return done


def check_table(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders) -> dict:
    """Frozen table source (LEGACY): the repo-built table equals the frozen tables. Repo table source: the table the later stages read is the one the table
    stage wrote, and its valid single touches per unit equal inputs.expected_valid_by_unit."""
    if steps.search.inputs.table_source != TABLE_SOURCE_REPO:
        return check_table_against_frozen(chk, cfg, steps, folders)
    built = pd.read_csv(folders.table / "touch_table_all.csv", float_precision="round_trip")
    chk(steps.search.inputs.repo_table == folders.table / "touch_table_all.csv", "the later stages do not read the table of this run")
    expected = steps.search.inputs.expected_valid_by_unit
    report = {}
    for neuron in cfg.scope.neurons:
        for contact in ("tap", "stroke"):
            n = int(((built.neuron_id == neuron) & (built.contact_type == contact) & built.valid.astype(bool)).sum())
            chk(n == expected[f"{neuron} {contact}"], f"{neuron} {contact}: {n} valid single touches in the table, expected {expected[f'{neuron} {contact}']}")
            report[f"{neuron} {contact}"] = n
    return report


def check_table_against_frozen(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders) -> dict:
    """The repo-built single-touch table equals the frozen tables the later stages read (valid rows, same ids, numbers to rtol 1e-9)."""
    built = pd.read_csv(folders.table / "touch_table_all.csv", float_precision="round_trip")
    built = built[built.valid.astype(bool)]
    old = pd.read_csv(steps.search.inputs.frozen_table_old, float_precision="round_trip")
    new = pd.read_csv(steps.search.inputs.frozen_table_st1801, float_precision="round_trip")
    reproc = steps.search.inputs.reprocessed_neuron
    report = {}
    for neuron in cfg.scope.neurons:
        frozen = (new if neuron == reproc else old)
        frozen = frozen[frozen.neuron_id == neuron]
        if neuron != reproc:
            vel = np.where(frozen.contact_type == "tap", frozen.tap_fall_speed, frozen.stroke_contact_speed)
            frozen = frozen[(vel > 0) & frozen.touch_depth_along_normal.notna() & frozen.touch_area.notna()]
        mine = built[built.neuron_id == neuron]
        chk(sorted(mine.touch_id) == sorted(frozen.touch_id), f"{neuron}: valid single touches of the repo table differ from the frozen table")
        a, b = mine.set_index("touch_id").sort_index(), frozen.set_index("touch_id").sort_index()
        worst = 0.0
        for c in TABLE_COLUMNS:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            chk(bool((np.isnan(x) == np.isnan(y)).all()), f"{neuron}.{c}: missing values differ")
            ok = ~np.isnan(y)
            rel = np.abs(x[ok] - y[ok]) / np.maximum(np.abs(y[ok]), np.finfo(float).tiny)
            chk(bool((rel <= TABLE_RTOL).all()), f"{neuron}.{c}: largest relative deviation {rel.max():.3g} exceeds {TABLE_RTOL}")
            worst = max(worst, float(rel.max()) if len(rel) else 0.0)
        report[neuron] = {"valid_single_touches": int(len(mine)), "largest_relative_deviation": worst}
    return report


def check_inputs(chk: Check, cfg: FeatureOutcomesConfig, steps: StepConfigs, folders: StageFolders) -> dict:
    m = json.loads((folders.inputs / "inputs_manifest.json").read_text(encoding="utf-8"))
    now = sha_of_files(IM.all_input_files(cfg, steps))
    chk(now == m["input_files_sha256"], "an input file changed since the inputs manifest was written")
    chk(m["config_snapshot"]["feature_outcomes"] == cfg.path.read_text(encoding="utf-8"), "feature_outcomes.yaml changed since the inputs manifest was written")
    for n in cfg.sub_config_paths:
        chk(m["config_snapshot"][n] == cfg.sub_config_text(n), f"config {n} changed since the inputs manifest was written")
    chk(m["run"]["scope_units"] == list(cfg.scope.units), "scope in the manifest differs from the config")
    chk(m["coverage"] == {"rule": "none: a vertex pressed by at least one single touch keeps its value", "min_single_touches_per_vertex": 1, "share_rules": 0}, "coverage in the manifest is not the no-rule record (share_rules 0, one single touch per vertex)")
    chk(m["compute"]["workers_this_run"] <= cfg.compute.max_workers <= 12, "worker cap exceeded or above 12")
    return {"input_files_checked": len(now), "git_commit": m["git"]["commit"], "git_working_tree_clean": m["git"]["working_tree_clean"], "config_files_checked": len(cfg.sub_config_paths) + 1}


def run_verify(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    key = key_of("cross_verify_feature_outcomes", config=cfg.text_sha256, collect=SS.read_info(folders.collect)["input_key"])
    if SS.begin(folders.verify, key, force) is SS.Decision.SKIP:
        print(f"[cross_verify_feature_outcomes] up to date: {folders.verify}", flush=True)
        return folders.verify
    t0 = time.time()
    ES_SETTINGS.activate(steps.equation)
    chk = Check()
    rep: dict = {"scope": {"units": list(cfg.scope.units), "complete": cfg.scope.is_complete, "chance_shuffles_in_this_run": cfg.scope.chance_shuffles,
                           "chance_shuffles_complete_run": steps.equation.chance_test.n_shuffles}}
    rep["stage_keys"] = check_stage_hashes(chk, folders)
    rep["inputs"] = check_inputs(chk, cfg, steps, folders)
    rep["single_touch_table"] = check_table(chk, cfg, steps, folders)
    groups = read_groups(folders.search)
    out = pd.read_csv(folders.outcomes / "group_outcomes.csv")
    rep["groups_per_unit"] = check_groups(chk, cfg, steps, folders, groups)
    rep["determinism_rerun_units"] = check_determinism(chk, cfg, steps, groups)
    rep["outcomes"] = check_outcomes(chk, cfg, steps, folders, groups, out)
    rep["fits"] = check_fits(chk, cfg, steps, folders, out)
    df = FT.load_all(folders.search / "groups.csv", folders.outcomes / "group_outcomes.csv")
    rep["refits"] = check_refits(chk, cfg, steps, folders, df, out)
    rep["checks_passed"], rep["passed"] = chk.n, True
    write_json_atomic(folders.verify / "verify.json", rep)
    SS.finish(folders.verify, key, {"checks_passed": chk.n, "seconds": round(time.time() - t0, 1), "files_sha256": {"verify.json": SS.file_sha256(folders.verify / "verify.json")}})
    return folders.verify
