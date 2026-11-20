"""Stage cross_collect_feature_outcomes: the per-fit and per-shuffle files become the tables and the page data.

Ported from the sandbox rf_fits_rank1 aggregate.py, perm_aggregate.py and export_page_fits.py. A fit or shuffle file that is missing raises; the chance-test
p value exists only for a fit whose shuffles are all done (a partial run says so, it never fills the missing shuffles).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.equation_search import fit_task as FT
from analysis.equation_search import settings as ES_SETTINGS
from analysis.equation_search.chance_test import p_value
from analysis.equation_search.config import EquationSearchConfig
from analysis.feature_outcomes.common import StageFolders, folders_for, key_of, load_steps, sub_text, write_csv_new
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.feature_outcomes.fits import fit_path, fit_tasks, shuffle_path
from analysis.pipeline import stage_state as SS

IN = ("velocity", "depth", "area")


def load_fits(cfg: FeatureOutcomesConfig, folders: StageFolders, eq: EquationSearchConfig, outcomes: pd.DataFrame) -> list[dict]:
    """The fit files of every (unit, outcome) of the run, in the order of the outcomes table; a missing file raises."""
    out = []
    wanted = {(u, o) for u, o, _ in fit_tasks(cfg, outcomes, [x.column for x in eq.outcomes])}
    for u in outcomes.unit.unique():
        for o in eq.outcomes:
            if (u, o.column) not in wanted:
                continue
            p = fit_path(folders.fits, u, o.column)
            if not p.is_file():
                raise FileNotFoundError(p)
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["phase"] != 2 or r["unit"] != u or r["outcome"] != o.column:
                raise ValueError(f"{p}: phase {r['phase']}, unit {r['unit']!r}, outcome {r['outcome']!r}")
            out.append(r)
    if len(out) != len(wanted):
        raise ValueError(f"{len(out)} fits found, {len(wanted)} expected")
    return out


def ne_text(df: pd.DataFrame, unit: str, flag: str) -> str:
    """Not-estimable flag text with the actual numbers (range and SD over the unit's group RFs)."""
    d = df[df.unit == unit]
    if flag.startswith("velocity"):
        v = d.mean_velocity_mm_s.values
        return f"velocity effect not estimable: mean-velocity range over the unit's {len(v)} RFs is only {v.max() - v.min():.1f} mm/s (SD {v.std(ddof=1):.1f} mm/s)"
    la = np.log10(d.geomean_area_mm2.values)
    return f"area effect not estimable: log10 area range over the unit's {len(la)} RFs is only {la.max() - la.min():.2f} (SD {la.std(ddof=1):.2f})"


def fmt_params(f: dict) -> str:
    return "; ".join(f"{nm}={e:.4g} [{lo:.4g}, {hi:.4g}]" for nm, e, lo, hi in zip(f["names"], f["estimate"], f["boot_lo"], f["boot_hi"]))


def perm_table(cfg: FeatureOutcomesConfig, folders: StageFolders, eq: EquationSearchConfig, fits: list[dict]) -> pd.DataFrame:
    """Per fit of tier B or C: real nested R2, the null R2 of every shuffle done, 95th percentile, p and pass (only when all shuffles are done)."""
    n_full = eq.chance_test.n_shuffles
    rows = []
    for r in fits:
        if r["tier"] == "A":
            continue
        nulls = []
        for k in range(cfg.scope.chance_shuffles):
            p = shuffle_path(folders.chance, r["unit"], r["outcome"], k)
            if not p.is_file():
                raise FileNotFoundError(p)
            s = json.loads(p.read_text(encoding="utf-8"))
            if s["shuffle"] != k or s["unit"] != r["unit"] or s["outcome"] != r["outcome"]:
                raise ValueError(f"{p}: identity differs from its file name")
            nulls.append(s["r2_nested_null"])
        row = {"unit": r["unit"], "outcome": r["outcome_name"], "outcome_column": r["outcome"], "tier": r["tier"], "n_used": r["n_used"],
               "real_r2_nested": r["final"]["cv_r2_nested"], "n_shuffles_done": len(nulls), "n_shuffles_complete_run": n_full}
        for k in range(n_full):
            row[f"null_{k + 1:02d}"] = nulls[k] if k < len(nulls) else np.nan
        if len(nulls) == n_full:
            row.update(p_value(row["real_r2_nested"], nulls))
        else:
            row.update(null_p95=np.nan, perm_p=np.nan, perm_pass=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_tables(cfg: FeatureOutcomesConfig, eq: EquationSearchConfig, df: pd.DataFrame, fits: list[dict], perm: pd.DataFrame, missing: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows, desc, sing, tried, shares, gp, dab, pars = [], [], [], [], [], [], [], []
    for r in fits:
        u, ok = r["unit"], r["outcome_name"]
        base = {"unit": u, "neuron_type": cfg.neuron_types[u.split()[0]], "outcome": ok}
        for d in r["describe"]:
            desc.append({**base, "tier": r["tier"], "n_used": r["n_used"], **{k: d[k] for k in ("input", "rho", "null_lo", "null_hi", "perm_p", "boot_lo", "boot_hi", "partial_rho", "min", "max", "range")},
                         "depth_area_rho": r["depth_area"]["rho"], "depth_area_null_lo": r["depth_area"]["null_lo"], "depth_area_null_hi": r["depth_area"]["null_hi"]})
        for s in r["singles"]:
            sing.append({**base, "tier": r["tier"], "n_used": r["n_used"], **s})
        row = {**base, "contact": u.split()[-1], "tier": r["tier"], "tier_by_total_n": r["tier_by_total"], "n_total": r["n_total"], "n_used": r["n_used"],
               "n_missing": r["n_missing"], "family": r["family"], "cv_scheme": r["cv_scheme"], "depth_area_rho": round(r["depth_area"]["rho"], 3),
               "grid_points_skipped": r["grid_points_skipped"]}
        if r["tier"] == "A":
            best = max(r["singles"], key=lambda s: (s["estimable"], s["cv_r2"]))
            row.update(chosen_equation=r["chosen_equation"], parameters="", cv_r2_equation=best["cv_r2"] if best["estimable"] else np.nan, cv_r2_linear=np.nan, cv_r2_gp=np.nan,
                       gp_clearly_better=False, interaction="", n_numbers=2)
            for s in r["singles"]:
                row[f"cv_r2_single_{s['input']}"] = s["cv_r2"]
        else:
            f, nest = r["final"], r["nested"]
            row.update(chosen_equation=f["equation"], parameters=fmt_params(f), cv_r2_equation=f["cv_r2"], dev_r2_in_sample=f["dev_r2_in_sample"], cv_r2_equation_nested=f["cv_r2_nested"],
                       cv_r2_linear_nested=nest["r2_linear"], cv_r2_gp_log_nested=nest["r2_gp_log"], cv_r2_gp_raw_nested=nest["r2_gp_raw"],
                       selection_matches_all_data_pct=nest["selection_matches_all_data_pct"], outer_folds=nest["outer_folds"], cv_r2_linear=r["linear"]["cv_r2"],
                       cv_r2_gp=r["gp"]["cv_r2"], gp_clearly_better=r["gp"]["clearly_better"], interaction=r["interaction_chosen"], n_numbers=f["n_numbers"],
                       shapes="; ".join(f"{IN[i]}={t[0]}" for i, t in enumerate(f["terms"])),
                       pair_term=("none" if f["pair"] is None else f"{IN[f['pair']['i']]}:{f['pair']['u'][0]} x {IN[f['pair']['j']]}:{f['pair']['w'][0]}"),
                       gp_relevance_rank=" > ".join(r["gp"]["relevance_rank"]), bootstrap_ok=f["boot_ok"], bootstrap_failed=f["boot_failed"], phase=r["phase"])
            for i, nm in enumerate(IN):
                k = f["terms"][i][0]
                row[f"shape_{nm}"] = k
                row[f"scale_{nm}"] = "log" if k.endswith("log") or k == "log" else ("none" if k == "flat" else "linear")
            for s in r["singles"]:
                row[f"cv_r2_single_{s['input']}"] = s["cv_r2"]
            for nm_, e, lo, hi in zip(f["names"], f["estimate"], f["boot_lo"], f["boot_hi"]):
                pars.append({**base, "tier": r["tier"], "parameter": nm_, "estimate": e, "boot_lo95": lo, "boot_hi95": hi})
            tried.extend({**base, "tier": r["tier"], **{k: v for k, v in t.items() if k not in ("unit", "outcome")}} for t in r["tried"])
            g = r["gp"]
            gp.append({**base, "tier": r["tier"], "relevance_rank": " > ".join(g["relevance_rank"]), **{f"length_scale_{nm}": g["length_scales"][i] for i, nm in enumerate(IN)},
                       **{f"at_bound_{nm}": g["at_bound"][i] for i, nm in enumerate(IN)}, "noise": g["noise"]})
            if "da_block" in r:
                b = r["da_block"]
                dab.append({**base, "tier": r["tier"], "depth_area_rho": r["depth_area"]["rho"], "cv_r2_joint": b["joint"], "cv_r2_depth_only": b["depth_only"], "cv_r2_area_only": b["area_only"],
                            "cv_gain_depth_given_area": b["cv_gain_depth_given_area"], "cv_gain_area_given_depth": b["cv_gain_area_given_depth"],
                            "F_p_depth_given_area": b["depth_added_given_area"]["p"], "F_p_area_given_depth": b["area_added_given_depth"]["p"]})
        if "shares" in r:
            sh = r["shares"]
            for i, nm in enumerate(IN):
                shares.append({**base, "input": nm, "shapley": sh["shapley"][i], "shapley_lo95": sh["shapley_lo"][i], "shapley_hi95": sh["shapley_hi"][i], "closed_first_order": sh["closed1"][i],
                               "closed_lo95": sh["closed1_lo"][i], "closed_hi95": sh["closed1_hi"][i], "n_boot": sh["n_boot"]})
            for k, v in sh["closed2"].items():
                a, b = int(k[0]), int(k[1])
                shares.append({**base, "input": f"{IN[a]}+{IN[b]}", "shapley": np.nan, "shapley_lo95": np.nan, "shapley_hi95": np.nan, "closed_first_order": v,
                               "closed_lo95": sh["closed2_lo"][k], "closed_hi95": sh["closed2_hi"][k], "n_boot": sh["n_boot"]})
        row["flags"] = " | ".join(ne_text(df, u, x) if "not estimable" in x else x for x in r["flags"])
        rows.append(row)
    fits_df = pd.DataFrame(rows).rename(columns={"cv_r2_equation": "cv_r2_equation_selection_on_all_data", "cv_r2_gp": "cv_r2_gp_first_pass"})
    fits_df["gp_ceiling_nested"] = fits_df[["cv_r2_gp_log_nested", "cv_r2_gp_raw_nested"]].max(axis=1)
    fits_df["gp_clearly_better_nested"] = (fits_df["gp_ceiling_nested"] - fits_df["cv_r2_equation_nested"]) >= eq.gp.gap
    pn = perm[["unit", "outcome", "null_p95", "perm_p", "perm_pass", "n_shuffles_done"]].rename(columns={"n_shuffles_done": "perm_shuffles_done"})
    fits_df = fits_df.merge(pn, on=["unit", "outcome"], how="left")
    gpd = pd.DataFrame(gp)
    ft = fits_df[fits_df.tier != "A"][["unit", "outcome", "cv_r2_equation_nested", "cv_r2_linear_nested", "cv_r2_gp_log_nested", "cv_r2_gp_raw_nested", "gp_ceiling_nested", "selection_matches_all_data_pct"]]
    gpd = gpd.merge(ft, on=["unit", "outcome"])
    gpd["gp_minus_equation"] = gpd["gp_ceiling_nested"] - gpd["cv_r2_equation_nested"]
    gpd["gp_clearly_better"] = gpd["gp_minus_equation"] >= eq.gp.gap
    return {"fits_per_unit_outcome": fits_df, "describe": pd.DataFrame(desc), "single_input_fits": pd.DataFrame(sing), "shapes_tried": pd.DataFrame(tried),
            "sensitivity_shares": pd.DataFrame(shares), "gp_ceiling": gpd, "parameters_long": pd.DataFrame(pars), "depth_area_block": pd.DataFrame(dab),
            "permutation_null": perm, "missing_zone_values": missing}


def r4(a) -> list[float]:
    return [float(f"{v:.4g}") for v in np.asarray(a).ravel()]


def feat_x(i: int, x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 10.0 ** x if i == 2 else x   # area was fitted on log10


def page_fits(fits: list[dict], perm: pd.DataFrame, n_full: int) -> dict:
    """For every unit x outcome the partial-effect curves (other inputs at the unit median), pair surfaces, equation text and scores in the units of the page."""
    p = perm.set_index(["unit", "outcome"]) if len(perm) else perm
    out = {}
    for r in fits:
        cur = r["curves"]
        e = {"tier": r["tier"], "n": r["n_used"], "phase": r["phase"], "grid_points_skipped": r["grid_points_skipped"]}
        e["single"] = [({"x": r4(feat_x(i, c["x"])), "mu": r4(c["mu"])} if c.get("estimable", True) else None) for i, c in enumerate(cur["single"])]
        e["pairs"] = [{"a": q["a"], "b": q["b"], "xa": r4(feat_x(q["a"], q["xa"])), "xb": r4(feat_x(q["b"], q["xb"])), "mu": r4(q["mu"])} for q in cur["pairs"]]
        if r["tier"] == "A":
            e.update(equation=r["chosen_equation"], cv_equation=None, singles_cv=[s["cv_r2"] for s in r["singles"]],
                     note="tier A: one curve per input from its own two-parameter fit; no joint equation")
        else:
            f, nest = r["final"], r["nested"]
            terms = f["terms"]
            pin = set() if f["pair"] is None else {f["pair"]["i"], f["pair"]["j"]}
            raw = nest["r2_gp_raw"]
            gps = [v for v in (nest["r2_gp_log"], raw) if v is not None and v == v]
            e.update(equation=f["equation"], cv_equation=f["cv_r2"], cv_nested=f["cv_r2_nested"], cv_linear_nested=nest["r2_linear"], cv_gp_nested=max(gps) if gps else None,
                     cv_linear=r["linear"]["cv_r2"], cv_gp=r["gp"]["cv_r2"], flat_plot=[terms[i][0] == "flat" and i not in pin for i in range(3)],
                     cv_gp_log_nested=nest["r2_gp_log"], cv_gp_raw_nested=None if (raw is None or raw != raw) else raw)
            key = (r["unit"], r["outcome_name"])
            if len(perm) and key in p.index and p.loc[key, "n_shuffles_done"] == n_full:
                e.update(null_p95=float(p.loc[key, "null_p95"]), perm_p=float(p.loc[key, "perm_p"]), perm_pass=bool(p.loc[key, "perm_pass"]))
            else:
                e.update(null_p95=None, perm_p=None, perm_pass=None)
            e["interaction"] = r["interaction_chosen"] if r["interaction_chosen"] == "none" else "pair term"
            e["note"] = ""
        out[f"{r['unit']}||{r['outcome']}"] = e
    return out


def run_collect(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    key = key_of("cross_collect_feature_outcomes", config=cfg.text_sha256, equation=sub_text(cfg, "equation_search"), outcomes=SS.read_info(folders.outcomes)["input_key"],
                 fits=SS.read_info(folders.fits)["input_key"], chance=SS.read_info(folders.chance)["input_key"])
    if SS.begin(folders.collect, key, force) is SS.Decision.SKIP:
        print(f"[cross_collect_feature_outcomes] up to date: {folders.collect}", flush=True)
        return folders.collect
    t0 = time.time()
    ES_SETTINGS.activate(steps.equation)
    df = FT.load_all(folders.search / "groups.csv", folders.outcomes / "group_outcomes.csv")
    outcomes = pd.read_csv(folders.outcomes / "group_outcomes.csv")
    fits = load_fits(cfg, folders, steps.equation, outcomes)
    perm = perm_table(cfg, folders, steps.equation, fits)
    tables = build_tables(cfg, steps.equation, df, fits, perm, pd.read_csv(folders.outcomes / "missing_zone_values.csv"))
    (folders.collect / "tables").mkdir()
    for name, t in tables.items():
        write_csv_new(t, folders.collect / "tables" / f"{name}.csv")
    pf = page_fits(fits, perm, steps.equation.chance_test.n_shuffles)
    (folders.collect / "tables" / "page_fits.json").write_text(json.dumps(pf, separators=(",", ":")), encoding="utf-8")
    SS.finish(folders.collect, key, {"fits": len(fits), "tables": {n: int(len(t)) for n, t in tables.items()}, "page_fits": len(pf), "seconds": round(time.time() - t0, 1)})
    return folders.collect
