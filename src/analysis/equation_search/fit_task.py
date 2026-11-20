"""One neuron x contact type x outcome: the fitting plan (describe, singles, linear baseline, equation selection,
nested held-out score, GP ceiling, bootstrap, shares). Raises on anything unexpected.
Ported from the sandbox module rf_fits_rank1/code/pipeline.py; paths, seeds and constants come from the configuration."""
from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd
from scipy import stats

from analysis.equation_search import cv as C
from analysis.equation_search import glm, settings
from analysis.equation_search import selection as SEL
from analysis.equation_search import sensitivity as S
from analysis.equation_search import terms as T


def load_all(groups_csv, group_outcomes_csv) -> pd.DataFrame:
    """Join the groups table (features) with the group-outcomes table (outcomes), one row per group of 5."""
    cfg = settings.active()
    feats, outs = cfg.features, cfg.outcomes
    g = pd.read_csv(groups_csv)
    o = pd.read_csv(group_outcomes_csv)
    if len(g) != len(o) or len(g) == 0:
        raise ValueError("group count differs between groups and group outcomes")
    for d in (g, o):
        if d.duplicated(["unit", "group_id"]).any():
            raise ValueError("duplicate unit+group_id")
    m = g[["unit", "neuron", "contact", "group_id"] + [f.column for f in feats]].merge(
        o[["unit", "group_id"] + [x.column for x in outs]], on=["unit", "group_id"], how="inner", validate="1:1")
    if len(m) != len(g) or m.unit.nunique() != g.unit.nunique():
        raise ValueError("join lost groups or units")
    for f in feats:
        if m[f.column].isna().any() or (m[f.column] <= 0).any():
            raise ValueError(f"feature {f.column} has missing or non-positive values")
    return m


def tier_of(n: int) -> str:
    t = settings.active().tiers
    return "A" if n < t.a_below else ("B" if n < t.b_below else "C")


def nz(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return [nz(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: nz(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nz(v) for v in x]
    return x


def lin_fit(Zs, sel, y, family):
    Xd = np.column_stack([np.ones(len(y)), Zs[:, sel]])
    return glm.fit_glm(Xd, y, family, want_cov=True)


def run_task(df: pd.DataFrame, unit: str, ok: str, log, save_p1) -> dict:
    t0 = time.time()
    cfg = settings.active()
    FEATS = [(f.column, f.name, f.unit) for f in cfg.features]
    NOT_ESTIMABLE = {(e.unit, e.input_index): e.reason for e in cfg.not_estimable}
    SEED = cfg.cv.seed
    outcome_name = {o.column: o.name for o in cfg.outcomes}[ok]
    d = df[df.unit == unit].reset_index(drop=True)
    n_total = len(d)
    y_all = d[ok].values.astype(float)
    keep = ~np.isnan(y_all)
    n_used, n_missing = int(keep.sum()), int((~keep).sum())
    tier = tier_of(n_used)
    y = y_all[keep]
    family = glm.check_family(y)
    X = np.column_stack([d[f[0]].values[keep] for f in FEATS])
    raw = np.column_stack([X[:, 0], X[:, 1], np.log10(X[:, 2])])   # area on log10 for descriptive work, Z and the GP
    mean, sd = raw.mean(0), raw.std(0, ddof=1)
    lo, hi = raw.min(0), raw.max(0)
    if np.any(sd <= 0) or np.any(hi <= lo):
        raise ValueError("an input has no spread")
    Z = (raw - mean) / sd
    K = T.constants_of(X)
    n = n_used
    res = {"unit": unit, "outcome": ok, "outcome_name": outcome_name, "tier": tier, "tier_by_total": tier_of(n_total),
           "n_total": n_total, "n_used": n_used, "n_missing": n_missing, "family": family,
           "input_mean": mean, "input_sd": sd, "input_lo": lo, "input_hi": hi, "flags": [], "stage_seconds": {}}
    if tier != tier_of(n_total):
        res["flags"].append(f"tier lowered from {tier_of(n_total)} to {tier} because {n_missing} RFs lack this zone value")
    if n_missing:
        res["flags"].append(f"{n_missing} RFs without a value dropped")
    folds, scheme, parts = C.make_folds(n, SEED, repeats=cfg.cv.repeats, loo_below=cfg.cv.loo_below, parts=cfg.cv.parts)
    res["cv_scheme"] = scheme
    cv_null = C.run_cv(C.null_predictor(y, family), y, family, folds, parts)
    factor = cv_null.factor
    res["cv_null_mean_dev"] = cv_null.mean_dev
    null_dev = float(np.sum(glm.unit_deviance(y, np.full(n, y.mean()), family)))

    def tick(name):
        res["stage_seconds"][name] = round(time.time() - tick.t, 1)
        tick.t = time.time()
        log(f"{unit} | {ok} | {name} done ({res['stage_seconds'][name]} s)")
    tick.t = time.time()

    # ------------------------------------------------ step 1 describe
    desc = []
    for i, (_, nm, _) in enumerate(FEATS):
        sb = S.spearman_block(raw[:, i], y, cfg.describe.n_perm, cfg.describe.n_boot, SEED + i)
        sb["partial_rho"] = S.partial_spearman(y, raw[:, i], [raw[:, k] for k in range(3) if k != i])
        sb.update(input=nm, min=float(X[:, i].min()), max=float(X[:, i].max()), range=float(X[:, i].max() - X[:, i].min()))
        desc.append(sb)
    da = S.spearman_block(raw[:, 1], raw[:, 2], cfg.describe.n_perm, cfg.describe.n_boot, SEED + 9)
    res["describe"], res["depth_area"] = desc, da
    res["depth_area_high"] = bool(abs(da["rho"]) > cfg.describe.depth_area_high)
    for (u_, i_), why in NOT_ESTIMABLE.items():
        if u_ == unit:
            res["flags"].append(f"{FEATS[i_][1]} effect not estimable: {why}")
    tick("describe")

    # ------------------------------------------------ step 2 one input at a time (standardised v, d, log10 area)
    singles, single_fits = [], {}
    for i in range(3):
        f = lin_fit(Z, [i], y, family)
        phi = glm.pearson_dispersion(f, y)
        se = np.sqrt(phi * np.diag(f.cov_unscaled))
        tc = stats.t.ppf(0.975, f.n - f.p)
        cvi = C.run_cv(C.lin_predictor(Z[:, [i]], y, family), y, family, folds, parts)
        z5, z95 = np.quantile(Z[:, i], [0.05, 0.95])
        singles.append({"input": FEATS[i][1], "slope_per_sd": float(f.beta[1]), "lo": float(f.beta[1] - tc * se[1]),
                        "hi": float(f.beta[1] + tc * se[1]), "intercept": float(f.beta[0]),
                        "dev_r2_in_sample": 1 - f.deviance / null_dev, "cv_r2": C.r2_against(cvi, cv_null),
                        "pct_change_p5_to_p95": float(np.exp(f.beta[1] * (z95 - z5)) - 1) * 100.0,
                        "estimable": (unit, i) not in NOT_ESTIMABLE})
        single_fits[i] = f
    res["singles"] = singles
    tick("singles")

    if tier == "A":
        usable = [s for s in singles if s["estimable"] and s["cv_r2"] > 0]
        best = max(usable, key=lambda s: s["cv_r2"]) if usable else None
        res["chosen_equation"] = ("descriptive only (n<20): best single input " + best["input"] +
                                  f", exp({best['intercept']:.4g} {best['slope_per_sd']:+.4g}*z), z in SDs of the unit (area on log10)"
                                  ) if best else "descriptive only (n<20): no single input predicts better than the average in leave-one-out"
        res["flags"].append("tier A: descriptive, not an equation")
        res["final"] = None
        res["curves"] = curves_for_singles(single_fits, lo, hi, sd, mean, unit, np.median(raw, axis=0))
        res["phase"] = 2
        res["seconds"] = round(time.time() - t0, 1)
        return nz(res)

    # ------------------------------------------------ step 3 linear baseline (+ depth-area block)
    f_lin = lin_fit(Z, [0, 1, 2], y, family)
    phi = glm.pearson_dispersion(f_lin, y)
    se = np.sqrt(phi * np.diag(f_lin.cov_unscaled))
    tc = stats.t.ppf(0.975, f_lin.n - f_lin.p)
    cv_lin = C.run_cv(C.lin_predictor(Z, y, family), y, family, folds, parts)
    res["linear"] = {"beta": f_lin.beta, "lo": f_lin.beta - tc * se, "hi": f_lin.beta + tc * se,
                     "cv_r2": C.r2_against(cv_lin, cv_null), "dispersion": phi,
                     "note": "velocity, depth and log10 area, each standardised"}
    if res["depth_area_high"]:
        cvs = {k: C.run_cv(C.lin_predictor(Z[:, sel], y, family), y, family, folds, parts)
               for k, sel in (("depth_only", [1]), ("area_only", [2]), ("joint", [1, 2]))}
        fj, fd, fa = (glm.fit_glm(np.column_stack([np.ones(n), Z[:, sel]]), y, family) for sel in ([1, 2], [1], [2]))
        phij = glm.pearson_dispersion(fj, y)

        def added(red):
            Fv = (red.deviance - fj.deviance) / phij
            return {"dev_drop": float(red.deviance - fj.deviance), "F": float(Fv), "p": float(stats.f.sf(Fv, 1, n - 3))}
        res["da_block"] = {k: C.r2_against(v, cv_null) for k, v in cvs.items()}
        res["da_block"]["depth_added_given_area"] = added(fa)
        res["da_block"]["area_added_given_depth"] = added(fd)
        res["da_block"]["cv_gain_depth_given_area"] = res["da_block"]["joint"] - res["da_block"]["area_only"]
        res["da_block"]["cv_gain_area_given_depth"] = res["da_block"]["joint"] - res["da_block"]["depth_only"]
        res["flags"].append(f"depth-area |rho|={abs(da['rho']):.2f}>{cfg.describe.depth_area_high}: joint, depth-only, area-only reported; no claim which drives the outcome")
    tick("linear")

    # ------------------------------------------------ steps 5-6 selection (code\selection.py)
    sel = SEL.select_equation(X, y, Z, K, family, folds, parts)
    base_fit = sel["base_fit"]
    current = base_fit.spec
    final = T.fit_refined(sel["spec"], X, K, y, family, maxfev=cfg.selection.maxfev_final, want_cov=True)
    cv_final = sel["cv_final"]
    res["interaction_chosen"] = sel["choice"]
    res["tried"] = [{"unit": unit, "outcome": ok, **t} for t in sel["tried"]]
    tick("selection")

    r2_final = C.r2_against(cv_final, cv_null)
    pr = final.spec.pair
    res["final"] = {"equation": T.equation_text(final), "names": T.parameter_names(final.spec) + T.number_names(final.spec),
                    "estimate": np.concatenate([final.beta, T.free_vector(final.spec)]),
                    "terms": [[t.kind, list(t.num)] for t in final.spec.terms],
                    "pair": None if pr is None else {"i": pr.i, "j": pr.j, "u": [pr.u.kind, list(pr.u.num)], "w": [pr.w.kind, list(pr.w.num)]},
                    "cv_r2": r2_final, "cv_mean_dev": cv_final.mean_dev, "dev_r2_in_sample": 1 - final.deviance / null_dev,
                    "n_numbers": final.spec.n_numbers()}
    res["curves"] = curves_for_final(final, lo, hi, np.median(X, axis=0))
    res["flags"].append("equation CV: inside numbers re-tuned in each training fold from the full-data values; shape constants from all RFs of the unit (slightly optimistic)")
    res["phase"] = 1
    save_p1(nz(res))
    tick("phase1_saved")

    # ------------------------------------------------ nested score: whole selection redone inside every outer training part
    nest = SEL.nested_score(X, y, family, SEED, final.spec, SEL.nested_repeats(tier), False)
    res["final"]["cv_r2_nested"] = nest["r2_equation"]
    res["nested"] = nest
    tick("nested")

    # ------------------------------------------------ step 7 GP ceiling (one 10-fold pass), standardised v, d, log10 area
    folds_gp = folds[:1]
    cv_gp = C.run_cv(S.gp_predictor(Z, y, SEED), y, family, folds_gp, parts)
    ls, noise, _ = S.gp_ard(Z, y, SEED)
    cv_null_gp = C.run_cv(C.null_predictor(y, family), y, family, folds_gp, parts)
    cv_fin_first = C.CV(cv_final.dev_rf[:1], cv_final.split_err[:len(cv_gp.split_err)], parts)
    dd = cv_fin_first.split_err - cv_gp.split_err
    gp_margin = float(np.sqrt(C.T.tie_rule.correction_factor(len(dd), parts) * np.var(dd, ddof=1)))
    r2_gp = C.r2_against(cv_gp, cv_null_gp)
    r2_fin1 = C.r2_against(cv_fin_first, cv_null_gp)
    gp_better = bool(dd.mean() > gp_margin and (r2_gp - r2_fin1) >= cfg.gp.gap)
    res["gp"] = {"cv_r2": r2_gp, "cv_r2_equation_same_pass": r2_fin1, "length_scales": ls, "noise": noise,
                 "relevance_rank": [FEATS[i][1] for i in np.argsort(ls)],
                 "diff_mean": float(dd.mean()), "margin": gp_margin, "clearly_better": gp_better,
                 "at_bound": [bool(l <= cfg.gp.bound_low_tol or l >= cfg.gp.bound_high_tol) for l in ls]}
    if gp_better:
        res["flags"].append(f"GP ceiling clearly better than the equation (CV R2 {r2_gp:.2f} vs {r2_fin1:.2f}, same pass)")
    tick("gp")

    # ------------------------------------------------ bootstrap of the chosen equation (no re-search)
    BOOT = cfg.bootstrap.n_boot
    rng = np.random.default_rng([SEED, cfg.bootstrap.seed_tag, n, zlib.crc32(unit.encode()) % 100000])
    boots, fails = [], 0
    do_shares = tier == "C" and (final.spec.pair is not None or any(t.kind != "flat" for t in final.spec.terms))
    boot_shares = []
    for b in range(BOOT):
        ix = rng.integers(0, n, n)
        try:
            fb = T.fit_refined(final.spec, X[ix], K, y[ix], family, maxfev=cfg.selection.maxfev_bootstrap)
        except (RuntimeError, np.linalg.LinAlgError, ValueError):
            fails += 1
            continue
        boots.append(np.concatenate([fb.beta, T.free_vector(fb.spec)]))
        if do_shares:
            try:
                boot_shares.append(S.shares(fb.mu(X[ix]), Z[ix]))
            except ValueError:
                fails += 1
    boots = np.array(boots)
    if len(boots) < cfg.bootstrap.min_refits:
        raise RuntimeError("too few bootstrap refits for intervals")
    if len(boots) < cfg.bootstrap.warn_fraction * BOOT:
        res["flags"].append(f"only {len(boots)} of {BOOT} bootstrap refits worked")
    res["final"].update(boot_lo=np.quantile(boots, 0.025, axis=0), boot_hi=np.quantile(boots, 0.975, axis=0),
                        boot_ok=len(boots), boot_failed=fails)
    tick("bootstrap")

    # ------------------------------------------------ Shapley shares (tier C)
    if do_shares:
        sh = S.shares(final.mu(X), Z)
        bs = np.array([b["shapley"] for b in boot_shares])
        b1 = np.array([b["closed1"] for b in boot_shares])
        b2 = {k: np.array([b["closed2"][k] for b in boot_shares]) for k in sh["closed2"]}
        res["shares"] = {"shapley": sh["shapley"], "shapley_lo": np.quantile(bs, 0.025, 0), "shapley_hi": np.quantile(bs, 0.975, 0),
                         "closed1": sh["closed1"], "closed1_lo": np.quantile(b1, 0.025, 0), "closed1_hi": np.quantile(b1, 0.975, 0),
                         "closed2": sh["closed2"], "closed2_lo": {k: float(np.quantile(v, 0.025)) for k, v in b2.items()},
                         "closed2_hi": {k: float(np.quantile(v, 0.975)) for k, v in b2.items()},
                         "k": sh["k"], "n_boot": len(boot_shares)}
    tick("shares")
    res["phase"] = 2
    res["seconds"] = round(time.time() - t0, 1)
    return nz(res)


def _grid_curves(predict_X, lo, hi, med_raw, npt=60, npair=25):
    """Partial effects (others at the unit median) and pair surfaces on grids over (v, d, log10 area)."""
    def mu_at(cols):
        Xg = cols.copy()
        Xg[:, 2] = 10.0 ** Xg[:, 2]
        return predict_X(Xg)
    med = np.array([med_raw[0], med_raw[1], np.log10(med_raw[2])])
    out = {"single": [], "pairs": [], "median": med}
    for i in range(3):
        g = np.linspace(lo[i], hi[i], npt)
        cols = np.tile(med, (npt, 1))
        cols[:, i] = g
        out["single"].append({"x": g, "mu": mu_at(cols)})
    for (a, b) in ((0, 1), (0, 2), (1, 2)):
        ga, gb = np.linspace(lo[a], hi[a], npair), np.linspace(lo[b], hi[b], npair)
        A, B = np.meshgrid(ga, gb, indexing="ij")
        cols = np.tile(med, (npair * npair, 1))
        cols[:, a], cols[:, b] = A.ravel(), B.ravel()
        out["pairs"].append({"a": a, "b": b, "xa": ga, "xb": gb, "mu": mu_at(cols).reshape(npair, npair)})
    return out


def curves_for_final(final, lo, hi, med_raw):
    return _grid_curves(final.mu, lo, hi, med_raw)


def curves_for_singles(single_fits, lo, hi, sd, mean, unit, med_log):
    out = {"single": [], "pairs": [], "median": med_log}
    for i in range(3):
        g = np.linspace(lo[i], hi[i], 60)
        f = single_fits[i]
        out["single"].append({"x": g, "mu": np.exp(f.beta[0] + f.beta[1] * (g - mean[i]) / sd[i]),
                              "estimable": (unit, i) not in {(e.unit, e.input_index) for e in settings.active().not_estimable}})
    return out
