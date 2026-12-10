"""Equation selection (one shape per input, then at most one pair term) and its nested score.

Eligibility rule (added 2026-11-13 after ST14-02 tap mid area): a candidate may only win if its mean held-out
deviance is below that of the flat term (pair step: below that of "no pair"). The tie rule runs among the
eligible candidates. Reason: its margin comes from the variance of each candidate's paired differences, so an erratic
candidate gets a huge margin and can beat flat although it predicts worse than the average.
"""
from __future__ import annotations
import numpy as np
from analysis.equation_search import cv as C
from analysis.equation_search import glm, settings
from analysis.equation_search import sensitivity as S
from analysis.equation_search import terms as T

FEAT_NAMES = T.INPUTS


def importance_order(Zs, y, family):
    full = glm.fit_glm(np.column_stack([np.ones(len(y)), Zs]), y, family).deviance
    rise = []
    for i in range(3):
        keep = [k for k in range(3) if k != i]
        rise.append(glm.fit_glm(np.column_stack([np.ones(len(y)), Zs[:, keep]]), y, family).deviance - full)
    return [int(i) for i in np.argsort(rise)[::-1]]


def _rows(step, sweep, inp, pk, cvs, eligible, cv_null, extra=None):
    out = []
    for name, v in cvs.items():
        row = {"step": step, "sweep": sweep, "input": inp, "candidate": name, "mean_dev": v.mean_dev,
               "cv_r2": C.r2_against(v, cv_null), "eligible": name in eligible}
        trow = next((r for r in pk.table if r.candidate == name), None)
        row.update(diff_to_best=trow.diff_to_best if trow else np.nan, margin=trow.margin if trow else np.nan,
                   within_margin=trow.within if trow else False, numbers=trow.numbers if trow else np.nan,
                   chosen=name == pk.chosen, best=name == pk.best)
        out.append(row)
    return out


def select_equation(X, y, Z, K, family, folds, parts):
    """Returns dict: base_fit (singles, refined), final_spec, cv_final (CV of the chosen), cv_null, choice, tried."""
    cv_null = C.run_cv(C.null_predictor(y, family), y, family, folds, parts)
    factor = cv_null.factor
    order = importance_order(Z, y, family)
    current = T.flat_spec()
    tried = []
    for sweep in range(1, settings.active().selection.sweeps + 1):
        changed = False
        for i in order:
            cands, nums = {}, {}
            spf = T.Spec(tuple(T.Term("flat") if k == i else current.terms[k] for k in range(3)), None)
            cands["flat"] = C.run_cv(C.spec_predictor(spf, X, K, y, family), y, family, folds, parts)
            nums["flat"] = 0
            for kind in T.SINGLE_ORDER:
                cands[kind] = C.run_cv(C.candidate_predictor(current, i, kind, X, K, y, family), y, family, folds, parts)
                nums[kind] = T.NUMBERS[kind]
            elig = {k: v for k, v in cands.items() if k == "flat" or v.mean_dev < cands["flat"].mean_dev}
            pk = C.pick(elig, {k: nums[k] for k in elig}, factor)
            tried += _rows("shape", sweep, FEAT_NAMES[i], pk, cands, elig, cv_null)
            if pk.chosen == "flat":
                new_term = T.Term("flat")
            elif pk.chosen in T.GRID_SHAPES:
                new_term = T.grid_fit_term(current, i, pk.chosen, X, K, y, family, refine=True).spec.terms[i]
            else:
                new_term = T.Term(pk.chosen)
            new = T.Spec(tuple(new_term if k == i else current.terms[k] for k in range(3)), None)
            if new.terms[i] != current.terms[i]:
                changed = True
            current = new
        if not changed:
            break
    base_fit = T.fit_refined(current, X, K, y, family, maxfev=settings.active().selection.maxfev_base)
    current = base_fit.spec
    icv = {"none": C.run_cv(C.refined_predictor(current, X, K, y, family, settings.active().selection.maxfev_fold), y, family, folds, parts),
           "pair": C.run_cv(C.pair_predictor(current, X, K, y, family, settings.active().selection.maxfev_fold), y, family, folds, parts)}
    elig = {k: v for k, v in icv.items() if k == "none" or v.mean_dev < icv["none"].mean_dev}
    ipk = C.pick(elig, {k: {"none": current.n_numbers(), "pair": current.n_numbers() + 3}[k] for k in elig}, factor)
    tried += _rows("pair", 0, "", ipk, icv, elig, cv_null)
    if ipk.chosen == "pair":
        pair, _ = T.scan_pair(base_fit, X, K, y)
        spec = T.Spec(current.terms, pair)
    else:
        spec = current
    return {"base_fit": base_fit, "spec": spec, "cv_final": icv[ipk.chosen], "cv_null": cv_null, "choice": ipk.chosen, "tried": tried}




def spec_signature(spec):
    """Shape per input and the pair term's inputs and factor shapes (numbers ignored)."""
    p = spec.pair
    return (tuple(t.kind for t in spec.terms), None if p is None else (p.i, p.j, p.u.kind, p.w.kind))


def nested_repeats(tier: str) -> int:
    cfg = settings.active().nested
    if tier == "B":
        return cfg.repeats_tier_b
    if tier == "C":
        return cfg.repeats_tier_c
    raise ValueError(f"nested score is defined for tiers B and C, not {tier!r}")


def nested_score(X, y, family, seed, reference_spec, repeats, equation_only):
    """Outer K-fold (repeated); the whole selection (shapes, lin/log, pair, tie rule) is redone inside each outer
    training part with an inner 10-fold CV (one repeat, also below 30 RFs). Shape constants and standardisation come
    from the training part only. The equation, the all-linear baseline and the GP are scored on the same outer folds:
    deviance R2 against the training mean, pooled over outer folds. The GP is fit on log(y) (back-transformed with
    the lognormal mean) and, separately, on raw y (scored only if all its predictions are positive).
    Also returns how often the outer-training selection equals the all-data selection (shapes and pair term)."""
    cfg = settings.active()
    outer_parts = cfg.nested.outer_parts
    n = len(y)
    tot = {"eq": 0.0, "lin": 0.0, "gp_log": 0.0, "gp_raw": 0.0, "null": 0.0}
    n_folds = n_match = n_pair = raw_invalid = 0
    ref = None if reference_spec is None else spec_signature(reference_spec)
    for r in range(repeats):
        perm = np.random.default_rng([seed, cfg.nested.seed_tag, r]).permutation(n)
        for te in np.array_split(perm, outer_parts):
            mask = np.ones(n, bool)
            mask[te] = False
            tr = np.flatnonzero(mask)
            Xtr = X[tr]
            raw_tr = np.column_stack([Xtr[:, 0], Xtr[:, 1], np.log10(Xtr[:, 2])])
            m, s_ = raw_tr.mean(0), raw_tr.std(0, ddof=1)
            Z = (raw_tr - m) / s_
            Zte = (np.column_stack([X[te, 0], X[te, 1], np.log10(X[te, 2])]) - m) / s_
            K = T.constants_of(Xtr)
            folds, _, parts = C.make_folds(len(tr), seed + cfg.nested.inner_seed_stride * (r + 1), repeats=1, loo_below=0, parts=cfg.cv.parts)
            sel = select_equation(Xtr, y[tr], Z, K, family, folds, parts)
            f = T.fit_refined(sel["spec"], Xtr, K, y[tr], family, maxfev=cfg.selection.maxfev_nested_final)
            dev = lambda mu: float(np.sum(glm.unit_deviance(y[te], mu, family)))
            tot["eq"] += dev(f.mu(X[te]))
            tot["null"] += dev(np.full(len(te), y[tr].mean()))
            if not equation_only:
                fl = glm.fit_glm(np.column_stack([np.ones(len(tr)), Z]), y[tr], family)
                tot["lin"] += dev(glm.mean_of(np.column_stack([np.ones(len(te)), Zte]) @ fl.beta))
                gpl = S._gp(Z, np.log(y[tr]), seed)
                _, noise = S.gp_parts(gpl)
                tot["gp_log"] += dev(np.exp(gpl.predict(Zte) + 0.5 * noise * float(np.std(np.log(y[tr]))) ** 2))
                gpr = S._gp(Z, y[tr], seed)
                pr = gpr.predict(Zte)
                if np.any(pr <= 0):
                    raw_invalid += 1
                else:
                    tot["gp_raw"] += dev(pr)
            n_folds += 1
            n_match += (reference_spec is not None) and spec_signature(sel["spec"]) == ref
            n_pair += sel["choice"] == "pair"
    if equation_only:
        return {"r2_equation": 1.0 - tot["eq"] / tot["null"]}
    r2 = {k: 1.0 - tot[k] / tot["null"] for k in ("eq", "lin", "gp_log")}
    r2["gp_raw"] = float("nan") if raw_invalid else 1.0 - tot["gp_raw"] / tot["null"]
    return {"r2_equation": r2["eq"], "r2_linear": r2["lin"], "r2_gp_log": r2["gp_log"], "r2_gp_raw": r2["gp_raw"],
            "gp_raw_folds_with_nonpositive_prediction": raw_invalid, "selection_matches_all_data_pct": 100.0 * n_match / n_folds,
            "pair_chosen_in_folds": n_pair, "outer_folds": n_folds}
