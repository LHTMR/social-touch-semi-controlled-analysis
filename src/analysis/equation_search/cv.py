"""Cross-validation at the receptive-field (RF) level. Plain K-fold is valid because RFs share no touches.
Fewer groups than cv.loo_below: leave-one-out (one 'repeat' of n splits). Otherwise cv.parts-fold repeated cv.repeats times.
Scores: held-out unit deviance (per split and per RF) and deviance R^2 against the training-fold mean.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from analysis.equation_search import glm, settings
from analysis.equation_search import terms as T


def make_folds(n: int, seed: int, repeats: int, loo_below: int, parts: int):
    """list over repeats of list of test-index arrays."""
    if n < loo_below:
        return [[np.array([i]) for i in range(n)]], "leave-one-out", n
    reps = []
    for r in range(repeats):
        perm = np.random.default_rng([seed, r]).permutation(n)
        reps.append([np.sort(a) for a in np.array_split(perm, parts)])
    return reps, f"{parts}-fold x{repeats}", parts


@dataclass
class CV:
    dev_rf: np.ndarray      # (repeats, n) held-out unit deviance
    split_err: np.ndarray   # mean held-out unit deviance per split
    parts: int

    @property
    def per_rf(self):
        return self.dev_rf.mean(0)

    @property
    def mean_dev(self):
        return float(self.per_rf.mean())

    @property
    def factor(self):
        return T.tie_rule.correction_factor(len(self.split_err), self.parts)


def run_cv(fit_predict, y, family, folds, parts) -> CV:
    """fit_predict(train_idx) -> function(test_idx) -> predicted means."""
    n = len(y)
    R = len(folds)
    dev = np.full((R, n), np.nan)
    errs = []
    for r, rep in enumerate(folds):
        for te in rep:
            mask = np.ones(n, bool)
            mask[te] = False
            tr = np.flatnonzero(mask)
            mu = fit_predict(tr)(te)
            d = glm.unit_deviance(y[te], mu, family)
            if not np.all(np.isfinite(d)):
                raise ValueError("non-finite held-out deviance")
            dev[r, te] = d
            errs.append(float(np.mean(d)))
    if np.isnan(dev).any():
        raise ValueError("a RF was never held out")
    return CV(dev, np.array(errs), parts)


def null_predictor(y, family):
    def fp(tr):
        m = float(np.mean(y[tr]))
        return lambda te: np.full(len(te), m)
    return fp


def spec_predictor(spec, X, K, y, family):
    """Amplitudes refit in every training fold; inside numbers as in `spec`."""
    def fp(tr):
        f = T.fit_fixed(spec, X[tr], K, y[tr], family)
        return lambda te: f.mu(X[te])
    return fp


def refined_predictor(spec, X, K, y, family, maxfev):
    """Inside numbers re-tuned on every training fold by Nelder-Mead, starting at the full-data values."""
    def fp(tr):
        f = T.fit_refined(spec, X[tr], K, y[tr], family, maxfev=maxfev)
        return lambda te: f.mu(X[te])
    return fp


def candidate_predictor(base, i, kind, X, K, y, family):
    """Term i of shape `kind`: inside numbers searched on the grid in every training fold."""
    def fp(tr):
        f = T.grid_fit_term(base, i, kind, X[tr], K, y[tr], family, refine=False)
        return lambda te: f.mu(X[te])
    return fp


def pair_predictor(singles, X, K, y, family, maxfev):
    """Singles re-tuned in the fold, then the best pair term scanned on the training fold and fitted."""
    def fp(tr):
        base = T.fit_refined(singles, X[tr], K, y[tr], family, maxfev=maxfev)
        pair, _ = T.scan_pair(base, X[tr], K, y[tr])
        f = T.fit_fixed(T.Spec(base.spec.terms, pair), X[tr], K, y[tr], family)
        return lambda te: f.mu(X[te])
    return fp


def lin_predictor(Zs, y, family):
    """Intercept plus linear terms in the given standardised columns (steps 2 and 3)."""
    def fp(tr):
        f = glm.fit_glm(np.column_stack([np.ones(len(tr)), Zs[tr]]), y[tr], family)
        return lambda te: glm.mean_of(np.column_stack([np.ones(len(te)), Zs[te]]) @ f.beta)
    return fp


def r2_against(cv: CV, cv_null: CV) -> float:
    return float(1.0 - cv.per_rf.sum() / cv_null.per_rf.sum())


def pick(cvs: dict, numbers: dict, factor: float):
    """Tie rule: the simplest candidate within a corrected one-SE margin of the best."""
    return T.tie_rule.pick_simplest_within_margin({k: v.split_err for k, v in cvs.items()}, numbers, factor, settings.active().selection.relative_tie_tolerance)
