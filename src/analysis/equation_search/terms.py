"""Equation terms on the RAW positive inputs (velocity mm/s, depth mm, area mm2), using the production shape
list (flat, linear, log, quadratic, quadratic_log, power, bell, bell_log, sigmoid, sigmoid_log; no hinge), its
shape formulas, its grids of inside-curve numbers, its pair factors and its tie rule. Gamma GLM with log link.

One term per input; at most one pair term (product of one factor of each of two inputs, each factor taking its
own shape and numbers, standardised, with the single-input part removed - level by level).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from analysis.equation_search import glm, settings
from analysis.equation_search import tie_rule  # noqa: F401  (used as terms.tie_rule by cv.py)
from analysis.equation_search.grids import grid_numbers, number_bounds, pair_factor_entries
from analysis.equation_search.shapes import (CATALOGUE_ORDER, GRID_SHAPES_IN_ORDER, PAIR_FACTOR_NUMBERS, SINGLE_NUMBERS,
                                             ShapeConstants, single_columns, unit_shape, unit_shape_matrix)

INPUTS = ("velocity", "depth", "area")
SINGLE_ORDER = CATALOGUE_ORDER            # non-flat candidates, in the order the selection tries them
GRID_SHAPES = GRID_SHAPES_IN_ORDER
NUMBERS = SINGLE_NUMBERS                  # fitted numbers per single-input shape (flat included)
PAIR_NUM = PAIR_FACTOR_NUMBERS            # fitted numbers per pair factor shape


def _grids():
    return settings.active().grids


def constants_of(X: np.ndarray) -> tuple:
    """eqsearch ShapeConstants of each input, from the unit's own values (inputs only, never the outcome)."""
    out = []
    for j in range(3):
        x = X[:, j]
        if np.any(x <= 0):
            raise ValueError("raw inputs must be positive")
        lx = np.log(x)
        out.append(ShapeConstants(mean=float(x.mean()), sd=float(x.std(ddof=1)), log_mean=float(lx.mean()),
                                  log_sd=float(lx.std(ddof=1)), lo=float(x.min()), hi=float(x.max()),
                                  log_lo=float(lx.min()), log_hi=float(lx.max()), log_range=float(lx.max() - lx.min())))
    return tuple(out)


@dataclass(frozen=True)
class Term:
    kind: str
    num: tuple = ()


@dataclass(frozen=True)
class Pair:
    i: int
    j: int
    u: Term
    w: Term


@dataclass(frozen=True)
class Spec:
    terms: tuple
    pair: Pair | None = None

    def n_numbers(self) -> int:
        n = 1 + sum(NUMBERS[t.kind] for t in self.terms)
        if self.pair:
            n += 1 + PAIR_NUM[self.pair.u.kind] + PAIR_NUM[self.pair.w.kind]
        return n


def flat_spec() -> Spec:
    return Spec((Term("flat"),) * 3)


def term_cols(t: Term, x, k) -> np.ndarray:
    if t.kind in ("quadratic", "quadratic_log"):
        return single_columns(t.kind, (), x, k)
    return unit_shape(t.kind, tuple(t.num), x, k)[:, None]


def design(spec: Spec, X, K, moments=None):
    cols = [np.ones((X.shape[0], 1))]
    for i, t in enumerate(spec.terms):
        if t.kind != "flat":
            cols.append(term_cols(t, X[:, i], K[i]))
    Xs = np.hstack(cols)
    if spec.pair is None:
        return Xs, None
    p = spec.pair
    u = unit_shape(p.u.kind, tuple(p.u.num), X[:, p.i], K[p.i])
    w = unit_shape(p.w.kind, tuple(p.w.num), X[:, p.j], K[p.j])
    if moments is None:
        mu_, su, mw, sw = u.mean(), u.std(ddof=1), w.mean(), w.std(ddof=1)
        if su <= 0 or sw <= 0:
            raise ValueError("a pair factor is constant")
        prod = ((u - mu_) / su) * ((w - mw) / sw)
        coef = np.linalg.lstsq(Xs, prod, rcond=None)[0]
        moments = (mu_, su, mw, sw, coef)
    else:
        mu_, su, mw, sw, coef = moments
        prod = ((u - mu_) / su) * ((w - mw) / sw)
    return np.column_stack([Xs, prod - Xs @ coef]), moments


def free_vector(spec: Spec) -> list:
    v = []
    for t in spec.terms:
        if t.kind in GRID_SHAPES:
            v.extend(t.num)
    if spec.pair:
        for f in (spec.pair.u, spec.pair.w):
            v.extend(f.num)
    return v


def with_vector(spec: Spec, v) -> Spec:
    v = list(v)
    pos = 0
    terms = []
    for t in spec.terms:
        if t.kind in GRID_SHAPES:
            terms.append(Term(t.kind, tuple(float(a) for a in v[pos:pos + len(t.num)])))
            pos += len(t.num)
        else:
            terms.append(t)
    pair = spec.pair
    if pair:
        nu, nw = len(pair.u.num), len(pair.w.num)
        pair = replace(pair, u=Term(pair.u.kind, tuple(float(a) for a in v[pos:pos + nu])),
                       w=Term(pair.w.kind, tuple(float(a) for a in v[pos + nu:pos + nu + nw])))
        pos += nu + nw
    if pos != len(v):
        raise ValueError("free vector length mismatch")
    return Spec(tuple(terms), pair)


def bounds_for(spec: Spec, X, K) -> list:
    b = []
    for i, t in enumerate(spec.terms):
        if t.kind in GRID_SHAPES:
            b.extend(number_bounds(t.kind, K[i], X[:, i], _grids()))
    if spec.pair:
        p = spec.pair
        for f, idx in ((p.u, p.i), (p.w, p.j)):
            if f.num:
                b.extend(number_bounds(f.kind, K[idx], X[:, idx], _grids()))
    return b


class Fitted:
    def __init__(self, spec, beta, moments, glmfit, family, K):
        self.spec, self.beta, self.moments, self.glm, self.family, self.K = spec, beta, moments, glmfit, family, K

    def mu(self, X):
        Xd, _ = design(self.spec, X, self.K, self.moments)
        return glm.mean_of(Xd @ self.beta)

    @property
    def deviance(self):
        return self.glm.deviance


def fit_fixed(spec: Spec, X, K, y, family, want_cov=False) -> Fitted:
    Xd, mom = design(spec, X, K)
    f = glm.fit_glm(Xd, y, family, want_cov=want_cov)
    return Fitted(spec, f.beta, mom, f, family, K)


def fit_refined(spec: Spec, X, K, y, family, maxfev, want_cov=False) -> Fitted:
    """Inside-curve numbers tuned by Nelder-Mead from the spec's values (bounds from grids.number_bounds)."""
    x0 = free_vector(spec)
    if not x0:
        return fit_fixed(spec, X, K, y, family, want_cov)
    bnd = bounds_for(spec, X, K)
    lo = np.array([b[0] for b in bnd], dtype=float)
    hi = np.array([b[1] for b in bnd], dtype=float)
    t0 = np.clip((np.array(x0) - lo) / (hi - lo), 0, 1)

    def obj(t):
        v = lo + np.clip(t, 0, 1) * (hi - lo)
        try:
            return fit_fixed(with_vector(spec, v), X, K, y, family).deviance
        except (RuntimeError, np.linalg.LinAlgError, ValueError):
            # Search-internal: a trial point where the GLM cannot be fitted is made unattractive to the optimiser.
            # The starting point and the final choice are fitted without this guard and raise on failure.
            return 1e30
    simplex = np.vstack([t0] + [np.clip(t0 + 0.08 * np.eye(len(t0))[k] * (1 if t0[k] < 0.9 else -1), 0, 1) for k in range(len(t0))])
    r = minimize(obj, t0, method="Nelder-Mead",
                 options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-7, "initial_simplex": simplex})
    best = with_vector(spec, lo + np.clip(r.x, 0, 1) * (hi - lo))
    f0 = fit_fixed(spec, X, K, y, family)
    f1 = fit_fixed(best, X, K, y, family, want_cov)
    return f1 if f1.deviance <= f0.deviance else fit_fixed(spec, X, K, y, family, want_cov)


def candidate_terms(kind: str, i: int, X, K) -> list:
    if kind in GRID_SHAPES:
        return [Term(kind, tuple(n)) for n in grid_numbers(kind, K[i], X[:, i], _grids())]
    return [Term(kind, ())]


_SKIPPED_GRID_POINTS = {"count": 0}


def reset_skipped_grid_points() -> None:
    _SKIPPED_GRID_POINTS["count"] = 0


def skipped_grid_points() -> int:
    """Grid points of grid_fit_term skipped (GLM not fittable) since the last reset_skipped_grid_points() in this process."""
    return int(_SKIPPED_GRID_POINTS["count"])


def grid_fit_term(base: Spec, i: int, kind: str, X, K, y, family, refine: bool) -> Fitted:
    best = None
    last = "none"
    for t in candidate_terms(kind, i, X, K):
        spec = Spec(tuple(t if k == i else base.terms[k] for k in range(3)), base.pair)
        try:
            f = fit_fixed(spec, X, K, y, family)
        except (RuntimeError, np.linalg.LinAlgError) as e:
            # one grid point whose GLM cannot be fitted is skipped and counted; if no point works the raise below fires
            _SKIPPED_GRID_POINTS["count"] += 1
            last = repr(e)
            continue
        if best is None or f.deviance < best.deviance:
            best = f
    if best is None:
        raise RuntimeError(f"no admissible grid point for {kind}; last fit error {last}; base {base}")
    return fit_refined(best.spec, X, K, y, family, maxfev=settings.active().selection.maxfev_candidate) if refine else best


# ---------------------------------------------------------------- pair scan (score gain, as eqsearch scores pairs)
def _factor_matrices(X, K):
    out = []
    for j in range(3):
        entries = pair_factor_entries(K[j], X[:, j], settings.active().active, _grids())
        M = unit_shape_matrix(entries, X[:, j], K[j])
        sd = M.std(axis=0, ddof=1)
        ok = sd > 1e-9 * max(1.0, np.abs(M).max())
        M = (M[:, ok] - M[:, ok].mean(0)) / sd[ok]
        out.append(([e for e, k in zip(entries, ok) if k], M))
    return out


def scan_pair(base: Fitted, X, K, y):
    """Best pair (inputs, factor shapes and numbers) by the score gain on the base fit's working residual
    (Gamma log link: working weights 1). Product standardised and made orthogonal to the single-input design."""
    if base.family != "gamma":
        raise NotImplementedError("pair scan written for the Gamma family (no exact zeros in these outcomes)")
    Xs, _ = design(base.spec, X, base.K, base.moments)
    Q, _ = np.linalg.qr(Xs)
    r = (y - base.mu(X)) / base.mu(X)
    fm = _factor_matrices(X, K)
    best = (-1.0, None)
    for (a, b) in ((0, 1), (0, 2), (1, 2)):
        ea, Ma = fm[a]
        eb, Mb = fm[b]
        for ia in range(Ma.shape[1]):
            P = Ma[:, ia:ia + 1] * Mb
            P = P - Q @ (Q.T @ P)
            den = np.einsum("ij,ij->j", P, P)
            num = (r @ P) ** 2
            g = np.where(den > 1e-9, num / np.maximum(den, 1e-12), -1.0)
            ib = int(np.argmax(g))
            if g[ib] > best[0]:
                best = (float(g[ib]), (a, b, ea[ia], eb[ib]))
    if best[1] is None:
        raise RuntimeError("no admissible pair term")
    a, b, eu, ew = best[1]
    return Pair(a, b, Term(eu.shape, tuple(eu.num)), Term(ew.shape, tuple(ew.num))), best[0]


# ---------------------------------------------------------------- equation text
def term_text(t: Term, name: str) -> str:
    n = t.num
    nm = name
    f = {"linear": lambda: f"({nm} standardised)", "log": lambda: f"(log {nm} standardised)",
         "quadratic": lambda: f"quadratic({nm}) [two coefficients]", "quadratic_log": lambda: f"quadratic(log {nm}) [two coefficients]",
         "power": lambda: f"({nm}/max {nm})^{n[0]:.3g}",
         "bell": lambda: f"exp(-({nm}-{n[0]:.3g})^2/(2*{n[1]:.3g}^2))",
         "bell_log": lambda: f"exp(-(ln {nm}-{n[0]:.3g})^2/(2*{n[1]:.3g}^2))",
         "sigmoid": lambda: f"1/(1+exp(-{n[1]:.3g}*({nm}-{n[0]:.3g})))",
         "sigmoid_log": lambda: f"1/(1+exp(-{n[1]:.3g}*(ln {nm}-{n[0]:.3g})))"}
    return f[t.kind]()


def equation_text(fit: Fitted) -> str:
    sp, b = fit.spec, fit.beta
    parts = [f"{b[0]:.4g}"]
    pos = 1
    for i, t in enumerate(sp.terms):
        if t.kind == "flat":
            continue
        w = 2 if t.kind in ("quadratic", "quadratic_log") else 1
        if w == 2:
            parts.append(f"{b[pos]:+.4g}*s1 {b[pos + 1]:+.4g}*s2 [{term_text(t, INPUTS[i])}]")
        else:
            parts.append(f"{b[pos]:+.4g}*{term_text(t, INPUTS[i])}")
        pos += w
    if sp.pair:
        p = sp.pair
        parts.append(f"{b[pos]:+.4g}*pair[{term_text(p.u, INPUTS[p.i])} x {term_text(p.w, INPUTS[p.j])}]")
    return "y = exp(" + " ".join(parts) + ")"


def parameter_names(spec: Spec) -> list:
    names = ["intercept"]
    for i, t in enumerate(spec.terms):
        if t.kind in ("quadratic", "quadratic_log"):
            names += [f"amp1_{INPUTS[i]}", f"amp2_{INPUTS[i]}"]
        elif t.kind != "flat":
            names.append(f"amp_{INPUTS[i]}")
    if spec.pair:
        names.append(f"amp_pair_{INPUTS[spec.pair.i]}_x_{INPUTS[spec.pair.j]}")
    return names


_LAB = {"power": ("exponent",), "bell": ("centre", "width"), "bell_log": ("centre", "width"),
        "sigmoid": ("centre", "steepness"), "sigmoid_log": ("centre", "steepness"), "quadratic": ("angle",), "quadratic_log": ("angle",)}


def number_names(spec: Spec) -> list:
    nm = []
    for i, t in enumerate(spec.terms):
        if t.kind in GRID_SHAPES:
            nm.extend(f"{INPUTS[i]}_{t.kind}_{l}" for l in _LAB[t.kind])
    if spec.pair:
        p = spec.pair
        for f, idx, tag in ((p.u, p.i, "u"), (p.w, p.j, "w")):
            if f.num:
                nm.extend(f"pair_{tag}_{INPUTS[idx]}_{f.kind}_{l}" for l in _LAB[f.kind])
    return nm
