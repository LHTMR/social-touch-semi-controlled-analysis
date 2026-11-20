"""Log-link Gamma GLM by Newton / IRLS steps, numpy only. Fails loudly on non-convergence and on outcomes that are not strictly positive.

Numerical limit: the linear predictor is clipped to +-ETA_MAX only when turned into a mean (exp(30) = 1e13,
far outside any outcome here); it is a guard against overflow, not a model choice.
"""
from __future__ import annotations

import numpy as np

ETA_MAX = 30.0
FAMILY = "gamma"
IRLS_MAX_ITER = 60
IRLS_TOL = 1e-9
HALVING_STEPS = 30


def mean_of(eta: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(eta, -ETA_MAX, ETA_MAX))


def unit_deviance(y: np.ndarray, mu: np.ndarray, family: str) -> np.ndarray:
    if family != FAMILY:
        raise ValueError(f"unknown family {family}: only {FAMILY} (log link) is implemented")
    r = y / mu
    return 2.0 * (r - 1.0 - np.log(r))


def check_family(y: np.ndarray) -> str:
    """Gamma needs strictly positive finite outcomes; anything else raises (no Tweedie fallback)."""
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite outcome")
    if np.any(y <= 0):
        raise ValueError("non-positive outcome: the Gamma family with log link needs y > 0")
    return FAMILY


class GlmFit:
    __slots__ = ("beta", "mu", "deviance", "iterations", "cov_unscaled", "edf_diag", "family", "n", "p")


def fit_glm(X: np.ndarray, y: np.ndarray, family: str, want_cov: bool = False) -> GlmFit:
    if family != FAMILY:
        raise ValueError(f"unknown family {family}: only {FAMILY} (log link) is implemented")
    n, p = X.shape
    beta = np.linalg.lstsq(X, np.log(y), rcond=None)[0]
    eta = X @ beta
    mu = mean_of(eta)
    dev = float(np.sum(unit_deviance(y, mu, family)))
    obj = dev
    for it in range(1, IRLS_MAX_ITER + 1):
        # Newton step with the observed information (weights y/mu): quadratic convergence where Fisher scoring creeps
        wo = y / mu
        A = X.T @ (X * wo[:, None])
        beta_new = beta + np.linalg.lstsq(A, X.T @ (y / mu - 1.0), rcond=None)[0]
        step = 1.0
        for _ in range(HALVING_STEPS):  # step halving keeps the deviance from increasing
            b_try = beta + step * (beta_new - beta)
            e = X @ b_try
            m = mean_of(e)
            d = float(np.sum(unit_deviance(y, m, family)))
            o = d
            if np.isfinite(o) and o <= obj * (1 + 1e-12) + 1e-12:
                break
            step *= 0.5
        else:
            raise RuntimeError("IRLS step halving failed")
        converged = abs(obj - o) <= IRLS_TOL * (abs(obj) + 0.1)
        beta, eta, mu, dev, obj = b_try, e, m, d, o
        if converged:
            break
    else:
        raise RuntimeError(f"IRLS did not converge: last objective change {abs(obj - o):.3g}, objective {obj:.6g}, max |eta| {np.abs(eta).max():.3g}, max |beta| {np.abs(beta).max():.3g}, n {n}, p {p}")
    f = GlmFit()
    w = mu ** 0.0  # Fisher weight of the Gamma family with log link is mu^(2-2) = 1
    A = X.T @ (X * w[:, None])
    f.beta, f.mu, f.deviance, f.iterations, f.family, f.n, f.p = beta, mu, dev, it, family, n, p
    f.cov_unscaled = None
    f.edf_diag = None
    if want_cov:
        Ainv = np.linalg.pinv(A)
        f.cov_unscaled = Ainv
        f.edf_diag = np.diag(Ainv @ (X.T @ (X * w[:, None])))
    return f


def pearson_dispersion(fit: GlmFit, y: np.ndarray) -> float:
    if fit.n - fit.p <= 0:
        raise ValueError("no residual degrees of freedom for a dispersion")
    return float(np.sum((y - fit.mu) ** 2 / fit.mu ** 2.0) / (fit.n - fit.p))
