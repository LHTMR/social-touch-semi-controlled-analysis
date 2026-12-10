"""GP ceiling, descriptive statistics and variance shares.

Variance shares (tier C): value of a set S of inputs = variance, over the RFs, of E[f | inputs in S],
estimated by averaging f over the k nearest RFs in the standardised space of S (k = max(5, round(sqrt(n)))).
Using the observed RFs as the joint distribution respects the depth-area correlation. Shapley effect of
input i = average over orderings of the value gain when i joins; the three effects add to 1 (of the variance
of the fitted equation over the RFs). Closed first-order share = value({i}) / value(all). The shares depend
on the convention (here: Shapley with the observed joint distribution) when inputs are correlated.
"""
from __future__ import annotations
import itertools
import math
import warnings
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.exceptions import ConvergenceWarning

from analysis.equation_search import settings


# ------------------------------------------------------------------ GP ceiling
def _gp(Z, ly, seed):
    g = settings.active().gp
    k = ConstantKernel(1.0, g.constant_bounds) * RBF(length_scale=np.ones(Z.shape[1]), length_scale_bounds=g.length_scale_bounds) \
        + WhiteKernel(g.noise_start, g.noise_bounds)
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=g.restarts, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # bounds hits are read from the fitted kernel instead
        gp.fit(Z, ly)
    return gp


def gp_parts(gp):
    k = gp.kernel_
    ls = np.atleast_1d(k.k1.k2.length_scale)
    noise = float(k.k2.noise_level)
    return ls, noise


def gp_predictor(Z, y, seed):
    ly = np.log(y)

    def fp(tr):
        gp = _gp(Z[tr], ly[tr], seed)
        _, noise = gp_parts(gp)
        sd_y = float(np.std(ly[tr]))
        half_var = 0.5 * noise * sd_y ** 2  # lognormal mean = median * exp(sigma^2 / 2); gamma outcome mean
        return lambda te: np.exp(gp.predict(Z[te]) + half_var)
    return fp


def gp_ard(Z, y, seed):
    gp = _gp(Z, np.log(y), seed)
    ls, noise = gp_parts(gp)
    return ls, noise, gp


# ------------------------------------------------------------------ descriptive
def spearman_block(a, b, n_perm, n_boot, seed):
    rng = np.random.default_rng(seed)
    ra, rb = rankdata(a), rankdata(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(n_perm)])
    p = float((1 + np.sum(np.abs(null) >= abs(rho))) / (n_perm + 1))
    n = len(a)
    boot = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if len(np.unique(a[ix])) < 2 or len(np.unique(b[ix])) < 2:
            continue
        boot.append(spearmanr(a[ix], b[ix]).statistic)
    boot = np.array(boot)
    return {"rho": rho, "null_lo": float(np.quantile(null, 0.025)), "null_hi": float(np.quantile(null, 0.975)),
            "perm_p": p, "boot_lo": float(np.quantile(boot, 0.025)), "boot_hi": float(np.quantile(boot, 0.975))}


def partial_spearman(y, x, others):
    """Spearman of y and x after removing the linear effect of the ranks of the other inputs from both ranks."""
    O = np.column_stack([np.ones(len(y))] + [rankdata(o) for o in others])
    ry, rx = rankdata(y), rankdata(x)
    ey = ry - O @ np.linalg.lstsq(O, ry, rcond=None)[0]
    ex = rx - O @ np.linalg.lstsq(O, rx, rcond=None)[0]
    return float(np.corrcoef(ey, ex)[0, 1])


# ------------------------------------------------------------------ variance shares
def _value(f, Z, subset, k):
    if len(subset) == 0:
        return 0.0
    n = len(f)
    S = Z[:, list(subset)]
    d = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :k]
    cond = f[idx].mean(1)
    return float(np.var(cond))


def shares(f, Z):
    n = len(f)
    k = max(5, int(round(math.sqrt(n))))
    total = float(np.var(f))
    if total <= 0:
        raise ValueError("the fitted surface is constant")
    v = {s: _value(f, Z, s, k) for r in range(4) for s in itertools.combinations(range(3), r)}
    v[(0, 1, 2)] = total  # k-nearest-neighbour smoothing would understate the full set
    shap = []
    for i in range(3):
        others = [j for j in range(3) if j != i]
        tot = 0.0
        for r in range(3):
            for s in itertools.combinations(others, r):
                w = math.factorial(len(s)) * math.factorial(2 - len(s)) / 6.0
                tot += w * (v[tuple(sorted(s + (i,)))] - v[s])
        shap.append(tot / total)
    closed1 = [v[(i,)] / total for i in range(3)]
    closed2 = {f"{a}{b}": v[(a, b)] / total for a, b in ((0, 1), (0, 2), (1, 2))}
    return {"shapley": shap, "closed1": closed1, "closed2": closed2, "k": k, "var_f": total}
