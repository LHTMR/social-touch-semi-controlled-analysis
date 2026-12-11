"""Statistics of the stroke-direction analysis: Holm, t interval, label-shuffle permutation test, bootstrap interval, Freedman-Lane location control. Pure functions, explicit generators."""
from __future__ import annotations

import numpy as np
from scipy import stats as sst


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, float)
    if p.ndim != 1 or np.isnan(p).any():
        raise ValueError("holm needs a 1-D array without NaN")
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def t_interval(x, confidence: float = 0.95):
    """t-based interval of the mean of x; (nan, nan) for fewer than 2 values."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    h = sst.t.ppf(0.5 + confidence / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def label_shuffle_p(a, is_distal, rng, draws: int, chunk: int) -> float:
    """Two-sided p of the gap mean(a | distal) - mean(a | proximal) when the direction labels are shuffled among the strokes of the neuron.
    p = (1 + #{|gap*| >= |gap|}) / (1 + draws), so the smallest possible value is 1 / (1 + draws)."""
    a = np.asarray(a, float)
    isd = np.asarray(is_distal, bool)
    nd, npr = int(isd.sum()), int((~isd).sum())
    if nd < 1 or npr < 1:
        raise ValueError("both directions need at least one stroke")
    tot = a.sum()
    obs = a[isd].mean() - a[~isd].mean()
    cnt = 0
    for s in range(0, draws, chunk):
        k = min(chunk, draws - s)
        idx = rng.permuted(np.tile(np.arange(len(a)), (k, 1)), axis=1)
        sd = a[idx[:, :nd]].sum(1)              # the first nd shuffled strokes play the distal group
        cnt += int(np.sum(np.abs(sd / nd - (tot - sd) / npr) >= abs(obs) - 1e-12))
    return (1 + cnt) / (1 + draws)


def bootstrap_gap_interval(a_distal, a_proximal, rng, draws: int, chunk: int, confidence: float = 0.95):
    """Percentile interval of the gap mean(distal) - mean(proximal), strokes resampled with replacement inside each direction."""
    a_d, a_p = np.asarray(a_distal, float), np.asarray(a_proximal, float)
    out = np.empty(draws)
    for s in range(0, draws, chunk):
        k = min(chunk, draws - s)
        bd = a_d[rng.integers(0, len(a_d), size=(k, len(a_d)))].mean(1)
        bp = a_p[rng.integers(0, len(a_p), size=(k, len(a_p)))].mean(1)
        out[s:s + k] = bd - bp
    lo = 100 * (1 - confidence) / 2
    return tuple(np.percentile(out, [lo, 100 - lo]))


def freedman_lane(a, d, mid, rng, draws: int, chunk: int):
    """Freedman-Lane permutation test of the direction coefficient b1 in a = b0 + b1 d + b2 mid (t statistic, residuals of the reduced model a = b0 + b2 mid permuted).
    Returns (b1, t, p) with p = (1 + #{|t*| >= |t|}) / (1 + draws)."""
    a = np.asarray(a, float)
    n = len(a)
    X = np.c_[np.ones(n), np.asarray(d, float), np.asarray(mid, float)]
    Z = X[:, [0, 2]]
    XtXi = np.linalg.inv(X.T @ X)

    def coef_t(Y):                       # Y (n, B)
        b = XtXi @ (X.T @ Y)
        r = Y - X @ b
        s2 = (r ** 2).sum(0) / (n - 3)
        return b[1], b[1] / np.sqrt(s2 * XtXi[1, 1])
    b1, t = (v[0] for v in coef_t(a[:, None]))
    bz = np.linalg.lstsq(Z, a, rcond=None)[0]
    fit, res = Z @ bz, a - Z @ bz
    ts = np.empty(draws)
    for s in range(0, draws, chunk):
        k = min(chunk, draws - s)
        idx = rng.permuted(np.tile(np.arange(n), (k, 1)), axis=1)
        ts[s:s + k] = coef_t((fit[None, :] + res[idx]).T)[1]
    return float(b1), float(t), float((1 + np.sum(np.abs(ts) >= abs(t) - 1e-12)) / (1 + draws))
