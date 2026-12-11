"""Robust radial super-Gaussian profile fit and its curvature landmarks.

Profile
-------
    v(r) = b + A * g(r),    g(r) = exp(-(r / w) ** p),    p >= p_min

Writing ``t = (r / w) ** p``, the derivatives of ``g`` along ``r`` are

    g''  =  g p t (p t - (p - 1)) / r**2
    g''' =  g p t (-p**2 t**2 + 3 p (p - 1) t - (p - 1)(p - 2)) / r**3

and the three landmarks of the hill are closed-form roots in ``t``:

    core = shoulder  (inner zero of g''')  t = (3(p-1) - sqrt((p-1)(5p-1))) / (2p)
    mid  = inflection (g'' = 0)            t = (p-1) / p
    foot = toe       (outer zero of g''')  t = (3(p-1) + sqrt((p-1)(5p-1))) / (2p)

    r_k = w * t_k ** (1/p),   level_k = b + A * exp(-t_k)

For ``p <= 2`` the inner root is not positive (no plateau): ``t_core = 0`` and the
core collapses to the peak. Check ``p = 2`` (Gaussian, ``w = sqrt(2) sigma``):
``r_mid = sigma``, ``r_foot = sqrt(3) sigma``.

The fit is a weighted (by exposure) ``soft_l1`` robust least squares from a fixed
multi-start grid (exponent x width); the lowest-cost solution is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

__all__ = [
    "SuperGaussianFit",
    "ProfileFitError",
    "super_gaussian_landmark_t",
    "fit_super_gaussian_profile",
]

LEVEL_NAMES = ("core", "mid", "foot")

# Multi-start grid of the non-linear solver (initial exponent x initial width as a
# fraction of the largest radius). These only seed the optimiser; the model and its
# bounds are set by the caller's parameters.
_START_EXPONENTS = (2.0, 4.0, 8.0)
_START_WIDTH_FRACS = (0.3, 0.7)


class ProfileFitError(ValueError):
    """The data cannot support a radial profile fit (too few cells, no hill)."""


@dataclass(frozen=True)
class SuperGaussianFit:
    """Fitted ``b + A exp(-(r/w)^p)`` and its landmark radii (mm) / levels."""

    b: float
    A: float
    w: float
    p: float
    p_at_bound: bool
    resid_mad: float
    cost_per_cell: float
    r_levels: dict
    level_values: dict


def super_gaussian_landmark_t(p: float) -> dict[str, float]:
    """Landmark values of ``t = (r/w)^p`` for exponent ``p`` (see module docstring)."""
    if not p >= 1.0:
        raise ValueError(f"super-Gaussian exponent must be >= 1, got {p}")
    disc = np.sqrt((p - 1.0) * (5.0 * p - 1.0))
    return {
        "core": max(0.0, (3.0 * (p - 1.0) - disc) / (2.0 * p)),
        "mid": (p - 1.0) / p,
        "foot": (3.0 * (p - 1.0) + disc) / (2.0 * p),
    }


def fit_super_gaussian_profile(
    r: np.ndarray,
    v: np.ndarray,
    weights: np.ndarray,
    *,
    p_min: float,
    p_max: float,
    f_scale_frac: float,
    min_cells: int,
    max_nfev: int,
) -> SuperGaussianFit:
    """Weighted robust least squares of ``v = b + A exp(-(r/w)^p)``.

    Parameters
    ----------
    r, v, weights:
        1-D arrays: pseudo-radius (mm), observed value, exposure weight (> 0).
    p_min, p_max:
        Bounds of the exponent.
    f_scale_frac:
        ``soft_l1`` scale as a fraction of the 5-95 % value range.
    min_cells:
        Minimum number of cells; fewer raises :class:`ProfileFitError`.
    max_nfev:
        Maximum function evaluations per start.

    Bounds: ``b`` in [1st percentile of v, max v] (the land level cannot lie below
    almost every observation), ``A`` in [0, 4 x range], ``w`` in [0.25, 10 x max r + 1].
    """
    if not (r.shape == v.shape == weights.shape and r.ndim == 1):
        raise ValueError(
            f"fit_super_gaussian_profile: r/v/weights must be equal-length 1-D arrays, "
            f"got {r.shape}, {v.shape}, {weights.shape}"
        )
    if not p_max > p_min:
        raise ValueError(f"p_max ({p_max}) must exceed p_min ({p_min})")
    if r.size < min_cells:
        raise ProfileFitError(f"only {r.size} cells for the radial profile fit (< {min_cells})")
    if not np.all(np.isfinite(r) & np.isfinite(v) & np.isfinite(weights) & (weights > 0)):
        raise ValueError("fit_super_gaussian_profile: non-finite input or non-positive weight")
    sw = np.sqrt(weights / np.median(weights))
    vlo, vhi = np.percentile(v, [5, 95])
    A0 = float(vhi - vlo)
    if not A0 > 0:
        raise ProfileFitError("flat values: no hill to fit")
    f_scale = max(1e-6, f_scale_frac * A0)
    rmax = float(r.max())
    lo = np.array([float(np.percentile(v, 1)), 0.0, 0.25, p_min])
    hi = np.array([float(v.max()), 4 * A0, 10 * rmax + 1.0, p_max])

    def resid(q):
        return sw * (q[0] + q[1] * np.exp(-np.power(r / q[2], q[3])) - v)

    best = None
    for p0 in _START_EXPONENTS:
        for wf in _START_WIDTH_FRACS:
            q0 = np.clip([vlo, A0, max(wf * rmax, 0.5), p0],
                         lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
            res = optimize.least_squares(resid, q0, bounds=(lo, hi), loss="soft_l1",
                                         f_scale=f_scale, max_nfev=max_nfev)
            if best is None or res.cost < best.cost:
                best = res
    b, Am, wm, p = (float(x) for x in best.x)
    if not Am > 0:
        raise ProfileFitError("fitted hill amplitude is 0: no hill")
    lt = super_gaussian_landmark_t(p)
    return SuperGaussianFit(
        b=b, A=Am, w=wm, p=p,
        p_at_bound=bool(p <= p_min * 1.001 or p >= p_max * 0.999),
        resid_mad=float(1.4826 * np.median(np.abs(best.fun / sw))),
        cost_per_cell=float(best.cost / r.size),
        r_levels={k: float(wm * t ** (1.0 / p)) for k, t in lt.items()},
        level_values={k: float(b + Am * np.exp(-t)) for k, t in lt.items()},
    )
