"""Area-curve RF boundaries: core / mid / foot levels read off the superlevel area curve.

Computational core of the ``area_curve`` boundary method
(:mod:`analysis.receptive_field_mapping.boundary.methods.area_curve`). Input is the
published, gridded RF map of one gesture (NaN outside the observed region) plus the
grid cell size in mm per axis (cells need not be square). All arrays are ``(R, C)``
grids with axis 0 = U and axis 1 = V; connectivity is 8-neighbour throughout.

Pipeline
--------
1. Smooth the map once: NaN-aware normalised Gaussian, ``sigma_mm`` converted per
   axis (``sigma_cells = sigma_mm / cell_mm[axis]``). NaN stays NaN (unobserved is
   never treated as low).
2. Merge tree (union-find over the valid cells in descending value order): the exact
   area ``A(t)`` of the superlevel component holding the peak, for every level ``t``,
   and the topographic prominence of every local maximum (elder rule).
3. Radial-equivalent profile ``t(r_eq)``, ``r_eq = sqrt(A / pi)`` mm, resampled on a
   uniform radius grid of ``n_r`` points. For a self-similar hill (any elliptic or
   irregular level-set shape) ``t(r_eq)`` is the 1-D radial profile, so plateau /
   slope / foot are read independently of the RF shape.
4. Saturation (censoring) guard: along the curve (``n_sat_probe`` radii) the share of
   the component boundary that is blocked (next to NaN, the grid edge or a foreign
   basin) is tracked. Once the open share falls below ``sat_frac`` x its running
   maximum, the component cannot grow any more and ``t(r_eq)`` shows an artificial
   cliff; the profile is analysed only up to that radius ``r_sat``.
5. Level selection (``level_method``):

   - ``'pl3'`` (default): continuous 3-segment piecewise-linear fit of ``t(r_eq)``
     with exhaustively searched breakpoints ``b1 < b2`` (core = ``t(b1)``, foot =
     ``t(b2)``). The foot is accepted only when the third segment is flat
     (``|s3| <= flat_ratio * |s2|``) and at least ``min_foot_mm`` long; otherwise
     the profile is refit with 2 segments and the foot is CENSORED (foot =
     ``t(r_sat)``, the lowest supported level). mid = steepest descent of the
     r-smoothed profile (``sigma_r_mm``) between the core and foot radii.
   - ``'sg'``: least-squares super-Gaussian ``b + A exp(-(r/w)^p)``; landmarks at the
     zeros of its 2nd / 3rd derivatives.
   - ``'deriv'``: shoulder / toe = extrema of ``t''`` of the r-smoothed profile
     around the steepest point.
   - ``'logistic'``: ``t = b + a / (1 + exp((r - r0) / w))``; core / foot =
     ``r0 -/+ 1.317 w`` (zeros of ``t'''``), mid = ``r0``.

6. Masks: the component of ``{surface >= level}`` holding the peak (holes inside
   filled, restricted to valid cells). Nested by construction.

``multi_peak=True``: significant peaks (prominence ``>= max(prom_frac * (max - min),
prom_noise_k * noise)``, basin area ``>= min_peak_area_mm2``) are each analysed inside
their watershed basin; the masks are the per-peak unions (each peak's core / mid
inside its own foot). The main peak is the highest one.

Errors
------
:class:`AreaCurveUnavailable` (a ``ValueError``) is raised when the data cannot
support the analysis (empty map, uncensored range too short for the fit, no
significant peak, a fit that cannot be carried out); the method adapter turns it
into "no boundary". Every other inconsistency raises a plain ``ValueError``.

Ported from the prototype ``rfb/methods/area_curve.py`` (2026-10); numerically
identical for identical inputs and parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
from scipy import ndimage, optimize

from analysis.receptive_field_mapping.metrics.rf_level_set_geometry import (
    EIGHT_CONNECTIVITY,
    boundary_fractions,
    fill_valid_holes,
    merge_tree,
    merge_tree_area,
)

__all__ = [
    "AREA_CURVE_LEVEL_METHODS",
    "LEVEL_ORDER",
    "LOGISTIC_K",
    "AreaCurveUnavailable",
    "AreaCurveParams",
    "AreaCurveResult",
    "smooth_nan",
    "peak_component",
    "fit_pl",
    "fit_sg",
    "sg_landmark_t",
    "select_levels",
    "analyse_hill",
    "significant_peaks",
    "compute_area_curve",
]

LEVEL_ORDER = ("core", "mid", "foot")
AREA_CURVE_LEVEL_METHODS = ("pl3", "sg", "deriv", "logistic")
LOGISTIC_K = float(np.log(2.0 + np.sqrt(3.0)))  # 1.317: t''' = 0 of a logistic


class AreaCurveUnavailable(ValueError):
    """The data cannot support an area-curve analysis (-> no boundary)."""


@dataclass(frozen=True)
class AreaCurveParams:
    """Every knob of the area-curve analysis (validated on construction)."""

    sigma_mm: float = 2.0
    """Map smoothing sigma (mm), converted per axis; 0 = no smoothing."""
    level_method: str = "pl3"
    """How the three levels are read off ``t(r_eq)``: pl3 | sg | deriv | logistic."""
    n_r: int = 150
    """Points of the uniform radius grid the profile is resampled on."""
    sat_frac: float = 0.5
    """Saturation when the open boundary share < sat_frac x its running max."""
    cens_frac: float = 0.5
    """A level is censored when >= this share of its boundary touches unobserved cells."""
    flat_ratio: float = 0.35
    """pl3: foot / plateau accepted when |slope| <= flat_ratio x |slope of the flank|."""
    min_foot_mm: float = 2.0
    """Profile length (mm) required beyond the foot for it to count as observed."""
    sigma_r_mm: float = 1.0
    """Smoothing (mm) of t(r) before derivatives (mid = steepest point)."""
    min_seg_mm: float = 1.0
    """Minimum length (mm) of a piecewise-linear segment."""
    n_sat_probe: int = 60
    """Radii probed along the curve for saturation."""
    prom_frac: float = 0.2
    """multi_peak: min prominence as a fraction of the map's value range."""
    prom_noise_k: float = 3.0
    """multi_peak: min prominence as a multiple of the robust noise SD."""
    min_peak_area_mm2: float = 20.0
    """multi_peak: min watershed-basin area (mm^2) of a secondary peak."""
    fill_holes: bool = True
    """Fill holes inside each level mask (restricted to valid cells)."""
    multi_peak: bool = False
    """False = main hill only; True = every significant peak (union of per-basin levels)."""

    def __post_init__(self) -> None:
        types = {"level_method": str, "n_r": int, "n_sat_probe": int,
                 "fill_holes": bool, "multi_peak": bool}
        for f in fields(self):
            v = getattr(self, f.name)
            want = types.get(f.name, float)
            if want is float:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
            elif want is int:
                ok = isinstance(v, int) and not isinstance(v, bool)
            else:
                ok = isinstance(v, want)
            if not ok:
                raise ValueError(f"AreaCurveParams.{f.name} must be {want.__name__}, got {v!r}")
        if self.level_method not in AREA_CURVE_LEVEL_METHODS:
            raise ValueError(
                f"AreaCurveParams.level_method must be one of {AREA_CURVE_LEVEL_METHODS}, "
                f"got {self.level_method!r}"
            )
        checks = (
            ("sigma_mm", self.sigma_mm >= 0),
            ("n_r", self.n_r >= 10),
            ("sat_frac", 0.0 < self.sat_frac <= 1.0),
            ("cens_frac", 0.0 < self.cens_frac <= 1.0),
            ("flat_ratio", self.flat_ratio >= 0),
            ("min_foot_mm", self.min_foot_mm >= 0),
            ("sigma_r_mm", self.sigma_r_mm >= 0),
            ("min_seg_mm", self.min_seg_mm > 0),
            ("n_sat_probe", self.n_sat_probe >= 2),
            ("prom_frac", 0.0 <= self.prom_frac <= 1.0),
            ("prom_noise_k", self.prom_noise_k >= 0),
            ("min_peak_area_mm2", self.min_peak_area_mm2 >= 0),
        )
        for name, ok in checks:
            if not ok:
                raise ValueError(f"AreaCurveParams.{name} out of range: {getattr(self, name)!r}")


@dataclass(frozen=True)
class AreaCurveResult:
    """Outcome of :func:`compute_area_curve` on one gesture's map."""

    surface: np.ndarray
    """(R, C) smoothed map the levels are read on (NaN outside the analysed region)."""
    masks: dict
    """{'core'|'mid'|'foot': (R, C) bool}, nested inner -> outer (union over peaks)."""
    levels: dict
    """{'core'|'mid'|'foot': float} iso-values of the main peak's hill."""
    peaks: tuple
    """((row, col), ...) analysed peaks; ``peaks[0]`` is the main (highest) one."""
    observed: np.ndarray
    """(R, C) bool, cells with data (the published map's valid mask)."""
    level_censored: dict
    """{'core'|'mid'|'foot': bool} censoring of the level on any analysed hill."""
    plateau_shape: str
    """'flat' when the main hill's profile has a detected plateau, else 'cone'."""
    per_peak: tuple = field(default=())
    """One ``dict(peak, levels, diag)`` per analysed peak (main first)."""
    peak_detection: dict = field(default_factory=dict)
    """multi_peak: prominence threshold, noise SD, candidate count."""


# --------------------------------------------------------------------------- smoothing
def smooth_nan(z: np.ndarray, valid: np.ndarray, sigma_mm: float, cell_mm) -> np.ndarray:
    """NaN-aware normalised Gaussian smoothing; sigma in mm, converted per axis."""
    if sigma_mm < 0:
        raise ValueError(f"sigma_mm must be >= 0, got {sigma_mm}")
    if not valid.any():
        raise AreaCurveUnavailable("no valid cell to smooth")
    if sigma_mm == 0:
        return np.where(valid, z, np.nan)
    sig = (sigma_mm / float(cell_mm[0]), sigma_mm / float(cell_mm[1]))
    w = valid.astype(float)
    num = ndimage.gaussian_filter(np.where(valid, z, 0.0), sig, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(w, sig, mode="constant", cval=0.0)
    out = np.full(z.shape, np.nan)
    out[valid] = num[valid] / den[valid]
    return out


# --------------------------------------------------------------------------- geometry
def peak_component(surface: np.ndarray, region: np.ndarray, level: float, peak_ij) -> np.ndarray:
    """8-connected component of ``region & (surface >= level)`` holding ``peak_ij``."""
    m = region & (surface >= level)
    if not m[peak_ij]:
        raise ValueError(f"peak {peak_ij} not in the superlevel set at {level}")
    lab, _ = ndimage.label(m, structure=EIGHT_CONNECTIVITY)
    return lab == lab[peak_ij]


# --------------------------------------------------------------------------- profile fits
def _pl_design(r, bks):
    cols = [np.ones_like(r), r] + [np.maximum(r - b, 0.0) for b in bks]
    return np.stack(cols, axis=1)


def fit_pl(r: np.ndarray, y: np.ndarray, n_seg: int, min_len: float) -> dict | None:
    """Continuous piecewise-linear LSQ fit with exhaustively searched breakpoints.

    Breakpoints are searched on the ``r`` grid (batched normal equations). Only
    mountain-shaped fits are kept: the second segment descends and is the steepest.
    Returns ``dict(sse, breaks, coef, slopes)``, or ``None`` when no candidate fit is
    mountain-shaped (PL2: no shoulder; PL3: no foot). Raises
    :class:`AreaCurveUnavailable` when ``r`` is too short for any breakpoint set.
    """
    if n_seg not in (2, 3):
        raise ValueError(f"fit_pl: n_seg must be 2 or 3, got {n_seg}")
    n = r.size
    cand = np.arange(2, n - 2)
    base = np.stack([np.ones_like(r), r], axis=1)
    hinge = np.maximum(r[None, :] - r[cand][:, None], 0.0)  # (nc, n)
    best = (np.inf, None, None)
    if n_seg == 2:
        ok = (r[-1] - r[cand]) >= min_len
        X = np.concatenate([np.broadcast_to(base, (cand.size, n, 2)), hinge[:, :, None]],
                           axis=2)[ok]
        bks = [(r[c],) for c in cand[ok]]
        sets = [(X, bks)]
    else:
        sets = []
        for ia, a in enumerate(cand):
            jb = np.flatnonzero((cand > a) & (r[cand] - r[a] >= min_len))
            if jb.size == 0:
                continue
            X = np.concatenate([np.broadcast_to(base, (jb.size, n, 2)),
                                np.broadcast_to(hinge[ia][None, :, None], (jb.size, n, 1)),
                                hinge[jb][:, :, None]], axis=2)
            sets.append((X, [(r[a], r[cand[j]]) for j in jb]))
    for X, bks in sets:
        if len(bks) == 0:
            continue
        XtX = np.einsum("bnk,bnl->bkl", X, X) + 1e-12 * np.eye(X.shape[2])
        Xty = np.einsum("bnk,n->bk", X, y)
        c = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        sse = np.sum((np.einsum("bnk,bk->bn", X, c) - y) ** 2, axis=1)
        # shape constraint: segment 2 is the steepest descending one (plateau/shoulder
        # -> slope -> toe); fits violating it are not mountain-shaped and are rejected.
        sl = np.cumsum(c[:, 1:], axis=1)
        okc = sl[:, 1] < 0
        okc &= sl[:, 1] <= sl[:, 0]
        if sl.shape[1] == 3:
            okc &= sl[:, 1] <= sl[:, 2]
        if not okc.any():
            continue
        sse = np.where(okc, sse, np.inf)
        i = int(np.argmin(sse))
        if sse[i] < best[0]:
            best = (float(sse[i]), bks[i], c[i])
    if not any(len(b) for _, b in sets):
        raise AreaCurveUnavailable(
            f"PL{n_seg} fit impossible: r range {r[0]:.2f}-{r[-1]:.2f} mm too short"
        )
    if best[1] is None:
        return None
    sse, bks, c = best
    slopes = np.cumsum(c[1:])  # slope of each segment
    return dict(sse=sse, breaks=tuple(float(b) for b in bks), coef=c, slopes=slopes)


def _smooth1d(y: np.ndarray, dr: float, sigma_r_mm: float) -> np.ndarray:
    s = sigma_r_mm / dr
    return ndimage.gaussian_filter1d(y, s, mode="nearest") if s > 0 else y.copy()


def sg_landmark_t(p: float) -> dict:
    """Landmark values of ``(r/w)^p`` for ``g = exp(-(r/w)^p)``.

    core = inner zero of g''' (shoulder), mid = zero of g'' , foot = outer zero of
    g''' (toe). ``p <= 2``: no plateau, the core collapses to ``r = 0``.
    """
    disc = np.sqrt((p - 1.0) * (5.0 * p - 1.0))
    return {"core": max(0.0, (3.0 * (p - 1.0) - disc) / (2.0 * p)), "mid": (p - 1.0) / p,
            "foot": (3.0 * (p - 1.0) + disc) / (2.0 * p)}


def fit_sg(r: np.ndarray, t: np.ndarray, p_bounds=(1.2, 30.0)) -> dict:
    """LSQ fit ``t(r) = b + A exp(-(r/w)^p)`` (multi-start over p and w).

    Returns ``dict(b, A, w, p, rmse, p_at_bound, r_core, r_mid, r_foot, t_core, ...)``.
    """
    tmin, tmax = float(t.min()), float(t.max())
    A0 = tmax - tmin
    if not A0 > 0:
        raise AreaCurveUnavailable("flat area-curve profile")
    half = r[np.argmax(t <= tmin + 0.5 * A0)]
    w0 = max(float(half), float(r[1] - r[0]) * 2)
    lo = np.array([tmin - 2.0 * A0, 0.0, float(r[1] - r[0]), p_bounds[0]])
    hi = np.array([tmax, 3.0 * A0, 10.0 * float(r[-1]) + 1.0, p_bounds[1]])

    def f(q):
        return q[0] + q[1] * np.exp(-np.power(np.maximum(r, 0) / q[2], q[3])) - t

    best = None
    for p0 in (2.0, 4.0, 8.0):
        for wf in (0.8, 1.0, 1.5):
            q0 = np.clip([tmin, A0, w0 * wf, p0], lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
            res = optimize.least_squares(f, q0, bounds=(lo, hi), max_nfev=4000)
            if best is None or res.cost < best.cost:
                best = res
    b, A, w, pp = best.x
    lt = sg_landmark_t(pp)
    out = dict(b=float(b), A=float(A), w=float(w), p=float(pp),
               rmse=float(np.sqrt(2 * best.cost / r.size)),
               p_at_bound=bool(pp <= p_bounds[0] * 1.001 or pp >= p_bounds[1] * 0.999))
    for k, v in lt.items():
        out[f"r_{k}"] = float(w * v ** (1.0 / pp))
        out[f"t_{k}"] = float(b + A * np.exp(-v))
    return out


def select_levels(r: np.ndarray, t: np.ndarray, *, level_method: str, flat_ratio: float,
                  min_foot_mm: float, sigma_r_mm: float, min_seg_mm: float) -> dict:
    """Radii of the three levels on the profile ``t(r)``.

    Returns ``dict(method, r_core, r_mid, r_foot, plateau_detected, mid_detected,
    foot_detected, ...fit diagnostics)``; ``r_foot`` is None when the foot is not
    observed (censored). ``'deriv'`` and ``'logistic'`` do not assess a plateau or
    the mid's observability: ``plateau_detected`` / ``mid_detected`` are False and
    ``foot_detected`` is ``r_foot is not None``.
    """
    dr = float(r[1] - r[0])
    ts = _smooth1d(t, dr, sigma_r_mm)
    slope = np.gradient(ts, dr)
    out: dict = dict(method=level_method)
    if level_method == "pl3":
        p3 = fit_pl(r, t, 3, min_seg_mm)
        if p3 is None:
            foot_ok = False
            out["pl3"] = None
        else:
            s1, s2, s3 = p3["slopes"]
            b1, b2 = p3["breaks"]
            foot_ok = (abs(s3) <= flat_ratio * abs(s2)) and (r[-1] - b2 >= min_foot_mm)
            out["pl3"] = dict(breaks=(b1, b2), slopes=(s1, s2, s3), sse=p3["sse"])
        no_shoulder = False
        if foot_ok:
            r_core, r_foot = b1, b2
        else:
            p2 = fit_pl(r, t, 2, min_seg_mm)
            if p2 is None:
                # no shoulder: the hill top is the peak itself (core collapses to the peak)
                out["pl2"] = None
                r_core, r_foot = float(r[0]), None
                s1, s2 = 0.0, -1.0
                no_shoulder = True
            else:
                out["pl2"] = dict(breaks=p2["breaks"], slopes=tuple(p2["slopes"]), sse=p2["sse"])
                r_core, r_foot = p2["breaks"][0], None
                s1, s2 = p2["slopes"]
        out["no_shoulder"] = no_shoulder
        hi = r_foot if r_foot is not None else r[-1]
        sel = (r >= r_core) & (r <= hi)
        if not sel.any():
            raise ValueError("empty core..foot interval")
        r_mid = float(r[sel][np.argmin(slope[sel])])
        out["plateau_detected"] = bool(abs(s1) <= flat_ratio * abs(s2)) and not no_shoulder
        out["foot_detected"] = bool(foot_ok)
        # mid is only "observed" if the profile visibly becomes less steep after it
        # (otherwise the steepest point is where the observed range ends / noise on a
        # straight cone)
        hi_i = np.flatnonzero(r <= hi)[-1]
        tail = slope[max(np.flatnonzero(r <= r_mid)[-1], int(0.85 * hi_i)):hi_i + 1]
        out["mid_detected"] = bool(foot_ok or (tail.size > 0
                                               and tail.mean() >= 0.7 * slope[sel].min()
                                               and r_mid < hi - min_foot_mm))
    elif level_method == "sg":
        fit = fit_sg(r, t)
        out["sg"] = fit
        r_core = min(fit["r_core"], float(r[-1]))
        r_mid = min(max(fit["r_mid"], r_core), float(r[-1]))
        # foot observed only if the fitted toe lies inside the analysed (uncensored)
        # range with min_foot_mm of profile beyond it
        r_foot = fit["r_foot"] if fit["r_foot"] <= r[-1] - min_foot_mm else None
        if r_foot is not None:
            r_foot = max(r_foot, r_mid)
        out["plateau_detected"] = fit["p"] > 2.0
        out["mid_detected"] = fit["r_mid"] <= r[-1]
        out["foot_detected"] = r_foot is not None
    elif level_method == "deriv":
        curv = np.gradient(slope, dr)
        i_mid = int(np.argmin(slope))
        r_mid = float(r[i_mid])
        r_core = float(r[:i_mid + 1][np.argmin(curv[:i_mid + 1])])
        tail = curv[i_mid:]
        i_toe = i_mid + int(np.argmax(tail))
        # toe must be an interior maximum of t'' (not the censored end of the curve)
        toe_interior = (i_toe < r.size - 1 - max(2, int(min_foot_mm / dr))) and tail.max() > 0
        r_foot = float(r[i_toe]) if toe_interior else None
        out["plateau_detected"] = False
        out["mid_detected"] = False
        out["foot_detected"] = r_foot is not None
    elif level_method == "logistic":
        b0, a0 = float(t.min()), float(t.max() - t.min())
        r0 = float(r[np.argmin(slope)])

        def f(rr, b, a, r0, w):
            return b + a / (1.0 + np.exp((rr - r0) / w))

        try:
            (b, a, r0f, w), _ = optimize.curve_fit(
                f, r, t, p0=(b0, a0, r0, max(dr * 3, (r[-1] - r[0]) / 10)), maxfev=20000)
        except RuntimeError as e:
            raise AreaCurveUnavailable(f"logistic fit failed: {e}") from e
        w = abs(w)
        out["logistic"] = dict(b=b, a=a, r0=r0f, w=w)
        r_mid = float(np.clip(r0f, r[0], r[-1]))
        r_core = float(np.clip(r0f - LOGISTIC_K * w, r[0], r_mid))
        rf = r0f + LOGISTIC_K * w
        r_foot = float(rf) if rf <= r[-1] - min_foot_mm else None
        out["plateau_detected"] = False
        out["mid_detected"] = False
        out["foot_detected"] = r_foot is not None
    else:
        raise ValueError(f"unknown level_method {level_method!r}")
    if not (r_core <= r_mid and (r_foot is None or r_mid <= r_foot)):
        raise ValueError(f"radii not ordered: core {r_core}, mid {r_mid}, foot {r_foot}")
    out.update(r_core=float(r_core), r_mid=float(r_mid),
               r_foot=None if r_foot is None else float(r_foot))
    return out


# --------------------------------------------------------------------------- one hill
def analyse_hill(surface: np.ndarray, region: np.ndarray, valid: np.ndarray, peak_ij,
                 cell_mm, prm: AreaCurveParams) -> dict:
    """Area curve + levels + nested masks of the hill of ``peak_ij`` inside ``region``.

    Returns ``dict(levels, masks, diag)``.
    """
    if not region[peak_ij]:
        raise ValueError(f"peak {peak_ij} outside region")
    H, W = surface.shape
    pflat = peak_ij[0] * W + peak_ij[1]
    mt = merge_tree_area(surface, region, track=pflat)
    vals, area_px = mt["values"], mt["area_track"]
    keep = area_px > 0
    vals, area_px = vals[keep], area_px[keep]
    cell_area = float(cell_mm[0]) * float(cell_mm[1])
    r_eq = np.sqrt(area_px * cell_area / np.pi)
    peak_val = float(surface[peak_ij])
    if not np.isclose(vals[0], peak_val):
        raise ValueError("tracked peak is not the highest cell of its region")

    def t_at_r(rq):
        # highest t at which the component reaches radius rq (staircase inverse)
        k = np.searchsorted(r_eq, rq, side="left")
        return vals[np.minimum(k, vals.size - 1)]

    # -- saturation probe along the curve
    r_full_end = float(r_eq[-1])
    probe_r = np.linspace(r_eq[0], r_full_end, prm.n_sat_probe)
    blocked, cens = [], []
    for rq in probe_r:
        comp = peak_component(surface, region, float(t_at_r(rq)), peak_ij)
        b, c = boundary_fractions(comp, region, valid)
        blocked.append(b)
        cens.append(c)
    blocked, cens = np.array(blocked), np.array(cens)
    r_min_check = 3.0 * max(cell_mm)  # tiny components: boundary fractions meaningless
    # saturation = the open (growable) share of the boundary collapses relative to its
    # running max: a peak on the coverage edge keeps a roughly constant blocked share
    # (half-disk: profile shape preserved) and is NOT truncated; a contour squeezed
    # against the coverage / basin edge is.
    open_ = 1.0 - blocked
    elig = probe_r >= r_min_check
    ref = np.maximum.accumulate(np.where(elig, open_, 0.0))
    sat_idx = np.flatnonzero(elig & (open_ < prm.sat_frac * ref))
    r_sat = float(probe_r[sat_idx[0]]) if sat_idx.size else r_full_end
    saturated = bool(sat_idx.size)

    r = np.linspace(r_eq[0], r_sat, prm.n_r)
    if r[-1] - r[0] < 3 * prm.min_seg_mm:
        raise AreaCurveUnavailable(
            f"uncensored area-curve range too short ({r[0]:.2f}-{r[-1]:.2f} mm)"
        )
    t = t_at_r(r).astype(float)
    sel = select_levels(r, t, level_method=prm.level_method, flat_ratio=prm.flat_ratio,
                        min_foot_mm=prm.min_foot_mm, sigma_r_mm=prm.sigma_r_mm,
                        min_seg_mm=prm.min_seg_mm)
    lv_core = float(t_at_r(sel["r_core"]))
    lv_mid = float(t_at_r(sel["r_mid"]))
    foot_censored = sel["r_foot"] is None
    lv_foot = float(t_at_r(r_sat)) if foot_censored else float(t_at_r(sel["r_foot"]))
    lv_core = min(lv_core, peak_val)
    if not (lv_core >= lv_mid >= lv_foot):
        raise ValueError(f"levels not ordered: {lv_core}, {lv_mid}, {lv_foot}")

    masks, fr = {}, {}
    for name, lv in (("core", lv_core), ("mid", lv_mid), ("foot", lv_foot)):
        comp = peak_component(surface, region, lv, peak_ij)
        fr[name] = boundary_fractions(comp, region, valid)
        masks[name] = fill_valid_holes(comp, valid & region) if prm.fill_holes else comp
    if fr["foot"][1] >= prm.cens_frac:
        foot_censored = True
    diag = dict(
        peak=tuple(peak_ij), peak_value=peak_val, level_fit=sel, r_sat_mm=r_sat,
        saturated=saturated, r_full_mm=r_full_end, foot_censored=bool(foot_censored),
        mid_censored=bool(fr["mid"][1] >= prm.cens_frac),
        core_censored=bool(fr["core"][1] >= prm.cens_frac),
        plateau_detected=bool(sel["plateau_detected"]),
        mid_detected=bool(sel["mid_detected"]),
        foot_detected=bool(sel["foot_detected"]),
        censored_frac={k: v[1] for k, v in fr.items()},
        blocked_frac={k: v[0] for k, v in fr.items()},
        curve_r=r, curve_t=t, probe_r=probe_r, probe_blocked=blocked, probe_censored=cens,
        r_eq_levels={k: float(np.sqrt(masks[k].sum() * cell_area / np.pi)) for k in masks},
    )
    return dict(levels=dict(core=lv_core, mid=lv_mid, foot=lv_foot), masks=masks, diag=diag)


# --------------------------------------------------------------------------- peaks / basins
def significant_peaks(surface: np.ndarray, region: np.ndarray, raw: np.ndarray,
                      prm: AreaCurveParams, cell_mm) -> tuple[list, np.ndarray, dict]:
    """Significant peaks (sorted by value, highest first) and their watershed basins.

    Prominence threshold ``max(prom_frac * (max - min), prom_noise_k * noise)`` with
    ``noise`` = MAD SD of ``raw - surface``; a secondary peak whose basin is smaller
    than ``min_peak_area_mm2`` is dropped and the basins are recomputed so they tile
    the region. Returns ``(peaks, basins, diag)``; basin label ``k`` = ``peaks[k-1]``.
    """
    from skimage.segmentation import watershed

    peaks_all = merge_tree(surface, region)
    vmin = float(np.nanmin(surface[region]))
    vmax = float(np.nanmax(surface[region]))
    resid = (raw - surface)[region & np.isfinite(raw)]
    noise = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    thr = max(prm.prom_frac * (vmax - vmin), prm.prom_noise_k * noise)
    H, W = surface.shape
    cand = [p for p in peaks_all if p["prominence"] >= thr]
    if not cand:
        raise AreaCurveUnavailable("no significant peak")
    cand.sort(key=lambda d: -d["value"])
    markers = np.zeros(surface.shape, dtype=np.int32)
    for k, p in enumerate(cand, 1):
        markers[divmod(p["idx"], W)] = k
    filled = np.where(region, surface, np.nanmin(surface[region]))
    basins = watershed(-filled, markers, mask=region, connectivity=2)
    cell_area = float(cell_mm[0]) * float(cell_mm[1])
    keep = []
    for k, p in enumerate(cand, 1):
        a = (basins == k).sum() * cell_area
        if a >= prm.min_peak_area_mm2 or k == 1:
            keep.append((k, p, a))
    # re-run the watershed with only the kept markers so basins tile the region
    markers2 = np.zeros_like(markers)
    peaks_out = []
    for n, (k, p, a) in enumerate(keep, 1):
        ij = divmod(p["idx"], W)
        markers2[ij] = n
        peaks_out.append(dict(ij=(int(ij[0]), int(ij[1])), value=p["value"],
                              prominence=p["prominence"]))
    basins = watershed(-filled, markers2, mask=region, connectivity=2)
    return peaks_out, basins, dict(prom_threshold=thr, noise_sd=noise, n_candidates=len(cand))


# --------------------------------------------------------------------------- entry point
def compute_area_curve(
    grid_z: np.ndarray,
    cell_mm: tuple[float, float],
    prm: AreaCurveParams,
) -> AreaCurveResult:
    """Run the area-curve analysis on one gesture's published map.

    ``grid_z`` is the ``(R, C)`` map (NaN = unobserved); ``cell_mm`` the cell size in
    mm along axis 0 (U) and axis 1 (V).
    """
    if not isinstance(prm, AreaCurveParams):
        raise TypeError(f"prm must be AreaCurveParams, got {type(prm).__name__}")
    z = np.asarray(grid_z, dtype=float)
    if z.ndim != 2:
        raise ValueError(f"grid_z must be 2-D, got shape {z.shape}")
    if len(cell_mm) != 2 or not all(np.isfinite(c) and c > 0 for c in cell_mm):
        raise ValueError(f"cell_mm must be two positive sizes, got {cell_mm}")
    cell_mm = (float(cell_mm[0]), float(cell_mm[1]))
    valid = np.isfinite(z)
    if not valid.any():
        raise AreaCurveUnavailable("published map is empty")
    surface = smooth_nan(z, valid, prm.sigma_mm, cell_mm)
    region_all = valid & np.isfinite(surface)
    if prm.multi_peak:
        peaks, basins, pdiag = significant_peaks(surface, region_all, z, prm, cell_mm)
        jobs = [(p["ij"], basins == (k + 1)) for k, p in enumerate(peaks)]
    else:
        ij = np.unravel_index(np.nanargmax(np.where(region_all, surface, -np.inf)),
                              surface.shape)
        ij = (int(ij[0]), int(ij[1]))
        lab, _ = ndimage.label(region_all, structure=EIGHT_CONNECTIVITY)
        jobs = [(ij, lab == lab[ij])]
        pdiag = {}
    out_surface = np.full(surface.shape, np.nan)
    masks = {k: np.zeros(surface.shape, bool) for k in LEVEL_ORDER}
    per_peak = []
    for ij, reg in jobs:
        res = analyse_hill(surface, reg & np.isfinite(surface), valid, ij, cell_mm, prm)
        out_surface[reg] = surface[reg]
        for k in masks:
            masks[k] |= res["masks"][k]
        per_peak.append(dict(peak=ij, levels=res["levels"], diag=res["diag"]))
    for a, b in (("core", "mid"), ("mid", "foot")):
        if (masks[a] & ~masks[b]).any():
            raise ValueError(f"nesting violated: {a} not inside {b}")
    main = per_peak[0]
    return AreaCurveResult(
        surface=out_surface,
        masks=masks,
        levels=dict(main["levels"]),
        peaks=tuple(pp["peak"] for pp in per_peak),
        observed=valid,
        level_censored={k: bool(any(pp["diag"][f"{k}_censored"] for pp in per_peak))
                        for k in LEVEL_ORDER},
        plateau_shape="flat" if main["diag"]["plateau_detected"] else "cone",
        per_peak=tuple(per_peak),
        peak_detection=pdiag,
    )
