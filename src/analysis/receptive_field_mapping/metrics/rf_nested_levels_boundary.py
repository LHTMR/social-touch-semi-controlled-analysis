"""``nested_levels`` RF boundary: three nested levels (core / mid / foot) of one hill.

Computational core of the ``nested_levels`` boundary method. Pure: takes the
gesture's interpolated grid plus its :class:`GestureVertexContext` and a frozen
:class:`NestedLevelsParams`; returns grid masks + diagnostics. No IO, no figures.

Pipeline (every number below is a parameter; names in brackets)
----------------------------------------------------------------
1. VALUES ``y`` and exposure weights ``n`` per grid cell [values_source]:
   ``'union'``: inside the published map's valid region (>= min-overlap exposure)
   the published map cell, weight = interpolated unique-touch count; elsewhere the
   exposure-weighted mean of the pre-threshold vertex values binned to the grid,
   over vertices hit by ``>= c_min = max(domain_min_count, ceil(domain_frac x
   n_touches))`` touches, weight = mean unique count. ``'vertex'``: the binned
   vertex values everywhere. The support (``domain``) is the binned cells plus grid
   cells inside mesh faces whose three vertices are domain vertices.
2. ORDER surface ``o`` = exposure-weighted Gaussian smoothing of ``y`` with
   shrinkage: every domain cell also carries a pseudo-observation of the background
   ``b`` (exposure-weighted ``shrink_prior_quantile`` of ``y``) with weight
   ``shrink_frac x n_touches``, i.e. ``o = G*(n y + lam b) / G*(n + lam)``. Sigma is
   noise-adaptive: pass 1 at ``sigma_min_mm`` -> main-hill fit -> SNR = A /
   residual MAD -> ``sigma = clip(snr_const / SNR, sigma_min_mm, sigma_max_mm)``;
   pass 2 when ``sigma > sigma_rerun_ratio x sigma_min_mm``.
3. PEAKS: main = highest ``o`` within ``main_sigma_mm`` of the maximum of a
   ``main_sigma_mm``-smoothed selection surface inside the published valid region;
   other hills need prominence ``>= prom_frac x (main - min o)``. Every hill is
   confined to its watershed basin among all prominent peaks. With ``multi_peak``,
   secondary hills whose peak exposure is ``>= support_frac x n_touches`` are drawn
   too (masks = union over hills).
4. PROFILE per hill: join levels -> pseudo-radius ``r`` (area-equivalent radius of
   the hill's own level sets) -> robust super-Gaussian fit ``y = b + A exp(-(r/w)^p)``
   (``p >= p_min``) on the cells with ``r <= r_sat`` (saturation guard). Landmark
   radii from the profile's curvature (``rf_super_gaussian_profile``).
5. MASKS = top-``r`` sets of ``o`` (rank-ordered, so nested by construction), then:
   * CORE = touch-bootstrap noise plateau (cells whose ``o_peak - o`` is within
     ``z_core`` bootstrap SDs of the peak; ``bootstrap_replicates`` touch resamples
     with seed ``bootstrap_seed``) union the fitted shoulder (``core_rule``), clipped
     to mid. ``plateau_shape = 'flat'`` if ``p > p_flat`` else ``'cone'``.
   * Every level is drawn only on cells touched by ``>= draw_frac x n_touches``
     touches (connected to the peak): the OBSERVED region.
   * FOOT capped at ``foot_tol x (r_foot - r_mid)`` (Euclidean, mm) beyond mid.
   * foot CENSORED when the fitted toe lies beyond the observed range
     (``r_foot > r_sat - min_foot_mm``) or the exposure clip removed more than
     ``clip_tol`` of the level-set foot; mid censored when ``r_mid > r_sat``.

Data that cannot support the analysis (too few domain vertices, no hill, too few
fit cells) raises :class:`NestedLevelsUnavailable` (a ``ValueError``); the method
layer maps it to "no boundary" (``None``). Every other inconsistency raises
``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.tri as mtri
import numpy as np
from scipy import ndimage

from analysis.receptive_field_mapping.boundary.vertex_context import (
    GestureVertexContext,
    aggregate_touch_fields,
)
from analysis.receptive_field_mapping.metrics.rf_level_set_geometry import (
    EIGHT_CONNECTIVITY,
    component_of,
    fill_valid_holes,
    join_levels,
    merge_tree,
    pseudo_radius,
    saturation_radius,
    watershed_basins,
)
from analysis.receptive_field_mapping.metrics.rf_super_gaussian_profile import (
    ProfileFitError,
    SuperGaussianFit,
    fit_super_gaussian_profile,
)

__all__ = [
    "LEVEL_ORDER",
    "NestedLevelsParams",
    "NestedLevelsResult",
    "NestedLevelsUnavailable",
    "compute_nested_levels",
]

LEVEL_ORDER = ("core", "mid", "foot")
"""Level names, inner -> outer."""

_VALUES_SOURCES = ("union", "vertex")
_CORE_RULES = ("noise", "fit", "union")


class NestedLevelsUnavailable(ValueError):
    """The gesture's data cannot support the nested-levels analysis."""


@dataclass(frozen=True)
class NestedLevelsParams:
    """Every tunable of the nested-levels analysis (no hidden constants)."""

    # ordering surface
    sigma_min_mm: float
    sigma_max_mm: float
    snr_const: float
    sigma_rerun_ratio: float
    shrink_frac: float
    shrink_prior_quantile: float
    # peaks
    main_sigma_mm: float
    prom_frac: float
    support_frac: float
    multi_peak: bool
    # domain / values
    values_source: str
    domain_frac: float
    domain_min_count: int
    domain_min_vertices: int
    draw_frac: float
    # profile fit
    p_min: float
    p_max: float
    fit_f_scale_frac: float
    fit_min_cells: int
    fit_max_nfev: int
    sat_frac: float
    sat_n_probe: int
    sat_min_radius_cells: float
    p_flat: float
    # core
    core_rule: str
    z_core: float
    bootstrap_replicates: int
    bootstrap_seed: int
    # foot / censoring
    min_foot_mm: float
    foot_tol: float
    clip_tol: float

    def __post_init__(self) -> None:
        if self.values_source not in _VALUES_SOURCES:
            raise ValueError(f"values_source must be one of {_VALUES_SOURCES}, got {self.values_source!r}")
        if self.core_rule not in _CORE_RULES:
            raise ValueError(f"core_rule must be one of {_CORE_RULES}, got {self.core_rule!r}")
        if not isinstance(self.multi_peak, bool):
            raise ValueError(f"multi_peak must be a bool, got {self.multi_peak!r}")
        positive = ("sigma_min_mm", "sigma_max_mm", "snr_const", "main_sigma_mm", "p_min",
                    "fit_f_scale_frac", "z_core", "sat_min_radius_cells")
        for name in positive:
            if not float(getattr(self, name)) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not self.sigma_max_mm >= self.sigma_min_mm:
            raise ValueError(
                f"sigma_max_mm ({self.sigma_max_mm}) must be >= sigma_min_mm ({self.sigma_min_mm})"
            )
        if not self.sigma_rerun_ratio >= 1.0:
            raise ValueError(f"sigma_rerun_ratio must be >= 1, got {self.sigma_rerun_ratio}")
        if not self.p_max > self.p_min:
            raise ValueError(f"p_max ({self.p_max}) must exceed p_min ({self.p_min})")
        for name in ("shrink_frac", "prom_frac", "support_frac", "domain_frac", "draw_frac",
                     "sat_frac", "clip_tol", "min_foot_mm", "foot_tol"):
            if not float(getattr(self, name)) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not 0.0 < self.shrink_prior_quantile < 1.0:
            raise ValueError(f"shrink_prior_quantile must be in (0, 1), got {self.shrink_prior_quantile}")
        for name in ("domain_min_count", "domain_min_vertices", "fit_min_cells", "fit_max_nfev",
                     "sat_n_probe", "bootstrap_replicates"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.bootstrap_replicates < 2:
            raise ValueError(f"bootstrap_replicates must be >= 2 (SD), got {self.bootstrap_replicates}")
        if isinstance(self.bootstrap_seed, bool) or not isinstance(self.bootstrap_seed, (int, np.integer)) \
                or self.bootstrap_seed < 0:
            raise ValueError(f"bootstrap_seed must be a non-negative int, got {self.bootstrap_seed!r}")


@dataclass(frozen=True)
class NestedLevelsResult:
    """Grid masks + diagnostics of one gesture's nested-levels analysis."""

    masks: dict
    """{'core'|'mid'|'foot': (R, C) bool}, nested inner -> outer."""

    observed: np.ndarray
    """(R, C) bool: cells a contour may run through (domain, exposure >= draw_frac)."""

    order_surface: np.ndarray
    """(R, C) ordering surface (NaN outside the domain)."""

    main_peak: tuple[int, int]
    drawn_peaks: tuple
    significant_peaks: tuple
    fit: SuperGaussianFit
    """Main hill's profile fit."""

    r_sat_mm: float
    sigma_mm_used: float
    level_censored: dict
    """{'core'|'mid'|'foot': bool} model-level censoring (any drawn hill)."""

    plateau_shape: str
    per_peak: tuple = field(default=())


# --------------------------------------------------------------------------- helpers
def _regular_grid(grid_u: np.ndarray, grid_v: np.ndarray) -> tuple[float, float]:
    if grid_u.shape != grid_v.shape or grid_u.ndim != 2 or min(grid_u.shape) < 2:
        raise ValueError(f"grid_u/grid_v must be equal 2-D grids, got {grid_u.shape}, {grid_v.shape}")
    du = float(grid_u[1, 0] - grid_u[0, 0])
    dv = float(grid_v[0, 1] - grid_v[0, 0])
    if not (du > 0 and dv > 0
            and np.allclose(np.diff(grid_u[:, 0]), du) and np.allclose(np.diff(grid_v[0, :]), dv)
            and np.allclose(grid_u, grid_u[:, :1]) and np.allclose(grid_v, grid_v[:1, :])):
        raise ValueError("grid is not a regular increasing mgrid (axis 0 = U, axis 1 = V)")
    return du, dv


def _grid_index(uv: np.ndarray, grid_u: np.ndarray, grid_v: np.ndarray, du: float, dv: float):
    H, W = grid_u.shape
    iu = np.rint((uv[:, 0] - grid_u[0, 0]) / du).astype(int)
    iv = np.rint((uv[:, 1] - grid_v[0, 0]) / dv).astype(int)
    ins = (iu >= 0) & (iu < H) & (iv >= 0) & (iv < W)
    return iu, iv, ins


def _bin_vertices(lin: np.ndarray, values: np.ndarray, counts: np.ndarray, n_cells: int, shape):
    """Exposure-weighted mean value and mean count per grid cell (NaN where empty)."""
    sc = np.bincount(lin, counts, n_cells)
    sch = np.bincount(lin, counts * values, n_cells)
    nv = np.bincount(lin, None, n_cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(nv > 0, sch / sc, np.nan).reshape(shape)
        n = np.where(nv > 0, sc / nv, np.nan).reshape(shape)
    return y, n


def _domain_data(ctx, grid_u, grid_v, du, dv, c_min, min_vertices):
    """Binned pre-threshold values + exposure + support mask on the grid."""
    h = np.asarray(ctx.heatmap_pre_threshold, float)
    c = np.asarray(ctx.unique_count, float)
    uv = np.asarray(ctx.forearm_uv, float)
    dom = np.isfinite(h) & (c >= c_min)
    if dom.sum() < min_vertices:
        raise NestedLevelsUnavailable(
            f"only {int(dom.sum())} vertices with unique_count >= {c_min} (< {min_vertices})"
        )
    iu, iv, ins = _grid_index(uv[dom], grid_u, grid_v, du, dv)
    if not ins.all():
        raise ValueError("a domain vertex lies outside the grid")
    H, W = grid_u.shape
    y, n = _bin_vertices(iu * W + iv, h[dom], c[dom], H * W, (H, W))
    faces = np.asarray(ctx.slim_faces)
    tri = mtri.Triangulation(uv[:, 0], uv[:, 1], triangles=faces)
    fidx = tri.get_trifinder()(grid_u.ravel(), grid_v.ravel())
    inside = fidx >= 0
    ok = np.zeros(fidx.shape, bool)
    ok[inside] = dom[faces[fidx[inside]]].all(axis=1)
    support = ok.reshape(H, W) | np.isfinite(y)
    return y, n, support


def weighted_smooth(z, w, region, sigma_mm, cell_mm, prior=None):
    """Exposure-weighted NaN-aware Gaussian smoothing (sigma in mm per axis), NaN outside
    ``region``. ``prior = (b, lam)`` adds a background pseudo-observation of weight
    ``lam`` to every region cell: ``o = G*(w z + lam b) / G*(w + lam)``."""
    ok = region & np.isfinite(z) & np.isfinite(w) & (w > 0)
    sig = (sigma_mm / float(cell_mm[0]), sigma_mm / float(cell_mm[1]))
    wz = np.where(ok, w * z, 0.0)
    ww = np.where(ok, w, 0.0)
    if prior is not None:
        b, lam = prior
        wz = wz + np.where(region, lam * b, 0.0)
        ww = ww + np.where(region, lam, 0.0)
    num = ndimage.gaussian_filter(wz, sig, mode="constant")
    den = ndimage.gaussian_filter(ww, sig, mode="constant")
    out = np.full(z.shape, np.nan)
    good = region & (den > 1e-12 * den.max())
    out[good] = num[good] / den[good]
    return out


def _prominent_peaks(o, region, prom_frac, peak_region, sel):
    """Main peak (bounded search around the response-mass maximum) + prominent others."""
    pr = peak_region & region
    if not pr.any():
        raise NestedLevelsUnavailable("main-peak search region is empty")
    sel_surface, radius_mm, cell_mm = sel
    pr2 = pr & np.isfinite(sel_surface)
    if not pr2.any():
        raise NestedLevelsUnavailable("selection surface is undefined on the main-peak region")
    st = np.unravel_index(np.argmax(np.where(pr2, sel_surface, -np.inf)), o.shape)
    H, W = o.shape
    di = (np.arange(H)[:, None] - st[0]) * float(cell_mm[0])
    dj = (np.arange(W)[None, :] - st[1]) * float(cell_mm[1])
    near = region & (di ** 2 + dj ** 2 <= radius_mm ** 2)
    main = np.unravel_index(np.argmax(np.where(near, o, -np.inf)), o.shape)
    main = (int(main[0]), int(main[1]))
    mt = merge_tree(o, region)
    thr = prom_frac * (float(o[main]) - float(np.nanmin(o[region])))
    pk = sorted((p for p in mt if p["prominence"] >= thr), key=lambda d: -d["value"])
    ij = [tuple(int(x) for x in divmod(p["idx"], W)) for p in pk]
    return [main] + [p for p in ij if p != main], dict(prom_threshold=thr)


# --------------------------------------------------------------------------- one hill
def _refine_masks(masks, o, region, peak, r_lv, foot_censored, cell_mm, fit, post, prm):
    """Bootstrap plateau core + observed-only, distance-capped foot (see module doc)."""
    draw = post["draw"] & region
    if not draw[peak]:
        draw = draw.copy()
        draw[peak] = True
    draw = component_of(draw, peak)
    mid = component_of(masks["mid"] & draw, peak)
    lvl_foot = masks["foot"]
    fd = component_of(lvl_foot & draw, peak)
    clip_frac = float((lvl_foot & ~fd).sum() / max(lvl_foot.sum(), 1))
    band = max(r_lv["foot"] - r_lv["mid"], max(cell_mm))
    dist = ndimage.distance_transform_edt(~mid, sampling=cell_mm)
    cap = dist <= prm.foot_tol * band
    foot = component_of((fd & cap) | mid, peak)
    capped_frac = float((fd & ~foot).sum() / max(fd.sum(), 1))
    st = post["stack"]
    sd_diff = np.nanstd(st[:, peak[0], peak[1]][:, None, None] - st, axis=0, ddof=1)
    with np.errstate(invalid="ignore"):
        flat = region & ((float(o[peak]) - o) <= prm.z_core * sd_diff)
    core_noise = component_of(flat, peak) & mid
    core_fit = masks["core"] & mid
    if prm.core_rule == "noise":
        core = core_noise
    elif prm.core_rule == "fit":
        core = core_fit
    else:
        core = core_noise | core_fit
    core = component_of(core | component_of(np.zeros_like(core), peak), peak) & mid
    if not core.any():
        core[peak] = True
    core = fill_valid_holes(core, mid)
    mid = fill_valid_holes(mid, foot)
    foot = fill_valid_holes(foot, draw)
    out = dict(core=core & mid, mid=mid & foot, foot=foot)
    exposure_cens = bool(clip_frac > prm.clip_tol)
    diag = dict(
        plateau_shape="flat" if fit.p > prm.p_flat else "cone",
        core_noise_cells=int(core_noise.sum()), core_fit_cells=int(core_fit.sum()),
        foot_clip_frac=clip_frac, foot_capped=bool(capped_frac > 0),
        foot_capped_frac=capped_frac, foot_band_mm=float(band),
        foot_censored_by_fit=bool(foot_censored), foot_censored_by_exposure=exposure_cens,
        foot_censored=bool(foot_censored or exposure_cens),
    )
    return out, diag


def _analyse_hill_cropped(o, values, weights, region, peak, cell_mm, prm, post):
    cell_area = float(cell_mm[0]) * float(cell_mm[1])
    lab, _ = ndimage.label(region, structure=EIGHT_CONNECTIVITY)
    region = lab == lab[peak]
    m = join_levels(o, region, peak)
    r = pseudo_radius(m, cell_area)
    r_sat, saturated, r_end = saturation_radius(
        region, region, r, cell_mm, sat_frac=prm.sat_frac, n_probe=prm.sat_n_probe,
        min_radius_cells=prm.sat_min_radius_cells,
    )
    use = np.isfinite(r) & (r <= r_sat) & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    try:
        fit = fit_super_gaussian_profile(
            r[use], values[use], weights[use], p_min=prm.p_min, p_max=prm.p_max,
            f_scale_frac=prm.fit_f_scale_frac, min_cells=prm.fit_min_cells,
            max_nfev=prm.fit_max_nfev,
        )
    except ProfileFitError as exc:
        raise NestedLevelsUnavailable(f"hill at {peak}: {exc}") from exc
    r_lv = dict(fit.r_levels)
    foot_censored = bool(r_lv["foot"] > r_sat - prm.min_foot_mm)
    mid_censored = bool(r_lv["mid"] > r_sat)
    r_min = float(np.nanmin(r))
    masks = {}
    for k in LEVEL_ORDER:
        mk = np.isfinite(r) & (r <= max(min(r_lv[k], r_sat), r_min) + 1e-9)
        if k == "core" and r_lv["core"] <= 0:
            mk = np.zeros_like(mk)
            mk[peak] = True
        masks[k] = fill_valid_holes(mk, region)
    pdiag: dict = {}
    if post is not None:
        masks, pdiag = _refine_masks(masks, o, region, peak, r_lv, foot_censored, cell_mm,
                                     fit, post, prm)
        foot_censored = pdiag["foot_censored"]
    for a, b in (("core", "mid"), ("mid", "foot")):
        if (masks[a] & ~masks[b]).any():
            raise ValueError(f"nesting violated: {a} not inside {b}")
    diag = dict(peak=peak, fit=fit, r_sat_mm=r_sat, saturated=saturated, r_end_mm=r_end,
                foot_censored=foot_censored, mid_censored=mid_censored,
                plateau_shape=pdiag.get("plateau_shape"), n_fit_cells=int(use.sum()), post=pdiag)
    return masks, diag


def _analyse_hill(o, values, weights, region, peak, cell_mm, prm, post):
    """Crop to the hill region's bounding box (+2 cells; pure speed-up) and paste back."""
    lab, _ = ndimage.label(region, structure=EIGHT_CONNECTIVITY)
    region = lab == lab[peak]
    ii, jj = np.nonzero(region)
    i0, i1 = max(ii.min() - 2, 0), min(ii.max() + 3, o.shape[0])
    j0, j1 = max(jj.min() - 2, 0), min(jj.max() + 3, o.shape[1])
    sl = (slice(i0, i1), slice(j0, j1))
    post_c = None if post is None else dict(draw=post["draw"][sl], stack=post["stack"][:, sl[0], sl[1]])
    mk, diag = _analyse_hill_cropped(o[sl], values[sl], weights[sl], region[sl],
                                     (peak[0] - i0, peak[1] - j0), cell_mm, prm, post_c)
    full = {}
    for k, m in mk.items():
        full[k] = np.zeros(o.shape, bool)
        full[k][sl] = m
    diag["peak"] = peak
    return full, diag


def _levels_driver(o, values, weights, region, sig_peaks, kept, cell_mm, prm, post):
    basins = watershed_basins(o, region, sig_peaks)
    masks = {k: np.zeros(o.shape, bool) for k in LEVEL_ORDER}
    per = []
    for p in kept:
        k = sig_peaks.index(p) + 1
        mk, dg = _analyse_hill(o, values, weights, basins == k, p, cell_mm, prm, post)
        for lv in masks:
            masks[lv] |= mk[lv]
        per.append(dg)
    return masks, per


def _order_and_fit(z, w, region, sigma_mm, cell_mm, peak_region, prm, prior):
    o = weighted_smooth(z, w, region, sigma_mm, cell_mm, prior)
    reg = region & np.isfinite(o)
    sel = (weighted_smooth(z, w, region, prm.main_sigma_mm, cell_mm, prior),
           prm.main_sigma_mm, cell_mm)
    sig, pdiag = _prominent_peaks(o, reg, prm.prom_frac, peak_region, sel)
    _, per = _levels_driver(o, z, w, reg, sig, [sig[0]], cell_mm, prm, None)
    return o, reg, sig, pdiag, per[0]["fit"]


def _bootstrap_replicates(ctx, grid_u, grid_v, du, dv, c_min, prm):
    """Binned (values, exposure) grids of ``bootstrap_replicates`` touch resamples.

    Each replicate draws ``n_touches`` touches with replacement from the gesture's
    touches (multinomial over the touch weights), re-aggregates the per-vertex
    pre-threshold values and counts exactly as the published fields, and rebins them
    with the same domain rule. Deterministic: ``rng = default_rng([seed, n_touches])``.
    """
    touches = ctx.touches
    w0 = np.asarray(touches.touch_weights, float)
    iu, iv, ins = _grid_index(np.asarray(ctx.forearm_uv, float), grid_u, grid_v, du, dv)
    H, W = grid_u.shape
    lin = np.where(ins, iu * W + iv, 0)
    n_total = int(round(w0.sum()))
    rng = np.random.default_rng([int(prm.bootstrap_seed), n_total])
    prob = w0 / w0.sum()
    reps = []
    for _ in range(prm.bootstrap_replicates):
        wk = rng.multinomial(n_total, prob).astype(float)
        pre, cnt = aggregate_touch_fields(touches, wk)
        dom = ins & np.isfinite(pre) & (cnt >= c_min)
        reps.append(_bin_vertices(lin[dom], pre[dom], cnt[dom], H * W, (H, W)))
    return reps


# --------------------------------------------------------------------------- entry point
def compute_nested_levels(
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    grid_z: np.ndarray,
    ctx: GestureVertexContext,
    prm: NestedLevelsParams,
) -> NestedLevelsResult:
    """Run the nested-levels analysis on one gesture's grid (see module docstring)."""
    if not isinstance(ctx, GestureVertexContext):
        raise TypeError(f"ctx must be a GestureVertexContext, got {type(ctx).__name__}")
    if not isinstance(prm, NestedLevelsParams):
        raise TypeError(f"prm must be NestedLevelsParams, got {type(prm).__name__}")
    du, dv = _regular_grid(grid_u, grid_v)
    if grid_z.shape != grid_u.shape or ctx.count_map.shape != grid_u.shape:
        raise ValueError(
            f"grid_z {grid_z.shape} / count_map {ctx.count_map.shape} do not match the grid "
            f"{grid_u.shape}"
        )
    cell_mm = (float(ctx.cell_mm[0]), float(ctx.cell_mm[1]))
    if not np.allclose(cell_mm, (du * ctx.uv_to_mm, dv * ctx.uv_to_mm), rtol=1e-9):
        raise ValueError(
            f"context cell_mm {cell_mm} disagrees with the grid spacing x uv_to_mm "
            f"({du * ctx.uv_to_mm}, {dv * ctx.uv_to_mm})"
        )
    valid = np.isfinite(grid_z)
    if not valid.any():
        raise NestedLevelsUnavailable("published map is empty")
    n_t = float(ctx.n_touches)
    c_min = max(int(prm.domain_min_count), int(np.ceil(prm.domain_frac * n_t)))

    # 1. values + exposure + support
    y, n, support = _domain_data(ctx, grid_u, grid_v, du, dv, c_min, prm.domain_min_vertices)
    if prm.values_source == "union":
        cnt_map = np.asarray(ctx.count_map, float)
        inv = valid & np.isfinite(cnt_map) & (cnt_map > 0)
        y = np.where(inv, grid_z, y)
        n = np.where(inv, cnt_map, n)
        support = support | inv
    reps = _bootstrap_replicates(ctx, grid_u, grid_v, du, dv, c_min, prm)

    # 2. shrinkage prior: exposure-weighted quantile of the values
    ok = support & np.isfinite(y) & np.isfinite(n) & (n > 0)
    if not ok.any():
        raise NestedLevelsUnavailable("no cell carries a value and an exposure")
    zs, ws = y[ok], n[ok]
    order = np.argsort(zs)
    cw = np.cumsum(ws[order]) / ws.sum()
    prior = (float(zs[order][np.searchsorted(cw, prm.shrink_prior_quantile)]),
             float(prm.shrink_frac) * n_t)

    # 3. noise-adaptive ordering surface (pass 1, optional pass 2)
    o, reg, sig, pdiag, fit = _order_and_fit(y, n, support, prm.sigma_min_mm, cell_mm, valid,
                                             prm, prior)
    snr = float(fit.A / fit.resid_mad) if fit.resid_mad > 0 else float("inf")
    sg = float(np.clip(prm.snr_const / snr, prm.sigma_min_mm, prm.sigma_max_mm))
    if sg > prm.sigma_min_mm * prm.sigma_rerun_ratio:
        o, reg, sig, pdiag, fit = _order_and_fit(y, n, support, sg, cell_mm, valid, prm, prior)
    else:
        sg = float(prm.sigma_min_mm)

    # 4. drawn peaks (multi_peak: exposure-supported secondary hills)
    cnt_map = np.asarray(ctx.count_map, float)
    support_frac = {p: (float(cnt_map[p] / n_t) if np.isfinite(cnt_map[p]) else 0.0) for p in sig}
    kept = [sig[0]] + ([p for p in sig[1:] if support_frac[p] >= prm.support_frac]
                       if prm.multi_peak else [])

    # 5. refined masks: bootstrap core, observed-only drawing, capped foot
    draw = reg & np.isfinite(cnt_map) & (cnt_map >= prm.draw_frac * n_t)
    stack = np.stack([weighted_smooth(yk, nk, reg, sg, cell_mm, prior) for yk, nk in reps])
    masks, per = _levels_driver(o, y, n, reg, sig, kept, cell_mm, prm,
                                dict(draw=draw, stack=stack))
    main = per[0]
    return NestedLevelsResult(
        masks=masks,
        observed=draw,
        order_surface=o,
        main_peak=tuple(kept[0]),
        drawn_peaks=tuple(tuple(p) for p in kept),
        significant_peaks=tuple(tuple(p) for p in sig),
        fit=main["fit"],
        r_sat_mm=float(main["r_sat_mm"]),
        sigma_mm_used=sg,
        level_censored=dict(
            core=False,
            mid=bool(any(d["mid_censored"] for d in per)),
            foot=bool(any(d["foot_censored"] for d in per)),
        ),
        plateau_shape=str(main["plateau_shape"]),
        per_peak=tuple(per),
    )
