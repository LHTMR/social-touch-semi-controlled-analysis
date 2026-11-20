"""Synthetic sessions with analytically known nested levels (core / mid / foot).

Builds a self-consistent (grid, GestureVertexContext) pair from per-touch data, the
same way the pipeline builds the published map:

* vertices = grid points inside a mesh mask (UV units = mm, uv_to_mm = 1); faces =
  two triangles per grid square whose four corners are vertices;
* each touch contacts the vertices within ``touch_radius_mm`` of a random centre and
  reports ``clean(v) + noise`` at each (noise sd = ``A / snr`` per touch and vertex);
* pre-threshold value = mean over the touches contacting a vertex, unique_count =
  number of touches; published map = pre where unique_count >= the 25 % overlap
  threshold (largest 8-connected island), count_map = unique_count on the grid.

Hill profile (super-Gaussian, ``rho`` = area-preserving elliptical radius in mm):

    clean = b + sum_k A_k exp(-(rho_k / w_k) ** p_k),   b = BACKGROUND_FRAC * max A

Truth radii: ``r_level = w * t_level ** (1/p)`` with the closed-form ``t`` of
``rf_super_gaussian_profile.super_gaussian_landmark_t``.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse

from analysis.receptive_field_mapping.boundary.vertex_context import (
    GestureVertexContext,
    TouchResponseMatrices,
    aggregate_touch_fields,
)
from analysis.receptive_field_mapping.data.rf_population_heatmap import (
    compute_threshold_from_ratio,
)
from analysis.receptive_field_mapping.metrics.rf_super_gaussian_profile import (
    super_gaussian_landmark_t,
)

BACKGROUND_FRAC = 0.3
EIGHT = np.ones((3, 3), bool)


def truth_radii(w: float, p: float) -> dict:
    return {k: w * t ** (1.0 / p) for k, t in super_gaussian_landmark_t(p).items()}


def hill_rho(gu, gv, hill):
    cu, cv = hill["center"]
    th = np.deg2rad(hill.get("angle_deg", 0.0))
    x, y = gu - cu, gv - cv
    xr = x * np.cos(th) + y * np.sin(th)
    yr = -x * np.sin(th) + y * np.cos(th)
    au, av = hill.get("axes", (1.0, 1.0))
    return np.sqrt((xr / au) ** 2 + (yr / av) ** 2) * np.sqrt(au * av)


def _grid_faces(mesh: np.ndarray) -> np.ndarray:
    vid = np.full(mesh.shape, -1)
    vid[mesh] = np.arange(mesh.sum())
    a, b, c, d = vid[:-1, :-1], vid[1:, :-1], vid[1:, 1:], vid[:-1, 1:]
    ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    return np.r_[np.c_[a[ok], b[ok], c[ok]], np.c_[a[ok], c[ok], d[ok]]]


def synthetic_session(
    hills: list[dict],
    *,
    shape=(100, 80),
    cell_mm=(1.2, 1.5),
    n_touches: int = 200,
    touch_radius_mm: float = 15.0,
    cover_center=(60.0, 60.0),
    cover_radius_mm: float = 18.0,
    snr: float = 20.0,
    seed: int = 0,
    mesh: np.ndarray | None = None,
    min_overlap_pct: float = 25.0,
):
    """Return ``(grid_u, grid_v, grid_z, ctx, info)`` (see module docstring)."""
    rng = np.random.default_rng(seed)
    H, W = shape
    du, dv = cell_mm
    iu, iv = np.mgrid[0:H, 0:W]
    gu, gv = iu * du, iv * dv
    a_main = max(h["A"] for h in hills)
    b = BACKGROUND_FRAC * a_main
    clean = np.full(gu.shape, b)
    for h in hills:
        clean = clean + h["A"] * np.exp(-(hill_rho(gu, gv, h) / h["w"]) ** h["p"])
    if mesh is None:
        mesh = np.ones(shape, bool)
    vidx = np.flatnonzero(mesh.ravel())
    uv = np.c_[gu.ravel()[vidx], gv.ravel()[vidx]]
    n_v = len(vidx)
    faces = _grid_faces(mesh)

    # touch centres: uniform in the coverage disc, on mesh vertices
    ang = rng.uniform(0, 2 * np.pi, n_touches)
    rad = cover_radius_mm * np.sqrt(rng.uniform(0, 1, n_touches))
    centers = np.c_[cover_center[0] + rad * np.cos(ang), cover_center[1] + rad * np.sin(ang)]
    sd = a_main / snr
    rows, cols, vals = [], [], []
    clean_v = clean.ravel()[vidx]
    for t, c in enumerate(centers):
        hit = np.flatnonzero(np.hypot(uv[:, 0] - c[0], uv[:, 1] - c[1]) <= touch_radius_mm)
        rows.append(np.full(hit.size, t))
        cols.append(hit)
        vals.append(clean_v[hit] + sd * rng.standard_normal(hit.size))
    rows, cols, vals = (np.concatenate(x) for x in (rows, cols, vals))
    R = sparse.csr_matrix((vals, (rows, cols)), shape=(n_touches, n_v))
    M = sparse.csr_matrix((np.ones_like(vals), (rows, cols)), shape=(n_touches, n_v))
    w = np.ones(n_touches)
    touches = TouchResponseMatrices(response=R, response_mask=M, contact=M.copy(), touch_weights=w)
    pre, cnt = aggregate_touch_fields(touches, w)
    threshold = compute_threshold_from_ratio(min_overlap_pct, n_touches)

    pre_g = np.full(H * W, np.nan)
    cnt_g = np.full(H * W, np.nan)
    pre_g[vidx] = pre
    cnt_g[vidx] = cnt
    pre_g, cnt_g = pre_g.reshape(shape), cnt_g.reshape(shape)
    published = np.isfinite(pre_g) & (cnt_g >= threshold)
    lab, n = ndimage.label(published, structure=EIGHT)
    if n == 0:
        raise ValueError("synthetic session: empty published map")
    sizes = ndimage.sum(published, lab, range(1, n + 1))
    published = lab == 1 + int(np.argmax(sizes))
    grid_z = np.where(published, pre_g, np.nan)
    ctx = GestureVertexContext(
        heatmap_pre_threshold=pre,
        unique_count=cnt,
        forearm_uv=uv.astype(float),
        slim_faces=faces,
        slim_V=np.c_[uv, np.zeros(n_v)].astype(float),
        n_touches=int(n_touches),
        threshold=int(threshold),
        count_map=cnt_g,
        uv_to_mm=1.0,
        cell_mm=(float(du), float(dv)),
        touches=touches,
    )
    info = dict(clean=clean, background=b, rhos=[hill_rho(gu, gv, h) for h in hills], hills=hills)
    return gu.astype(float), gv.astype(float), grid_z, ctx, info


def default_nested_params(**overrides) -> dict:
    """The schema defaults of the nested_levels method, with overrides."""
    from analysis.receptive_field_mapping.boundary.methods.nested_levels import (
        NESTED_LEVELS_SCHEMA,
    )
    params = {s.key: s.default for s in NESTED_LEVELS_SCHEMA}
    for k in overrides:
        if k not in params:
            raise KeyError(k)
    params.update(overrides)
    return params
