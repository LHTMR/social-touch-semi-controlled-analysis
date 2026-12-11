"""Synthetic surface patches with analytically known curvature, for validation.

Sign convention as in ``curvature``: convex seen from outside = positive.
All patches are built around the origin with outward normal +z at the origin,
irregularly sampled (jittered grid, Delaunay-triangulated in parameter space).

Used by the curvature tests and by ``simulate`` (the synthetic sessions are
built on these patches). Lengths in mm, curvatures in 1/mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy import ndarray
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

KINDS = ("plane", "sphere", "cylinder", "saddle")


@dataclass(frozen=True)
class Patch:
    kind: str
    points: ndarray        # (N, 3) mm, possibly noisy
    faces: ndarray         # (M, 3)
    query_xyz: ndarray     # on the noise-free surface
    normal_xyz: ndarray    # true outward unit normal at the query
    k1: float              # true principal curvatures at the query (1/mm), k1 >= k2
    k2: float
    dir1_xyz: ndarray      # true direction of k1 (meaningless when k1 == k2)
    dir2_xyz: ndarray      # true direction of k2
    interior_xyz: ndarray  # a point on the inner side of the surface
    chart_ab: ndarray      # (N, 2) parameter coordinates (mm); an isometric chart for plane and cylinder


def monge_curvature(hx, hy, hxx, hxy, hyy):
    """Principal curvatures (convex-positive w.r.t. the upward normal) and
    3-D directions of the graph z = h(x, y), from textbook fundamental forms."""
    w = np.sqrt(1 + hx * hx + hy * hy)
    first = np.array([[1 + hx * hx, hx * hy], [hx * hy, 1 + hy * hy]])
    second = np.array([[hxx, hxy], [hxy, hyy]]) / w
    lam, vec = np.linalg.eig(np.linalg.solve(first, second))
    order = np.argsort(lam.real)             # ascending lambda = descending k
    lam, vec = lam.real[order], vec.real[:, order]
    xu, xv = np.array([1.0, 0.0, hx]), np.array([0.0, 1.0, hy])
    d = [vec[0, i] * xu + vec[1, i] * xv for i in range(2)]
    d = [x / np.linalg.norm(x) for x in d]
    n = np.array([-hx, -hy, 1.0]) / w
    return -lam[0], -lam[1], d[0], d[1], n


def _jittered_disc(half_width: float, pitch: float, rng: np.random.Generator) -> ndarray:
    g = np.arange(-half_width, half_width + pitch, pitch)
    a, b = np.meshgrid(g, g)
    ab = np.stack([a.ravel(), b.ravel()], axis=1)
    ab = ab + rng.uniform(-0.35 * pitch, 0.35 * pitch, size=ab.shape)
    return ab[np.hypot(ab[:, 0], ab[:, 1]) <= half_width]


def make_patch(
    kind: str,
    rng: np.random.Generator,
    *,
    radius_a: float = 40.0,
    radius_b: float = 60.0,
    half_width: float = 45.0,
    pitch: float = 1.3,
    noise_sd: float = 0.0,
    quantise_mm: float = 0.0,
    n_holes: int = 0,
    hole_radius: float = 3.0,
    cut_offset: float | None = None,
    cut_low: float | None = None,
    query_ab: tuple[float, float] = (0.0, 0.0),
) -> Patch:
    """Build one patch.

    kind: plane | sphere (radius_a) | cylinder (radius_a, axis along y) |
          saddle z = x^2/(2 radius_a) - y^2/(2 radius_b).
    noise_sd: Gaussian noise along the true normal (mm).
    quantise_mm: round all coordinates to this step (sensor-grid noise), 0 = off.
    n_holes: number of random circular holes (vertices and their faces removed).
    cut_offset: remove everything with parameter a > cut_offset (a mesh edge).
    cut_low: remove everything with parameter a < cut_low (the opposite edge).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")
    ab = _jittered_disc(half_width, pitch, rng)
    qa, qb = query_ab

    def embed(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if kind == "plane":
            P = np.stack([a, b, np.zeros_like(a)], axis=-1)
            N = np.broadcast_to(np.array([0.0, 0.0, 1.0]), P.shape).copy()
        elif kind == "cylinder":
            t = a / radius_a
            P = np.stack([radius_a * np.sin(t), b, radius_a * np.cos(t) - radius_a], axis=-1)
            N = np.stack([np.sin(t), np.zeros_like(t), np.cos(t)], axis=-1)
        elif kind == "sphere":
            rho = np.hypot(a, b)
            phi = np.arctan2(b, a)
            t = rho / radius_a
            N = np.stack([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)], axis=-1)
            P = radius_a * N - np.array([0.0, 0.0, radius_a])
        else:  # saddle
            z = a * a / (2 * radius_a) - b * b / (2 * radius_b)
            P = np.stack([a, b, z], axis=-1)
            N = np.stack([-a / radius_a, b / radius_b, np.ones_like(a)], axis=-1)
            N = N / np.linalg.norm(N, axis=-1, keepdims=True)
        return P, N

    P, N = embed(ab[:, 0], ab[:, 1])
    q, nq = embed(qa, qb)

    if kind == "plane":
        k1, k2 = 0.0, 0.0
        d1, d2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        interior = q - 40.0 * nq
    elif kind == "cylinder":
        k1, k2 = 1.0 / radius_a, 0.0
        t = qa / radius_a
        d1, d2 = np.array([np.cos(t), 0.0, -np.sin(t)]), np.array([0.0, 1.0, 0.0])
        interior = np.array([0.0, qb, -radius_a])
    elif kind == "sphere":
        k1 = k2 = 1.0 / radius_a
        d1 = np.cross(nq, [0.0, 1.0, 0.0])
        d1 = d1 / np.linalg.norm(d1)
        d2 = np.cross(nq, d1)
        interior = np.array([0.0, 0.0, -radius_a])
    else:
        k1, k2, d1, d2, n_check = monge_curvature(qa / radius_a, -qb / radius_b, 1 / radius_a, 0.0, -1 / radius_b)
        if not np.allclose(n_check, nq):
            raise AssertionError("saddle normal mismatch")
        interior = q - 40.0 * nq

    faces = Delaunay(ab).simplices.astype(np.int64)
    keep = np.ones(len(ab), dtype=bool)
    for _ in range(n_holes):
        c = rng.uniform(-0.6 * half_width, 0.6 * half_width, size=2)
        keep &= np.hypot(ab[:, 0] - c[0], ab[:, 1] - c[1]) > hole_radius
    if cut_offset is not None:
        keep &= ab[:, 0] <= cut_offset
    if cut_low is not None:
        keep &= ab[:, 0] >= cut_low
    faces = faces[keep[faces].all(axis=1)]
    remap = -np.ones(len(ab), dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    faces = remap[faces]
    P, N = P[keep], N[keep]

    if noise_sd > 0:
        P = P + N * rng.normal(0.0, noise_sd, size=(len(P), 1))
    if quantise_mm > 0:
        P = np.round(P / quantise_mm) * quantise_mm
    return Patch(kind, P, faces, np.asarray(q, float), np.asarray(nq, float), float(k1), float(k2),
                 np.asarray(d1, float), np.asarray(d2, float), np.asarray(interior, float), ab[keep])


def rigid_transform(patch: Patch, rotation: Rotation, translation: ndarray) -> Patch:
    """The same patch expressed in another rigid frame."""
    R = rotation.as_matrix()
    t = np.asarray(translation, float)
    mv = lambda x: x @ R.T + t
    rv = lambda x: x @ R.T
    return Patch(patch.kind, mv(patch.points), patch.faces, mv(patch.query_xyz), rv(patch.normal_xyz),
                 patch.k1, patch.k2, rv(patch.dir1_xyz), rv(patch.dir2_xyz), mv(patch.interior_xyz),
                 patch.chart_ab)
