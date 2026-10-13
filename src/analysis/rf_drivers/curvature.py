"""Local skin curvature at an explicit scale, by polynomial (jet) fitting.

Method
------
For a query point q and a neighbourhood radius r (mm):

1. Collect the surface samples inside the ball B(q, r): Euclidean ball, or
   edge-graph geodesic ball when a triangulation is supplied.
2. Build a local frame (t1, t2, n): n = smallest-variance PCA axis of the
   neighbours, oriented with a caller-supplied outward hint.
3. Least-squares fit a bivariate polynomial height function h(u, v) of total
   degree ``degree`` (2, 3 or 4) to the neighbours, in that frame.
4. Re-centre the frame on the fitted foot point with the fitted normal and
   refit (``n_refine`` times), so the final frame is the osculating one.
5. Read the principal curvatures and directions from the first and second
   fundamental forms of the fitted graph at (0, 0) (exact for the fitted
   polynomial, no small-slope approximation).

Sign convention
---------------
Curvature is POSITIVE where the surface is CONVEX seen from outside (bends away
from the outward normal): a forearm of radius R gives k1 = +1/R across the arm
and k2 = 0 along it. k1 >= k2 always. ``dir2_xyz`` is the minimum-curvature
direction (the arm axis on a cylinder). Directions are axial: d and -d are the
same direction.

Shape index (Koenderink & van Doorn 1992, with the sign convention above):
S = (2/pi) * atan2(k1 + k2, k1 - k2), in [-1, 1]:
+1 convex cap, +0.5 convex ridge (cylinder), 0 symmetric saddle,
-0.5 rut, -1 cup. Curvedness C = sqrt((k1^2 + k2^2) / 2), 1/mm.
S is undefined on a plane; ``shape_index`` is NaN and ``shape_index_defined``
is False when C < ``planar_curvedness_tol`` (an explicit, flagged outcome).

Fail-fast: every invalid input, under-populated ball, ambiguous normal
orientation or ill-conditioned fit raises ValueError. Nothing is defaulted.
The failures that depend on the surface around the query, not on the arguments,
raise :class:`CurvatureFitError` (a ValueError) with a :class:`FitFailure`
code, so that a caller building a table can record *why* a value is missing
instead of stopping; no other error may be recorded that way.

Recommended settings on the hand scans (``configs/rf_driver_analysis.yaml``):
jet fit of degree 2 in a Euclidean ball of 8 mm, with 6 and 12 mm as
sensitivity radii. :func:`skin_curvature_columns` and
:func:`rf_region_curvature_columns` turn the fits into the per-neuron predictor
columns; the 3-D direction vectors stay in the session's own frame and must not
be compared across sessions, only angles are frame-free.

Contract: this module knows about points, faces and millimetres. It reads no
file and knows nothing about touches, neurons or RF maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy import ndarray
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

VALID_DEGREES = (2, 3, 4)
VALID_METHODS = ("jet", "quadric")
VALID_NEIGHBOURHOODS = ("euclidean", "geodesic")


class FitFailure(str, Enum):
    """Why the surface around a query does not support a curvature fit."""

    TOO_FEW_POINTS = "too_few_points_in_ball"
    COLLINEAR_NEIGHBOURHOOD = "collinear_neighbourhood"
    AMBIGUOUS_ORIENTATION = "ambiguous_outward_orientation"
    ILL_CONDITIONED = "ill_conditioned_fit"
    EMPTY_OUTER_ANNULUS = "empty_outer_annulus"
    DEGENERATE_QUADRIC = "degenerate_quadric_fit"      # implicit quadric: no usable foot point or normal


class CurvatureFitError(ValueError):
    """The neighbourhood of the query cannot be fitted; ``reason`` says why."""

    def __init__(self, reason: FitFailure, message: str):
        super().__init__(message)
        self.reason = reason


# --------------------------------------------------------------------------- #
# Surface container
# --------------------------------------------------------------------------- #
class Surface:
    """Surface samples (mm) with an optional triangulation.

    ``faces`` is needed only for: the geodesic neighbourhood, vertex areas
    (area weights), and the mesh-boundary flags.
    """

    def __init__(self, points: ndarray, faces: Optional[ndarray] = None):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got {points.shape}.")
        if len(points) < 6:
            raise ValueError(f"Need at least 6 points, got {len(points)}.")
        if not np.all(np.isfinite(points)):
            raise ValueError("points contain non-finite values.")
        self.points = points
        self.tree = cKDTree(points)
        self.has_faces = faces is not None
        if not self.has_faces:
            return

        faces = np.asarray(faces)
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"faces must be (M >= 1, 3), got {faces.shape}.")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError(f"faces must be integer, got {faces.dtype}.")
        if faces.min() < 0 or faces.max() >= len(points):
            raise ValueError("faces index outside the points array.")
        self.faces = faces.astype(np.int64)

        tri = points[self.faces]
        self.face_area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        self.vertex_area = np.zeros(len(points))
        np.add.at(self.vertex_area, self.faces.ravel(), np.repeat(self.face_area / 3.0, 3))

        # Undirected edges with multiplicity = number of incident faces.
        e = np.vstack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        e = np.sort(e, axis=1)
        uniq, counts = np.unique(e, axis=0, return_counts=True)
        self.edges = uniq
        self.edge_face_count = counts
        self.edge_length = np.linalg.norm(points[uniq[:, 0]] - points[uniq[:, 1]], axis=1)
        self.boundary_vertex_mask = np.zeros(len(points), dtype=bool)
        self.boundary_vertex_mask[uniq[counts == 1].ravel()] = True
        n = len(points)
        self.graph = coo_matrix(
            (
                np.concatenate([self.edge_length, self.edge_length]),
                (np.concatenate([uniq[:, 0], uniq[:, 1]]), np.concatenate([uniq[:, 1], uniq[:, 0]])),
            ),
            shape=(n, n),
        ).tocsr()

    def _require_faces(self, what: str) -> None:
        if not self.has_faces:
            raise ValueError(f"{what} requires a triangulation (faces), none was given.")

    def ball_indices(self, query_xyz: ndarray, radius_mm: float, neighbourhood: str) -> ndarray:
        """Indices of the samples within ``radius_mm`` of the query."""
        if neighbourhood not in VALID_NEIGHBOURHOODS:
            raise ValueError(f"neighbourhood must be one of {VALID_NEIGHBOURHOODS}, got {neighbourhood!r}.")
        if neighbourhood == "euclidean":
            return np.asarray(sorted(self.tree.query_ball_point(query_xyz, radius_mm)), dtype=np.int64)
        self._require_faces("neighbourhood='geodesic'")
        d0, seed = self.tree.query(query_xyz)
        if d0 >= radius_mm:
            raise ValueError(
                f"Nearest vertex is {d0:.3f} mm from the query, not inside the {radius_mm} mm ball."
            )
        dist = dijkstra(self.graph, directed=False, indices=int(seed), limit=radius_mm - d0)
        return np.flatnonzero(np.isfinite(dist)).astype(np.int64)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CurvatureResult:
    query_xyz: ndarray           # mm, as given
    foot_xyz: ndarray            # mm, query projected on the fitted surface
    radius_mm: float
    neighbourhood: str
    method: str                  # 'jet' (height-function polynomial) or 'quadric' (implicit, Taubin)
    degree: int
    k1: float                    # 1/mm, maximum principal curvature (convex > 0)
    k2: float                    # 1/mm, minimum principal curvature
    mean_curvature: float        # 1/mm, (k1 + k2) / 2
    gaussian_curvature: float    # 1/mm^2, k1 * k2
    shape_index: float           # [-1, 1]; NaN iff not shape_index_defined
    shape_index_defined: bool
    curvedness: float            # 1/mm
    dir1_xyz: ndarray            # unit, direction of k1 (axial)
    dir2_xyz: ndarray            # unit, direction of k2 (axial)
    normal_xyz: ndarray          # unit outward normal of the fitted surface
    n_vertices: int              # samples used in the fit
    residual_rms_mm: float       # RMS residual of the fit (jet: height; quadric: Taubin approximate distance)
    condition_number: float      # jet: of the scaled design matrix; quadric: of the gradient-normalisation matrix
    max_angular_gap_deg: float   # largest empty angular sector among samples in the outer annulus of the ball
    ball_incomplete: bool        # max_angular_gap_deg > max_gap_deg  (point-based edge/hole flag)
    n_boundary_vertices: Optional[int]     # mesh boundary vertices inside the ball (None without faces)
    touches_mesh_boundary: Optional[bool]  # n_boundary_vertices > 0          (None without faces)
    area_fill_ratio: Optional[float]       # tangent-projected mesh area in ball / (pi r^2); ~1 when complete (None without faces)


# --------------------------------------------------------------------------- #
# Core estimator
# --------------------------------------------------------------------------- #
def _exponents(degree: int) -> list[tuple[int, int]]:
    return [(i - j, j) for i in range(degree + 1) for j in range(i + 1)]


def n_coefficients(degree: int) -> int:
    return (degree + 1) * (degree + 2) // 2


def _unit(v: ndarray, what: str) -> ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"{what} has zero or non-finite length.")
    return v / n


def _tangent_basis(normal: ndarray) -> tuple[ndarray, ndarray]:
    helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
    t1 = _unit(np.cross(normal, helper), "tangent basis")
    return t1, np.cross(normal, t1)


def _fit_jet(P, w, q, normal, radius_mm, degree, n_refine, max_condition):
    """Height-function polynomial fit in an iteratively refined tangent frame."""
    origin = q.copy()
    expo = _exponents(degree)
    sw = np.sqrt(w)
    for it in range(n_refine + 1):
        t1, t2 = _tangent_basis(normal)
        D = P - origin
        u, v, h = D @ t1, D @ t2, D @ normal
        us, vs = u / radius_mm, v / radius_mm
        A = np.stack([us**i * vs**j for i, j in expo], axis=1)
        Aw = A * sw[:, None]
        sing = np.linalg.svd(Aw, compute_uv=False)
        cond = float(sing[0] / sing[-1]) if sing[-1] > 0 else np.inf
        if cond > max_condition:
            raise CurvatureFitError(
                FitFailure.ILL_CONDITIONED,
                f"Ill-conditioned degree-{degree} fit (condition {cond:.3g} > {max_condition:.3g}) "
                f"with {len(P)} samples in the {radius_mm} mm ball."
            )
        coef_s = np.linalg.lstsq(Aw, h * sw, rcond=None)[0]
        coef = {ij: cs / radius_mm ** (ij[0] + ij[1]) for ij, cs in zip(expo, coef_s)}
        a, b, cc = coef[(0, 0)], coef[(1, 0)], coef[(0, 1)]
        if it == n_refine:
            break
        origin = origin + a * normal
        normal = _unit(normal - b * t1 - cc * t2, "refined normal")

    resid = h - A @ coef_s
    residual_rms = float(np.sqrt(np.sum(w * resid**2)))

    # Fundamental forms of the graph (u, v, h(u, v)) at (0, 0).
    huu, huv, hvv = 2.0 * coef[(2, 0)], coef[(1, 1)], 2.0 * coef[(0, 2)]
    wn = np.sqrt(1.0 + b * b + cc * cc)
    first = np.array([[1.0 + b * b, b * cc], [b * cc, 1.0 + cc * cc]])
    second = np.array([[huu, huv], [huv, hvv]]) / wn
    lam, vec = eigh(second, first)          # ascending; curvature towards +normal
    # Convex-positive convention: k = -lambda.  k1 = max, k2 = min.
    k1, k2 = float(-lam[0]), float(-lam[1])
    xu, xv = t1 + b * normal, t2 + cc * normal
    dir1 = _unit(vec[0, 0] * xu + vec[1, 0] * xv, "dir1")
    dir2 = _unit(vec[0, 1] * xu + vec[1, 1] * xv, "dir2")
    normal_fit = _unit(normal - b * t1 - cc * t2, "fitted normal")
    foot = origin + a * normal
    return k1, k2, dir1, dir2, normal_fit, foot, residual_rms, cond


_QUADRIC_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _fit_implicit_quadric(P, w, q, normal, radius_mm, max_condition):
    """Implicit quadric F(x) = x'Ax + b'x + c = 0 fitted by Taubin's method
    (minimise sum F^2 / sum |grad F|^2), curvature read at the foot of the query.

    Unlike the height-function jet it has no preferred projection direction, so
    it stays exact on cylinders, spheres and quadric saddles when the ball
    radius is comparable to the radius of curvature (digits).
    """
    X = (P - q) / radius_mm
    n = len(X)
    mono = np.empty((n, 9))
    grad = np.zeros((n, 3, 9))
    for j, (a, b) in enumerate(_QUADRIC_PAIRS):
        mono[:, j] = X[:, a] * X[:, b]
        grad[:, a, j] += X[:, b]
        grad[:, b, j] += X[:, a]
    for a in range(3):
        mono[:, 6 + a] = X[:, a]
        grad[:, a, 6 + a] = 1.0
    mu = (w[:, None] * mono).sum(axis=0)
    Mc = mono - mu
    M = (Mc * w[:, None]).T @ Mc
    N = np.einsum("n,nai,naj->ij", w, grad, grad)
    evN = np.linalg.eigvalsh(N)
    cond = float(evN[-1] / evN[0]) if evN[0] > 0 else np.inf
    if cond > max_condition:
        raise CurvatureFitError(
            FitFailure.ILL_CONDITIONED,
            f"Ill-conditioned implicit-quadric normalisation (condition {cond:.3g} > {max_condition:.3g}) "
            f"with {n} samples in the {radius_mm} mm ball."
        )
    lam, vec = eigh(M, N)
    c = vec[:, 0]
    c0 = -float(mu @ c)
    A = np.zeros((3, 3))
    for j, (a, b) in enumerate(_QUADRIC_PAIRS):
        A[a, b] += 0.5 * c[j]
        A[b, a] += 0.5 * c[j]
    bvec = c[6:9]

    def F(x):
        return float(x @ A @ x + bvec @ x + c0)

    def G(x):
        return 2.0 * A @ x + bvec

    x = np.zeros(3)
    for _ in range(50):
        g = G(x)
        gg = float(g @ g)
        if gg < 1e-24:
            raise CurvatureFitError(FitFailure.DEGENERATE_QUADRIC, "Implicit quadric has a vanishing gradient at the query (degenerate fit).")
        step = F(x) / gg * g
        x = x - step
        if np.linalg.norm(step) < 1e-12:
            break
    else:
        raise CurvatureFitError(FitFailure.DEGENERATE_QUADRIC, "Foot-point projection on the implicit quadric did not converge.")
    if np.linalg.norm(x) > 1.0:
        raise CurvatureFitError(FitFailure.DEGENERATE_QUADRIC, 
            f"Foot point on the fitted quadric is {np.linalg.norm(x) * radius_mm:.2f} mm from the query, outside the ball."
        )
    g = G(x)
    H = 2.0 * A
    gn = float(np.linalg.norm(g))
    n_fit = g / gn
    cos_n = float(n_fit @ normal)
    if abs(cos_n) < 0.5:
        raise CurvatureFitError(FitFailure.DEGENERATE_QUADRIC, 
            f"Implicit-quadric normal is {np.degrees(np.arccos(abs(cos_n))):.1f} deg from the PCA normal (degenerate fit)."
        )
    if cos_n < 0:                      # make the gradient point outward
        n_fit, H = -n_fit, -H
    t1, t2 = _tangent_basis(n_fit)
    T = np.stack([t1, t2], axis=1)
    S = T.T @ H @ T / gn               # outward gradient: convex -> positive
    ev, evec = np.linalg.eigh(S)
    k2, k1 = float(ev[0] / radius_mm), float(ev[1] / radius_mm)
    dir2 = _unit(T @ evec[:, 0], "dir2")
    dir1 = _unit(T @ evec[:, 1], "dir1")
    foot = q + x * radius_mm
    residual_rms = float(np.sqrt(max(lam[0], 0.0)) * radius_mm)   # Taubin approximate RMS distance
    return k1, k2, dir1, dir2, n_fit, foot, residual_rms, cond


def estimate_curvature(
    surface: Surface,
    query_xyz: ndarray,
    radius_mm: float,
    outward_hint_xyz: ndarray,
    *,
    method: str,
    degree: int,
    neighbourhood: str,
    max_snap_mm: float,
    min_points: int,
    area_weighted: bool = False,
    n_refine: int = 3,
    max_condition: float = 1e6,
    max_gap_deg: float = 90.0,
    outer_annulus_fraction: float = 0.75,
    min_hint_cosine: float = 0.3,
    planar_curvedness_tol: float = 1e-4,
) -> CurvatureResult:
    """Principal curvatures of ``surface`` at ``query_xyz`` at scale ``radius_mm``.

    Parameters
    ----------
    outward_hint_xyz : approximate outward direction at the query (e.g. towards
        the depth camera, or away from a point inside the limb). Only its
        hemisphere is used; raises if it is within ``min_hint_cosine`` of the
        tangent plane.
    max_snap_mm : the query must lie within this distance of a sample.
    min_points : minimum number of samples in the ball; must be at least
        2 x the number of polynomial coefficients.
    area_weighted : weight each sample by its mesh vertex area (needs faces),
        which makes the fit approximate an area integral under uneven sampling.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}.")
    if method == "quadric" and degree != 2:
        raise ValueError(f"method='quadric' is a degree-2 implicit surface; got degree={degree}.")
    if degree not in VALID_DEGREES:
        raise ValueError(f"degree must be one of {VALID_DEGREES}, got {degree}.")
    if not (np.isfinite(radius_mm) and radius_mm > 0):
        raise ValueError(f"radius_mm must be finite and > 0, got {radius_mm}.")
    n_coef = 9 if method == "quadric" else n_coefficients(degree)
    if min_points < 2 * n_coef:
        raise ValueError(f"min_points={min_points} < 2 x {n_coef} coefficients for method {method!r}, degree {degree}.")
    if n_refine < 1:
        raise ValueError(f"n_refine must be >= 1, got {n_refine}.")
    q = np.asarray(query_xyz, dtype=np.float64)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise ValueError(f"query_xyz must be 3 finite numbers, got {query_xyz!r}.")
    hint = _unit(np.asarray(outward_hint_xyz, dtype=np.float64).reshape(-1), "outward_hint_xyz")
    if hint.shape != (3,):
        raise ValueError("outward_hint_xyz must have 3 components.")

    snap = float(surface.tree.query(q)[0])
    if snap > max_snap_mm:
        raise ValueError(f"Query is {snap:.3f} mm from the nearest sample (> max_snap_mm={max_snap_mm}).")

    idx = surface.ball_indices(q, radius_mm, neighbourhood)
    if len(idx) < min_points:
        raise CurvatureFitError(
            FitFailure.TOO_FEW_POINTS,
            f"Only {len(idx)} sample(s) in the {radius_mm} mm {neighbourhood} ball (< min_points={min_points})."
        )
    P = surface.points[idx]
    if area_weighted:
        surface._require_faces("area_weighted=True")
        w = surface.vertex_area[idx]
        if np.any(w <= 0):
            raise ValueError(f"{int(np.sum(w <= 0))} sample(s) in the ball belong to no face; cannot area-weight.")
    else:
        w = np.ones(len(idx))
    w = w / w.sum()

    # Initial frame: PCA plane of the neighbours.
    c = (w[:, None] * P).sum(axis=0)
    X = P - c
    evals, evecs = np.linalg.eigh((X * w[:, None]).T @ X)
    if evals[1] < 1e-4 * evals[2]:
        raise CurvatureFitError(
            FitFailure.COLLINEAR_NEIGHBOURHOOD, "Neighbourhood is (near-)collinear; no tangent plane can be defined.")
    normal = evecs[:, 0]
    cos_hint = float(normal @ hint)
    if abs(cos_hint) < min_hint_cosine:
        raise CurvatureFitError(
            FitFailure.AMBIGUOUS_ORIENTATION,
            f"outward hint is {np.degrees(np.arccos(abs(cos_hint))):.1f} deg from the fitted normal; "
            f"orientation is ambiguous (|cos| < {min_hint_cosine})."
        )
    if cos_hint < 0:
        normal = -normal

    if method == "jet":
        k1, k2, dir1, dir2, normal_fit, foot, residual_rms, cond = _fit_jet(
            P, w, q, normal, radius_mm, degree, n_refine, max_condition)
    else:
        k1, k2, dir1, dir2, normal_fit, foot, residual_rms, cond = _fit_implicit_quadric(
            P, w, q, normal, radius_mm, max_condition)
    t1, t2 = _tangent_basis(normal_fit)
    D = P - foot
    u, v = D @ t1, D @ t2

    curvedness = float(np.sqrt(0.5 * (k1 * k1 + k2 * k2)))
    defined = bool(curvedness >= planar_curvedness_tol)
    shape_index = float(2.0 / np.pi * np.arctan2(k1 + k2, k1 - k2)) if defined else float("nan")

    # Point-based completeness: largest empty angular sector in the outer annulus of the
    # ball. A straight mesh edge at distance d from the query opens a gap of 2*acos(d/r),
    # so the default 90 deg flags an edge closer than about 0.7 r.
    rho = np.hypot(u, v)
    outer = rho > outer_annulus_fraction * radius_mm
    if int(outer.sum()) < 3:
        raise CurvatureFitError(
            FitFailure.EMPTY_OUTER_ANNULUS,
            f"Fewer than 3 samples in the outer annulus (> {outer_annulus_fraction} r) of the {radius_mm} mm ball."
        )
    ang = np.sort(np.arctan2(v[outer], u[outer]))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2.0 * np.pi]))
    max_gap = float(np.degrees(gaps.max()))

    if surface.has_faces:
        in_ball = np.zeros(len(surface.points), dtype=bool)
        in_ball[idx] = True
        n_bnd = int(np.count_nonzero(surface.boundary_vertex_mask[idx]))
        touches = bool(n_bnd > 0)
        # Faces whose centroid lies in the ball, projected on the fitted tangent
        # plane (projection removes the area inflation caused by rough/noisy faces).
        tri = surface.points[surface.faces[in_ball[surface.faces].any(axis=1)]]
        cen_in = np.linalg.norm(tri.mean(axis=1) - q, axis=1) <= radius_mm
        area_vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fill = float(np.abs(area_vec[cen_in] @ normal_fit).sum() / (np.pi * radius_mm**2))
    else:
        n_bnd, touches, fill = None, None, None

    return CurvatureResult(
        query_xyz=q, foot_xyz=foot, radius_mm=float(radius_mm), neighbourhood=neighbourhood, method=method, degree=degree,
        k1=k1, k2=k2, mean_curvature=0.5 * (k1 + k2), gaussian_curvature=k1 * k2,
        shape_index=shape_index, shape_index_defined=defined, curvedness=curvedness,
        dir1_xyz=dir1, dir2_xyz=dir2, normal_xyz=normal_fit,
        n_vertices=int(len(idx)), residual_rms_mm=residual_rms, condition_number=cond,
        max_angular_gap_deg=max_gap, ball_incomplete=bool(max_gap > max_gap_deg),
        n_boundary_vertices=n_bnd, touches_mesh_boundary=touches, area_fill_ratio=fill,
    )


# --------------------------------------------------------------------------- #
# Axial-direction helpers
# --------------------------------------------------------------------------- #
def axial_angle_deg(a: ndarray, b: ndarray) -> float:
    """Angle in [0, 90] deg between two axial (sign-free) directions."""
    a = _unit(np.asarray(a, dtype=np.float64), "a")
    b = _unit(np.asarray(b, dtype=np.float64), "b")
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))


def mean_axial_direction(directions: ndarray, weights: ndarray) -> tuple[ndarray, float]:
    """Weighted mean of axial directions via the orientation tensor.

    Returns (unit axis, coherence), coherence = (l1 - l2) / (l1 + l2) of the two
    largest tensor eigenvalues: 1 = all parallel, 0 = isotropic in a plane.
    """
    d = np.asarray(directions, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3 or len(d) != len(w) or len(d) == 0:
        raise ValueError(f"directions {d.shape} / weights {w.shape} are inconsistent or empty.")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum.")
    T = (d * (w / w.sum())[:, None]).T @ d
    ev, evec = np.linalg.eigh(T)
    return evec[:, 2], float((ev[2] - ev[1]) / (ev[2] + ev[1]))


def _project_to_plane(points: ndarray, origin: ndarray, normal: ndarray) -> tuple[ndarray, ndarray, ndarray]:
    t1, t2 = _tangent_basis(normal)
    D = points - origin
    return np.stack([D @ t1, D @ t2], axis=1), t1, t2


def long_axis_from_vertices(points: ndarray, weights: ndarray, normal: ndarray) -> tuple[ndarray, float]:
    """Long axis (3D unit, in the plane orthogonal to ``normal``) and elongation
    (sqrt of the in-plane variance ratio, >= 1) of a weighted vertex set."""
    points = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(points) < 3 or len(points) != len(w):
        raise ValueError("Need >= 3 region vertices with one weight each.")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum.")
    normal = _unit(np.asarray(normal, dtype=np.float64), "normal")
    w = w / w.sum()
    c = (w[:, None] * points).sum(axis=0)
    uv, t1, t2 = _project_to_plane(points, c, normal)
    cov = (uv * w[:, None]).T @ uv
    return _axis_from_cov(cov, t1, t2)


def long_axis_from_contour(contour_xyz: ndarray, normal: ndarray) -> tuple[ndarray, float]:
    """Long axis and elongation of the area enclosed by a closed contour, from
    the exact second area moments of the polygon projected on the plane
    orthogonal to ``normal`` (independent of contour vertex spacing)."""
    P = np.asarray(contour_xyz, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
        raise ValueError(f"contour_xyz must be (N >= 3, 3), got {P.shape}.")
    normal = _unit(np.asarray(normal, dtype=np.float64), "normal")
    uv, t1, t2 = _project_to_plane(P, P.mean(axis=0), normal)
    p, qn = uv, np.roll(uv, -1, axis=0)
    cross = p[:, 0] * qn[:, 1] - p[:, 1] * qn[:, 0]
    area = 0.5 * cross.sum()
    if abs(area) < 1e-9:
        raise ValueError("Contour encloses zero area.")
    cen = ((p + qn) * cross[:, None]).sum(axis=0) / (6.0 * area)
    s = p + qn
    M = (
        np.einsum("n,ni,nj->ij", cross, p, p)
        + np.einsum("n,ni,nj->ij", cross, qn, qn)
        + np.einsum("n,ni,nj->ij", cross, s, s)
    ) / 24.0
    cov = M / area - np.outer(cen, cen)
    return _axis_from_cov(cov, t1, t2)


def _axis_from_cov(cov: ndarray, t1: ndarray, t2: ndarray) -> tuple[ndarray, float]:
    ev, evec = np.linalg.eigh(cov)
    if ev[0] <= 0:
        raise ValueError("Region is degenerate (zero width); no long axis.")
    axis = _unit(evec[0, 1] * t1 + evec[1, 1] * t2, "long axis")
    return axis, float(np.sqrt(ev[1] / ev[0]))


# --------------------------------------------------------------------------- #
# Region summary
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegionCurvatureSummary:
    radius_mm: float
    n_region_vertices: int
    region_area_mm2: float
    k1_mean: float                      # area-weighted means, 1/mm
    k2_mean: float
    mean_curvature_mean: float
    gaussian_curvature_mean: float      # 1/mm^2
    curvedness_mean: float
    k1_sd: float                        # area-weighted SD across the region
    k2_sd: float
    k1_median: float                    # area-weighted medians (robust to grooves / edge vertices)
    k2_median: float
    curvedness_median: float
    min_curv_dir_xyz: ndarray           # area-weighted mean axis of dir2
    min_curv_dir_coherence: float       # 0..1
    mean_normal_xyz: ndarray
    long_axis_xyz: ndarray              # region long axis (tangent plane)
    elongation: float                   # >= 1
    angle_long_axis_vs_min_curv_deg: float  # 0..90
    frac_area_ball_incomplete: float
    frac_area_touching_mesh_boundary: float
    residual_rms_mm_mean: float
    n_vertices_min: int


def region_curvature_summary(
    surface: Surface,
    region_vertex_idx: ndarray,
    radius_mm: float,
    reference_point_xyz: ndarray,
    reference_side: str,
    *,
    method: str,
    degree: int,
    neighbourhood: str,
    min_points: int,
    contour_xyz: Optional[ndarray] = None,
    **kwargs,
) -> RegionCurvatureSummary:
    """Area-weighted curvature summary over a set of mesh vertices (an RF).

    Curvature is estimated at every region vertex (any failure raises). The
    outward hint at each vertex is the direction away from ``reference_point_xyz``
    when ``reference_side='interior'`` (a point inside the limb) and towards it
    when ``reference_side='exterior'`` (e.g. the depth-camera position, from
    which every scanned point is visible). The long axis comes from ``contour_xyz`` when
    given (exact polygon moments), otherwise from the area-weighted vertices.
    """
    surface._require_faces("region_curvature_summary")
    idx = np.asarray(region_vertex_idx)
    if idx.ndim != 1 or len(idx) < 3 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("region_vertex_idx must be a 1-D integer array of >= 3 vertices.")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("region_vertex_idx contains duplicates.")
    if idx.min() < 0 or idx.max() >= len(surface.points):
        raise ValueError("region_vertex_idx outside the vertex array.")
    w = surface.vertex_area[idx]
    if np.any(w <= 0):
        raise ValueError(f"{int(np.sum(w <= 0))} region vertex/vertices belong to no face (zero area).")
    if reference_side not in ("interior", "exterior"):
        raise ValueError(f"reference_side must be 'interior' or 'exterior', got {reference_side!r}.")
    ref = np.asarray(reference_point_xyz, dtype=np.float64)
    if ref.shape != (3,) or not np.all(np.isfinite(ref)):
        raise ValueError("reference_point_xyz must be 3 finite numbers.")
    sign = 1.0 if reference_side == "interior" else -1.0

    res = [
        estimate_curvature(
            surface, surface.points[i], radius_mm, sign * (surface.points[i] - ref),
            method=method, degree=degree, neighbourhood=neighbourhood, max_snap_mm=1e-9, min_points=min_points, **kwargs,
        )
        for i in idx
    ]
    wn = w / w.sum()

    def wmean(x):
        return float(np.sum(wn * np.asarray(x, dtype=np.float64)))

    def wmedian(x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x)
        cum = np.cumsum(wn[order])
        return float(x[order][np.searchsorted(cum, 0.5)])

    def wsd(x):
        x = np.asarray(x, dtype=np.float64)
        return float(np.sqrt(np.sum(wn * (x - np.sum(wn * x)) ** 2)))

    k1 = [r.k1 for r in res]
    k2 = [r.k2 for r in res]
    dir2, coherence = mean_axial_direction(np.array([r.dir2_xyz for r in res]), wn)
    mean_normal = _unit((wn[:, None] * np.array([r.normal_xyz for r in res])).sum(axis=0), "mean normal")
    if contour_xyz is not None:
        long_axis, elong = long_axis_from_contour(contour_xyz, mean_normal)
    else:
        long_axis, elong = long_axis_from_vertices(surface.points[idx], w, mean_normal)

    return RegionCurvatureSummary(
        radius_mm=float(radius_mm), n_region_vertices=int(len(idx)), region_area_mm2=float(w.sum()),
        k1_mean=wmean(k1), k2_mean=wmean(k2),
        mean_curvature_mean=wmean([r.mean_curvature for r in res]),
        gaussian_curvature_mean=wmean([r.gaussian_curvature for r in res]),
        curvedness_mean=wmean([r.curvedness for r in res]),
        k1_sd=wsd(k1), k2_sd=wsd(k2),
        k1_median=wmedian(k1), k2_median=wmedian(k2), curvedness_median=wmedian([r.curvedness for r in res]),
        min_curv_dir_xyz=dir2, min_curv_dir_coherence=coherence, mean_normal_xyz=mean_normal,
        long_axis_xyz=long_axis, elongation=elong,
        angle_long_axis_vs_min_curv_deg=axial_angle_deg(long_axis, dir2),
        frac_area_ball_incomplete=wmean([r.ball_incomplete for r in res]),
        frac_area_touching_mesh_boundary=wmean([r.touches_mesh_boundary for r in res]),
        residual_rms_mm_mean=wmean([r.residual_rms_mm for r in res]),
        n_vertices_min=int(min(r.n_vertices for r in res)),
    )


# --------------------------------------------------------------------------- #
# Scan edge, camera position
# --------------------------------------------------------------------------- #
def boundary_distance_mm(surface: Surface, points_xyz: ndarray) -> ndarray:
    """Euclidean distance (mm) from each point to the nearest mesh-boundary vertex.

    The mesh boundary is where the scan ends. Raises when the mesh is closed:
    a hand scan always has an edge, so a mesh without one is not a scan.
    """
    surface._require_faces("boundary_distance_mm")
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError(f"points_xyz must be finite (N, 3), got shape {points.shape}.")
    boundary = surface.points[surface.boundary_vertex_mask]
    if len(boundary) == 0:
        raise ValueError("The mesh has no boundary edge; distance to the scan edge is undefined.")
    return cKDTree(boundary).query(points)[0]


def rigid_motion(source_xyz: ndarray, target_xyz: ndarray, max_residual_mm: float) -> tuple[ndarray, ndarray, float]:
    """Proper rigid motion ``target = source @ R.T + t`` between matched clouds (Kabsch).

    Returns ``(R, t, largest residual in mm)``. ``t`` is the image of the source
    origin: with the camera-frame cloud as source, it is the camera position in
    the target frame, the outward reference of a single-view scan.

    The rotation is the best *proper* one (Kabsch with the determinant
    correction), so that a flat cloud, whose mirror image in its own plane fits
    equally well, still gives the rigid motion. Raises when that rotation
    leaves a residual above ``max_residual_mm``; the message says so when the
    unconstrained best orthogonal map was a reflection (a mirrored cloud).
    """
    src = np.asarray(source_xyz, dtype=np.float64)
    dst = np.asarray(target_xyz, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or src.shape != dst.shape or len(src) < 3:
        raise ValueError(f"source {src.shape} and target {dst.shape} must be matched (N >= 3, 3) clouds.")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("source / target contain non-finite values.")
    if not (np.isfinite(max_residual_mm) and max_residual_mm > 0):
        raise ValueError(f"max_residual_mm must be finite and > 0, got {max_residual_mm}.")
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    mirrored = bool(np.linalg.det(U @ Vt) < 0)
    R = (U @ np.diag([1.0, 1.0, -1.0 if mirrored else 1.0]) @ Vt).T
    t = cd - cs @ R.T
    residual = float(np.linalg.norm(src @ R.T + t - dst, axis=1).max())
    if residual > max_residual_mm:
        if mirrored:
            raise ValueError(
                f"The best orthogonal map between the two clouds is a reflection, not a rigid motion "
                f"(the best proper rotation leaves a residual of {residual:.3f} mm > {max_residual_mm} mm).")
        raise ValueError(f"Clouds are not related by a rigid motion: largest residual {residual:.3f} mm > {max_residual_mm} mm.")
    return R, t, residual


# --------------------------------------------------------------------------- #
# Predictor columns
# --------------------------------------------------------------------------- #
def _radius_tag(radius_mm: float) -> str:
    return f"r{radius_mm:g}"


def _outward_hint(point_xyz: ndarray, reference_point_xyz: ndarray, reference_side: str) -> ndarray:
    if reference_side not in ("interior", "exterior"):
        raise ValueError(f"reference_side must be 'interior' or 'exterior', got {reference_side!r}.")
    ref = np.asarray(reference_point_xyz, dtype=np.float64)
    if ref.shape != (3,) or not np.all(np.isfinite(ref)):
        raise ValueError("reference_point_xyz must be 3 finite numbers.")
    sign = 1.0 if reference_side == "interior" else -1.0
    return sign * (np.asarray(point_xyz, dtype=np.float64) - ref)


def skin_curvature_columns(
    surface: Surface,
    query_xyz: ndarray,
    reference_point_xyz: ndarray,
    reference_side: str,
    *,
    method: str,
    degree: int,
    neighbourhood: str,
    primary_radius_mm: float,
    sensitivity_radii_mm: tuple[float, ...],
    scale_ratio_radii_mm: tuple[float, ...],
    min_points: int,
    max_snap_mm: float,
    min_hint_cosine: float,
) -> dict:
    """Curvature predictor columns at one query point (the RF centroid).

    Column names carry the radius (``skin_k1_r8`` for 8 mm). Units: curvatures
    1/mm, Gaussian curvature 1/mm^2, lengths mm.

    Two columns can be undefined, each with its own boolean beside it:
    ``skin_shape_index_<r>`` on a plane (``skin_shape_index_defined_<r>``), and
    ``skin_k1_scale_ratio`` (max / min of k1 over ``scale_ratio_radii_mm``) when
    k1 is not positive at every radius (``skin_k1_scale_ratio_defined``).
    """
    surface._require_faces("skin_curvature_columns")
    radii = tuple(float(r) for r in scale_ratio_radii_mm)
    if float(primary_radius_mm) not in radii:
        raise ValueError(f"scale_ratio_radii_mm {radii} must contain primary_radius_mm {primary_radius_mm}.")
    if float(primary_radius_mm) in tuple(float(r) for r in sensitivity_radii_mm):
        raise ValueError(f"sensitivity_radii_mm {sensitivity_radii_mm} repeats primary_radius_mm {primary_radius_mm}.")
    q = np.asarray(query_xyz, dtype=np.float64)
    hint = _outward_hint(q, reference_point_xyz, reference_side)

    def fit(radius_mm: float) -> CurvatureResult:
        return estimate_curvature(
            surface, q, radius_mm, hint, method=method, degree=degree, neighbourhood=neighbourhood,
            max_snap_mm=max_snap_mm, min_points=min_points, min_hint_cosine=min_hint_cosine,
        )

    fits = {r: fit(r) for r in sorted(set(radii) | {float(r) for r in sensitivity_radii_mm})}
    main = fits[float(primary_radius_mm)]
    tag = _radius_tag(primary_radius_mm)
    columns = {
        f"skin_k1_{tag}": main.k1,
        f"skin_k2_{tag}": main.k2,
        f"skin_mean_curv_{tag}": main.mean_curvature,
        f"skin_gauss_curv_{tag}": main.gaussian_curvature,
        f"skin_curvedness_{tag}": main.curvedness,
        f"skin_shape_index_{tag}": main.shape_index,
        f"skin_shape_index_defined_{tag}": main.shape_index_defined,
        f"skin_anisotropy_{tag}": main.k1 - main.k2,
    }
    for r in sensitivity_radii_mm:
        columns[f"skin_k1_{_radius_tag(r)}"] = fits[float(r)].k1
        columns[f"skin_k2_{_radius_tag(r)}"] = fits[float(r)].k2
    k1_over_radii = np.array([fits[r].k1 for r in radii])
    ratio_defined = bool(np.all(k1_over_radii > 0))
    columns["skin_k1_scale_ratio"] = (
        float(k1_over_radii.max() / k1_over_radii.min()) if ratio_defined else float("nan"))
    columns["skin_k1_scale_ratio_defined"] = ratio_defined
    columns.update({
        f"skin_fit_n_vertices_{tag}": main.n_vertices,
        f"skin_fit_resid_mm_{tag}": main.residual_rms_mm,
        f"skin_r_times_kmax_{tag}": float(primary_radius_mm) * max(abs(main.k1), abs(main.k2)),
        "skin_edge_dist_mm": float(boundary_distance_mm(surface, q[None, :])[0]),
        f"skin_ball_fill_{tag}": main.area_fill_ratio,
        f"skin_ball_incomplete_{tag}": main.ball_incomplete,
        f"skin_ball_touches_edge_{tag}": main.touches_mesh_boundary,
    })
    return columns


def rf_region_curvature_columns(
    surface: Surface,
    region_vertex_idx: ndarray,
    query_xyz: ndarray,
    reference_point_xyz: ndarray,
    reference_side: str,
    *,
    method: str,
    degree: int,
    neighbourhood: str,
    radius_mm: float,
    edge_band_mm: float,
    min_points: int,
    max_snap_mm: float,
    min_hint_cosine: float,
    contour_xyz: Optional[ndarray] = None,
) -> dict:
    """Curvature predictor columns over an RF region (a set of mesh vertices).

    * ``rf_k1_median_<r>``, ``rf_k2_median_<r>``, ``rf_min_curv_dir_coherence_<r>``:
      area-weighted summaries over the region vertices at least ``radius_mm``
      from the scan edge, whose share of the region area is ``rf_frac_area_used_<r>``.
      The median is used, never the mean: vertices near the edge dominate a mean.
    * ``rf_frac_area_within_<band>mm_of_edge``: share of the region area closer
      than ``edge_band_mm`` to the scan edge (how much of the RF the scan cuts).
    * ``rf_long_axis_vs_min_curv_deg_<r>``, ``rf_elongation_3d``: the region's
      long axis in the tangent plane fitted at ``query_xyz`` against the
      minimum-curvature direction there. The axis comes from ``contour_xyz``
      (exact polygon area moments) when given, otherwise from the area-weighted
      region vertices.
    """
    surface._require_faces("rf_region_curvature_columns")
    idx = np.asarray(region_vertex_idx)
    if idx.ndim != 1 or len(idx) < 3 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("region_vertex_idx must be a 1-D integer array of >= 3 vertices.")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("region_vertex_idx contains duplicates.")
    if idx.min() < 0 or idx.max() >= len(surface.points):
        raise ValueError("region_vertex_idx outside the vertex array.")
    if not (np.isfinite(edge_band_mm) and edge_band_mm > 0):
        raise ValueError(f"edge_band_mm must be finite and > 0, got {edge_band_mm}.")
    area = surface.vertex_area[idx]
    if np.any(area <= 0):
        raise ValueError(f"{int(np.sum(area <= 0))} region vertex/vertices belong to no face (zero area).")
    edge_distance = boundary_distance_mm(surface, surface.points[idx])
    interior = idx[edge_distance >= radius_mm]
    if len(interior) < 3:
        raise ValueError(
            f"Only {len(interior)} region vertex/vertices lie at least {radius_mm} mm from the scan edge; "
            f"the interior summary is undefined."
        )
    q = np.asarray(query_xyz, dtype=np.float64)
    centre = estimate_curvature(
        surface, q, radius_mm, _outward_hint(q, reference_point_xyz, reference_side), method=method, degree=degree,
        neighbourhood=neighbourhood, max_snap_mm=max_snap_mm, min_points=min_points, min_hint_cosine=min_hint_cosine,
    )
    summary = region_curvature_summary(
        surface, interior, radius_mm, reference_point_xyz, reference_side, method=method, degree=degree,
        neighbourhood=neighbourhood, min_points=min_points, min_hint_cosine=min_hint_cosine,
    )
    if contour_xyz is not None:
        long_axis, elongation = long_axis_from_contour(contour_xyz, centre.normal_xyz)
    else:
        long_axis, elongation = long_axis_from_vertices(surface.points[idx], area, centre.normal_xyz)
    tag = _radius_tag(radius_mm)
    return {
        f"rf_long_axis_vs_min_curv_deg_{tag}": axial_angle_deg(long_axis, centre.dir2_xyz),
        "rf_elongation_3d": elongation,
        f"rf_k1_median_{tag}": summary.k1_median,
        f"rf_k2_median_{tag}": summary.k2_median,
        f"rf_min_curv_dir_coherence_{tag}": summary.min_curv_dir_coherence,
        f"rf_frac_area_used_{tag}": float(surface.vertex_area[interior].sum() / area.sum()),
        f"rf_frac_area_within_{edge_band_mm:g}mm_of_edge": float(area[edge_distance < edge_band_mm].sum() / area.sum()),
    }
