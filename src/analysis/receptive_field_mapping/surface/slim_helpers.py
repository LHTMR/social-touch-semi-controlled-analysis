"""
_slim_helpers.py
================

Reusable primitives for SLIM-based forearm flattening.

Extracted from sandbox scripts so both the production pipeline and the
sandbox comparison harness can import a single authoritative copy.

Functions
---------
clean_mesh             — Keep largest component, fix winding, drop orphans,
                         remove non-manifold edges and pinch vertices.
boundary_loop          — Return ordered boundary vertex indices.
canonicalise_uv        — Rigid 2D similarity: centre at origin, boundary[0] on +x.
_tutte_uniform_map     — Tutte (1963) uniform-weight Laplacian; provably bijective
                         on a convex boundary.  Used as a fallback for flatten_slim.
_has_flipped_triangles — Return True when the UV map has inconsistent triangle
                         orientation.
flatten_slim           — Symmetric-Dirichlet SLIM, initialised from a harmonic map.
                         Falls back to Tutte, then trims degenerate faces if needed.
                         Returns (V_out, F_out, uv) — V/F may be trimmed.
compute_face_distortion — Per-face conformal and area distortion via Jacobian SVD.
"""

import logging
from typing import NamedTuple

import numpy as np
import igl
import open3d as o3d
import trimesh
import trimesh.repair
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import KDTree as _KDTree
from matplotlib.path import Path as _MplPath

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Triangle quality
# ---------------------------------------------------------------------------

_SLIVER_AR_THRESHOLD: float = 10.0


def _compute_face_aspect_ratios(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-face aspect ratio: longest edge / shortest edge (>= 1.0)."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e0 = np.linalg.norm(p1 - p0, axis=1)
    e1 = np.linalg.norm(p2 - p1, axis=1)
    e2 = np.linalg.norm(p0 - p2, axis=1)
    longest = np.maximum(np.maximum(e0, e1), e2)
    shortest = np.minimum(np.minimum(e0, e1), e2).clip(1e-15)
    return longest / shortest


# ---------------------------------------------------------------------------
# Mesh cleaning
# ---------------------------------------------------------------------------

def _boundary_edges(F: np.ndarray) -> np.ndarray:
    """Undirected boundary edges (edges of exactly one face), shape (K, 2), sorted rows."""
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).astype(np.int64), axis=1)
    edges, counts = np.unique(E, axis=0, return_counts=True)
    return edges[counts == 1]


def _odd_boundary_vertices(F: np.ndarray) -> np.ndarray:
    """Vertices incident to an odd number of boundary edges.

    Empty on an edge-manifold mesh (each vertex fan contributes two boundary
    edges or none); nonzero only where an edge has three or more faces.
    """
    B = _boundary_edges(F)
    if len(B) == 0:
        return np.empty(0, dtype=np.int64)
    deg = np.bincount(B.ravel())
    return np.flatnonzero(deg % 2 == 1)


def _find_boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Trace all boundary loops from the undirected boundary edges.

    Every boundary edge (edge of exactly one face) is used exactly once. The
    edges are walked without regard to face winding, so a winding seam
    reaching the boundary (BPA meshes are often non-orientable) does not
    break a loop. A boundary vertex shared by several loops (a boundary
    pinch: four or more boundary edges) is split there, so each returned loop
    is simple — no vertex repeats within a loop — and closed (its last vertex
    connects back to its first by a boundary edge).

    Returns a list of loops, each a list of vertex indices in traversal order.
    The loops are sorted longest-first.

    Raises ValueError when a vertex has an odd number of boundary edges
    (only possible with non-manifold edges): the boundary then has no
    decomposition into closed loops.
    """
    B = _boundary_edges(F)
    if len(B) == 0:
        return []
    odd = _odd_boundary_vertices(F)
    if len(odd):
        raise ValueError(
            f"Boundary tracing: {len(odd)} vertex(es) (e.g. {odd[:5].tolist()}) "
            "have an odd number of boundary edges — the mesh has non-manifold "
            "edges and its boundary is not a set of closed loops."
        )

    adj: dict[int, list[int]] = {}
    for u, v in B.tolist():
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    used: set[tuple[int, int]] = set()

    def _next_unused(cur: int) -> int | None:
        nbrs = adj[cur]
        while nbrs:
            nxt = nbrs.pop()
            edge = (cur, nxt) if cur < nxt else (nxt, cur)
            if edge not in used:
                used.add(edge)
                return nxt
        return None

    loops: list[list[int]] = []
    for start in sorted(adj):
        while True:
            # Walk unused edges until the walk returns to a vertex already on
            # it; the closed part is one simple loop, cut out of the walk.
            # Every vertex has even degree, so a walk can only stop at start.
            first = _next_unused(start)
            if first is None:
                break
            path: list[int] = [start]
            pos: dict[int, int] = {start: 0}
            nxt: int | None = first
            while True:
                if nxt in pos:
                    k = pos[nxt]
                    cycle = path[k:]
                    for v in cycle[1:]:
                        del pos[v]
                    del path[k + 1:]
                    loops.append(cycle)
                    if k == 0:
                        break
                else:
                    pos[nxt] = len(path)
                    path.append(nxt)
                nxt = _next_unused(path[-1])
                if nxt is None:
                    raise RuntimeError(
                        f"Boundary tracing dead-ended at vertex {path[-1]} on a "
                        "boundary with even vertex degrees — logic error."
                    )

    loops.sort(key=len, reverse=True)
    return loops


_HOLE_FILL_EDGE_FACTOR: float = 3.0
"""Insert Steiner points when hole diameter exceeds this multiple of the
median boundary edge length."""


_MAX_HOLE_FILL_AREA_MM2: float = 200.0
"""Maximum 2D polygon area (mm^2) of a boundary loop that will be filled,
measured on the loop's maximum-area projection plane (norm of its vector area). Loops larger than this are treated as
genuine missing surface (empty space) and left unfilled.

Reference scale: a typical forearm mesh covers roughly 20 000 mm^2. 200 mm^2 (~1 %)
is large enough to cover real topological defects produced by non-manifold-edge
removal and pinch repair but small enough to reject session-wide voids.

Tune by enabling the interactive viewer (precompute_forearm_slim_uv interactive=True)
and inspecting which loops are highlighted as 'rejected' on the Interior hole filling
step."""


_MIN_FACE_AREA_REL: float = 1e-6
"""A face is degenerate when its area is below this fraction of the median
face area of the mesh (hole filler: of the squared median boundary edge
length). Zero-area faces make the harmonic / SLIM solves return NaN."""


def _triangle_area2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Twice the signed area of 2D triangles (a, b, c); > 0 when CCW."""
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (
        b[..., 1] - a[..., 1]
    ) * (c[..., 0] - a[..., 0])


_EAR_CLIP_MAX_NODES: int = 200_000
"""Most ear choices the backtracking ear clipper may try for one hole loop before it raises."""


def _ear_clip(pts2d: np.ndarray, min_area2: float) -> list[list[int]]:
    """Triangulate a simple CCW polygon by ear clipping, without new vertices.

    An ear is accepted only when its doubled area exceeds *min_area2* and no
    other remaining polygon vertex lies inside or on it, so collinear runs of
    boundary vertices never produce zero-area triangles. Among the valid ears
    the best-shaped one (``4 * sqrt(3) * area / sum(edge^2)``, earliest vertex on a tie) is
    clipped first. When that choice leaves the remaining polygon without a valid ear, or with
    a degenerate last triangle (a collinear run left for the end), the clipper backtracks to
    the next-best ear (depth first), so a triangulation without degenerate triangles is found
    whenever one exists and the result is the greedy one whenever the greedy order succeeds.

    Raises ValueError when no triangulation without degenerate triangles exists, or when more
    than ``_EAR_CLIP_MAX_NODES`` ear choices were tried (self-intersecting projection).
    """
    nodes = [0]

    def ears(rem: np.ndarray) -> list[tuple[float, int]]:
        n = len(rem)
        found: list[tuple[float, int]] = []
        for k in range(n):
            a, b, c = pts2d[rem[k - 1]], pts2d[rem[k]], pts2d[rem[(k + 1) % n]]
            area2 = float(_triangle_area2(a, b, c))
            if area2 <= min_area2:
                continue
            others = pts2d[np.delete(rem, [(k - 1) % n, k, (k + 1) % n])]
            # Closed-triangle containment: on or left of all three edges.
            inside = (
                (_triangle_area2(a, b, others) >= 0.0)
                & (_triangle_area2(b, c, others) >= 0.0)
                & (_triangle_area2(c, a, others) >= 0.0)
            )
            if np.any(inside):
                continue
            sq = float(np.sum((b - a) ** 2) + np.sum((c - b) ** 2) + np.sum((a - c) ** 2))
            found.append((2.0 * np.sqrt(3.0) * area2 / sq, k))
        found.sort(key=lambda t: (-t[0], t[1]))
        return found

    def clip(rem: np.ndarray) -> list[list[int]] | None:
        if len(rem) == 3:
            a, b, c = (pts2d[i] for i in rem)
            if float(_triangle_area2(a, b, c)) <= min_area2:
                return None
            return [[int(i) for i in rem]]
        n = len(rem)
        for _, k in ears(rem):
            nodes[0] += 1
            if nodes[0] > _EAR_CLIP_MAX_NODES:
                raise ValueError(
                    f"Hole filling: more than {_EAR_CLIP_MAX_NODES} ear choices tried on a loop of "
                    f"{len(pts2d)} boundary vertices without finding a triangulation without degenerate "
                    "triangles — the loop projected to its maximum-area plane is self-intersecting or degenerate."
                )
            rest = clip(np.delete(rem, k))
            if rest is not None:
                return [[int(rem[k - 1]), int(rem[k]), int(rem[(k + 1) % n])]] + rest
        return None

    faces = clip(np.arange(len(pts2d)))
    if faces is None:
        raise ValueError(
            "Hole filling: no triangulation without degenerate triangles exists for the hole loop — "
            "the loop projected to its maximum-area plane is self-intersecting or degenerate."
        )
    return faces


def _loop_vector_area(pts3d: np.ndarray) -> np.ndarray:
    """Vector area ``0.5 * sum(c_i x c_{i+1})`` of a closed 3D loop (Newell normal).

    Its norm is the largest area the loop encloses on any projection plane.
    """
    centered = pts3d - pts3d.mean(axis=0)
    return 0.5 * np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)


def _loop_projection_frame(
    vector_area: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal in-plane axes ``(u1, u2)`` of a loop's maximum-area plane.

    The plane normal is the loop's vector area (Newell normal, see
    ``_loop_vector_area``), not the least-squares (SVD) plane normal.
    Projected onto a plane with unit normal ``n`` the loop encloses the signed
    area ``vector_area . n``, so the Newell plane is the projection that
    maximises the enclosed area — and the loop is counter-clockwise in the
    returned ``(u1, u2)`` frame by construction. For a near-planar loop both
    normals coincide; for a strongly non-planar (saddle-shaped) loop the SVD
    smallest-variance direction is ill-conditioned and its projection can fold
    the loop onto itself while the Newell projection stays simple.

    Raises ValueError on a zero vector area (no projection plane exists).
    """
    norm = float(np.linalg.norm(vector_area))
    if norm == 0.0:
        raise ValueError("Loop projection frame: the loop's vector area is zero.")
    normal = vector_area / norm
    # First in-plane axis: the coordinate axis least aligned with the normal.
    seed = np.zeros(3)
    seed[int(np.argmin(np.abs(normal)))] = 1.0
    u1 = np.cross(normal, seed)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(normal, u1)
    return u1, u2


def _polygon_self_intersections(
    pts2d: np.ndarray, min_area2: float,
) -> list[tuple[int, int]]:
    """Pairs ``(i, j)`` of non-adjacent edges of a closed 2D polygon that cross or touch.

    Edge ``i`` joins vertex ``i`` to ``i + 1``. Two edges cross when each
    straddles the other's supporting line; they touch when an endpoint of one
    lies on the other (doubled triangle area at or below *min_area2* and its
    projection inside the segment). An empty list means the polygon is simple.
    """
    n = len(pts2d)
    a = pts2d
    b = np.roll(pts2d, -1, axis=0)

    def _on_segment(p, s0, s1, area2):
        seg = s1 - s0
        t = np.sum((p - s0) * seg, axis=-1) / np.sum(seg * seg, axis=-1)
        return (np.abs(area2) <= min_area2) & (t >= 0.0) & (t <= 1.0)

    hits: list[tuple[int, int]] = []
    for i in range(n):
        # Non-adjacent edges j > i (edge i-1 and i+1 share a vertex with i).
        js = np.array([j for j in range(i + 2, n) if (j + 1) % n != i], dtype=np.int64)
        if len(js) == 0:
            continue
        ai, bi = a[i], b[i]
        c, d = a[js], b[js]
        o1 = _triangle_area2(ai, bi, c)
        o2 = _triangle_area2(ai, bi, d)
        o3 = _triangle_area2(c, d, ai)
        o4 = _triangle_area2(c, d, bi)
        cross = (o1 * o2 < 0.0) & (o3 * o4 < 0.0)
        touch = (
            _on_segment(c, ai, bi, o1) | _on_segment(d, ai, bi, o2)
            | _on_segment(ai, c, d, o3) | _on_segment(bi, c, d, o4)
        )
        hits.extend((i, int(j)) for j in js[cross | touch])
    return hits


def _insert_point(
    pts2d: np.ndarray, faces: list[list[int]], p_idx: int, min_area2: float,
) -> bool:
    """Split the triangle strictly containing ``pts2d[p_idx]`` into three.

    Returns False (point not inserted) when no triangle contains the point with
    all three sub-triangles above *min_area2* — i.e. it lies on an edge.
    """
    F = np.asarray(faces)
    p = pts2d[p_idx]
    a, b, c = pts2d[F[:, 0]], pts2d[F[:, 1]], pts2d[F[:, 2]]
    s0 = _triangle_area2(a, b, p)
    s1 = _triangle_area2(b, c, p)
    s2 = _triangle_area2(c, a, p)
    hit = np.flatnonzero((s0 > min_area2) & (s1 > min_area2) & (s2 > min_area2))
    if len(hit) == 0:
        return False
    i, j, k = faces[int(hit[0])]
    faces[int(hit[0])] = [i, j, p_idx]
    faces.append([j, k, p_idx])
    faces.append([k, i, p_idx])
    return True


def _lawson_flip(
    pts2d: np.ndarray,
    faces: list[list[int]],
    constrained: set[tuple[int, int]],
    min_area2: float,
) -> list[list[int]]:
    """Flip non-constrained edges until the CCW triangulation is Delaunay.

    An edge is flipped only when the opposite vertex lies strictly inside the
    circumcircle and both new triangles exceed *min_area2* (convex quad), so a
    flip never creates a degenerate triangle. Lawson's algorithm terminates;
    the pass cap only guards against a logic error.
    """
    max_passes = 4 * len(faces) ** 2 + 10
    for _ in range(max_passes):
        edge_owner: dict[tuple[int, int], int] = {}
        for fi, (i, j, k) in enumerate(faces):
            edge_owner[(i, j)] = fi
            edge_owner[(j, k)] = fi
            edge_owner[(k, i)] = fi
        flipped = False
        for (u, v), fi in edge_owner.items():
            if (min(u, v), max(u, v)) in constrained or (v, u) not in edge_owner:
                continue
            fj = edge_owner[(v, u)]
            w = next(t for t in faces[fi] if t != u and t != v)  # (u, v, w) CCW
            x = next(t for t in faces[fj] if t != u and t != v)  # (v, u, x) CCW
            pu, pv, pw, px = pts2d[u], pts2d[v], pts2d[w], pts2d[x]
            # In-circle test: det > 0 iff x is inside the circumcircle of (u, v, w).
            du, dv, dw = pu - px, pv - px, pw - px
            det = float(np.linalg.det(np.array([
                [du[0], du[1], du @ du],
                [dv[0], dv[1], dv @ dv],
                [dw[0], dw[1], dw @ dw],
            ])))
            if det <= min_area2 ** 2:
                continue
            if (
                float(_triangle_area2(pw, pu, px)) <= min_area2
                or float(_triangle_area2(px, pv, pw)) <= min_area2
            ):
                continue
            faces[fi] = [w, u, x]
            faces[fj] = [x, v, w]
            flipped = True
            break
        if not flipped:
            return faces
    raise RuntimeError(
        f"Hole filling: Lawson edge flipping did not converge in {max_passes} passes."
    )


class _HoleProjection(NamedTuple):
    """A hole loop projected onto its maximum-area plane (``_project_hole_loop``)."""

    centroid: np.ndarray          # (3,) loop vertex centroid
    u1: np.ndarray                # (3,) first in-plane axis
    u2: np.ndarray                # (3,) second in-plane axis
    pts2d: np.ndarray             # (N, 2) projected loop, counter-clockwise
    min_area2: float              # doubled-area floor of a non-degenerate triangle
    crossings: list[tuple[int, int]]  # self-intersecting edge pairs (empty: simple)
    desc: str                     # loop size / centroid / area, for error messages


def _project_hole_loop(V: np.ndarray, loop: list[int]) -> _HoleProjection:
    """Project a hole loop onto its maximum-area plane and test it for simplicity.

    Raises ValueError when the loop is collinear or encloses zero area on
    every plane — no non-degenerate triangulation exists then.
    """
    pts3d = V[loop]          # (N, 3)
    N = len(loop)
    centroid = pts3d.mean(axis=0)
    S = np.linalg.svd(pts3d - centroid, compute_uv=False)
    if S[1] <= 1e-9 * S[0]:
        raise ValueError(
            f"Hole filling: boundary loop of {N} vertices is collinear "
            f"(singular values {S[0]:.3g}, {S[1]:.3g}) — it cannot be filled "
            "with non-degenerate triangles."
        )

    median_edge_3d = float(np.median(
        np.linalg.norm(np.roll(pts3d, -1, axis=0) - pts3d, axis=1)
    ))
    vector_area = _loop_vector_area(pts3d)
    area = float(np.linalg.norm(vector_area))
    desc = (
        f"boundary loop of {N} vertices (centroid "
        f"{np.array2string(centroid, precision=2)} mm, projected area "
        f"{area:.3g} mm^2, median edge {median_edge_3d:.3g} mm, "
        f"non-planarity S3/S1 {S[2] / S[0]:.2f})"
    )
    if area <= _MIN_FACE_AREA_REL * median_edge_3d ** 2:
        raise ValueError(
            f"Hole filling: {desc} encloses zero area on every plane — it "
            "cannot be filled with non-degenerate triangles."
        )

    u1, u2 = _loop_projection_frame(vector_area)
    centered = pts3d - centroid
    pts2d = np.column_stack([centered @ u1, centered @ u2])  # (N, 2), CCW
    median_edge = float(np.median(
        np.linalg.norm(np.roll(pts2d, -1, axis=0) - pts2d, axis=1)
    ))
    min_area2 = 2.0 * _MIN_FACE_AREA_REL * median_edge ** 2
    crossings = _polygon_self_intersections(pts2d, min_area2)
    return _HoleProjection(centroid, u1, u2, pts2d, min_area2, crossings, desc)


def _fill_hole_delaunay(
    V: np.ndarray,
    loop: list[int],
    n_extra_verts: int = 0,
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Constrained-Delaunay fill of one hole loop with no degenerate triangles.

    Projects the loop onto its maximum-area plane (normal = the loop's vector
    area, ``_loop_projection_frame``), checks that the projected polygon is
    simple, and triangulates it by ear clipping, accepting only ears with nonzero area (so runs of
    collinear boundary vertices are handled). When the hole diameter exceeds
    ``_HOLE_FILL_EDGE_FACTOR`` times the median boundary edge length, interior
    Steiner points on a grid at the median spacing (kept at least half a
    spacing from the boundary) are inserted so filled triangles stay
    comparable in size to the surrounding mesh. Non-boundary edges are then
    Lawson-flipped to the constrained Delaunay triangulation. Every triangle
    has a projected area above ``_MIN_FACE_AREA_REL * median_edge^2``; its 3D
    area is at least its projected area.

    Parameters
    ----------
    V:
        Current vertex array (before new vertices from this pass are appended).
    loop:
        Ordered boundary vertex indices into V.
    n_extra_verts:
        Number of new vertices already accumulated in the current
        _fill_interior_holes pass (not yet appended to V).  Used to
        compute the correct new vertex IDs.

    Returns
    -------
    new_verts : list of (3,) float64 arrays — positions to append to V
    new_faces : list of [int, int, int] — faces using correct global vertex IDs

    Raises
    ------
    ValueError
        If the loop is collinear, encloses zero area, or its projection onto
        the maximum-area plane self-intersects, so no non-degenerate planar
        triangulation exists. The message names the loop size, centroid,
        projected area and non-planarity.
    """
    N = len(loop)
    proj = _project_hole_loop(V, loop)
    centroid_3d, u1, u2 = proj.centroid, proj.u1, proj.u2
    pts2d, min_area2 = proj.pts2d, proj.min_area2
    median_edge = float(np.median(
        np.linalg.norm(np.roll(pts2d, -1, axis=0) - pts2d, axis=1)
    ))

    if proj.crossings:
        raise ValueError(
            f"Hole filling: {proj.desc} is self-intersecting on its maximum-area "
            f"projection plane (crossing/touching edge pairs {proj.crossings[:5]}"
            f"{' ...' if len(proj.crossings) > 5 else ''}) — no planar "
            "triangulation without overlapping or degenerate triangles exists."
        )

    try:
        faces = _ear_clip(pts2d, min_area2)
    except ValueError as exc:
        raise ValueError(f"{exc} Loop: {proj.desc}.") from exc

    # ---- Optional interior Steiner points ----
    from scipy.spatial.distance import pdist as _pdist
    diameter = float(_pdist(pts2d).max())
    interior_2d = np.empty((0, 2), dtype=np.float64)
    if diameter > _HOLE_FILL_EDGE_FACTOR * median_edge:
        step = median_edge
        margin = step * 0.5
        xmin, ymin = pts2d.min(axis=0) + margin
        xmax, ymax = pts2d.max(axis=0) - margin
        xs = np.arange(float(xmin), float(xmax) + 1e-12, step)
        ys = np.arange(float(ymin), float(ymax) + 1e-12, step)
        if len(xs) > 0 and len(ys) > 0:
            grid = np.array([[x, y] for x in xs for y in ys], dtype=np.float64)
            grid = grid[_MplPath(pts2d).contains_points(grid)]
            # Distance from each grid point to its nearest boundary segment;
            # points closer than half a spacing would create slivers.
            a = pts2d[None, :, :]
            ab = np.roll(pts2d, -1, axis=0)[None, :, :] - a
            ap = grid[:, None, :] - a
            t = np.clip(np.sum(ap * ab, axis=2) / np.sum(ab * ab, axis=2), 0.0, 1.0)
            dist = np.linalg.norm(ap - t[..., None] * ab, axis=2).min(axis=1)
            interior_2d = grid[dist >= margin]

    pts2d_ext = np.vstack([pts2d, interior_2d])
    inserted: list[int] = []
    for k in range(len(interior_2d)):
        # A grid point lying exactly on an edge is not inserted: Steiner
        # points only refine triangle size, the fill is complete without them.
        if _insert_point(pts2d_ext, faces, N + k, min_area2):
            inserted.append(N + k)

    constrained = {(min(i, (i + 1) % N), max(i, (i + 1) % N)) for i in range(N)}
    faces = _lawson_flip(pts2d_ext, faces, constrained, min_area2)

    if inserted:
        logger.debug(
            "Hole (%d boundary verts): diameter=%.2f, median_edge=%.2f "
            "→ inserted %d Steiner point(s).",
            N, diameter, median_edge, len(inserted),
        )

    base_vid = V.shape[0] + n_extra_verts
    local_to_global = {i: int(loop[i]) for i in range(N)}
    for new_i, local in enumerate(inserted):
        local_to_global[local] = base_vid + new_i
    new_verts = [
        centroid_3d + pts2d_ext[local, 0] * u1 + pts2d_ext[local, 1] * u2
        for local in inserted
    ]
    new_faces = [[local_to_global[i] for i in f] for f in faces]
    return new_verts, new_faces


def _hole_polygon_area_mm2(V: np.ndarray, loop: list[int]) -> float:
    """Polygon area (mm^2) of a closed boundary loop on its maximum-area plane.

    The norm of the loop's vector area (``_loop_vector_area``) — exactly the
    shoelace area of the loop projected onto the plane ``_fill_hole_delaunay``
    triangulates on. 0.0 for a collinear loop.
    """
    return float(np.linalg.norm(_loop_vector_area(V[loop])))


def _hole_fold_faces(F: np.ndarray, loop: list[int]) -> np.ndarray:
    """Indices of faces folded into a hole: all three vertices on *loop*, one edge on it.

    Such a face overlaps its own hole: its apex is a vertex of the loop that
    is not adjacent to the face's loop edge (a sliver bridging the hole) or it
    has two loop edges (a flap sticking into it). It makes the loop
    self-intersecting on every projection plane; removing it turns the hole
    into simple loops (split at the apex, a boundary pinch vertex).
    """
    on_loop = np.isin(F, loop).all(axis=1)
    n = len(loop)
    loop_edges = {
        (min(loop[i], loop[(i + 1) % n]), max(loop[i], loop[(i + 1) % n]))
        for i in range(n)
    }
    fold = [
        fi for fi in np.flatnonzero(on_loop)
        if any(
            (min(int(a), int(b)), max(int(a), int(b))) in loop_edges
            for a, b in ((F[fi, 0], F[fi, 1]), (F[fi, 1], F[fi, 2]), (F[fi, 2], F[fi, 0]))
        )
    ]
    return np.asarray(fold, dtype=np.int64)


def _remove_faces_compact(
    V: np.ndarray,
    F: np.ndarray,
    face_ids: set[int],
    vertex_keys: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, set[tuple[int, ...]]]:
    """Remove faces, drop vertices left unreferenced, and reindex.

    *vertex_keys* (tuples of vertex ids) are remapped to the new ids. Raises
    ValueError when the removal disconnects the mesh or orphans a vertex a key
    refers to.
    """
    F = np.delete(F, sorted(face_ids), axis=0)
    used = np.unique(F)
    remap = np.full(V.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V = V[used]
    F = remap[F].astype(np.int32)
    keys: set[tuple[int, ...]] = set()
    for key in vertex_keys:
        new = tuple(sorted(int(remap[v]) for v in key))
        if min(new) < 0:
            raise ValueError(
                "Removing folded faces orphaned a vertex of a rejected hole loop."
            )
        keys.add(new)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    adj = coo_matrix(
        (np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V), len(V)),
    )
    n_comp, _ = connected_components(adj, directed=False)
    if n_comp != 1:
        raise ValueError(
            f"Removing {len(face_ids)} folded face(s) split the mesh into "
            f"{n_comp} connected components."
        )
    return V, F, keys


def _degenerate_face_mask(
    V: np.ndarray, F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(mask, areas, min_area)`` of the degenerate-face test.

    A face is degenerate when its area is at or below ``_MIN_FACE_AREA_REL``
    times the median face area. This is the single definition used both by the
    removal step and by the post-fill check in ``_fill_interior_holes``.
    """
    areas = 0.5 * np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1,
    )
    min_area = _MIN_FACE_AREA_REL * float(np.median(areas))
    return areas <= min_area, areas, min_area


def _assert_single_manifold_closed(
    F: np.ndarray, n_loops_expected: int, session_id: str,
) -> None:
    """Raise unless ``F`` is one connected manifold whose boundary is closed loops.

    Same requirements the later stages impose: no edge shared by more than two
    faces, no vertex with an odd number of boundary edges, one connected
    component, and the boundary loop count unchanged by the removal.
    """
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if int(counts.max()) > 2:
        raise ValueError(
            f"{session_id}: after degenerate-face removal {int((counts > 2).sum())} "
            "edge(s) are shared by more than two faces (non-manifold)."
        )
    odd = _odd_boundary_vertices(F)
    if len(odd):
        raise ValueError(
            f"{session_id}: after degenerate-face removal {len(odd)} vertex(es) have an "
            "odd number of boundary edges; the boundary is not a set of closed loops."
        )
    n_vert = int(F.max()) + 1
    adj = coo_matrix(
        (np.ones(len(F) * 3), (F.ravel(), np.roll(F, -1, axis=1).ravel())),
        shape=(n_vert, n_vert),
    )
    n_comp, _ = connected_components(adj, directed=False)
    if n_comp != 1:
        raise ValueError(
            f"{session_id}: degenerate-face removal split the mesh into {n_comp} "
            "connected components."
        )
    n_loops = len(_find_boundary_loops(F))
    if n_loops != n_loops_expected:
        raise ValueError(
            f"{session_id}: degenerate-face removal changed the number of boundary "
            f"loops from {n_loops_expected} to {n_loops}."
        )


def _remove_degenerate_faces(
    V: np.ndarray,
    F: np.ndarray,
    *,
    max_degenerate_faces_removed: int,
    session_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove faces failing the degenerate-face test, at most a configured number.

    The test is ``_degenerate_face_mask`` (area <= ``_MIN_FACE_AREA_REL`` x
    median face area), the one the post-fill check applies, so the check passes
    for every face removed here. Faces are dropped together with the vertices
    they leave unreferenced. The removed face indices, areas and centroids are
    logged with the session id. More degenerate faces than
    ``max_degenerate_faces_removed`` raises ``ValueError``. After a removal the
    mesh must still be one connected manifold with closed boundary loops and
    an unchanged boundary-loop count, else ``ValueError``. A mesh without
    degenerate faces is returned as the same arrays.
    """
    if (isinstance(max_degenerate_faces_removed, bool)
            or not isinstance(max_degenerate_faces_removed, int)
            or max_degenerate_faces_removed < 0):
        raise ValueError(
            "max_degenerate_faces_removed must be an int >= 0, got "
            f"{max_degenerate_faces_removed!r}."
        )
    mask, areas, min_area = _degenerate_face_mask(V, F)
    n_deg = int(np.count_nonzero(mask))
    if n_deg == 0:
        return V, F
    ids = np.flatnonzero(mask)
    if n_deg > max_degenerate_faces_removed:
        raise ValueError(
            f"{session_id}: {n_deg} of {len(F)} face(s) are degenerate (area <= "
            f"{min_area:.3g} mm^2 = {_MIN_FACE_AREA_REL:g} x median face area), more than "
            f"max_degenerate_faces_removed={max_degenerate_faces_removed}; SLIM would "
            "return NaN on this mesh."
        )
    n_loops_before = len(_find_boundary_loops(F))
    centroids = V[F[ids]].mean(axis=1)
    F_keep = F[~mask]
    used = np.unique(F_keep)
    remap = np.full(V.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V_new = V[used]
    F_new = remap[F_keep].astype(F.dtype)
    _assert_single_manifold_closed(F_new, n_loops_before, session_id)
    logger.warning(
        "%s: removed %d degenerate face(s) of %d (limit %d; area <= %.3g mm^2): "
        "face indices %s, areas %s mm^2, centroids %s; dropped %d unreferenced vertex(es).",
        session_id, n_deg, len(F), max_degenerate_faces_removed, min_area,
        ids.tolist(), areas[ids].tolist(), np.round(centroids, 3).tolist(),
        V.shape[0] - V_new.shape[0],
    )
    return V_new, F_new


def _fill_interior_holes(
    V: np.ndarray,
    F: np.ndarray,
    max_passes: int = 5,
    *,
    max_degenerate_faces_removed: int,
    session_id: str,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Fill non-largest boundary loops with non-degenerate triangulations.

    Interior holes left by ``remove_non_manifold_edges()`` break the
    single-boundary disk topology required by harmonic/Tutte parameterisation.
    This function closes each inner hole with ``_fill_hole_delaunay``
    (ear clipping + optional Steiner points + constrained Delaunay flips on
    the loop's maximum-area projection plane).  Winding is fixed afterwards.

    Loops whose projected polygon area exceeds ``_MAX_HOLE_FILL_AREA_MM2`` are
    treated as genuine missing surface (empty space) and skipped — their
    boundary vertex positions are returned in ``rejected_loops`` so callers
    can highlight them in diagnostics overlays.

    A loop that self-intersects on its projection plane is a hole that wraps
    around faces folded into it (``_hole_fold_faces``: a sliver bridging the
    hole or a flap sticking into it). Those faces are removed and the
    boundary re-traced before anything is filled in that pass; the hole then
    splits at the folded face's apex into simple loops, which later passes
    fill.

    Iterates up to ``max_passes`` because filling can occasionally create
    new small boundary anomalies that require an additional pass.

    Returns ``(V, F, rejected_loops)`` — V may have new vertices appended and,
    when folded faces were removed, unreferenced vertices dropped (indices
    change); ``rejected_loops`` is a list of (N, 3) float64 arrays of
    skipped-loop vertex positions.

    Before the final check, up to ``max_degenerate_faces_removed`` degenerate
    faces are removed and logged (``_remove_degenerate_faces``); more raise.

    Raises ValueError if a hole loop cannot be filled without degenerate
    triangles (including a self-intersecting loop with no folded face), if
    fillable holes remain after ``max_passes``, or if any face of the result
    has an area at or below ``_MIN_FACE_AREA_REL`` times the median face area.
    """
    total_holes = 0
    total_tris = 0
    rejected_loops: list[np.ndarray] = []
    rejected_keys: set[tuple[int, ...]] = set()

    total_peeled = 0
    for _pass in range(max_passes):
        loops = _find_boundary_loops(F)
        if len(loops) <= 1:
            break

        inner_loops = loops[1:]
        fillable: list[tuple[list[int], float]] = []
        n_rejected_this_pass = 0
        peel: set[int] = set()

        for loop in inner_loops:
            area = _hole_polygon_area_mm2(V, loop)
            if area > _MAX_HOLE_FILL_AREA_MM2:
                key = tuple(sorted(int(v) for v in loop))
                if key not in rejected_keys:
                    rejected_keys.add(key)
                    rejected_loops.append(V[loop].copy())
                    logger.warning(
                        "Interior hole skipped: %d boundary vertices, "
                        "projected area %.1f mm^2 exceeds threshold %.1f mm^2 "
                        "— treating as empty space, not filling.",
                        len(loop), area, _MAX_HOLE_FILL_AREA_MM2,
                    )
                n_rejected_this_pass += 1
                continue

            proj = _project_hole_loop(V, loop)
            if proj.crossings:
                fold = _hole_fold_faces(F, loop)
                if len(fold) == 0:
                    raise ValueError(
                        f"Hole filling: {proj.desc} is self-intersecting on its "
                        "maximum-area projection plane (crossing/touching edge "
                        f"pairs {proj.crossings[:5]}) and no face folds into it "
                        "(no face with all three vertices on the loop and an "
                        "edge on it) — no planar triangulation exists."
                    )
                peel.update(int(f) for f in fold)
                logger.warning(
                    "Interior hole %s is self-intersecting on its projection "
                    "plane: removing %d face(s) folded into it, then re-tracing.",
                    proj.desc, len(fold),
                )
                continue
            fillable.append((loop, area))

        if peel:
            # Re-trace before filling anything: removing the folded faces
            # reshapes this pass's loops (typically splitting the hole at a
            # boundary pinch vertex into simple loops).
            V, F, rejected_keys = _remove_faces_compact(V, F, peel, rejected_keys)
            total_peeled += len(peel)
            continue

        new_verts: list[np.ndarray] = []
        new_faces: list[list[int]] = []
        for loop, area in fillable:
            lv, lf = _fill_hole_delaunay(V, loop, n_extra_verts=len(new_verts))
            new_verts.extend(lv)
            new_faces.extend(lf)
            logger.debug(
                "Hole (%d verts, area %.1f mm^2) filled: %d new vertex(es), "
                "%d new triangle(s).",
                len(loop), area, len(lv), len(lf),
            )

        if not new_faces:
            # No fillable loops left this pass — done, even if some were rejected.
            break

        if new_verts:
            V = np.vstack([V, np.array(new_verts, dtype=np.float64)])
        F = np.vstack([F, np.array(new_faces, dtype=np.int32)])
        total_holes += len(inner_loops) - n_rejected_this_pass
        total_tris += len(new_faces)

        tmp = trimesh.Trimesh(vertices=V, faces=F, process=False)
        trimesh.repair.fix_winding(tmp)
        V = np.asarray(tmp.vertices, dtype=np.float64)
        F = np.asarray(tmp.faces, dtype=np.int32)
    else:
        remaining = [
            loop for loop in _find_boundary_loops(F)[1:]
            if _hole_polygon_area_mm2(V, loop) <= _MAX_HOLE_FILL_AREA_MM2
        ]
        if remaining:
            raise ValueError(
                f"Interior hole filling left {len(remaining)} fillable hole(s) "
                f"(sizes {[len(l) for l in remaining]}) open after {max_passes} "
                "passes."
            )

    if total_holes > 0 or rejected_loops:
        logger.info(
            "Filled %d interior hole(s) with %d total triangle(s); "
            "rejected %d oversize loop(s); removed %d folded face(s).",
            total_holes, total_tris, len(rejected_loops), total_peeled,
        )

    # Fail here rather than as NaN inside the harmonic / SLIM solve.
    if F.shape[0] == 0:
        raise ValueError("Interior hole filling received a mesh with no faces.")
    V, F = _remove_degenerate_faces(
        V, F,
        max_degenerate_faces_removed=max_degenerate_faces_removed,
        session_id=session_id,
    )
    mask, _areas, min_area = _degenerate_face_mask(V, F)
    n_degenerate = int(np.count_nonzero(mask))
    if n_degenerate:
        raise ValueError(
            f"{n_degenerate} of {len(F)} face(s) are degenerate after interior "
            f"hole filling (area <= {min_area:.3g} mm^2 = {_MIN_FACE_AREA_REL:g} x "
            "median face area); SLIM would return NaN on this mesh."
        )

    return V, F, rejected_loops


_BOUNDARY_GAP_PROXIMITY_MM: float = 5.0
_BOUNDARY_GAP_MAX_CLOSE_RATIO: float = 0.25
"""Upper bound on the fraction of a secondary loop's vertices that may be close
to the main boundary for the loop to be classified as a junction gap.

A genuine junction gap's secondary loop consists mostly of the appendage perimeter
(which is far from the main boundary), with only a few gap-edge vertices nearby
(typically < 15% of the loop).  A small interior-hole artifact near the boundary
will have a much higher close ratio (> 50%).  Loops exceeding this threshold are
treated as interior holes and left for ``_fill_interior_holes``."""


def _stitch_boundary_gaps(
    V: np.ndarray,
    F: np.ndarray,
    proximity_mm: float = _BOUNDARY_GAP_PROXIMITY_MM,
    max_passes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld secondary boundary loops that are junction gaps into the main boundary.

    Secondary loops whose vertices lie close to the main boundary are caused by
    narrow gaps at appendage junctions (e.g. thumb–forearm).  Filling these as
    interior holes encloses the appendage, bypassing it in the boundary loop and
    producing extreme conformal distortion.  Welding collapses the gap vertices
    onto their nearest main-boundary counterparts, merging the two loops into one
    and preserving the appendage as part of the outer boundary.

    A secondary loop is classified as a junction gap when at least 2 of its
    vertices are within ``proximity_mm`` of the main boundary AND the fraction of
    close vertices does not exceed ``_BOUNDARY_GAP_MAX_CLOSE_RATIO``.  The ratio
    guard prevents welding small interior-hole artifacts that lie entirely near the
    boundary (high close ratio) — those are left for ``_fill_interior_holes``.

    Parameters
    ----------
    V:
        Vertex positions, shape (N, 3), float64 (mm).
    F:
        Face indices, shape (M, 3), int32.
    proximity_mm:
        Distance threshold for classifying a secondary loop as a gap.
    max_passes:
        Maximum number of weld–repair iterations.

    Returns
    -------
    (V, F) — unchanged if no gap loops are found; otherwise the welded mesh
    after degenerate-face removal, winding fix, and largest-component selection.
    """
    F = F.copy()

    for pass_idx in range(max_passes):
        loops = _find_boundary_loops(F)
        if len(loops) <= 1:
            break

        main_loop = loops[0]
        secondary_loops = loops[1:]

        print(
            f"[stitch] pass {pass_idx}: main loop={len(main_loop)} verts, "
            f"{len(secondary_loops)} secondary loop(s)."
        )
        logger.info(
            "_stitch_boundary_gaps pass %d: main loop=%d verts, %d secondary loop(s).",
            pass_idx,
            len(main_loop),
            len(secondary_loops),
        )

        main_positions = V[main_loop]
        tree = _KDTree(main_positions)

        welded_any = False

        for loop_idx, sec_loop in enumerate(secondary_loops):
            sec_positions = V[sec_loop]
            dists, nearest_idx = tree.query(sec_positions)

            close_mask = dists < proximity_mm
            n_close = int(close_mask.sum())
            close_ratio = n_close / len(sec_loop)

            if n_close < 2 or close_ratio > _BOUNDARY_GAP_MAX_CLOSE_RATIO:
                print(
                    f"[stitch]   loop {loop_idx}: size={len(sec_loop)}, "
                    f"n_close={n_close} (ratio={close_ratio:.2f}) → SKIP"
                )
                logger.info(
                    "  secondary loop %d: size=%d, n_close=%d (ratio=%.2f) → skip"
                    " (n_close<2 or ratio>%.2f, treating as interior hole).",
                    loop_idx,
                    len(sec_loop),
                    n_close,
                    close_ratio,
                    _BOUNDARY_GAP_MAX_CLOSE_RATIO,
                )
                continue

            print(
                f"[stitch]   loop {loop_idx}: size={len(sec_loop)}, "
                f"n_close={n_close} (ratio={close_ratio:.2f}), "
                f"min_dist={float(dists[close_mask].min()):.2f} mm → WELD"
            )
            logger.info(
                "  secondary loop %d: size=%d, n_close=%d (ratio=%.2f), min_dist=%.2f mm"
                " → welding as junction gap.",
                loop_idx,
                len(sec_loop),
                n_close,
                close_ratio,
                float(dists[close_mask].min()),
            )

            welded_any = True
            for i, v_sec in enumerate(sec_loop):
                if close_mask[i]:
                    v_main = main_loop[nearest_idx[i]]
                    F[F == v_sec] = v_main

        if not welded_any:
            break

        non_degenerate = np.array(
            [len(np.unique(face)) == 3 for face in F],
            dtype=bool,
        )
        n_degen = int((~non_degenerate).sum())
        if n_degen:
            logger.info(
                "_stitch_boundary_gaps pass %d: removed %d degenerate face(s) after welding.",
                pass_idx,
                n_degen,
            )
        F = F[non_degenerate]

        if F.shape[0] == 0:
            raise ValueError(
                "_stitch_boundary_gaps: all faces became degenerate after welding — "
                "the proximity threshold may be too large for this mesh."
            )

        tmp = trimesh.Trimesh(vertices=V, faces=F, process=False)
        trimesh.repair.fix_winding(tmp)
        F = np.asarray(tmp.faces, dtype=np.int32)

        components = trimesh.Trimesh(vertices=V, faces=F, process=False).split(
            only_watertight=False
        )
        if components:
            lc = max(components, key=lambda m: len(m.faces))
            used = np.unique(lc.faces)
            remap = np.full(V.shape[0], -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            V = V[used]
            F = remap[np.asarray(lc.faces, dtype=np.int32)]

    return V, F


def _remove_sliver_faces(
    V: np.ndarray,
    F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove faces with aspect ratio exceeding ``_SLIVER_AR_THRESHOLD``.

    BPA mesh reconstruction occasionally produces elongated sliver triangles
    at mesh boundaries where point density drops.  These degrade SLIM
    convergence and create distortion hotspots.

    After removal, takes the largest connected component and removes orphan
    vertices.  Does **not** fill holes — the caller should call
    ``_fill_interior_holes()`` afterwards.

    Returns ``(V, F)`` unchanged if no slivers exist.
    """
    ar = _compute_face_aspect_ratios(V, F)
    sliver_mask = ar > _SLIVER_AR_THRESHOLD
    n_slivers = int(sliver_mask.sum())

    if n_slivers == 0:
        return V, F

    logger.info(
        "Removing %d sliver face(s) with aspect ratio > %.1f "
        "(max AR: %.2f).",
        n_slivers, _SLIVER_AR_THRESHOLD, float(ar[sliver_mask].max()),
    )

    F = F[~sliver_mask]

    if F.shape[0] == 0:
        raise ValueError(
            "Zero faces remain after sliver removal — the entire mesh "
            "consists of degenerate triangles."
        )

    used = np.unique(F)
    remap = np.full(V.shape[0], -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    V, F = V[used], remap[F]

    components = trimesh.Trimesh(vertices=V, faces=F, process=False).split(
        only_watertight=False
    )
    if components:
        lc = max(components, key=lambda m: len(m.vertices))
        V = np.asarray(lc.vertices, dtype=np.float64)
        F = np.asarray(lc.faces, dtype=np.int32)

    return V, F


def _record_clean_step(
    diagnostics: dict | None,
    label: str,
    V: np.ndarray,
    F: np.ndarray,
    info: str = "",
    overlay_points: dict[str, np.ndarray] | None = None,
) -> None:
    """Append a (V, F, label, info, overlay_points) snapshot to diagnostics["clean_steps"].

    ``overlay_points`` is an optional dict of ``{label: (N, 3) array}`` matching
    ``SlimStep.overlay_points`` — used to highlight features like rejected
    interior-hole loops in the interactive viewer.
    """
    if diagnostics is None:
        return
    odd = _odd_boundary_vertices(F)
    # Steps before non-manifold removal can have edges with 3+ faces; their
    # boundary does not decompose into loops (``_find_boundary_loops`` raises).
    loop_sizes = [] if len(odd) else [len(l) for l in _find_boundary_loops(F)]
    if len(odd):
        loop_info = (
            f"boundary loops not traced: {len(odd)} vertex(es) with an odd "
            "number of boundary edges (non-manifold edges)"
        )
    elif loop_sizes:
        loop_info = (
            f"{len(loop_sizes)} boundary loop(s) "
            f"(main={loop_sizes[0]}, others={loop_sizes[1:]})"
        )
    else:
        loop_info = "0 boundary loops (closed surface)"
    full_info = f"{V.shape[0]} verts, {F.shape[0]} faces; {loop_info}"
    if info:
        full_info = f"{info}; {full_info}"
    diagnostics.setdefault("clean_steps", []).append(
        (V.copy(), F.copy(), label, full_info, overlay_points)
    )


def clean_mesh(
    mesh: trimesh.Trimesh,
    diagnostics: dict | None = None,
    clean_steps: dict | None = None,
    *,
    max_degenerate_faces_removed: int,
    session_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the largest connected component, fix winding, drop orphan vertices.

    Parameters
    ----------
    mesh:
        Input trimesh (may have multiple components, flipped faces, or
        unreferenced vertices).
    diagnostics:
        When provided, intermediate ``(V, F, label, info)`` tuples are appended
        to ``diagnostics["clean_steps"]`` at each sub-step boundary.  Used by
        the interactive step-by-step viewer.  When ``None`` no snapshots are
        captured and behaviour is unchanged.
    clean_steps:
        Optional dict of boolean toggles for individual cleaning steps.
        Recognised keys (all default to ``True``):
        ``remove_non_manifold``, ``repair_pinch_vertices``,
        ``remove_slivers``, ``stitch_boundary_gaps``, ``fill_interior_holes``.
        Steps 1-3 (largest component, fix winding, remove orphans) always run.
    max_degenerate_faces_removed:
        Required. Most degenerate faces (area <= ``_MIN_FACE_AREA_REL`` x median
        face area) the interior-hole-filling step may remove and log before its
        degenerate-face check; more raise ``ValueError``. 0 removes none.
    session_id:
        Required. Names the session in the removal log and in errors.

    Returns
    -------
    V : np.ndarray
        Vertex positions, shape (N, 3), float64.
    F : np.ndarray
        Face indices (into V), shape (M, 3), int64.

    Raises
    ------
    ValueError
        If the mesh has zero faces after cleaning (completely degenerate
        input or wrong PLY file).
    """
    _steps = clean_steps or {}
    do_non_manifold = _steps.get("remove_non_manifold", True)
    do_pinch = _steps.get("repair_pinch_vertices", True)
    do_slivers = _steps.get("remove_slivers", True)
    do_stitch = _steps.get("stitch_boundary_gaps", True)
    do_fill = _steps.get("fill_interior_holes", True)
    # Split into connected components; keep the one with the most vertices.
    components = mesh.split(only_watertight=False)
    if len(components) == 0:
        raise ValueError(
            "mesh.split() returned no components — the mesh is empty or "
            "entirely degenerate."
        )

    largest = max(components, key=lambda m: len(m.vertices))

    # Fix face winding for consistent outward normals.
    trimesh.repair.fix_winding(largest)

    V_step = np.asarray(largest.vertices, dtype=np.float64)
    F_step = np.asarray(largest.faces, dtype=np.int32)
    _record_clean_step(
        diagnostics, "Largest component + winding fix",
        V_step, F_step,
        info=f"kept {len(components)}→1 component",
    )

    # Remove vertices that are not referenced by any face.
    largest.remove_unreferenced_vertices()

    _record_clean_step(
        diagnostics, "Orphan vertices removed",
        np.asarray(largest.vertices, dtype=np.float64),
        np.asarray(largest.faces, dtype=np.int32),
    )

    # libigl LSCM/harmonic/ARAP require a strictly manifold mesh.
    # BPA output frequently has non-manifold edges; clean via Open3D.
    if do_non_manifold:
        o3d_mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(largest.vertices),
            triangles=o3d.utility.Vector3iVector(largest.faces),
        )
        o3d_mesh.remove_duplicated_vertices()
        o3d_mesh.remove_duplicated_triangles()
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_non_manifold_edges()

        V = np.asarray(o3d_mesh.vertices, dtype=np.float64)
        F = np.asarray(o3d_mesh.triangles, dtype=np.int32)

        if F.shape[0] == 0:
            raise ValueError(
                "Zero faces remain after cleaning the mesh. "
                "Check that PLY_PATH points to a segmented forearm cloud, "
                "not a raw scan or an empty file."
            )

        _record_clean_step(
            diagnostics, "Non-manifold edges removed (open3d)",
            V, F,
        )
    else:
        V = np.asarray(largest.vertices, dtype=np.float64)
        F = np.asarray(largest.faces, dtype=np.int32)
        _record_clean_step(
            diagnostics, "Non-manifold edges removed (open3d)",
            V, F, info="SKIPPED (disabled)",
        )

    # libigl LSCM fails on "pinch" boundary vertices — vertices that appear as
    # source in 2+ entries of igl.boundary_facets.  These arise from inconsistent
    # face winding near BPA seam edges.  Remove faces around pinch vertices and
    # re-take the largest connected component.  Small holes that remain are OK
    # for LSCM (it does not require single-loop boundary topology).
    if do_pinch:
        import igl as _igl
        pinch_passes = 0
        pinch_removed_faces = 0
        for _ in range(10):
            BF_pre, _, _ = _igl.boundary_facets(F.astype(np.int64))
            source_counts: dict = {}
            for _e in BF_pre:
                _u = int(_e[0])
                source_counts[_u] = source_counts.get(_u, 0) + 1
            pinch = np.array([u for u, c in source_counts.items() if c > 1], dtype=np.int32)
            if len(pinch) == 0:
                break
            bad_mask = np.any(np.isin(F, pinch), axis=1)
            pinch_removed_faces += int(bad_mask.sum())
            F = F[~bad_mask]
            if F.shape[0] == 0:
                raise ValueError("Mesh became empty during pinch-vertex repair.")
            used = np.unique(F)
            remap = np.full(V.shape[0], -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            V, F = V[used], remap[F]
            components = trimesh.Trimesh(vertices=V, faces=F, process=False).split(
                only_watertight=False
            )
            if components:
                lc = max(components, key=lambda m: len(m.vertices))
                V = np.asarray(lc.vertices, dtype=np.float64)
                F = np.asarray(lc.faces, dtype=np.int32)
            pinch_passes += 1

        _record_clean_step(
            diagnostics, "Pinch-vertex repair",
            V, F,
            info=f"{pinch_passes} pass(es), removed {pinch_removed_faces} face(s)",
        )
    else:
        _record_clean_step(
            diagnostics, "Pinch-vertex repair",
            V, F, info="SKIPPED (disabled)",
        )

    # BPA reconstruction can produce elongated sliver triangles at mesh
    # edges.  Remove them before hole filling so the Delaunay filler can
    # patch the resulting gaps with well-conditioned triangles.
    if do_slivers:
        n_faces_before = F.shape[0]
        V, F = _remove_sliver_faces(V, F)
        _record_clean_step(
            diagnostics, "Sliver-face removal (AR > 10)",
            V, F,
            info=f"removed {n_faces_before - F.shape[0]} sliver face(s)",
        )
    else:
        _record_clean_step(
            diagnostics, "Sliver-face removal (AR > 10)",
            V, F, info="SKIPPED (disabled)",
        )

    # Narrow gaps at appendage junctions (e.g. thumb–forearm) appear as
    # secondary boundary loops whose vertices are close to the main boundary.
    # Weld those gap vertices onto the main boundary before hole filling so
    # the appendage perimeter remains part of the outer boundary loop rather
    # than being enclosed by a hole-fill patch.
    if do_stitch:
        loops_before = _find_boundary_loops(F)
        V, F = _stitch_boundary_gaps(V, F)
        loops_after = _find_boundary_loops(F)
        n_welded = max(0, (len(loops_before) - len(loops_after)))
        _record_clean_step(
            diagnostics, "Boundary-gap stitching",
            V, F,
            info=(
                f"loops {len(loops_before)}→{len(loops_after)} "
                f"({n_welded} secondary loop(s) welded)"
            ),
        )
    else:
        _record_clean_step(
            diagnostics, "Boundary-gap stitching",
            V, F, info="SKIPPED (disabled)",
        )

    # Non-manifold removal, pinch repair, and sliver removal can all leave
    # interior holes that break the single-boundary disk topology required
    # for harmonic/Tutte UV initialisation.  Fill them as the last step.
    if do_fill:
        loops_pre_fill = _find_boundary_loops(F)
        n_faces_before_fill = F.shape[0]
        n_loops_before_fill = len(loops_pre_fill)
        V, F, rejected_loops = _fill_interior_holes(
            V, F,
            max_degenerate_faces_removed=max_degenerate_faces_removed,
            session_id=session_id,
        )
        overlay = None
        if rejected_loops:
            overlay = {"rejected_hole": np.vstack(rejected_loops)}
        n_filled = max(0, n_loops_before_fill - 1 - len(rejected_loops))
        _record_clean_step(
            diagnostics, "Interior hole filling",
            V, F,
            info=(
                f"filled {n_filled} interior hole(s), "
                f"rejected {len(rejected_loops)} oversize loop(s), "
                f"added {F.shape[0] - n_faces_before_fill} face(s)"
            ),
            overlay_points=overlay,
        )
    else:
        _record_clean_step(
            diagnostics, "Interior hole filling",
            V, F, info="SKIPPED (disabled)",
        )

    return V, F


# ---------------------------------------------------------------------------
# Boundary helpers
# ---------------------------------------------------------------------------

def boundary_loop(F: np.ndarray) -> np.ndarray:
    """Return the ordered boundary vertex indices for the mesh."""
    b = igl.boundary_loop(F)
    if b is None or len(b) == 0:
        raise RuntimeError(
            "No boundary loop found — the mesh appears to be a closed surface. "
            "Forearm meshes must have an open boundary for flattening."
        )
    return b


def canonicalise_uv(
    uv: np.ndarray,
    center_vid: int,
    boundary_vid: int,
) -> np.ndarray:
    # Rigid 2D similarity: translate uv[center_vid] -> origin, rotate so
    # uv[boundary_vid] lies on +x. Preserves scale and orientation, so it
    # cannot create or remove distortion — it only re-frames the layout.
    # The scale (and any per-method distortion) is left untouched.
    out = uv - uv[center_vid]
    anchor = out[boundary_vid]
    r = float(np.hypot(anchor[0], anchor[1]))
    if r < 1e-12:
        raise ValueError(
            f"Cannot canonicalise UV: boundary anchor vid={boundary_vid} "
            f"coincides with centre vid={center_vid} after translation."
        )
    cos_t, sin_t = anchor[0] / r, anchor[1] / r
    # Rotate by -theta so that the anchor lands on +x.
    R = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float64)
    return out @ R.T


# ---------------------------------------------------------------------------
# SLIM helpers
# ---------------------------------------------------------------------------

def _has_flipped_triangles(uv: np.ndarray, F: np.ndarray) -> bool:
    # Triangles agree on orientation iff all signed areas share one sign.
    p0, p1, p2 = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    return bool(np.any(cross > 0) and np.any(cross < 0))


def _identify_flipped_triangles(uv: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Return (M,) bool array — True for faces whose signed area disagrees with
    the mesh majority.

    A consistently-wound mesh has all signed areas of one sign; the minority
    sign marks the flipped subset. Returns all-False when every triangle agrees
    (nothing to highlight) or when the mesh is empty.
    """
    if len(F) == 0:
        return np.zeros(0, dtype=bool)
    p0, p1, p2 = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    n_pos = int(np.sum(cross > 0))
    n_neg = int(np.sum(cross < 0))
    if n_pos == 0 or n_neg == 0:
        return np.zeros(len(F), dtype=bool)
    return (cross < 0) if n_pos >= n_neg else (cross > 0)


def _tutte_uniform_map(
    F: np.ndarray,
    n_vertices: int,
    boundary: np.ndarray,
    boundary_uv: np.ndarray,
) -> np.ndarray:
    """Tutte (1963) uniform-weight Laplacian with a convex boundary.

    Provably bijective when the boundary maps homeomorphically to a convex
    polygon (unit circle here).  Used as a fallback init for SLIM when the
    cotangent-harmonic init produces flipped triangles.
    """
    e_all = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges = np.unique(np.sort(e_all, axis=1), axis=0)
    a = edges[:, 0]
    b = edges[:, 1]
    n_e = len(edges)
    rows = np.concatenate([a, b, a, b])
    cols = np.concatenate([b, a, a, b])
    vals = np.concatenate([-np.ones(n_e), -np.ones(n_e), np.ones(n_e), np.ones(n_e)])
    L = coo_matrix((vals, (rows, cols)), shape=(n_vertices, n_vertices)).tolil()

    boundary = np.asarray(boundary, dtype=np.int64)
    for bi in boundary:
        L.rows[int(bi)] = [int(bi)]
        L.data[int(bi)] = [1.0]
    rhs = np.zeros((n_vertices, 2), dtype=np.float64)
    rhs[boundary] = boundary_uv

    return np.asarray(spsolve(L.tocsr(), rhs), dtype=np.float64)


def flatten_slim(
    V: np.ndarray,
    F: np.ndarray,
    boundary: np.ndarray,
    center_vid: int | None = None,
    n_iter: int = 40,
    diagnostics: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric-Dirichlet SLIM flattening, initialised from a harmonic map.

    Mirrors libigl's ``tutorial/709_SLIM/param_2d_demo_iter.cpp``:

    * Initialise UV with the cotangent-harmonic map, **boundary-only**
      Dirichlet constraints (no interior pin — interior pins break the
      Rado-Kneser-Choquet bijectivity guarantee and create fold-overs).
    * If the harmonic init has any flipped triangles, fall back to the
      Tutte (uniform-weight Laplacian) map.  A ``logger.warning`` is
      emitted when this fallback is taken.
    * If the Tutte init still has ≤ ``_TRIM_FLIP_MAX`` flipped faces (a
      sign of degenerate sliver triangles from BPA meshing rather than
      global topology failure), the 1-ring neighbourhood of those faces is
      excised from the mesh, the boundary and ``center_vid`` are re-located
      via KDTree, and Tutte is recomputed on the trimmed mesh.  A second
      ``logger.warning`` is emitted.  If flips persist after the trim,
      ``RuntimeError`` is raised.
    * Run ``slim_precompute`` with **empty** ``b``/``bc`` and ``soft_p=0``.
    * If ``center_vid`` is given, apply a rigid 2D similarity transform
      after the solve to place the centre at the UV origin.

    Returns
    -------
    V_out : np.ndarray, shape (N', 3)
        Vertex positions of the (possibly trimmed) mesh.
    F_out : np.ndarray, shape (M', 3), int32
        Face indices of the (possibly trimmed) mesh.
    uv : np.ndarray, shape (N', 2), float64
        SLIM UV coordinates.

    In the common case (no trimming), ``V_out is V`` and ``F_out is F``.

    Raises
    ------
    ValueError
        If ``center_vid`` is on the mesh boundary.
    RuntimeError
        If the cotangent-harmonic initialisation produces NaN values.
    RuntimeError
        If the Tutte init still has flipped triangles after the 1-ring trim
        (the mesh topology is too complex for boundary-only parameterisation).
    RuntimeError
        If SLIM produces NaN values after the solve.
    """
    from scipy.spatial import KDTree as _KDTree

    # Save the 3D position of the centre so we can re-locate it after any
    # potential mesh trimming.
    _center_3d: np.ndarray | None = (
        V[int(center_vid)].copy() if center_vid is not None else None
    )

    if center_vid is not None and int(center_vid) in set(int(v) for v in boundary):
        raise ValueError(
            f"center_vid {int(center_vid)} is on the mesh boundary — "
            "it must be an interior vertex for centre-aligned flattening."
        )

    def _setup_boundary_uv(bdy: np.ndarray) -> np.ndarray:
        angles = np.linspace(0.0, 2.0 * np.pi, len(bdy), endpoint=False)
        return np.column_stack([np.cos(angles), np.sin(angles)])

    _trimmed = False

    # Boundary-only harmonic init (no interior pin).
    boundary_uv = _setup_boundary_uv(boundary)
    uv_init = igl.harmonic(V, F, boundary.astype(np.int32), boundary_uv, 1).astype(
        np.float64
    )

    _init_method = "harmonic"
    _harmonic_nan = np.any(np.isnan(uv_init))

    if _harmonic_nan:
        logger.warning(
            "Cotangent-harmonic initialisation produced NaN (mesh likely has "
            "near-degenerate faces) — falling back to Tutte (uniform-weight "
            "Laplacian) initialisation."
        )
        _init_method = "tutte"
        uv_init = _tutte_uniform_map(F, V.shape[0], boundary, boundary_uv)

    # Cotangent-harmonic can flip on ill-conditioned forearm topologies.
    # Fall back to the Tutte (uniform-weight) map.
    if not _harmonic_nan and _has_flipped_triangles(uv_init, F):
        logger.warning(
            "Cotangent-harmonic initialisation produced flipped triangles — "
            "falling back to Tutte (uniform-weight Laplacian) initialisation."
        )
        _init_method = "tutte"
        uv_init = _tutte_uniform_map(F, V.shape[0], boundary, boundary_uv)

        for _trim_round in range(_TRIM_MAX_ROUNDS):
            if not _has_flipped_triangles(uv_init, F):
                break

            p0, p1, p2 = uv_init[F[:, 0]], uv_init[F[:, 1]], uv_init[F[:, 2]]
            cross = (
                (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
            )
            flipped_fi = np.where(cross < 0)[0]
            n_flip = len(flipped_fi)

            if n_flip > _TRIM_FLIP_MAX:
                if diagnostics is not None:
                    diagnostics["tutte_fail_V"] = V.copy()
                    diagnostics["tutte_fail_F"] = F.copy()
                    diagnostics["tutte_fail_uv"] = uv_init.copy()
                    diagnostics["tutte_fail_flipped"] = (cross < 0)
                    diagnostics["tutte_fail_round"] = int(_trim_round)
                    diagnostics["tutte_fail_n_flipped"] = int(n_flip)
                raise RuntimeError(
                    f"Tutte fallback has {n_flip} flipped triangle(s) — too many "
                    f"to repair by trimming (limit: {_TRIM_FLIP_MAX}).  The mesh "
                    "topology may have severe non-manifold structure; re-mesh with "
                    "a finer BPA radius or inspect the forearm PLY."
                )

            logger.warning(
                "Tutte init has %d flipped face(s) (round %d) — trimming "
                "1-ring of degenerate face vertices and retrying.",
                n_flip, _trim_round + 1,
            )

            _trimmed = True

            bad_verts = set(int(v) for fi in flipped_fi for v in F[fi])
            ring_mask = np.any(np.isin(F, list(bad_verts)), axis=1)
            F_trim = F[~ring_mask]
            if F_trim.shape[0] == 0:
                raise RuntimeError(
                    "Mesh became empty while trimming degenerate flip-faces."
                )

            used = np.unique(F_trim)
            remap_arr = np.full(V.shape[0], -1, dtype=np.int32)
            remap_arr[used] = np.arange(len(used), dtype=np.int32)
            V = V[used]
            F = remap_arr[F_trim]

            comps = trimesh.Trimesh(
                vertices=V, faces=F, process=False
            ).split(only_watertight=False)
            if not comps:
                raise RuntimeError(
                    "No components remain after trimming degenerate flip-faces."
                )
            lc = max(comps, key=lambda m: len(m.vertices))
            V = np.asarray(lc.vertices, dtype=np.float64)
            F = np.asarray(lc.faces, dtype=np.int32)

            V, F, _ = _fill_interior_holes(
                V, F, max_degenerate_faces_removed=0, session_id="flatten_slim retrim",
            )

            boundary = boundary_loop(F)
            boundary_uv = _setup_boundary_uv(boundary)

            if _center_3d is not None:
                _, center_vid = _KDTree(V).query(_center_3d)
                center_vid = int(center_vid)
                if center_vid in set(int(v) for v in boundary):
                    raise ValueError(
                        f"center_vid {center_vid} landed on the new mesh boundary "
                        "after trimming — the spike centroid is in the excised region."
                    )

            uv_init = _tutte_uniform_map(F, V.shape[0], boundary, boundary_uv)
        else:
            if _has_flipped_triangles(uv_init, F):
                if diagnostics is not None:
                    flipped_mask = _identify_flipped_triangles(uv_init, F)
                    diagnostics["tutte_fail_V"] = V.copy()
                    diagnostics["tutte_fail_F"] = F.copy()
                    diagnostics["tutte_fail_uv"] = uv_init.copy()
                    diagnostics["tutte_fail_flipped"] = flipped_mask
                    diagnostics["tutte_fail_round"] = int(_TRIM_MAX_ROUNDS)
                    diagnostics["tutte_fail_n_flipped"] = int(flipped_mask.sum())
                raise RuntimeError(
                    f"Tutte fallback still has flipped triangles after "
                    f"{_TRIM_MAX_ROUNDS} trim rounds — the mesh topology is too "
                    "complex for boundary-only parameterisation.  Re-mesh with "
                    "a finer BPA radius or inspect the forearm PLY."
                )

    if diagnostics is not None:
        diagnostics["init_method"] = _init_method
        diagnostics["init_uv"] = uv_init.copy()
        diagnostics["trimmed"] = _trimmed
        diagnostics["V_trimmed"] = V.copy()
        diagnostics["F_trimmed"] = F.copy()

    # libigl 709 tutorial pattern: empty constraints, soft_p=0.
    empty_b = np.empty((0,), dtype=np.int32)
    empty_bc = np.empty((0, 2), dtype=np.float64)
    data = igl.slim_precompute(
        V,
        F,
        uv_init,
        igl.MappingEnergyType.SYMMETRIC_DIRICHLET,
        empty_b,
        empty_bc,
        0.0,
    )

    uv = uv_init
    for _ in range(n_iter):
        uv = igl.slim_solve(data, 1)

    if np.any(np.isnan(uv)):
        raise RuntimeError(
            "SLIM produced NaN values — mesh may be degenerate."
        )
    uv = uv.astype(np.float64)

    if center_vid is not None:
        uv = canonicalise_uv(uv, int(center_vid), int(boundary[0]))

    return V, F, uv


# Maximum number of flipped faces that trigger the 1-ring trim fallback.
# Beyond this count the failure is global, not local, and trimming would
# remove too much of the mesh.
_TRIM_FLIP_MAX: int = 50
_TRIM_MAX_ROUNDS: int = 5


# ---------------------------------------------------------------------------
# Distortion metrics
# ---------------------------------------------------------------------------

def compute_face_distortion(
    V: np.ndarray,
    F: np.ndarray,
    uv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-face distortion via Jacobian SVD of the 3D-to-UV affine map.

    Returns
    -------
    conformal : (M,) float64 — σ_max/σ_min per face (1 = perfectly conformal).
    area : (M,) float64 — log2(det_J / median(det_J)); 0 = median area ratio.
    """
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]

    t1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True).clip(1e-15)
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-15)
    t2 = np.cross(n, t1)

    q1x = np.einsum("ij,ij->i", e1, t1)
    q1y = np.einsum("ij,ij->i", e1, t2)
    q2x = np.einsum("ij,ij->i", e2, t1)
    q2y = np.einsum("ij,ij->i", e2, t2)

    du1 = uv[F[:, 1]] - uv[F[:, 0]]
    du2 = uv[F[:, 2]] - uv[F[:, 0]]

    det = q1x * q2y - q2x * q1y
    degen = np.abs(det) < 1e-15
    det_safe = np.where(degen, 1.0, det)

    iq00 = q2y / det_safe
    iq01 = -q2x / det_safe
    iq10 = -q1y / det_safe
    iq11 = q1x / det_safe

    M_faces = len(F)
    J = np.empty((M_faces, 2, 2), dtype=np.float64)
    J[:, 0, 0] = du1[:, 0] * iq00 + du2[:, 0] * iq10
    J[:, 0, 1] = du1[:, 0] * iq01 + du2[:, 0] * iq11
    J[:, 1, 0] = du1[:, 1] * iq00 + du2[:, 1] * iq10
    J[:, 1, 1] = du1[:, 1] * iq01 + du2[:, 1] * iq11

    S = np.linalg.svd(J, compute_uv=False)
    s1 = np.maximum(S[:, 0], 1e-15)
    s2 = np.maximum(S[:, 1], 1e-15)
    s1[degen] = 1.0
    s2[degen] = 1.0

    conformal = s1 / s2
    det_J = s1 * s2
    area = np.log2(det_J / np.maximum(np.median(det_J), 1e-15))

    return conformal, area
