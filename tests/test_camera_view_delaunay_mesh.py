"""Camera-view Delaunay mesh, degenerate-free hole filling, and no stale mesh cache.

All fixtures are synthetic. The curved sheet is a camera-facing strip of a
cylinder (radius 40 mm, axis along Y, centre at x = 300 mm, z = 500 mm), so the
line of sight to it is tilted ~31 deg from the optical axis: the strip wraps
past the orthographic (Z) silhouette, which folds its XY projection back on
itself, whereas the line-of-sight projection (x/z, y/z) stays single-layer.
"""

import numpy as np
import open3d as o3d
import pytest

from analysis.receptive_field_mapping.surface.rf_surface_utils import (
    build_camera_view_delaunay_mesh,
    build_delaunay_mesh,
    load_or_build_forearm_mesh,
)
from analysis.receptive_field_mapping.surface.slim_helpers import (
    _MIN_FACE_AREA_REL,
    _fill_hole_delaunay,
    _fill_interior_holes,
    _find_boundary_loops,
    _has_flipped_triangles,
    boundary_loop,
    clean_mesh,
    flatten_slim,
)

_SPACING_MM = 2.0
_MAX_EDGE_MM = 4.0


def _curved_sheet(seed: int = 0) -> np.ndarray:
    """Camera-facing strip of a cylinder, ~2 mm grid with 0.1 mm jitter."""
    rng = np.random.default_rng(seed)
    R = 40.0
    centre = np.array([300.0, 0.0, 500.0])
    d = -centre[[0, 2]] / np.linalg.norm(centre[[0, 2]])   # centre → camera (xz)
    t = np.array([-d[1], d[0]])                             # tangent (xz)
    alphas = np.arange(-70.0, 70.0 + 1e-9, np.degrees(_SPACING_MM / R))
    ys = np.arange(-30.0, 30.0 + 1e-9, _SPACING_MM)
    a, y = np.meshgrid(np.radians(alphas), ys, indexing="ij")
    xz = (
        centre[[0, 2]]
        + R * (np.cos(a)[..., None] * d + np.sin(a)[..., None] * t)
    )
    pts = np.column_stack([xz[..., 0].ravel(), y.ravel(), xz[..., 1].ravel()])
    return pts + rng.normal(scale=0.1, size=pts.shape)


def _boundary_edge_count(F: np.ndarray) -> int:
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert counts.max() <= 2, "non-manifold edge"
    return int(np.sum(counts == 1))


def _euler(V: np.ndarray, F: np.ndarray) -> int:
    edges = np.unique(
        np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0,
    )
    return len(np.unique(F)) - len(edges) + len(F)


def _face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1,
    )


# ---------------------------------------------------------------------------
# Camera-view projection
# ---------------------------------------------------------------------------

def test_fixture_folds_in_xy_projection():
    """Sanity: along the arc, the XY-projected x coordinate folds back."""
    R, centre = 40.0, np.array([300.0, 500.0])
    d = -centre / np.linalg.norm(centre)
    t = np.array([-d[1], d[0]])
    alphas = np.radians(np.linspace(-70.0, 70.0, 200))
    x = centre[0] + R * (np.cos(alphas) * d[0] + np.sin(alphas) * t[0])
    dx = np.diff(x)
    assert np.any(dx > 0) and np.any(dx < 0), "fixture must fold in XY"


def test_xy_projection_fragments_the_folded_sheet():
    """Contrast: the old XY (2.5D) triangulation drops points and fragments."""
    pts = _curved_sheet()
    mesh = build_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)
    assert len(np.unique(mesh.faces)) < len(pts)
    assert len(mesh.split(only_watertight=False)) > 1


def test_camera_view_mesh_is_single_layer_disk():
    pts = _curved_sheet()
    mesh = build_camera_view_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)
    F = np.asarray(mesh.faces)

    assert len(mesh.vertices) == len(pts)
    assert len(np.unique(F)) == len(pts), "every original point must be used"
    assert len(mesh.split(only_watertight=False)) == 1
    _boundary_edge_count(F)   # asserts manifold edges

    V, F_clean = clean_mesh(
        mesh,
        max_degenerate_faces_removed=0,
        session_id="test",
        clean_steps={
            "remove_non_manifold": True,
            "repair_pinch_vertices": False,
            "remove_slivers": False,
            "stitch_boundary_gaps": False,
            "fill_interior_holes": True,
        },
    )
    assert len(V) >= len(pts)
    assert len(_find_boundary_loops(F_clean)) == 1
    assert _euler(V, F_clean) == 1


def test_camera_view_mesh_keeps_3d_coordinates_and_filters_edges():
    pts = _curved_sheet()
    mesh = build_camera_view_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)
    np.testing.assert_array_equal(np.asarray(mesh.vertices), pts)
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    e = np.linalg.norm(V[F] - V[np.roll(F, -1, axis=1)], axis=2)
    assert e.max() <= _MAX_EDGE_MM


def test_camera_view_raises_on_points_behind_camera():
    pts = _curved_sheet()
    pts[5, 2] = 0.0
    with pytest.raises(ValueError, match="camera-frame"):
        build_camera_view_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)
    pts[5, 2] = -10.0
    with pytest.raises(ValueError, match="z <= 0"):
        build_camera_view_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)


def test_camera_view_raises_when_no_triangle_survives():
    with pytest.raises(ValueError, match="no triangle"):
        build_camera_view_delaunay_mesh(_curved_sheet(), max_edge_mm=0.01)


# ---------------------------------------------------------------------------
# Degenerate-free hole filling
# ---------------------------------------------------------------------------

def _grid_mesh_with_holes() -> tuple[np.ndarray, np.ndarray]:
    """30 x 30 grid on a cylinder patch with three interior holes.

    - rectangle 4 x 3 cells: long collinear boundary runs (the case that gave
      zero-area triangles when a filler joined three collinear vertices);
    - L-shaped hole: non-convex with collinear runs;
    - single-vertex star: hexagon-like hole of 6 boundary vertices.
    """
    n = 30
    s = np.arange(n) * _SPACING_MM
    u, v = np.meshgrid(s, s, indexing="ij")
    R = 40.0
    theta = u / R
    V = np.column_stack([
        (R * np.sin(theta)).ravel(), v.ravel(), (600.0 - R * np.cos(theta)).ravel(),
    ])
    idx = np.arange(n * n).reshape(n, n)
    faces, cells = [], []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            faces += [[a, b, c], [a, c, d]]
            cells += [(i, j), (i, j)]
    F = np.asarray(faces, dtype=np.int32)
    cells = np.asarray(cells)

    rect = (cells[:, 0] >= 4) & (cells[:, 0] < 8) & (cells[:, 1] >= 4) & (cells[:, 1] < 7)
    ell = (
        ((cells[:, 0] >= 15) & (cells[:, 0] < 20) & (cells[:, 1] >= 5) & (cells[:, 1] < 7))
        | ((cells[:, 0] >= 15) & (cells[:, 0] < 17) & (cells[:, 1] >= 7) & (cells[:, 1] < 11))
    )
    star_vid = idx[10, 20]
    star = np.any(F == star_vid, axis=1)
    keep = ~(rect | ell) & ~star
    return V, F[keep]


def test_fill_interior_holes_no_degenerate_faces():
    V, F = _grid_mesh_with_holes()
    assert len(_find_boundary_loops(F)) == 4   # outer + 3 holes

    V_out, F_out, rejected = _fill_interior_holes(V, F, max_degenerate_faces_removed=0, session_id="test")

    assert rejected == []
    areas = _face_areas(V_out, F_out)
    assert areas.min() > _MIN_FACE_AREA_REL * np.median(areas)
    assert len(_find_boundary_loops(F_out)) == 1
    _boundary_edge_count(F_out)
    # The star vertex is unreferenced after removal; Euler counts used vertices.
    assert _euler(V_out, F_out) == 1


def test_fill_hole_collinear_runs_no_new_vertices_small_hole():
    """Rectangle 3 x 1 edges with collinear sides: 8 vertices → 6 triangles."""
    V = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0],
        [3, 1, 0], [2, 1, 0], [1, 1, 0], [0, 1, 0],
    ], dtype=np.float64)
    loop = list(range(8))
    new_verts, new_faces = _fill_hole_delaunay(V, loop)
    assert new_verts == []
    assert len(new_faces) == 6
    areas = _face_areas(V, np.asarray(new_faces))
    np.testing.assert_allclose(areas.sum(), 3.0)
    assert areas.min() > 0.1


def test_fill_interior_holes_nonconvex_quad_hole():
    """Chevron (4-vertex, non-convex) hole whose vertex centroid coincides with
    its reflex vertex: a centroid fan gives a zero-area triangle. Must close
    with 2 non-degenerate triangles and no new vertex."""
    from matplotlib.path import Path as MplPath
    from scipy.spatial import Delaunay

    chevron = np.array([[0.0, 0.0], [2.0, 1.0], [4.0, 0.0], [2.0, 3.0]])
    ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ring = np.column_stack([2.0 + 8.0 * np.cos(ang), 1.0 + 8.0 * np.sin(ang)])
    pts2d = np.vstack([ring, chevron])
    F = Delaunay(pts2d).simplices.astype(np.int32)
    inside = MplPath(chevron).contains_points(pts2d[F].mean(axis=1))
    F = F[~inside]
    V = np.column_stack([pts2d, np.full(len(pts2d), 500.0)])
    loops = _find_boundary_loops(F)
    assert len(loops) == 2 and sorted(loops[1]) == [24, 25, 26, 27], "fixture"

    V_out, F_out, _ = _fill_interior_holes(V, F, max_degenerate_faces_removed=0, session_id="test")

    assert len(V_out) == len(V)
    assert len(F_out) == len(F) + 2
    areas = _face_areas(V_out, F_out)
    assert areas.min() > _MIN_FACE_AREA_REL * np.median(areas)
    assert len(_find_boundary_loops(F_out)) == 1
    assert _euler(V_out, F_out) == 1


def test_fill_hole_self_intersecting_loop_raises():
    """Bow-tie loop: projection self-intersects → no valid ear → ValueError."""
    V = np.array([
        [0, 0, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0], [-1, 1, 0],
    ], dtype=np.float64)
    with pytest.raises(ValueError, match="self-intersecting|zero area"):
        _fill_hole_delaunay(V, [0, 1, 2, 3, 4])


def test_fill_interior_holes_raises_on_degenerate_face():
    V, F = _grid_mesh_with_holes()
    # Collapse one face onto a line (its third vertex is moved to the midpoint
    # of the other two) — a pre-existing zero-area face must not reach SLIM.
    V = V.copy()
    a, b, c = F[0]
    V[c] = 0.5 * (V[a] + V[b])
    with pytest.raises(ValueError, match="degenerate"):
        _fill_interior_holes(V, F, max_degenerate_faces_removed=0, session_id="test")


def _segments_cross(p: np.ndarray) -> bool:
    """True when any two non-adjacent edges of closed 2D polygon *p* cross."""
    n = len(p)

    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i in range(n):
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            a, b, c, d = p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]
            if o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0:
                return True
    return False


def test_fill_hole_saddle_loop_uses_max_area_plane():
    """Strongly non-planar (saddle) hexagonal hole, shape taken from a BPA
    forearm mesh: projected onto its least-squares (SVD) plane the loop
    self-intersects, so ear clipping there finds no valid ear. On its
    maximum-area (vector-area) plane it is simple and fills with 4
    non-degenerate triangles and no new vertex."""
    V = np.array([
        [-1.8, 0.0, -0.4], [-0.8, -1.1, -0.2], [0.0, -1.0, 0.9],
        [0.1, 2.2, -0.3], [1.4, 0.3, -1.3], [0.5, -0.6, -0.4],
    ])
    c = V - V.mean(axis=0)
    _, S, Vt = np.linalg.svd(c)
    assert S[2] / S[0] > 0.4, "fixture: loop must be strongly non-planar"
    assert _segments_cross(c @ Vt[:2].T), "fixture: SVD projection must self-intersect"

    new_verts, new_faces = _fill_hole_delaunay(V, list(range(6)))

    assert new_verts == []
    assert len(new_faces) == 4
    areas = _face_areas(V, np.asarray(new_faces))
    assert areas.min() > 0.1
    # A disk triangulation of the loop: every boundary edge used exactly once,
    # every diagonal exactly twice.
    edges = np.sort(np.vstack([np.asarray(new_faces)[:, k] for k in ([0, 1], [1, 2], [2, 0])]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    for (u, v), cnt in zip(uniq, counts):
        assert cnt == (1 if (v - u) % 6 in (1, 5) else 2)


def _orient_ccw(V: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    F = np.asarray(faces, dtype=np.int32)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
          - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
    F[cw] = F[cw][:, ::-1]
    return F


def _folded_hole_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Rectangle 7 x 6 mm (last two faces: sliver, flap) with an interior pentagon A-P-B-C-D whose inside is
    covered only by a sliver (P, A, B) and a flap (C, P, D). Their apex P lies
    on the hole loop, so the hole loop A-B-C-P-D wraps around both folded
    faces and self-intersects on every projection plane (shape taken from a
    BPA forearm mesh)."""
    V = np.array([
        [1.0, -1.0, 0.0],   # 0 A
        [1.0, 1.0, 0.0],    # 1 B
        [-2.0, 1.0, 0.0],   # 2 C
        [1.3, 0.0, 0.0],    # 3 P (apex of both folded faces)
        [-2.0, -1.0, 0.0],  # 4 D
        [3.0, -3.0, 0.0],   # 5 E
        [3.0, 3.0, 0.0],    # 6 F
        [-4.0, 3.0, 0.0],   # 7 G
        [-4.0, -3.0, 0.0],  # 8 H
        [0.0, -3.0, 0.0],   # 9 M1 (keeps the outer loop the longest)
        [0.0, 3.0, 0.0],    # 10 M2
    ])
    A, B, C, P, D, E, Fr, G, H, M1, M2 = range(11)
    annulus = [
        [A, E, P], [P, E, Fr], [P, Fr, B],
        [B, Fr, M2], [B, M2, C], [C, M2, G],
        [C, G, H], [C, H, D],
        [D, H, M1], [D, M1, A], [A, M1, E],
    ]
    folded = [[P, A, B], [C, P, D]]
    return V, _orient_ccw(V, annulus + folded)


def test_find_boundary_loops_splits_at_boundary_pinch_vertex():
    """Sliver removed, flap kept: two triangular holes (P, B, C) and (P, D, A)
    share vertex P (figure-8 boundary). They are traced as two closed simple
    loops, not as one open path through P."""
    V, F = _folded_hole_mesh()
    F = np.delete(F, len(F) - 2, axis=0)  # the sliver (P, A, B)
    loops = _find_boundary_loops(F)
    assert len(loops) == 3
    assert sorted(sorted(l) for l in loops[1:]) == [[0, 3, 4], [1, 2, 3]]
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = {tuple(e) for e in uniq[counts == 1].tolist()}
    traced = set()
    for loop in loops:
        assert len(set(loop)) == len(loop)
        # Closed: every consecutive pair, including last → first, is a
        # boundary edge; together the loops use each boundary edge once.
        for k in range(len(loop)):
            e = tuple(sorted((loop[k], loop[(k + 1) % len(loop)])))
            assert e in boundary and e not in traced
            traced.add(e)
    assert traced == boundary


def test_find_boundary_loops_ignores_winding_seam():
    """A winding seam reaching the boundary (both faces of an interior edge
    traverse it in the same direction — BPA meshes are often non-orientable)
    leaves vertices with two outgoing or two incoming directed boundary
    edges; the undirected trace still returns the one closed loop."""
    V, F = _folded_hole_mesh()
    F = F[:-2].copy()          # annulus only: outer loop + pentagon hole
    F[0] = F[0][::-1]          # flip one face → seam on its interior edges
    loops = _find_boundary_loops(F)
    assert sorted(sorted(l) for l in loops) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]


def test_find_boundary_loops_raises_on_odd_boundary_vertex():
    """Three faces on one edge (non-manifold): the boundary has odd-degree
    vertices and no decomposition into closed loops."""
    F = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int32)
    with pytest.raises(ValueError, match="odd number of boundary edges"):
        _find_boundary_loops(F)


def test_fill_interior_holes_removes_faces_folded_into_hole():
    V, F = _folded_hole_mesh()
    loops = _find_boundary_loops(F)
    assert len(loops) == 2 and sorted(loops[1]) == [0, 1, 2, 3, 4], "fixture"
    with pytest.raises(ValueError, match="self-intersecting"):
        _fill_hole_delaunay(V, loops[1])

    V_out, F_out, rejected = _fill_interior_holes(V, F, max_degenerate_faces_removed=0, session_id="test")

    assert rejected == []
    assert len(V_out) == len(V)
    # 11 annulus faces + 3 triangles filling the convex pentagon A-P-B-C-D.
    assert len(F_out) == 14
    assert not {(3, 0, 1), (2, 3, 4)} & {
        tuple(np.roll(f, -int(np.argmin(f)))) for f in F_out
    }
    areas = _face_areas(V_out, F_out)
    assert areas.min() > _MIN_FACE_AREA_REL * np.median(areas)
    np.testing.assert_allclose(areas.sum(), 42.0)  # no overlap, no gap
    assert len(_find_boundary_loops(F_out)) == 1
    assert _boundary_edge_count(F_out) == 6
    assert _euler(V_out, F_out) == 1


# ---------------------------------------------------------------------------
# No stale mesh cache
# ---------------------------------------------------------------------------

def _write_ply(path, pts):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    assert o3d.io.write_point_cloud(str(path), pcd)


def test_delaunay_max_edge_change_rebuilds_mesh(tmp_path):
    pts = _curved_sheet()
    ply = tmp_path / "ST00-01_forearm.ply"
    _write_ply(ply, pts)

    mesh_small = load_or_build_forearm_mesh(ply, mesh_method="delaunay", max_edge_mm=2.5)
    mesh_large = load_or_build_forearm_mesh(ply, mesh_method="delaunay", max_edge_mm=6.0)
    mesh_small_again = load_or_build_forearm_mesh(
        ply, mesh_method="delaunay", max_edge_mm=2.5,
    )

    assert len(mesh_large.faces) > len(mesh_small.faces)
    np.testing.assert_array_equal(mesh_small.faces, mesh_small_again.faces)
    assert list(tmp_path.glob("*_mesh_*")) == [], "delaunay mesh must not be cached"


def test_delaunay_rejects_cache_path(tmp_path):
    ply = tmp_path / "ST00-01_forearm.ply"
    _write_ply(ply, _curved_sheet())
    with pytest.raises(ValueError, match="never cached"):
        load_or_build_forearm_mesh(
            ply, mesh_cache_path=tmp_path / "m.obj", mesh_method="delaunay",
        )


# ---------------------------------------------------------------------------
# End-to-end flatten
# ---------------------------------------------------------------------------

def test_flatten_camera_view_sheet_has_no_flipped_faces():
    pts = _curved_sheet()
    mesh = build_camera_view_delaunay_mesh(pts, max_edge_mm=_MAX_EDGE_MM)
    V, F = clean_mesh(mesh, max_degenerate_faces_removed=0, session_id="test")
    bnd = boundary_loop(F)
    interior = np.setdiff1d(np.unique(F), bnd)
    centre = int(interior[np.argmin(np.linalg.norm(V[interior] - V.mean(axis=0), axis=1))])

    V_out, F_out, uv = flatten_slim(V, F, bnd, center_vid=centre, n_iter=20)

    assert np.all(np.isfinite(uv))
    assert not _has_flipped_triangles(uv, F_out)
