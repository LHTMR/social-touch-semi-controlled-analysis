"""The SLIM flat-map centre is the vertex with the highest TOTAL IFF.

``run_slim_pipeline_core`` places the UV origin at the raw-PLY position of the
single contacted vertex whose total IFF is highest — the SUM over touches of
its per-touch value from the mean single-touch NPZ (the depth-weighted mean IFF
over the frames that pressed it in). Not a weighted average of positions, which
lands between two separated hot regions; an exact tie for the maximum raises.

Synthetic fixtures only: a flat triangulated square, a hand-written ``rf_data``
NPZ, and the mesh/PLY loaders monkeypatched to return the synthetic vertices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import Delaunay

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import analysis.receptive_field_mapping.surface.forearm_slim_uv as _mod  # noqa: E402
from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR  # noqa: E402


@pytest.fixture
def grid_mesh():
    """Flat 21 x 21 grid on [-1, 1]^2 (spacing 0.1), Delaunay-triangulated."""
    xs = np.linspace(-1.0, 1.0, 21)
    gx, gy = np.meshgrid(xs, xs)
    pts_2d = np.column_stack([gx.ravel(), gy.ravel()])
    F = Delaunay(pts_2d).simplices.astype(np.int32)
    V = np.column_stack([pts_2d, np.zeros(len(pts_2d))]).astype(np.float64)
    return V, F


def _vid_at(V: np.ndarray, x: float, y: float) -> int:
    """Index of the grid vertex at (x, y); raises if none lies there."""
    d = np.linalg.norm(V[:, :2] - np.array([x, y]), axis=1)
    vid = int(np.argmin(d))
    if d[vid] > 1e-9:
        raise ValueError(f"No grid vertex at ({x}, {y})")
    return vid


def _run_core(V, F, rf_data: dict, tmp_path: Path, monkeypatch) -> dict:
    ply_path = tmp_path / "forearm_test.ply"
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(ply_path))
    rf_npz = tmp_path / "single_touch_rf_maps_mean.npz"
    np.savez(rf_npz, rf_data=rf_data, rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR)

    monkeypatch.setattr(
        _mod, "load_or_build_forearm_mesh",
        lambda path, **kw: trimesh.Trimesh(vertices=V, faces=F, process=False),
    )
    monkeypatch.setattr(_mod, "load_forearm_vertices", lambda path: V)

    return _mod.run_slim_pipeline_core(
        ply_path, rf_npz, n_iter=5, collect_diagnostics=False,
        max_degenerate_faces_removed=0, session_id="test",
    )


def test_many_moderate_touches_outweigh_one_strong_touch(
    grid_mesh, tmp_path, monkeypatch,
):
    """Vertex A: 50 touches at IFF 20 (total 1000). Vertex B: 1 touch at IFF 40.

    Totals 1000 vs 40 -> centre exactly at A. Mean weighting (20 vs 40) would
    have picked B.
    """
    V, F = grid_mesh
    a = _vid_at(V, -0.5, 0.0)
    b = _vid_at(V, 0.5, 0.0)

    rf_data = {t: [(a, 20.0)] for t in range(50)}
    rf_data[50] = [(b, 40.0)]

    result = _run_core(V, F, rf_data, tmp_path, monkeypatch)

    np.testing.assert_array_equal(result["centre_3d"], V[a])
    np.testing.assert_allclose(
        result["V_clean"][result["center_vid"]], V[a], atol=1e-9,
    )


def test_peak_not_pulled_towards_separated_bulk(grid_mesh, tmp_path, monkeypatch):
    """Peak vertex P (total 30) at (-0.6, 0); bulk of 9 vertices around
    (0.6, 0), each total 10 (sum 90).

    A total-IFF-weighted average would sit at x = (30 * -0.6 + 90 * 0.6) / 120
    = 0.3, in the gap between the two regions. The peak centre stays on P.
    """
    V, F = grid_mesh
    p = _vid_at(V, -0.6, 0.0)
    bulk = [
        _vid_at(V, x, y)
        for x in (0.5, 0.6, 0.7)
        for y in (-0.1, 0.0, 0.1)
    ]

    rf_data = {0: [(p, 30.0)], 1: [(v, 10.0) for v in bulk]}

    result = _run_core(V, F, rf_data, tmp_path, monkeypatch)

    np.testing.assert_array_equal(result["centre_3d"], V[p])
    np.testing.assert_allclose(
        result["V_clean"][result["center_vid"]], V[p], atol=1e-9,
    )
    weighted_avg = (30.0 * V[p] + 10.0 * V[bulk].sum(axis=0)) / 120.0
    np.testing.assert_allclose(weighted_avg, [0.3, 0.0, 0.0], atol=1e-12)
    assert np.linalg.norm(result["centre_3d"] - weighted_avg) > 0.8


def test_total_is_sum_over_touches(grid_mesh, tmp_path, monkeypatch):
    """Vertex p: touches with IFF 1, 2, 3 (total 6). Vertex q: one touch, IFF 5.

    Centre at p (6 > 5); a per-touch mean (2 vs 5) would have picked q.
    """
    V, F = grid_mesh
    p = _vid_at(V, -0.4, 0.2)
    q = _vid_at(V, 0.4, -0.2)

    rf_data = {
        0: [(p, 1.0)],
        1: [(p, 2.0), (q, 5.0)],
        2: [(p, 3.0)],
    }

    result = _run_core(V, F, rf_data, tmp_path, monkeypatch)

    np.testing.assert_array_equal(result["centre_3d"], V[p])


def test_exact_tie_for_peak_raises(grid_mesh, tmp_path, monkeypatch):
    """Vertices p and q both total 12 -> ambiguous centre, raise naming both."""
    V, F = grid_mesh
    p = _vid_at(V, -0.3, 0.0)
    q = _vid_at(V, 0.3, 0.0)
    r = _vid_at(V, 0.0, 0.3)

    rf_data = {0: [(p, 12.0), (r, 4.0)], 1: [(q, 5.0)], 2: [(q, 7.0)]}

    with pytest.raises(ValueError, match="peak-IFF centre is ambiguous") as exc:
        _run_core(V, F, rf_data, tmp_path, monkeypatch)
    assert str(sorted([p, q])) in str(exc.value)
