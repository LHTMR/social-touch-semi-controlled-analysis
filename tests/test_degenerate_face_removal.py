"""Logged removal of zero-area faces before the interior-hole-filling degenerate-face check."""

import logging

import numpy as np
import pytest

from analysis.receptive_field_mapping.surface.slim_helpers import (
    _assert_single_manifold_closed,
    _fill_interior_holes,
    _find_boundary_loops,
    _remove_degenerate_faces,
)

SESSION = "2099-01-01_TEST-01"


def _grid(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Planar n x n vertex grid, two triangles per cell, 1 mm spacing."""
    u, v = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    V = np.column_stack([u.ravel(), v.ravel(), np.zeros(n * n)])
    idx = np.arange(n * n).reshape(n, n)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, dtype=np.int32)


def _with_zero_area_faces(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid plus k zero-area faces: each joins a bottom boundary edge to a new vertex at its midpoint."""
    V, F = _grid()
    n = 6
    V_list, F_list = [V], [F]
    next_id = len(V)
    for j in range(k):
        a, b = j * n, (j + 1) * n          # boundary edge along i at v = 0
        mid = 0.5 * (V[a] + V[b])
        V_list.append(mid[None, :])
        F_list.append(np.array([[b, a, next_id]], dtype=np.int32))
        next_id += 1
    return np.vstack(V_list), np.vstack(F_list)


def test_zero_area_face_is_removed_and_logged(caplog):
    V0, F0 = _grid()
    V, F = _with_zero_area_faces(1)
    n_loops = len(_find_boundary_loops(F))
    with caplog.at_level(logging.WARNING):
        V_out, F_out = _remove_degenerate_faces(V, F, max_degenerate_faces_removed=5, session_id=SESSION)
    assert np.array_equal(V_out, V0) and np.array_equal(F_out, F0)   # vertex left unreferenced is dropped
    assert len(_find_boundary_loops(F_out)) == n_loops
    text = caplog.text
    assert SESSION in text and "removed 1 degenerate face(s)" in text and f"[{len(F0)}]" in text


def test_removal_runs_before_the_fill_check_so_it_passes():
    V, F = _with_zero_area_faces(1)
    V_out, F_out, rejected = _fill_interior_holes(
        V, F, max_degenerate_faces_removed=5, session_id=SESSION,
    )
    assert rejected == [] and len(F_out) == len(F) - 1


def test_more_than_the_limit_raises_naming_session_and_count():
    V, F = _with_zero_area_faces(2)
    with pytest.raises(ValueError, match=rf"{SESSION}: 2 of {len(F)} face\(s\) are degenerate"):
        _remove_degenerate_faces(V, F, max_degenerate_faces_removed=1, session_id=SESSION)
    with pytest.raises(ValueError, match="degenerate"):
        _fill_interior_holes(V, F, max_degenerate_faces_removed=1, session_id=SESSION)


def test_zero_limit_keeps_the_strict_behaviour():
    V, F = _with_zero_area_faces(1)
    with pytest.raises(ValueError, match="degenerate"):
        _fill_interior_holes(V, F, max_degenerate_faces_removed=0, session_id=SESSION)


def test_clean_mesh_is_returned_unchanged():
    V, F = _grid()
    V_out, F_out = _remove_degenerate_faces(V, F, max_degenerate_faces_removed=5, session_id=SESSION)
    assert V_out is V and F_out is F
    V2, F2, _ = _fill_interior_holes(V, F, max_degenerate_faces_removed=5, session_id=SESSION)
    assert np.array_equal(V2, V) and np.array_equal(F2, F)


def test_manifold_check_rejects_a_split_mesh_and_a_changed_loop_count():
    V, F = _grid()
    far = F[:2] + len(V)                                # a second, disconnected patch
    F_two = np.vstack([F, far])
    with pytest.raises(ValueError, match="connected components"):
        _assert_single_manifold_closed(F_two, 2, SESSION)
    with pytest.raises(ValueError, match="number of boundary loops"):
        _assert_single_manifold_closed(F, 2, SESSION)
    _assert_single_manifold_closed(F, 1, SESSION)       # intact grid passes


@pytest.mark.parametrize("bad", [-1, True, 2.0, None])
def test_limit_must_be_a_non_negative_int(bad):
    V, F = _grid()
    with pytest.raises(ValueError, match="max_degenerate_faces_removed"):
        _remove_degenerate_faces(V, F, max_degenerate_faces_removed=bad, session_id=SESSION)
