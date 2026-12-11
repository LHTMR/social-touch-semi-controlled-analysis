"""Leader-line geometry of the preferred / not preferred spider figure (analysis.feature_outcomes.preferred_spider.geometry)."""
import numpy as np
import pytest

from analysis.feature_outcomes.preferred_spider import geometry as geo

TRI_A = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]])
TRI_B = np.array([[0.0, 3.0], [10.0, 3.0], [5.0, 11.0]])


def test_leader_ends_on_an_edge_at_least_a_quarter_of_its_length_from_both_vertices():
    anchors = [np.array([-4.0, -3.0]), np.array([-4.0, 4.0]), np.array([14.0, 4.0])]
    _, a, p, k = geo.leader(anchors, TRI_A, TRI_B)
    e0, e1 = TRI_A[k], TRI_A[(k + 1) % 3]
    # the end point lies on the edge ...
    t = np.dot(p - e0, e1 - e0) / np.dot(e1 - e0, e1 - e0)
    assert np.allclose(e0 + t * (e1 - e0), p)
    # ... in its inner part
    assert geo.EDGE_MARGIN - 1e-9 <= t <= 1 - geo.EDGE_MARGIN + 1e-9
    assert geo.edge_margin_ok(TRI_A, k, p)


def test_leader_does_not_cross_its_own_triangle_before_reaching_the_edge():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.uniform(-8, 18, 2)
        if np.hypot(*(a - np.array([5.0, 3.0]))) < 8:
            continue  # keep the anchor outside the triangle
        _, a_used, p, _ = geo.leader([a], TRI_A, TRI_B)
        assert geo.n_cross(a_used, a_used + 0.97 * (p - a_used), TRI_A) == 0


def test_leader_prefers_fewest_crossings_of_the_other_triangle():
    far = np.array([-6.0, -2.0])
    near_other = np.array([5.0, -6.0])
    score, a, p, k = geo.leader([far, near_other], TRI_A, TRI_B)
    assert score[0] == min(geo.n_cross(x, geo.leader([x], TRI_A, TRI_B)[2], TRI_B) for x in (far, near_other))


def test_edge_margin_check_rejects_a_point_near_a_vertex():
    e0, e1 = TRI_A[0], TRI_A[1]
    assert geo.edge_margin_ok(TRI_A, 0, e0 + 0.5 * (e1 - e0))
    assert geo.edge_margin_ok(TRI_A, 0, e0 + 0.25 * (e1 - e0))
    assert not geo.edge_margin_ok(TRI_A, 0, e0 + 0.20 * (e1 - e0))
    assert not geo.edge_margin_ok(TRI_A, 0, e1)


def test_axis_points_run_from_the_minimum_to_the_maximum_of_each_axis():
    lo = geo.axis_point(0, 0, 10.0, 0, 0.0)
    hi = geo.axis_point(0, 0, 10.0, 0, 1.0)
    assert np.hypot(*lo) == pytest.approx(10.0 * geo.HOLE)
    assert np.hypot(*hi) == pytest.approx(10.0)
    assert hi[1] < 0 and abs(hi[0]) < 1e-9  # velocity points up (y runs down on the canvas)


def test_log_area_position_is_geometric_not_linear():
    assert geo.relative_position(True, 100.0, 10.0, 1000.0) == pytest.approx(0.5)
    assert geo.relative_position(False, 100.0, 10.0, 1000.0) == pytest.approx(90 / 990)


def test_segment_box_hit():
    box = (0.0, 0.0, 2.0, 2.0)
    assert geo.seg_hits_box(np.array([-1.0, 1.0]), np.array([3.0, 1.0]), box)
    assert not geo.seg_hits_box(np.array([-1.0, 3.0]), np.array([3.0, 3.0]), box)
