"""Validation of ``analysis.rf_drivers.curvature`` on surfaces with known curvature.

Tolerances were set from the error tables measured with the prototype (arm-scale
and hand-scale surfaces, noise 0 to 0.5 mm) with a margin; they are truth tests,
not snapshots. Units: curvature in 1/mm, lengths in mm.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.curvature import (
    CurvatureFitError, FitFailure, Surface, axial_angle_deg, boundary_distance_mm, estimate_curvature, long_axis_from_contour,
    long_axis_from_vertices, mean_axial_direction, region_curvature_summary, rf_region_curvature_columns,
    rigid_motion, skin_curvature_columns,
)
from analysis.rf_drivers.synthetic_surfaces import make_patch, rigid_transform

KINDS = ("plane", "sphere", "cylinder", "saddle")


def fit(p, r, *, method="jet", degree=2, neighbourhood="euclidean", min_points=None, hint=None, **kw):
    if min_points is None:
        min_points = 40 if (method == "jet" and degree == 4) else 20
    return estimate_curvature(Surface(p.points, p.faces), p.query_xyz, r, p.normal_xyz if hint is None else hint,
                              method=method, degree=degree, neighbourhood=neighbourhood, max_snap_mm=3.0,
                              min_points=min_points, **kw)


def rng(seed=0):
    return np.random.default_rng(seed)


# ----------------------------------------------------------------- accuracy, noise-free
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("degree,tol", [(2, 0.6e-3), (4, 0.1e-3)])
def test_noise_free_accuracy_r10(kind, degree, tol):
    p = make_patch(kind, rng(1), query_ab=(1.5, -2.0))
    res = fit(p, 10.0, degree=degree)
    assert abs(res.k1 - p.k1) < tol and abs(res.k2 - p.k2) < tol
    assert res.mean_curvature == pytest.approx(0.5 * (res.k1 + res.k2))
    assert res.gaussian_curvature == pytest.approx(res.k1 * res.k2)
    assert res.k1 >= res.k2
    assert np.degrees(np.arccos(res.normal_xyz @ p.normal_xyz)) < 0.2
    assert res.residual_rms_mm < 0.01


def test_principal_directions_cylinder_and_saddle():
    for kind in ("cylinder", "saddle"):
        p = make_patch(kind, rng(2), query_ab=(2.0, 1.0))
        res = fit(p, 10.0)
        assert axial_angle_deg(res.dir2_xyz, p.dir2_xyz) < 0.5     # min-curvature direction (cylinder axis)
        assert axial_angle_deg(res.dir1_xyz, p.dir1_xyz) < 0.5
        assert abs(res.dir1_xyz @ res.dir2_xyz) < 1e-6
        assert abs(res.dir1_xyz @ res.normal_xyz) < 1e-9 and abs(res.dir2_xyz @ res.normal_xyz) < 1e-9
        for v in (res.dir1_xyz, res.dir2_xyz, res.normal_xyz):
            assert np.linalg.norm(v) == pytest.approx(1.0)


def test_shape_index_and_sign_convention():
    assert fit(make_patch("sphere", rng(3)), 10.0).shape_index == pytest.approx(1.0, abs=0.02)      # convex cap
    assert fit(make_patch("cylinder", rng(3)), 10.0).shape_index == pytest.approx(0.5, abs=0.02)    # convex ridge
    sym = make_patch("saddle", rng(3), radius_a=40.0, radius_b=40.0)
    assert fit(sym, 10.0).shape_index == pytest.approx(0.0, abs=0.02)                               # saddle
    plane = fit(make_patch("plane", rng(3)), 10.0)
    assert plane.shape_index_defined is False and np.isnan(plane.shape_index) and plane.curvedness < 1e-6
    # viewing the sphere from inside (hint flipped) makes it a cup: both curvatures negative
    p = make_patch("sphere", rng(3))
    cup = fit(p, 10.0, hint=-p.normal_xyz)
    assert cup.k1 == pytest.approx(-1 / 40, abs=0.6e-3) and cup.k2 == pytest.approx(-1 / 40, abs=0.6e-3)
    assert cup.shape_index == pytest.approx(-1.0, abs=0.02)
    sph = fit(p, 10.0)
    assert sph.curvedness == pytest.approx(1 / 40, abs=0.6e-3)


# ----------------------------------------------------------------- noise and scale
def _errors(kind, r, n_seeds, degree=2, method="jet", **patch_kw):
    e1, e2, d = [], [], []
    for s in range(n_seeds):
        p = make_patch(kind, rng(100 + s), **patch_kw)
        res = fit(p, r, degree=degree, method=method)
        e1.append(res.k1 - p.k1)
        e2.append(res.k2 - p.k2)
        d.append(axial_angle_deg(res.dir2_xyz, p.dir2_xyz))
    e1, e2 = np.array(e1), np.array(e2)
    return e1.mean(), np.sqrt((e1**2).mean()), e2.mean(), np.sqrt((e2**2).mean()), float(np.median(d))


@pytest.mark.parametrize("kind", ("sphere", "cylinder", "saddle", "plane"))
def test_noise_0p5mm_radius_20_is_accurate(kind):
    _, rmse1, _, rmse2, _ = _errors(kind, 20.0, 12, noise_sd=0.5)
    assert rmse1 < 3e-3 and rmse2 < 3e-3            # < 12 % of 1/40 per mm


def test_noise_0p5mm_radius_5_is_dominated_by_noise():
    _, rmse1, _, _, _ = _errors("cylinder", 5.0, 12, noise_sd=0.5)
    assert rmse1 > 10e-3                            # documents why 5 mm is not usable at 0.5 mm noise


def test_direction_under_noise_cylinder():
    assert _errors("cylinder", 20.0, 12, noise_sd=0.5)[4] < 2.0
    assert _errors("cylinder", 10.0, 12, noise_sd=0.2)[4] < 4.0


def test_sensor_quantisation_1mm():
    b1, rmse1, _, rmse2, _ = _errors("cylinder", 15.0, 12, noise_sd=0.3, quantise_mm=1.0)
    assert rmse1 < 3e-3 and rmse2 < 3e-3


def test_irregular_triangulation_and_holes_do_not_bias():
    for kind in ("sphere", "cylinder"):
        p = make_patch(kind, rng(7), n_holes=12, pitch=1.6)
        res = fit(p, 15.0)
        assert abs(res.k1 - p.k1) < 1.5e-3 and abs(res.k2 - p.k2) < 1.5e-3


def test_area_weighting_agrees_on_clean_surface():
    p = make_patch("cylinder", rng(8))
    a, b = fit(p, 10.0), fit(p, 10.0, area_weighted=True)
    assert abs(a.k1 - b.k1) < 0.5e-3 and abs(a.k2 - b.k2) < 0.5e-3


# ----------------------------------------------------------------- hand scale (digits)
DIGIT = dict(radius_a=10.0, half_width=30.0, cut_offset=12.0, cut_low=-12.0)


def test_digit_radius_6mm_jet_is_usable():
    b1, rmse1, _, rmse2, ang = _errors("cylinder", 6.0, 15, noise_sd=0.2, **DIGIT)
    assert 0.0 < b1 < 0.15 * 0.1 and rmse1 < 0.15 * 0.1 and rmse2 < 0.01 and ang < 4.0


def test_digit_radius_12mm_jet_breaks_down():
    """Ball radius > digit radius: the tangent-plane height field is biased by > 20 %."""
    b1 = _errors("cylinder", 12.0, 5, **DIGIT)[0]
    assert b1 > 0.2 * 0.1


def test_implicit_quadric_exact_on_digit_without_noise():
    for kind, kw in (("cylinder", DIGIT), ("sphere", dict(radius_a=12.0, half_width=14.0))):
        p = make_patch(kind, rng(9), **kw)
        res = fit(p, 10.0, method="quadric")
        assert abs(res.k1 - p.k1) < 1e-6 and abs(res.k2 - p.k2) < 1e-6
    p = make_patch("cylinder", rng(9), **DIGIT)
    assert axial_angle_deg(fit(p, 10.0, method="quadric").dir2_xyz, p.dir2_xyz) < 1e-3


# ----------------------------------------------------------------- frame invariance
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", ("jet", "quadric"))
def test_rigid_frame_invariance(kind, method):
    if method == "quadric" and kind == "plane":
        pytest.skip("implicit quadric is degenerate on a plane (documented limitation)")
    p = make_patch(kind, rng(11), noise_sd=0.3 if method == "jet" else 0.0, n_holes=8, query_ab=(1.0, 2.0))
    rot = Rotation.from_euler("zyx", [123.0, -47.0, 15.0], degrees=True)
    p2 = rigid_transform(p, rot, np.array([412.0, -655.0, 233.0]))
    a, b = fit(p, 12.0, method=method), fit(p2, 12.0, method=method)
    assert a.n_vertices == b.n_vertices
    for f in ("k1", "k2", "mean_curvature", "gaussian_curvature", "curvedness"):
        assert getattr(a, f) == pytest.approx(getattr(b, f), abs=1e-9)
    # residual: the noise-free quadric residual is sqrt(rounding-level eigenvalue) ~ 1e-8 mm, hence the looser bound
    assert a.residual_rms_mm == pytest.approx(b.residual_rms_mm, abs=1e-6)
    R = rot.as_matrix()
    assert np.degrees(np.arccos(min(1.0, (a.normal_xyz @ R.T) @ b.normal_xyz))) < 1e-4
    if kind in ("cylinder", "saddle"):
        assert axial_angle_deg(a.dir2_xyz @ R.T, b.dir2_xyz) < 1e-4
    assert np.allclose(a.foot_xyz @ R.T + [412.0, -655.0, 233.0], b.foot_xyz, atol=1e-7)


# ----------------------------------------------------------------- boundary / hole flags, truncation
def test_flags_clean_ball():
    res = fit(make_patch("cylinder", rng(12)), 10.0)
    assert res.ball_incomplete is False and res.touches_mesh_boundary is False and res.n_boundary_vertices == 0
    assert res.area_fill_ratio == pytest.approx(1.0, abs=0.05)


def test_flags_mesh_edge_inside_ball():
    res = fit(make_patch("cylinder", rng(12), cut_offset=4.0), 10.0)
    assert res.ball_incomplete is True and res.touches_mesh_boundary is True
    assert res.area_fill_ratio < 0.8 and res.max_angular_gap_deg > 90.0
    far = fit(make_patch("cylinder", rng(12), cut_offset=8.5), 10.0)      # edge at 0.85 r: gap < 90 deg
    assert far.ball_incomplete is False and far.touches_mesh_boundary is True


def test_flags_hole_inside_ball():
    p = make_patch("plane", rng(13), n_holes=40, hole_radius=3.0)
    res = fit(p, 20.0)
    assert res.touches_mesh_boundary is True and res.area_fill_ratio < 0.95


def test_flags_none_without_faces():
    p = make_patch("cylinder", rng(12))
    res = estimate_curvature(Surface(p.points), p.query_xyz, 10.0, p.normal_xyz, method="jet", degree=2,
                             neighbourhood="euclidean", max_snap_mm=3.0, min_points=20)
    assert res.touches_mesh_boundary is None and res.area_fill_ratio is None and res.n_boundary_vertices is None
    assert res.k1 == pytest.approx(1 / 40, abs=0.6e-3)


def test_truncated_ball_degrades_gracefully():
    """Scan edge 5 mm from the query, 10 mm ball, 0.2 mm noise: error stays < 15 % of k1."""
    b1, rmse1, _, rmse2, _ = _errors("cylinder", 10.0, 15, noise_sd=0.2, cut_offset=5.0)
    assert rmse1 < 0.15 / 40 and rmse2 < 0.15 / 40


# ----------------------------------------------------------------- geodesic neighbourhood
def test_geodesic_ball_ignores_a_second_sheet():
    p = make_patch("plane", rng(14))
    n = len(p.points)
    pts = np.vstack([p.points, p.points + [0.0, 0.0, -6.0]])        # second sheet 6 mm below
    faces = np.vstack([p.faces, p.faces + n])
    s = Surface(pts, faces)
    kw = dict(method="jet", degree=2, max_snap_mm=3.0, min_points=20)
    geo = estimate_curvature(s, p.query_xyz, 10.0, p.normal_xyz, neighbourhood="geodesic", **kw)
    euc = estimate_curvature(s, p.query_xyz, 10.0, p.normal_xyz, neighbourhood="euclidean", **kw)
    assert geo.residual_rms_mm < 1e-6 and abs(geo.k1) < 1e-6 and abs(geo.k2) < 1e-6
    assert euc.residual_rms_mm > 1.0                                  # Euclidean ball mixes both sheets
    assert euc.n_vertices > geo.n_vertices


def test_geodesic_matches_euclidean_on_gentle_surface():
    p = make_patch("cylinder", rng(15))
    a, b = fit(p, 12.0), fit(p, 12.0, neighbourhood="geodesic")
    assert abs(a.k1 - b.k1) < 1.0e-3 and abs(a.k2 - b.k2) < 1.0e-3


# ----------------------------------------------------------------- fail-fast behaviour
def test_fail_fast():
    p = make_patch("cylinder", rng(16))
    s = Surface(p.points, p.faces)
    ok = dict(method="jet", degree=2, neighbourhood="euclidean", max_snap_mm=3.0, min_points=20)
    call = lambda q=p.query_xyz, r=10.0, h=p.normal_xyz, **kw: estimate_curvature(s, q, r, h, **{**ok, **kw})
    with pytest.raises(ValueError, match="sample"):
        call(r=1.5)                                         # too few neighbours
    with pytest.raises(ValueError, match="nearest sample"):
        call(q=p.query_xyz + 30.0 * p.normal_xyz)           # query off the surface
    with pytest.raises(ValueError, match="degree"):
        call(degree=5)
    with pytest.raises(ValueError, match="method"):
        call(method="spline")
    with pytest.raises(ValueError, match="quadric"):
        call(method="quadric", degree=4)
    with pytest.raises(ValueError, match="neighbourhood"):
        call(neighbourhood="knn")
    with pytest.raises(ValueError, match="min_points"):
        call(min_points=8)
    with pytest.raises(ValueError, match="radius_mm"):
        call(r=-1.0)
    with pytest.raises(ValueError, match="ambiguous"):
        call(h=p.dir1_xyz)                                  # hint lies in the tangent plane
    with pytest.raises(ValueError, match="zero"):
        call(h=np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        call(q=np.array([np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="non-finite"):
        bad = p.points.copy(); bad[0, 0] = np.inf
        Surface(bad, p.faces)
    with pytest.raises(ValueError, match="index"):
        Surface(p.points, p.faces + len(p.points))
    with pytest.raises(ValueError, match="requires a triangulation"):
        estimate_curvature(Surface(p.points), p.query_xyz, 10.0, p.normal_xyz, **{**ok, "neighbourhood": "geodesic"})
    with pytest.raises(ValueError, match="requires a triangulation"):
        estimate_curvature(Surface(p.points), p.query_xyz, 10.0, p.normal_xyz, area_weighted=True, **ok)


def test_collinear_neighbourhood_raises():
    t = np.linspace(-5, 5, 60)
    line = np.stack([t, np.zeros_like(t), np.zeros_like(t)], axis=1)
    with pytest.raises(ValueError, match="collinear"):
        estimate_curvature(Surface(line), np.zeros(3), 6.0, [0, 0, 1.0], method="jet", degree=2,
                           neighbourhood="euclidean", max_snap_mm=1.0, min_points=20)


# ----------------------------------------------------------------- region summaries, long axis
def _ellipse(a, b, angle_deg, n=200):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    x, y = a * np.cos(t), b * np.sin(t)
    return np.stack([c * x - s * y, s * x + c * y], axis=1)


def test_long_axis_from_contour_exact_ellipse():
    xy = _ellipse(15.0, 6.0, 30.0)
    axis, elong = long_axis_from_contour(np.column_stack([xy, np.zeros(len(xy))]), [0, 0, 1.0])
    assert elong == pytest.approx(2.5, rel=1e-3)
    assert axial_angle_deg(axis, [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0]) < 0.05
    with pytest.raises(ValueError):
        long_axis_from_contour(np.zeros((5, 3)), [0, 0, 1.0])            # zero area


def test_long_axis_from_vertices():
    g = rng(17)
    pts = np.column_stack([g.uniform(-15, 15, 4000), g.uniform(-5, 5, 4000), np.zeros(4000)])
    axis, elong = long_axis_from_vertices(pts, np.ones(4000), [0, 0, 1.0])
    assert elong == pytest.approx(3.0, rel=0.05) and axial_angle_deg(axis, [1.0, 0, 0]) < 2.0


def test_mean_axial_direction_ignores_sign():
    d = np.array([[1.0, 0, 0], [-1.0, 0, 0], [1.0, 0.02, 0], [-1.0, 0.02, 0]])
    axis, coh = mean_axial_direction(d, np.ones(4))
    assert axial_angle_deg(axis, [1.0, 0, 0]) < 1.0 and coh > 0.99
    with pytest.raises(ValueError):
        mean_axial_direction(d, -np.ones(4))


@pytest.mark.parametrize("angle_deg", (0.0, 30.0, 90.0))
def test_region_summary_on_cylinder(angle_deg):
    """Elliptic RF (15 x 6 mm semi-axes) on a cylinder of radius 40 mm whose axis is y.
    angle_deg is measured from the cylinder axis in the unrolled (isometric) parameter plane."""
    p = make_patch("cylinder", rng(18), noise_sd=0.1)
    s = Surface(p.points, p.faces)
    R = 40.0
    a_par = R * np.arctan2(p.points[:, 0], p.points[:, 2] + R)       # arc-length coordinate
    b_par = p.points[:, 1]
    th = np.radians(angle_deg)
    along = np.sin(th) * a_par + np.cos(th) * b_par                    # RF long axis coordinate
    across = np.cos(th) * a_par - np.sin(th) * b_par
    region = np.flatnonzero((along / 15.0) ** 2 + (across / 6.0) ** 2 <= 1.0)
    S = region_curvature_summary(s, region, 8.0, p.interior_xyz, "interior", method="jet", degree=2,
                                 neighbourhood="euclidean", min_points=20)
    assert S.k1_mean == pytest.approx(1 / R, rel=0.08) and abs(S.k2_mean) < 2e-3
    assert S.k1_median == pytest.approx(1 / R, rel=0.08)
    assert S.region_area_mm2 == pytest.approx(np.pi * 15 * 6, rel=0.05)
    assert S.min_curv_dir_coherence > 0.9
    assert axial_angle_deg(S.min_curv_dir_xyz, [0, 1.0, 0]) < 2.0
    assert S.angle_long_axis_vs_min_curv_deg == pytest.approx(angle_deg, abs=4.0)
    assert S.elongation == pytest.approx(2.5, rel=0.12)
    assert S.frac_area_touching_mesh_boundary == 0.0 and S.frac_area_ball_incomplete == 0.0
    # exterior reference (a "camera" 600 mm above the patch) gives the same orientation
    S2 = region_curvature_summary(s, region, 8.0, np.array([0.0, 0.0, 600.0]), "exterior", method="jet", degree=2,
                                  neighbourhood="euclidean", min_points=20)
    assert S2.k1_mean == pytest.approx(S.k1_mean, abs=1e-12)


def test_region_summary_fail_fast():
    p = make_patch("cylinder", rng(19))
    s = Surface(p.points, p.faces)
    kw = dict(method="jet", degree=2, neighbourhood="euclidean", min_points=20)
    with pytest.raises(ValueError, match="duplicates"):
        region_curvature_summary(s, np.array([1, 1, 2, 3]), 8.0, p.interior_xyz, "interior", **kw)
    with pytest.raises(ValueError, match="reference_side"):
        region_curvature_summary(s, np.array([1, 2, 3]), 8.0, p.interior_xyz, "inside", **kw)
    with pytest.raises(ValueError, match="outside"):
        region_curvature_summary(s, np.array([1, 2, 10**7]), 8.0, p.interior_xyz, "interior", **kw)
    with pytest.raises(ValueError, match="triangulation"):
        region_curvature_summary(Surface(p.points), np.array([1, 2, 3]), 8.0, p.interior_xyz, "interior", **kw)


# ----------------------------------------------------------------- predictor columns (configured settings)
def _settings():
    """Estimator settings of the shipped config, as keyword arguments."""
    c = load_config(DEFAULT_CONFIG_PATH).curvature
    return dict(method=c.method, degree=c.degree, neighbourhood=c.neighbourhood, min_points=c.min_points,
                max_snap_mm=c.max_snap_mm, min_hint_cosine=c.min_hint_cosine), c


def test_skin_curvature_columns_on_arm_scale_cylinder():
    kw, c = _settings()
    p = make_patch("cylinder", rng(20))
    cols = skin_curvature_columns(
        Surface(p.points, p.faces), p.query_xyz, p.interior_xyz, "interior", primary_radius_mm=c.primary_radius_mm,
        sensitivity_radii_mm=c.sensitivity_radii_mm, scale_ratio_radii_mm=c.scale_ratio_radii_mm, **kw)
    assert set(cols) == {
        "skin_k1_r8", "skin_k2_r8", "skin_mean_curv_r8", "skin_gauss_curv_r8", "skin_curvedness_r8",
        "skin_shape_index_r8", "skin_shape_index_defined_r8", "skin_anisotropy_r8", "skin_k1_r6", "skin_k2_r6",
        "skin_k1_r12", "skin_k2_r12", "skin_k1_scale_ratio", "skin_k1_scale_ratio_defined",
        "skin_fit_n_vertices_r8", "skin_fit_resid_mm_r8", "skin_r_times_kmax_r8", "skin_edge_dist_mm",
        "skin_ball_fill_r8", "skin_ball_incomplete_r8", "skin_ball_touches_edge_r8",
    }
    for name in ("skin_k1_r6", "skin_k1_r8", "skin_k1_r12"):
        assert cols[name] == pytest.approx(1 / 40, abs=0.6e-3)
    assert abs(cols["skin_k2_r8"]) < 0.6e-3
    assert cols["skin_mean_curv_r8"] == pytest.approx(0.5 * (cols["skin_k1_r8"] + cols["skin_k2_r8"]))
    assert cols["skin_anisotropy_r8"] == pytest.approx(cols["skin_k1_r8"] - cols["skin_k2_r8"])
    assert cols["skin_shape_index_defined_r8"] is True and cols["skin_shape_index_r8"] == pytest.approx(0.5, abs=0.02)
    assert cols["skin_k1_scale_ratio_defined"] is True and 1.0 <= cols["skin_k1_scale_ratio"] < 1.05
    assert cols["skin_r_times_kmax_r8"] == pytest.approx(8.0 * cols["skin_k1_r8"])
    # disc of half-width 45 mm: the nearest edge vertex lies round the cylinder, chord 2 R sin(45 / 2R) = 42.7 mm
    assert cols["skin_edge_dist_mm"] == pytest.approx(42.7, abs=2.0)
    assert cols["skin_ball_incomplete_r8"] is False and cols["skin_ball_touches_edge_r8"] is False
    assert cols["skin_ball_fill_r8"] == pytest.approx(1.0, abs=0.05)
    assert cols["skin_fit_n_vertices_r8"] > 20 and cols["skin_fit_resid_mm_r8"] < 0.01


def test_skin_curvature_columns_digit_bias_is_upward_and_bounded():
    """10 mm cylinder (a digit): the 8 mm jet overestimates k1, by less than 30 %."""
    kw, c = _settings()
    p = make_patch("cylinder", rng(21), radius_a=10.0, half_width=30.0, cut_offset=12.0, cut_low=-12.0)
    cols = skin_curvature_columns(
        Surface(p.points, p.faces), p.query_xyz, p.interior_xyz, "interior", primary_radius_mm=c.primary_radius_mm,
        sensitivity_radii_mm=c.sensitivity_radii_mm, scale_ratio_radii_mm=c.scale_ratio_radii_mm, **kw)
    assert 0.1 < cols["skin_k1_r8"] < 0.13
    assert cols["skin_k1_r6"] < cols["skin_k1_r8"] < cols["skin_k1_r12"]
    assert cols["skin_r_times_kmax_r8"] > 0.8                                   # flagged as overestimated
    assert cols["skin_edge_dist_mm"] == pytest.approx(11.3, abs=1.5)                # chord of the 12 mm arc
    assert cols["skin_ball_touches_edge_r8"] is False


def test_skin_curvature_columns_flag_undefined_outcomes_on_a_plane():
    kw, c = _settings()
    p = make_patch("plane", rng(22))
    cols = skin_curvature_columns(
        Surface(p.points, p.faces), p.query_xyz, np.array([0.0, 0.0, 600.0]), "exterior",
        primary_radius_mm=c.primary_radius_mm, sensitivity_radii_mm=c.sensitivity_radii_mm,
        scale_ratio_radii_mm=c.scale_ratio_radii_mm, **kw)
    assert cols["skin_shape_index_defined_r8"] is False and np.isnan(cols["skin_shape_index_r8"])
    assert cols["skin_k1_scale_ratio_defined"] is False and np.isnan(cols["skin_k1_scale_ratio"])
    assert abs(cols["skin_k1_r8"]) < 1e-9 and abs(cols["skin_k2_r8"]) < 1e-9


def test_skin_curvature_columns_fail_fast():
    kw, c = _settings()
    p = make_patch("cylinder", rng(23))
    s = Surface(p.points, p.faces)
    with pytest.raises(ValueError, match="must contain primary_radius_mm"):
        skin_curvature_columns(s, p.query_xyz, p.interior_xyz, "interior", primary_radius_mm=8.0,
                               sensitivity_radii_mm=(6.0, 12.0), scale_ratio_radii_mm=(6.0, 12.0), **kw)
    with pytest.raises(ValueError, match="repeats primary_radius_mm"):
        skin_curvature_columns(s, p.query_xyz, p.interior_xyz, "interior", primary_radius_mm=8.0,
                               sensitivity_radii_mm=(8.0, 12.0), scale_ratio_radii_mm=(8.0, 12.0), **kw)
    with pytest.raises(ValueError, match="reference_side"):
        skin_curvature_columns(s, p.query_xyz, p.interior_xyz, "inside", primary_radius_mm=8.0,
                               sensitivity_radii_mm=(6.0,), scale_ratio_radii_mm=(8.0,), **kw)
    with pytest.raises(ValueError, match="requires a triangulation"):
        skin_curvature_columns(Surface(p.points), p.query_xyz, p.interior_xyz, "interior", primary_radius_mm=8.0,
                               sensitivity_radii_mm=(6.0,), scale_ratio_radii_mm=(8.0,), **kw)


def test_rf_region_columns_on_cylinder_with_a_scan_edge():
    """Elliptic region (15 x 6 mm semi-axes, long axis along the cylinder axis) on a 40 mm
    cylinder whose scan edge runs 10 mm from the region centre."""
    kw, c = _settings()
    p = make_patch("cylinder", rng(24), noise_sd=0.1, cut_offset=10.0)
    s = Surface(p.points, p.faces)
    a_par = 40.0 * np.arctan2(p.points[:, 0], p.points[:, 2] + 40.0)
    region = np.flatnonzero((p.points[:, 1] / 15.0) ** 2 + (a_par / 6.0) ** 2 <= 1.0)
    cols = rf_region_curvature_columns(
        s, region, p.query_xyz, p.interior_xyz, "interior", radius_mm=c.primary_radius_mm,
        edge_band_mm=c.edge_band_mm, **kw)
    assert set(cols) == {
        "rf_long_axis_vs_min_curv_deg_r8", "rf_elongation_3d", "rf_k1_median_r8", "rf_k2_median_r8",
        "rf_min_curv_dir_coherence_r8", "rf_frac_area_used_r8", "rf_frac_area_within_5mm_of_edge",
    }
    assert cols["rf_k1_median_r8"] == pytest.approx(1 / 40, rel=0.15) and abs(cols["rf_k2_median_r8"]) < 3e-3
    assert cols["rf_long_axis_vs_min_curv_deg_r8"] < 5.0 and cols["rf_elongation_3d"] == pytest.approx(2.5, rel=0.12)
    assert cols["rf_min_curv_dir_coherence_r8"] > 0.8
    # edge at a = 10: the strip a >= 2 of the ellipse is closer than 8 mm; the strip a >= 5 (4 % of the area) is
    # closer than 5 mm to an ideal edge, more to the sampled one, whose vertices sit up to one pitch inside
    assert 0.5 < cols["rf_frac_area_used_r8"] < 0.9
    assert 0.03 < cols["rf_frac_area_within_5mm_of_edge"] < 0.15
    # the exact contour gives the same axis as the vertex set
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    a, b = 6.0 * np.cos(t), 15.0 * np.sin(t)
    contour = np.stack([40.0 * np.sin(a / 40.0), b, 40.0 * np.cos(a / 40.0) - 40.0], axis=1)
    with_contour = rf_region_curvature_columns(
        s, region, p.query_xyz, p.interior_xyz, "interior", radius_mm=c.primary_radius_mm,
        edge_band_mm=c.edge_band_mm, contour_xyz=contour, **kw)
    assert with_contour["rf_long_axis_vs_min_curv_deg_r8"] < 5.0
    assert with_contour["rf_elongation_3d"] == pytest.approx(2.5, rel=0.03)
    assert with_contour["rf_k1_median_r8"] == cols["rf_k1_median_r8"]


def test_rf_region_columns_fail_fast():
    kw, c = _settings()
    p = make_patch("cylinder", rng(25), cut_offset=4.0)
    s = Surface(p.points, p.faces)
    near_edge = np.flatnonzero(np.linalg.norm(p.points - p.query_xyz, axis=1) < 3.0)
    with pytest.raises(ValueError, match="from the scan edge"):
        rf_region_curvature_columns(s, near_edge, p.query_xyz, p.interior_xyz, "interior", radius_mm=8.0,
                                    edge_band_mm=5.0, **kw)
    with pytest.raises(ValueError, match="duplicates"):
        rf_region_curvature_columns(s, np.array([1, 1, 2]), p.query_xyz, p.interior_xyz, "interior",
                                    radius_mm=8.0, edge_band_mm=5.0, **kw)
    with pytest.raises(ValueError, match="edge_band_mm"):
        rf_region_curvature_columns(s, near_edge, p.query_xyz, p.interior_xyz, "interior", radius_mm=8.0,
                                    edge_band_mm=0.0, **kw)


# ----------------------------------------------------------------- scan edge, camera position
def test_boundary_distance():
    p = make_patch("plane", rng(26), cut_offset=10.0)
    s = Surface(p.points, p.faces)
    d = boundary_distance_mm(s, np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [-20.0, 0.0, 0.0]]))
    assert d[0] == pytest.approx(10.0, abs=1.0) and d[1] < 1.0 and d[2] == pytest.approx(25.0, abs=1.5)
    with pytest.raises(ValueError, match="requires a triangulation"):
        boundary_distance_mm(Surface(p.points), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="finite"):
        boundary_distance_mm(s, np.array([[np.nan, 0.0, 0.0]]))
    tetra = Surface(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 2, 2]]),
                    np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]))
    with pytest.raises(ValueError, match="no boundary edge"):
        boundary_distance_mm(tetra, np.zeros((1, 3)))


def test_rigid_motion_recovers_the_camera_position():
    g = rng(27)
    cam_frame = g.uniform(-50, 50, size=(400, 3)) + [0.0, 0.0, 600.0]
    rot = Rotation.from_euler("zyx", [100.0, -40.0, 20.0], degrees=True).as_matrix()
    shift = np.array([30.0, -12.0, 5.0])
    pipeline_frame = np.round((cam_frame @ rot.T + shift) / 0.1) * 0.1          # stored at 0.1 mm
    R, t, residual = rigid_motion(cam_frame, pipeline_frame, max_residual_mm=0.2)
    assert np.allclose(R, rot, atol=1e-4) and np.allclose(t, shift, atol=0.05) and residual < 0.1
    with pytest.raises(ValueError, match="largest residual"):
        rigid_motion(cam_frame, pipeline_frame * [1.0, 1.0, 1.2], max_residual_mm=0.2)
    with pytest.raises(ValueError, match="reflection"):
        rigid_motion(cam_frame, cam_frame * [1.0, 1.0, -1.0], max_residual_mm=0.2)
    with pytest.raises(ValueError, match="matched"):
        rigid_motion(cam_frame, pipeline_frame[:-1], max_residual_mm=0.2)
    # A flat cloud fits its mirror image as well as itself; the proper rotation is still returned.
    flat = cam_frame * [1.0, 1.0, 0.0] + [0.0, 0.0, 600.0]
    R_flat, t_flat, residual_flat = rigid_motion(flat, flat @ rot.T + shift, max_residual_mm=0.2)
    assert np.allclose(R_flat, rot, atol=1e-9) and np.allclose(t_flat, shift, atol=1e-6) and residual_flat < 1e-9
    assert np.linalg.det(R_flat) == pytest.approx(1.0)


def test_fit_failures_carry_a_reason_code():
    """What depends on the surface around the query raises CurvatureFitError with its reason;
    what depends on the arguments stays a plain ValueError."""
    p = make_patch("plane", rng(31), half_width=30.0, pitch=1.3)
    surface = Surface(p.points, p.faces)
    common = dict(method="jet", degree=2, neighbourhood="euclidean", max_snap_mm=3.0, min_points=20)
    with pytest.raises(CurvatureFitError) as too_few:
        estimate_curvature(surface, p.query_xyz, 2.0, p.normal_xyz, **common)
    assert too_few.value.reason is FitFailure.TOO_FEW_POINTS and isinstance(too_few.value, ValueError)
    with pytest.raises(CurvatureFitError) as ambiguous:
        estimate_curvature(surface, p.query_xyz, 8.0, np.array([1.0, 0.0, 0.0]), **common)
    assert ambiguous.value.reason is FitFailure.AMBIGUOUS_ORIENTATION
    line = Surface(np.column_stack([np.linspace(-10, 10, 60), np.zeros(60), np.zeros(60)]))
    with pytest.raises(CurvatureFitError) as collinear:
        estimate_curvature(line, np.zeros(3), 8.0, np.array([0.0, 0.0, 1.0]), **common)
    assert collinear.value.reason is FitFailure.COLLINEAR_NEIGHBOURHOOD
    with pytest.raises(ValueError, match="radius_mm") as argument:
        estimate_curvature(surface, p.query_xyz, -1.0, p.normal_xyz, **common)
    assert not isinstance(argument.value, CurvatureFitError)
    assert {f.value for f in FitFailure} == {
        "too_few_points_in_ball", "collinear_neighbourhood", "ambiguous_outward_orientation", "degenerate_quadric_fit",
        "ill_conditioned_fit", "empty_outer_annulus"}
