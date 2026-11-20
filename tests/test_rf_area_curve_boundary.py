"""Known-answer and fail-fast tests for the ``area_curve`` boundary method.

Synthetic maps follow the prototype walkthrough (``rfb/area_curve_walkthrough``):
an elliptic hill (U semi-axis x1.2, V / 1.2) with a 30 Hz plateau to r = 3 mm, a
linear fall to 10 Hz at 8 mm, Gaussian noise SD 1 Hz (seed 7), on non-square
0.5 x 0.8 mm cells; observed region = disk of radius 16 mm centred at U = +3 mm.
Expected numbers are those of the prototype ``rfb/methods/area_curve.py`` on the
identical input (the port is checked against it bit-for-bit on real data
separately).
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.contract import validate_contour
from analysis.receptive_field_mapping.boundary.methods.area_curve import (
    AREA_CURVE_SCHEMA,
    AreaCurveMethod,
    area_curve_params_from_schema,
    grid_cell_mm,
)
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import (
    LEVEL_ORDER,
    AreaCurveParams,
    AreaCurveUnavailable,
    compute_area_curve,
    fit_pl,
    sg_landmark_t,
    smooth_nan,
)
from analysis.receptive_field_mapping.metrics.rf_level_set_geometry import (
    merge_tree,
    merge_tree_area,
)

CELL = (0.5, 0.8)
ELL = 1.2
_U = np.arange(-20.0, 24.0 + 1e-9, CELL[0])
_V = np.arange(-18.0, 18.0 + 1e-9, CELL[1])
UU, VV = np.meshgrid(_U, _V, indexing="ij")
R_ELL = np.sqrt((UU / ELL) ** 2 + (VV * ELL) ** 2)
VALID_MAIN = (UU - 3.0) ** 2 + VV ** 2 <= 16.0 ** 2


def profile_main(r):
    return np.interp(r, [0, 3, 8, 1e3], [30, 30, 10, 10])


def profile_fail(r):  # still descending when the data end (r = 9 mm)
    return np.interp(r, [0, 3, 16, 1e3], [30, 30, 10, 10])


def build(profile, valid, noise_sd=1.0, seed=7):
    z = profile(R_ELL) + np.random.default_rng(seed).normal(0.0, noise_sd, UU.shape)
    return np.where(valid, z, np.nan)


def run(z, **kw) -> object:
    return compute_area_curve(z, CELL, AreaCurveParams(**kw))


def two_peak_map():
    r1 = np.sqrt((UU + 8.0) ** 2 + VV ** 2)
    r2 = np.sqrt((UU - 10.0) ** 2 + VV ** 2)
    z = np.interp(r1, [0, 2.5, 7, 1e3], [30, 30, 8, 8]) + np.interp(r2, [0, 2.5, 6, 1e3], [22, 22, 0, 0])
    return z + np.random.default_rng(3).normal(0.0, 0.5, UU.shape)


def assert_nested(masks):
    for a, b in zip(LEVEL_ORDER[:-1], LEVEL_ORDER[1:]):
        assert not (masks[a] & ~masks[b]).any(), f"{a} not inside {b}"


# --------------------------------------------------------------------------- known answers
def test_walkthrough_pl3_breakpoints_and_levels():
    res = run(build(profile_main, VALID_MAIN))
    d = res.per_peak[0]["diag"]
    lf = d["level_fit"]
    assert lf["method"] == "pl3"
    b1, b2 = lf["pl3"]["breaks"]
    # ideal profile: shoulder 3 mm, toe 8 mm; smoothing (sigma 2 mm) rounds both
    assert b1 == pytest.approx(2.6109120778545414, abs=1e-9)
    assert b2 == pytest.approx(8.58914349229207, abs=1e-9)
    assert lf["foot_detected"] and not d["foot_censored"]
    assert d["saturated"] and d["r_sat_mm"] == pytest.approx(14.9594, abs=1e-4)
    assert lf["r_mid"] == pytest.approx(5.257, abs=1e-3)
    expect = {"core": 26.2871, "mid": 19.4990, "foot": 11.7903}
    for k, v in expect.items():
        assert res.levels[k] == pytest.approx(v, abs=1e-4)
    assert {k: int(m.sum()) for k, m in res.masks.items()} == {"core": 54, "mid": 218, "foot": 580}
    assert_nested(res.masks)
    assert res.level_censored == {"core": False, "mid": False, "foot": False}
    assert len(res.peaks) == 1


@pytest.mark.parametrize("seed", range(1, 9))
@pytest.mark.parametrize("multi_peak", [False, True])
def test_nesting_and_breakpoints_over_seeds(seed, multi_peak):
    res = run(build(profile_main, VALID_MAIN, seed=seed), multi_peak=multi_peak)
    assert_nested(res.masks)
    assert res.levels["core"] >= res.levels["mid"] >= res.levels["foot"]
    lf = res.per_peak[0]["diag"]["level_fit"]
    b1, b2 = lf["pl3"]["breaks"]
    assert 2.5 <= b1 <= 2.7 and 8.45 <= b2 <= 8.6  # prototype seeds 1-8: 2.55-2.67, 8.48-8.59
    assert lf["foot_detected"]


def test_censored_foot_when_data_end_mid_slope():
    valid = UU ** 2 + VV ** 2 <= 9.0 ** 2
    res = run(build(profile_fail, valid))
    d = res.per_peak[0]["diag"]
    assert not d["level_fit"]["foot_detected"]
    assert d["foot_censored"] and res.level_censored["foot"]
    assert d["level_fit"]["pl2"] is not None  # PL3 foot rejected -> PL2 refit
    assert d["censored_frac"]["foot"] == pytest.approx(0.5294117647058824)
    expect = {"core": 28.51132203454396, "mid": 24.886923377087708, "foot": 22.896095476539557}
    for k, v in expect.items():
        assert res.levels[k] == pytest.approx(v, abs=1e-9)
    assert_nested(res.masks)


@pytest.mark.parametrize(
    "level_method, levels, sizes",
    [
        ("sg", (26.8936, 19.8592, 13.1381), (37, 202, 470)),
        ("deriv", (26.9816, 19.4990, 12.4323), (33, 218, 528)),
        ("logistic", (25.0417, 19.6644, 14.0619), (77, 214, 420)),
    ],
)
def test_level_method_variants(level_method, levels, sizes):
    res = run(build(profile_main, VALID_MAIN), level_method=level_method)
    for k, v in zip(LEVEL_ORDER, levels):
        assert res.levels[k] == pytest.approx(v, abs=1e-4)
    assert tuple(int(res.masks[k].sum()) for k in LEVEL_ORDER) == sizes
    assert_nested(res.masks)
    assert not res.level_censored["foot"]


def test_two_peaks_main_hill_vs_all_peaks():
    z = two_peak_map()
    main = run(z)
    assert main.peaks == ((24, 22),)
    assert tuple(int(main.masks[k].sum()) for k in LEVEL_ORDER) == (37, 159, 446)
    multi = run(z, multi_peak=True)
    assert multi.peaks == ((24, 22), (60, 23))
    assert tuple(int(multi.masks[k].sum()) for k in LEVEL_ORDER) == (56, 282, 859)
    assert multi.levels["foot"] == pytest.approx(9.904907968788198, abs=1e-9)
    assert_nested(multi.masks)
    # the secondary hill gets its own core, which the main-hill variant does not draw
    assert multi.masks["core"][60, 23] and not main.masks["foot"][60, 23]


def test_smoothing_sigma_is_per_axis_in_mm():
    z = np.zeros((41, 41))
    z[20, 20] = 1.0
    valid = np.ones_like(z, bool)
    s = smooth_nan(z, valid, 2.0, (0.5, 1.0))
    # sigma 4 cells along axis 0, 2 cells along axis 1 -> wider along axis 0
    assert s[24, 20] > s[20, 24] * 0.99 and s[28, 20] > s[20, 28]
    assert np.isnan(smooth_nan(np.where(valid, z, np.nan), valid & (np.arange(41)[:, None] < 30),
                               1.0, (1.0, 1.0))[35, 0])


def test_merge_tree_area_matches_merge_tree_and_counts_component():
    z = two_peak_map()
    region = np.ones(z.shape, bool)
    track = 24 * z.shape[1] + 22
    mt = merge_tree_area(z, region, track=track)
    assert mt["peaks"] == merge_tree(z, region)
    assert mt["area_track"][-1] == region.sum()
    assert np.all(np.diff(mt["area_track"]) >= 0)
    assert np.all(np.diff(mt["values"]) <= 0)
    with pytest.raises(ValueError, match="outside the region"):
        merge_tree_area(z, np.zeros(z.shape, bool) | (np.arange(z.shape[0])[:, None] > 50), track=track)


def test_sg_landmarks_ordered():
    for p in (2.5, 4.0, 8.0):
        lt = sg_landmark_t(p)
        assert 0.0 <= lt["core"] < lt["mid"] < lt["foot"]
    assert sg_landmark_t(2.0)["core"] == 0.0


def test_fit_pl_recovers_breakpoints_of_a_clean_profile():
    r = np.linspace(0.0, 15.0, 151)
    t = profile_main(r)
    fit = fit_pl(r, t, 3, 1.0)
    assert fit["breaks"] == pytest.approx((3.0, 8.0), abs=0.11)


# --------------------------------------------------------------------------- method adapter
def _method_inputs(z):
    return UU, VV, z  # grid in mm -> uv_to_mm = 1


def test_method_levels_match_metric_and_primary_is_foot():
    z = build(profile_main, VALID_MAIN)
    c = AreaCurveMethod().compute(*_method_inputs(z), uv_to_mm=1.0)
    validate_contour(c)
    assert c.method_name == "area_curve" and c.primary_level == "foot"
    assert list(c.levels) == list(LEVEL_ORDER)
    res = run(z)
    for k in LEVEL_ORDER:
        np.testing.assert_array_equal(c.levels[k].mask, res.masks[k])
        assert c.levels[k].level_value == pytest.approx(res.levels[k], abs=1e-9)
    np.testing.assert_array_equal(c.contour_uv, c.levels["foot"].contour_uv)
    assert c.area_uv == c.levels["foot"].area_uv
    # foot area (uv_to_mm = 1 -> mm^2) ~ pixel area of the mask
    assert c.area_uv == pytest.approx(580 * 0.4, rel=0.1)
    assert c.has_diagnostic("area_curve_curve_t")
    assert c.diagnostic_fields["area_curve_r_levels_mm"][1] == pytest.approx(5.257, abs=1e-3)


def test_method_uv_scale_converts_cells_to_mm():
    """Same map on a grid in UV units with uv_to_mm = 4 gives the same masks."""
    z = build(profile_main, VALID_MAIN)
    c_mm = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0)
    c_uv = AreaCurveMethod().compute(UU / 4.0, VV / 4.0, z, uv_to_mm=4.0)
    for k in LEVEL_ORDER:
        np.testing.assert_array_equal(c_uv.levels[k].mask, c_mm.levels[k].mask)
    assert grid_cell_mm(UU / 4.0, VV / 4.0, 4.0) == pytest.approx(CELL)


def test_method_primary_level_and_censoring_flags():
    valid = UU ** 2 + VV ** 2 <= 9.0 ** 2
    z = build(profile_fail, valid)
    c = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0, area_curve_primary_level="core")
    validate_contour(c)
    assert c.primary_level == "core"
    np.testing.assert_array_equal(c.contour_uv, c.levels["core"].contour_uv)
    assert c.levels["foot"].censored and not c.levels["core"].censored
    # the censored foot traces the data edge: most of its vertices are flagged
    assert c.levels["foot"].censored_vertices.mean() > 0.3
    assert not c.levels["core"].censored_vertices.any()


def test_method_all_peaks_reports_islands():
    z = two_peak_map()
    main = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0)
    multi = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0, area_curve_multi_peak=True)
    validate_contour(main)
    validate_contour(multi)
    assert all(len(main.levels[k].islands_uv) == 0 for k in LEVEL_ORDER)
    assert len(multi.levels["core"].islands_uv) == 1
    assert multi.diagnostic_fields["area_curve_peaks_uv"].shape == (2, 2)


def test_method_returns_none_when_data_cannot_support_it():
    m = AreaCurveMethod()
    assert m.compute(UU, VV, np.full(UU.shape, np.nan), uv_to_mm=1.0) is None
    tiny = np.full(UU.shape, np.nan)
    tiny[40:43, 20:23] = 5.0 + np.arange(9).reshape(3, 3)
    assert m.compute(UU, VV, tiny, uv_to_mm=1.0) is None


# --------------------------------------------------------------------------- fail fast
@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(level_method="spline"), "level_method"),
        (dict(n_r=5), "n_r"),
        (dict(n_r=150.0), "n_r"),
        (dict(sat_frac=0.0), "sat_frac"),
        (dict(cens_frac=1.5), "cens_frac"),
        (dict(sigma_mm=-1.0), "sigma_mm"),
        (dict(sigma_mm=True), "sigma_mm"),
        (dict(min_seg_mm=0.0), "min_seg_mm"),
        (dict(n_sat_probe=1), "n_sat_probe"),
        (dict(prom_frac=2.0), "prom_frac"),
        (dict(multi_peak=1), "multi_peak"),
        (dict(flat_ratio=float("nan")), "flat_ratio"),
    ],
)
def test_params_validation(kw, match):
    with pytest.raises(ValueError, match=match):
        AreaCurveParams(**kw)


def test_method_fail_fast():
    z = build(profile_main, VALID_MAIN)
    m = AreaCurveMethod()
    with pytest.raises(ValueError, match="uv_to_mm"):
        m.compute(UU, VV, z)
    with pytest.raises(ValueError, match="uv_to_mm"):
        m.compute(UU, VV, z, uv_to_mm=0.0)
    with pytest.raises(TypeError, match="uv_to_mm"):
        m.compute(UU, VV, z, uv_to_mm="1")
    with pytest.raises(ValueError, match="unknown parameter"):
        m.compute(UU, VV, z, uv_to_mm=1.0, nested_sigma_min_mm=4.0)
    with pytest.raises(ValueError, match="area_curve_primary_level"):
        m.compute(UU, VV, z, uv_to_mm=1.0, area_curve_primary_level="halo")
    with pytest.raises(ValueError, match="area_curve_n_r must be int"):
        m.compute(UU, VV, z, uv_to_mm=1.0, area_curve_n_r="150")
    with pytest.raises(ValueError, match="does not match the grid"):
        m.compute(UU, VV, z[:-1], uv_to_mm=1.0)
    with pytest.raises(ValueError, match="regular"):
        m.compute(UU[::-1], VV, z, uv_to_mm=1.0)  # decreasing U axis
    with pytest.raises(TypeError, match="AreaCurveParams"):
        compute_area_curve(z, CELL, {"sigma_mm": 2.0})
    with pytest.raises(ValueError, match="cell_mm"):
        compute_area_curve(z, (0.5, -1.0), AreaCurveParams())


def test_schema_defaults_equal_params_defaults():
    """The ParamSpec defaults and the AreaCurveParams defaults are the same numbers,
    and they equal the prototype's DEFAULTS (+ n_sat_probe = 60, multi_peak False)."""
    resolved = {s.key: s.default for s in AREA_CURVE_SCHEMA}
    assert area_curve_params_from_schema(resolved) == AreaCurveParams()
    assert AreaCurveParams() == AreaCurveParams(
        sigma_mm=2.0, level_method="pl3", n_r=150, sat_frac=0.5, cens_frac=0.5,
        flat_ratio=0.35, min_foot_mm=2.0, sigma_r_mm=1.0, min_seg_mm=1.0, n_sat_probe=60,
        prom_frac=0.2, prom_noise_k=3.0, min_peak_area_mm2=20.0, fill_holes=True,
        multi_peak=False,
    )
    assert resolved["area_curve_primary_level"] == "foot"
    # YAML integers for float knobs are accepted as the same number
    resolved["area_curve_sigma_mm"] = 2
    assert area_curve_params_from_schema(resolved).sigma_mm == 2.0


def test_three_level_figure_renders(tmp_path):
    from analysis.receptive_field_mapping.rendering.rf_nested_levels_renderer import (
        render_level_contours_figure,
    )

    valid = UU ** 2 + VV ** 2 <= 9.0 ** 2
    z = build(profile_fail, valid)
    c = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0)
    out = tmp_path / "S_rf_area_curve_all.png"
    render_level_contours_figure(UU, VV, z, c, uv_to_mm=1.0, title="S all", output_path=out,
                                 cmap="inferno")
    assert out.exists() and out.stat().st_size > 0
