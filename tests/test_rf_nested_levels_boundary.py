"""Synthetic known-answer tests of the ``nested_levels`` boundary method.

Sessions come from :mod:`nested_levels_fixtures`: per-touch data aggregated into
the published map exactly as the pipeline does, on NON-SQUARE cells (1.2 x 1.5 mm).
Truth = closed-form landmark radii of the super-Gaussian hill.

Covers: radii on non-square cells and 1:3 anisotropy; nesting over a sweep of
seeds / SNR / multi_peak; per-vertex censoring only on cut segments; two-peak
basin confinement; every fail-fast ValueError; determinism of the bootstrap seed.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.contract import validate_contour
from analysis.receptive_field_mapping.boundary.methods.nested_levels import (
    NestedLevelsMethod,
    nested_params_from_schema,
)
from analysis.receptive_field_mapping.boundary.vertex_context import (
    GestureVertexContext,
    TouchResponseMatrices,
)
from analysis.receptive_field_mapping.metrics.rf_nested_levels_boundary import (
    LEVEL_ORDER,
    NestedLevelsParams,
    compute_nested_levels,
)
from nested_levels_fixtures import default_nested_params, synthetic_session, truth_radii

_CELL_AREA = 1.2 * 1.5
_C = (60.0, 60.0)
_METHOD = NestedLevelsMethod()


def _run(hills, params=None, **session_kw):
    gu, gv, gz, ctx, info = synthetic_session(hills, **session_kw)
    c = _METHOD.compute(gu, gv, gz, vertex_context=ctx, **(params or default_nested_params()))
    return c, (gu, gv, gz, ctx, info)


def _r_eq(mask):
    return float(np.sqrt(mask.sum() * _CELL_AREA / np.pi))


def _dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


# --------------------------------------------------------------------------- radii
@pytest.mark.parametrize(
    "hill, rel_tol",
    [
        (dict(w=10.0, p=4.0, A=40.0, center=_C), 0.03),
        (dict(w=10.0, p=8.0, A=40.0, center=_C), 0.03),
        # 1:3 anisotropy (axes 0.577 : 1.732), rotated 30 deg; area-preserving radius
        (dict(w=10.0, p=4.0, A=40.0, center=_C, axes=(0.577, 1.732), angle_deg=30.0), 0.08),
    ],
    ids=["iso_p4", "mesa_p8", "aniso_1to3"],
)
@pytest.mark.parametrize("snr", [20.0, 8.0])
def test_radii_match_closed_form(hill, rel_tol, snr):
    c, (_, _, _, _, info) = _run([hill], snr=snr, seed=0)
    assert c is not None
    validate_contour(c)
    truth = truth_radii(hill["w"], hill["p"])
    for k in LEVEL_ORDER:
        assert _r_eq(c.levels[k].mask) == pytest.approx(truth[k], rel=rel_tol), k
        # the mask follows the hill's (elliptical) shape, not a disc
        truth_mask = info["rhos"][0] <= truth[k]
        assert _dice(c.levels[k].mask, truth_mask) >= 0.85, k
    assert c.levels["foot"].plateau_shape == "flat"
    assert not any(lv.censored for lv in c.levels.values())


def test_gaussian_has_cone_core_at_the_peak():
    c, _ = _run([dict(w=10.0, p=2.0, A=40.0, center=_C)], snr=20.0)
    truth = truth_radii(10.0, 2.0)
    assert c.levels["core"].mask.sum() == 1  # no plateau: core = the peak cell
    assert c.levels["foot"].plateau_shape == "cone"
    for k in ("mid", "foot"):
        assert _r_eq(c.levels[k].mask) == pytest.approx(truth[k], rel=0.03)


def test_top_level_mirrors_the_primary_level():
    for primary in LEVEL_ORDER:
        c, _ = _run([dict(w=10.0, p=4.0, A=40.0, center=_C)],
                    default_nested_params(nested_primary_level=primary))
        assert c.primary_level == primary
        assert np.array_equal(c.contour_uv, c.levels[primary].contour_uv)
        assert c.area_uv == c.levels[primary].area_uv
        assert list(c.levels) == list(LEVEL_ORDER)


# --------------------------------------------------------------------------- nesting
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("snr", [20.0, 8.0, 3.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_levels_are_nested(seed, snr, multi):
    hills = [dict(w=7.0, p=4.0, A=40.0, center=(48.0, 60.0)),
             dict(w=6.0, p=3.0, A=28.0, center=(74.0, 60.0))]
    c, _ = _run(hills, default_nested_params(nested_multi_peak=multi),
                cover_center=(61.0, 60.0), cover_radius_mm=22.0, snr=snr, seed=seed)
    assert c is not None
    validate_contour(c)  # raises on a nesting violation
    core, mid, foot = (c.levels[k].mask for k in LEVEL_ORDER)
    assert not (core & ~mid).any()
    assert not (mid & ~foot).any()


# --------------------------------------------------------------------------- censoring
def test_censored_flags_only_on_the_cut_segment():
    hill = dict(w=10.0, p=4.0, A=40.0, center=_C)
    gu0 = np.mgrid[0:100, 0:80][0] * 1.2
    u_cut = _C[0] + truth_radii(10.0, 4.0)["mid"]
    mesh = gu0 <= u_cut  # no skin beyond the hill's inflection radius on +U
    c, _ = _run([hill], mesh=mesh)
    last_col_u = gu0[gu0 <= u_cut].max()
    for k in LEVEL_ORDER:
        lv = c.levels[k]
        u = lv.contour_uv[:, 0]
        assert lv.censored_vertices.any(), k
        # flagged vertices sit on the cut (the last observed column), nowhere else
        assert np.all(u[lv.censored_vertices] >= last_col_u - 1.2 / 2), k
        assert not np.any(lv.censored_vertices & (u < last_col_u - 1.2)), k


def test_uncut_hill_has_no_censored_vertex():
    c, _ = _run([dict(w=10.0, p=4.0, A=40.0, center=_C)])
    for k in LEVEL_ORDER:
        assert not c.levels[k].censored_vertices.any(), k
        assert not c.levels[k].censored


def test_foot_censored_when_exposure_cuts_it():
    # coverage barely wider than the mid: the observed (>= draw_frac) region clips the foot
    c, _ = _run([dict(w=10.0, p=4.0, A=40.0, center=_C)],
                cover_radius_mm=3.0, touch_radius_mm=11.0)
    assert c is not None
    assert c.levels["foot"].censored
    assert c.levels["foot"].censored_vertices.any()


# --------------------------------------------------------------------------- two peaks
def _two_peaks(multi):
    hills = [dict(w=7.0, p=4.0, A=40.0, center=(48.0, 60.0)),
             dict(w=6.0, p=4.0, A=28.0, center=(74.0, 60.0))]
    return _run(hills, default_nested_params(nested_multi_peak=multi),
                cover_center=(61.0, 60.0), cover_radius_mm=22.0, seed=0)


def test_main_hill_is_confined_to_its_basin():
    c, (_, _, _, _, info) = _two_peaks(False)
    second_mid = info["rhos"][1] <= truth_radii(6.0, 4.0)["mid"]
    for k in LEVEL_ORDER:
        assert not (c.levels[k].mask & second_mid).any(), k
        assert c.levels[k].islands_uv == ()
    main_core = info["rhos"][0] <= truth_radii(7.0, 4.0)["core"]
    assert (c.levels["core"].mask & main_core).any()


def test_all_peaks_variant_draws_the_second_hill_as_an_island():
    c, (_, _, _, _, info) = _two_peaks(True)
    second_core = info["rhos"][1] <= truth_radii(6.0, 4.0)["core"]
    for k in LEVEL_ORDER:
        lv = c.levels[k]
        assert (lv.mask & second_core).any(), k
        assert len(lv.islands_uv) == 1
        assert lv.islands_censored_vertices[0].shape == (lv.islands_uv[0].shape[0],)
    # the top-level contour is still the MAIN hill's island
    main_peak_u = 48.0
    assert abs(c.levels["foot"].centroid_uv[0] - main_peak_u) < 3.0


# --------------------------------------------------------------------------- determinism
def test_same_seed_gives_same_masks():
    hill = [dict(w=10.0, p=4.0, A=40.0, center=_C)]
    a, _ = _run(hill, snr=4.0)
    b, _ = _run(hill, snr=4.0)
    for k in LEVEL_ORDER:
        assert np.array_equal(a.levels[k].mask, b.levels[k].mask)


# --------------------------------------------------------------------------- fail-fast
def _session():
    return synthetic_session([dict(w=10.0, p=4.0, A=40.0, center=_C)])


def _params(**kw):
    return nested_params_from_schema(default_nested_params(**kw))


@pytest.mark.parametrize(
    "field, value",
    [
        ("values_source", "map"),
        ("core_rule", "both"),
        ("multi_peak", 1),
        ("sigma_min_mm", 0.0),
        ("sigma_max_mm", 1.0),  # < sigma_min_mm
        ("sigma_rerun_ratio", 0.9),
        ("p_max", 2.0),  # == p_min
        ("shrink_frac", -0.1),
        ("shrink_prior_quantile", 1.0),
        ("domain_min_count", 0),
        ("fit_min_cells", 2.5),
        ("bootstrap_replicates", 1),
        ("bootstrap_seed", -1),
        ("z_core", 0.0),
    ],
)
def test_params_validation_raises(field, value):
    base = dataclasses.asdict(_params())
    base[field] = value
    with pytest.raises(ValueError):
        NestedLevelsParams(**base)


def test_compute_requires_vertex_context():
    gu, gv, gz, ctx, _ = _session()
    with pytest.raises(ValueError, match="vertex_context"):
        _METHOD.compute(gu, gv, gz, **default_nested_params())
    with pytest.raises(TypeError):
        _METHOD.compute(gu, gv, gz, vertex_context=object(), **default_nested_params())


def test_unknown_param_raises():
    gu, gv, gz, ctx, _ = _session()
    with pytest.raises(ValueError, match="unknown parameter"):
        _METHOD.compute(gu, gv, gz, vertex_context=ctx, nested_bogus=1)


@pytest.mark.parametrize(
    "key, value",
    [
        ("nested_multi_peak", "yes"),
        ("nested_bootstrap_replicates", 30.0),
        ("nested_domain_min_count", True),
        ("nested_primary_level", "toe"),
        ("nested_values_source", "grid"),
    ],
)
def test_bad_param_value_raises(key, value):
    gu, gv, gz, ctx, _ = _session()
    with pytest.raises(ValueError):
        _METHOD.compute(gu, gv, gz, vertex_context=ctx, **default_nested_params(**{key: value}))


def test_grid_and_context_mismatches_raise():
    gu, gv, gz, ctx, _ = _session()
    prm = _params()
    with pytest.raises(ValueError, match="count_map"):
        compute_nested_levels(gu[:-1], gv[:-1], gz[:-1], ctx, prm)
    bad_cell = dataclasses.replace(ctx, cell_mm=(1.0, 1.0))
    with pytest.raises(ValueError, match="cell_mm"):
        compute_nested_levels(gu, gv, gz, bad_cell, prm)
    gu_irregular = gu.copy()
    gu_irregular[5:, :] += 0.3
    with pytest.raises(ValueError, match="regular"):
        compute_nested_levels(gu_irregular, gv, gz, ctx, prm)


def test_unsupported_data_returns_none():
    gu, gv, gz, ctx, _ = _session()
    out = _METHOD.compute(gu, gv, gz, vertex_context=ctx,
                          **default_nested_params(nested_domain_min_vertices=10 ** 6))
    assert out is None


def test_vertex_context_validation():
    gu, gv, gz, ctx, _ = _session()
    with pytest.raises(ValueError):
        dataclasses.replace(ctx, unique_count=ctx.unique_count[:-1])
    with pytest.raises(ValueError):
        dataclasses.replace(ctx, n_touches=ctx.n_touches + 1)  # != touch weight sum
    with pytest.raises(ValueError):
        dataclasses.replace(ctx, uv_to_mm=0.0)
    t = ctx.touches
    with pytest.raises(ValueError):
        TouchResponseMatrices(t.response, t.response_mask, t.contact, t.touch_weights * 0.5)
    with pytest.raises(ValueError):
        TouchResponseMatrices(t.response, t.response_mask, t.contact, np.zeros_like(t.touch_weights))
    with pytest.raises(ValueError):
        TouchResponseMatrices(t.response, t.response_mask[:, :-1], t.contact, t.touch_weights)
    assert isinstance(ctx, GestureVertexContext)
