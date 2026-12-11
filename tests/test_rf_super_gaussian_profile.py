"""Known-answer tests of the super-Gaussian radial profile fit and its landmarks.

The landmarks are closed-form roots of the profile's 2nd / 3rd derivative; these
tests check them against (a) the Gaussian special case, (b) finite differences of
``g(r) = exp(-(r/w)^p)``, and check that the robust fit recovers known parameters
and fails loudly on unusable input.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.receptive_field_mapping.metrics.rf_super_gaussian_profile import (
    ProfileFitError,
    fit_super_gaussian_profile,
    super_gaussian_landmark_t,
)

_FIT = dict(p_min=1.2, p_max=30.0, f_scale_frac=0.1, min_cells=20, max_nfev=3000)


def _g(r, w, p):
    return np.exp(-(r / w) ** p)


def test_gaussian_special_case():
    sigma = 3.0
    w = np.sqrt(2.0) * sigma
    t = super_gaussian_landmark_t(2.0)
    assert t["core"] == 0.0  # no plateau
    assert w * t["mid"] ** 0.5 == pytest.approx(sigma)
    assert w * t["foot"] ** 0.5 == pytest.approx(np.sqrt(3.0) * sigma)


@pytest.mark.parametrize("p", [4.0, 8.0])
def test_level_fractions_of_the_amplitude(p):
    # Documented values: p=4 -> 0.834 / 0.472 / 0.126, p=8 -> 0.756 / 0.417 / 0.096
    expected = {4.0: (0.834, 0.472, 0.126), 8.0: (0.756, 0.417, 0.096)}[p]
    t = super_gaussian_landmark_t(p)
    got = tuple(np.exp(-t[k]) for k in ("core", "mid", "foot"))
    assert got == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("p", [2.5, 4.0, 8.0, 15.0])
def test_landmarks_are_derivative_zeros(p):
    w = 10.0
    t = super_gaussian_landmark_t(p)
    r = np.linspace(0.05, 3 * w, 200001)
    dr = r[1] - r[0]
    g2 = np.gradient(np.gradient(_g(r, w, p), dr), dr)
    g3 = np.gradient(g2, dr)
    r_mid = w * t["mid"] ** (1 / p)
    r_core = w * t["core"] ** (1 / p)
    r_foot = w * t["foot"] ** (1 / p)
    # sign changes bracket the analytic roots within a few grid steps
    for r0, d in ((r_mid, g2), (r_core, g3), (r_foot, g3)):
        i = int(np.searchsorted(r, r0))
        assert np.sign(d[i - 50]) != np.sign(d[i + 50]), (p, r0)
    assert r_core < r_mid < r_foot


def test_fit_recovers_known_profile():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 30, 3000)
    b, A, w, p = 12.0, 40.0, 10.0, 4.0
    v = b + A * _g(r, w, p) + rng.normal(0, 1.0, r.size)
    fit = fit_super_gaussian_profile(r, v, np.ones_like(r), **_FIT)
    assert fit.b == pytest.approx(b, abs=0.3)
    assert fit.A == pytest.approx(A, rel=0.03)
    assert fit.w == pytest.approx(w, rel=0.02)
    assert fit.p == pytest.approx(p, rel=0.05)
    t = super_gaussian_landmark_t(p)
    for k in ("core", "mid", "foot"):
        assert fit.r_levels[k] == pytest.approx(w * t[k] ** (1 / p), rel=0.03)
        assert fit.level_values[k] == pytest.approx(b + A * np.exp(-t[k]), rel=0.03)


def test_fit_is_robust_to_outliers():
    rng = np.random.default_rng(1)
    r = rng.uniform(0, 30, 2000)
    v = 5.0 + 30.0 * _g(r, 8.0, 3.0) + rng.normal(0, 0.5, r.size)
    v[rng.choice(r.size, 60, replace=False)] += 80.0  # 3 % gross outliers
    fit = fit_super_gaussian_profile(r, v, np.ones_like(r), **_FIT)
    assert fit.w == pytest.approx(8.0, rel=0.05)
    assert fit.p == pytest.approx(3.0, rel=0.1)


def test_exponent_floor_is_respected():
    rng = np.random.default_rng(2)
    r = rng.uniform(0, 30, 1000)
    v = 1.0 + 10.0 * _g(r, 6.0, 1.5) + rng.normal(0, 0.1, r.size)
    fit = fit_super_gaussian_profile(r, v, np.ones_like(r), **dict(_FIT, p_min=2.0))
    assert fit.p >= 2.0
    assert fit.p_at_bound


@pytest.mark.parametrize(
    "case, exc",
    [
        ("few_cells", ProfileFitError),
        ("flat", ProfileFitError),
        ("bad_bounds", ValueError),
        ("shape", ValueError),
        ("bad_weight", ValueError),
        ("nan", ValueError),
    ],
)
def test_fit_fails_loudly(case, exc):
    r = np.linspace(0, 20, 100)
    v = 1.0 + 5.0 * _g(r, 5.0, 4.0)
    wts = np.ones_like(r)
    kw = dict(_FIT)
    if case == "few_cells":
        r, v, wts = r[:10], v[:10], wts[:10]
    elif case == "flat":
        v = np.full_like(r, 3.0)
    elif case == "bad_bounds":
        kw["p_max"] = kw["p_min"]
    elif case == "shape":
        v = v[:-1]
    elif case == "bad_weight":
        wts[3] = 0.0
    elif case == "nan":
        v[5] = np.nan
    with pytest.raises(exc):
        fit_super_gaussian_profile(r, v, wts, **kw)


def test_landmark_rejects_exponent_below_one():
    with pytest.raises(ValueError):
        super_gaussian_landmark_t(0.5)
