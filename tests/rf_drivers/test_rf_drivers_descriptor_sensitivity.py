"""Noise sensitivity of the map descriptors: the smoothing helper and the two tables.

The full tables (200 and 30 replicates per cell) are produced by a script and
reported; these tests run small versions and pin the direction of the main
findings: independent noise on the map inflates the peak, and with it every
intensity-weighted size and width, unless the map is smoothed first.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.descriptor_sensitivity import (
    NO_SMOOTHING, SessionMap, additive_noise_table, sensitivity_spec, smooth_on_support, summarise_replicates,
    touch_count_table,
)
from analysis.rf_drivers.simulate import simulate_session

SETTINGS = load_config(DEFAULT_CONFIG_PATH).descriptors.settings()


@pytest.fixture(scope="module")
def reference_session():
    return simulate_session(sensitivity_spec(30, 30, iff_mode="rate", seed=5))


# ------------------------------------------------------------------------- smoothing
def test_smoothing_known_answers():
    positions = np.array([[0.0, 0.0], [2.0, 0.0], [50.0, 0.0], [1.0, 0.0]])
    values = np.array([10.0, 20.0, 7.0, 1e9])
    observed = np.array([True, True, True, False])
    weights = np.array([1.0, 3.0, 2.0, 5.0])
    smoothed = smooth_on_support(values, observed, weights, positions, sigma_mm=2.0, truncate=3.0)
    k = np.exp(-0.5)                                     # two vertices one SD apart
    assert smoothed[0] == pytest.approx((1.0 * 10.0 + k * 3.0 * 20.0) / (1.0 + k * 3.0))
    assert smoothed[1] == pytest.approx((k * 1.0 * 10.0 + 3.0 * 20.0) / (k * 1.0 + 3.0))
    assert smoothed[2] == 7.0                            # nothing within 3 SD: unchanged
    assert np.isnan(smoothed[3])                         # unobserved: no value, and its 1e9 entered nowhere
    # A constant map stays constant whatever the weights.
    constant = smooth_on_support(np.full(4, 3.5), observed, weights, positions, sigma_mm=5.0, truncate=3.0)
    assert np.allclose(constant[observed], 3.5)


@pytest.mark.parametrize("changes, message", [
    (dict(observed=np.zeros(4, dtype=bool)), "empty support"),
    (dict(observed=np.ones(4, dtype=np.int64)), "one length"),
    (dict(values=np.array([1.0, np.nan, 1.0, 1.0])), "non-finite"),
    (dict(weights=np.array([1.0, 0.0, 1.0, 1.0])), "> 0 on the observed"),
    (dict(positions_mm=np.zeros((4, 4))), "positions_mm"),
    (dict(sigma_mm=0.0), "sigma_mm"),
    (dict(truncate=-1.0), "sigma_mm and truncate"),
])
def test_smoothing_refuses_invalid_input(changes, message):
    arguments = dict(values=np.ones(4), observed=np.ones(4, dtype=bool), weights=np.ones(4),
                     positions_mm=np.arange(8, dtype=np.float64).reshape(4, 2), sigma_mm=2.0, truncate=3.0)
    arguments.update(changes)
    with pytest.raises(ValueError, match=message):
        smooth_on_support(**arguments)


def test_smoothing_keeps_the_support_and_stays_within_the_range_of_the_map(reference_session):
    """A weighted average: defined exactly on the support, never outside the range of the
    values it averages, and lower at the top of a single bump."""
    base = SessionMap(reference_session)
    weights = base.exposure * base.area
    smoothed = smooth_on_support(base.values, base.observed, weights, base.chart, sigma_mm=2.0, truncate=3.0)
    assert np.array_equal(np.isnan(smoothed), ~base.observed)
    assert smoothed[base.observed].max() < base.values[base.observed].max()
    assert smoothed[base.observed].min() >= base.values[base.observed].min() - 1e-12
    assert np.isfinite(smoothed[base.observed]).all()


# ---------------------------------------------------------------------------- tables
def test_identical_replicates_have_no_bias_and_no_spread(reference_session):
    base = SessionMap(reference_session)
    reference = base.describe(base.values, SETTINGS, None, 3.0)
    table = summarise_replicates(reference, [reference, reference, reference])
    defined = table[table["reference_defined"]]
    assert len(table) == len(reference.records)
    assert (defined["bias"].abs() < 1e-12).all() and (defined["sd"].abs() < 1e-12).all()
    assert (table["n_replicates"] == 3).all()
    with pytest.raises(ValueError, match="No replicate"):
        summarise_replicates(reference, [])


def test_additive_noise_inflates_sizes_and_smoothing_reduces_it(reference_session):
    table = additive_noise_table(
        reference_session, SETTINGS, noise_sd_hz=(4.0,), n_replicates=20, smoothing_sigma_mm=(None, 2.0),
        smoothing_truncate=3.0, seed=3)
    assert set(table["smoothing"]) == {NO_SMOOTHING, "gaussian_2mm"}
    assert (table["n_replicates"] == 20).all()
    raw = table[table["smoothing"] == NO_SMOOTHING].set_index("descriptor")
    smooth = table[table["smoothing"] == "gaussian_2mm"].set_index("descriptor")
    # Noise of about a quarter of the contrast on every vertex.
    assert 0.15 < raw.loc["peak_hz", "noise_over_contrast"] < 0.35
    # The maximum of noisy values overshoots, and the 10th percentile undershoots.
    assert raw.loc["peak_hz", "bias"] > 0 and raw.loc["background_hz", "bias"] < 0
    # Rectified noise above the floor spreads over the whole support.
    for name in ("area_0.25", "area_eff", "sigma_major", "sigma_minor", "sigma_along", "sigma_across"):
        assert raw.loc[name, "bias_pct"] > 50.0, name
        assert 0.0 < smooth.loc[name, "bias_pct"] < 0.3 * raw.loc[name, "bias_pct"], name
    # The area above three quarters of an overshooting peak shrinks instead.
    assert raw.loc["area_0.75", "bias_pct"] < -10.0
    assert abs(smooth.loc["area_0.75", "bias_pct"]) < abs(raw.loc["area_0.75", "bias_pct"])
    # Noise changes no vertex's membership of the support.
    assert raw.loc["support_area_mm2", "bias"] == 0.0 and raw.loc["support_area_mm2", "sd"] == 0.0


def test_additive_noise_table_refuses_a_noisy_reference_and_bad_arguments(reference_session):
    noisy = simulate_session(sensitivity_spec(2, 2, iff_mode="spikes", seed=5))
    common = dict(n_replicates=2, smoothing_sigma_mm=(None,), smoothing_truncate=3.0, seed=1)
    with pytest.raises(ValueError, match="noise-free"):
        additive_noise_table(noisy, SETTINGS, noise_sd_hz=(1.0,), **common)
    with pytest.raises(ValueError, match="noise_sd_hz"):
        additive_noise_table(reference_session, SETTINGS, noise_sd_hz=(0.0,), **common)
    with pytest.raises(ValueError, match="at least 2 replicates"):
        additive_noise_table(reference_session, SETTINGS, noise_sd_hz=(1.0,), **{**common, "n_replicates": 1})


def test_touch_count_table_runs_and_is_reproducible():
    arguments = dict(n_touches=(8,), n_replicates=2, n_reference_touches=16, reference_iff_mode="spikes",
                     smoothing_sigma_mm=(None, 2.0), smoothing_truncate=3.0, support_min_overlap_pct=(None, 25.0),
                     seed=4)
    table = touch_count_table(SETTINGS, **arguments)
    n_descriptors = len(SETTINGS.level_fractions) + 18
    assert len(table) == 4 * n_descriptors
    assert set(table["n_touches"]) == {8} and (table["n_replicates"] == 2).all()
    assert set(table["support"]) == {"stored", "min_overlap_25pct"}
    assert set(table["smoothing"]) == {NO_SMOOTHING, "gaussian_2mm"}
    stored = table[(table["support"] == "stored") & (table["smoothing"] == NO_SMOOTHING)].set_index("descriptor")
    overlap = table[(table["support"] == "min_overlap_25pct")
                    & (table["smoothing"] == NO_SMOOTHING)].set_index("descriptor")
    # With 8 touches the minimum-overlap support holds vertices touched at least twice.
    assert stored.loc["peak_hz", "median_touches_per_vertex"] >= 1
    assert overlap.loc["peak_hz", "median_touches_per_vertex"] >= 2
    assert overlap.loc["support_area_mm2", "mean"] < stored.loc["support_area_mm2", "mean"]
    again = touch_count_table(SETTINGS, **arguments)
    assert table.equals(again)
    with pytest.raises(ValueError, match="even"):
        touch_count_table(SETTINGS, **{**arguments, "n_touches": (5,)})


def test_minimum_overlap_support_follows_the_pipeline_rule(reference_session):
    base = SessionMap(reference_session)
    assert base.n_touches == 60
    assert np.array_equal(base.support(None), base.observed)
    # 25 % of 60 touches = 15; 1 % rounds to 1 (never 0).
    assert np.array_equal(base.support(25.0), base.observed & (base.exposure >= 15))
    assert np.array_equal(base.support(1.0), base.observed & (base.exposure >= 1))
    assert 0 < base.support(25.0).sum() < base.observed.sum()
    with pytest.raises(ValueError, match="min_overlap_pct"):
        base.support(0.0)


def test_sensitivity_spec_is_a_valid_plane_session():
    spec = sensitivity_spec(3, 2, iff_mode="rate", seed=1)
    assert spec.surface_kind == "plane" and [t.n_touches for t in spec.trials] == [3, 2]
    assert dataclasses.replace(spec, seed=2).seed == 2
    with pytest.raises(ValueError, match="at least one stroke and one tap"):
        sensitivity_spec(0, 2, iff_mode="rate", seed=1)


def test_sensitivity_run_writes_both_tables_from_synthetic_sessions_only(tmp_path):
    import dataclasses

    from analysis.rf_drivers.config import SensitivitySettings
    from analysis.rf_drivers.flows import (
        MANIFEST_FILENAME, SENSITIVITY_DIRNAME, SENSITIVITY_NOISE_TABLE, SENSITIVITY_TOUCH_TABLE,
        run_descriptor_sensitivity,
    )

    shipped = load_config(DEFAULT_CONFIG_PATH)
    small = SensitivitySettings(noise_sd_hz=(2.0,), n_noise_replicates=2, noise_reference_touches=40,
                                n_touches=(20,), n_touch_replicates=2, n_reference_touches=40, seed=3)
    # A data root that holds nothing: the run may not need any experimental file.
    config = dataclasses.replace(shipped, data_root=tmp_path, input_analysed_dir=tmp_path / "4_analysed",
                                 merged_dir=tmp_path / "3_merged", output_analysed_dir=tmp_path / "out",
                                 descriptor_sensitivity=small)
    noise_path, touch_path = run_descriptor_sensitivity(config, overwrite=False)
    folder = tmp_path / "out" / SENSITIVITY_DIRNAME
    assert (noise_path, touch_path) == (folder / SENSITIVITY_NOISE_TABLE, folder / SENSITIVITY_TOUCH_TABLE)
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == sorted(
        [SENSITIVITY_NOISE_TABLE, SENSITIVITY_TOUCH_TABLE, MANIFEST_FILENAME])
    noise, touches = pd.read_csv(noise_path), pd.read_csv(touch_path)
    assert set(noise["smoothing"]) == {"none", "gaussian_2mm"} and set(noise["noise_sd_hz"]) == {2.0}
    assert set(touches["support"]) == {"stored", "min_overlap_25pct"} and set(touches["n_touches"]) == {20}
    assert {"area_0.5", "sigma_major", "elongation"} <= set(noise["descriptor"])
    with pytest.raises(FileExistsError):
        run_descriptor_sensitivity(config, overwrite=False)


@pytest.mark.parametrize("changes, message", [
    (dict(n_touches=[21]), "even number"),
    (dict(n_reference_touches=1), "even number"),
    (dict(n_noise_replicates=1), "must be >= 2"),
    (dict(noise_sd_hz=[]), "non-empty list"),
])
def test_sensitivity_settings_refuse_invalid_values(changes, message):
    from analysis.rf_drivers.config import SensitivitySettings

    mapping = dict(noise_sd_hz=[1.0], n_noise_replicates=2, noise_reference_touches=40, n_touches=[20],
                   n_touch_replicates=2, n_reference_touches=40, seed=1)
    SensitivitySettings.from_mapping(dict(mapping), "descriptor_sensitivity")
    mapping.update(changes)
    with pytest.raises(ValueError, match=message):
        SensitivitySettings.from_mapping(mapping, "descriptor_sensitivity")
