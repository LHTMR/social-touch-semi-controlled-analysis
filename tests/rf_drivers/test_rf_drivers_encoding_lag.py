"""Tests of the lag analyses: model-free position map, model profile, block range, hill adequacy.

Also the independent-generator test: spikes drawn at 1 kHz by code that shares nothing with the
package's rate or binning, fitted on a 5 ms lag grid, with assertions in Hz and ms.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers import encoding_lag
from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, load_encoding_config
from analysis.rf_drivers.encoding_inference import IntervalKind
from analysis.rf_drivers.encoding_lag import (
    ReportedAdequacy,
    LATENCY_CONTENT,
    ScenarioValidation,
    SupportLevel,
    reported_adequacy,
    support_level,
    AdequacyVerdict,
    LagEstimate,
    LagStatus,
    RangeStatus,
    block_range,
    constant_time_lag,
    decompose_level_lags,
    hill_adequacy,
    level_lags,
    map_lag,
    model_lag,
    subset_strokes,
    trial_folds,
)
from analysis.rf_drivers.encoding_model import (
    FitStatus,
    SmearMode,
    build_encoding_data,
    fit_encoding_model,
    simulate_counts,
)
from rf_drivers_encoding_fixtures import encoding_case, layout_of, planted_vector  # noqa: F401
from rf_drivers_encoding_independent import make_session

TRUE_LAG_MS = 20


@pytest.fixture(scope="module")
def lag_settings():
    """The repository settings with a 0 to 40 ms lag grid.

    The synthetic strokes are separate recordings (a gap between two strokes), so the first bins of
    each, up to the longest lag, have no known lagged position and are excluded; the fast strokes
    last 278 ms. Real strokes follow each other without a gap and lose nothing.
    """
    settings = load_encoding_config(DEFAULT_ENCODING_CONFIG_PATH)
    return replace(settings, lag=replace(settings.lag, grid_ms=tuple(range(0, 41, 5))))


def _planted_frames(case, settings, seed, lag_ms=TRUE_LAG_MS, second_hotspot=None, **values):
    data = build_encoding_data(case.frames, settings.lag.grid_ms)
    layout = layout_of(data, settings, SmearMode.ZERO)
    x = planted_vector(layout, data, **values)
    counts = simulate_counts(x, layout, data, lag_ms, np.random.default_rng(seed), second_hotspot=second_hotspot)
    return replace(case.frames, counts=counts)


# ----------------------------------------------------------------- building blocks
def test_lag_and_range_statuses_are_closed_enums():
    assert {s.value for s in LagStatus} == {
        "ok", "lag_at_grid_edge", "criterion_flat_around_optimum", "too_few_spikes", "too_few_held_out_strokes",
        "model_fit_not_converged", "fewer_than_three_usable_speed_levels"}
    assert {s.value for s in RangeStatus} == {"ok", "too_few_blocks_for_resampling", "too_few_usable_resamples"}


def test_folds_never_remove_a_cell_or_a_force_from_training(encoding_case, lag_settings):
    data = build_encoding_data(encoding_case.frames, (0, 20))
    folds = trial_folds(data, lag_settings.lag.n_folds)
    cov = data.covariates
    hand = np.array([cov.cell_labels[c][1] == "whole hand" for c in cov.cell])
    assert (folds[~hand] >= 0).all() and (folds[hand] == -1).all()       # one whole-hand trial per level
    for fold in np.unique(folds[folds >= 0]):
        training = folds != fold
        assert set(cov.cell[training]) == set(cov.cell)
        assert set(cov.force[training]) == set(cov.force)
        assert set(cov.block[training]) == set(cov.block)
    for trial in np.unique(cov.trial):
        assert len(np.unique(folds[cov.trial == trial])) == 1          # a trial is held out whole
    with pytest.raises(ValueError, match="n_folds"):
        trial_folds(data, 1)


def test_a_cell_with_a_single_trial_is_never_held_out(encoding_case):
    first_block = (encoding_case.frames.strokes["block_order_id"] == 2).to_numpy()     # the only whole-hand block
    data = build_encoding_data(subset_strokes(encoding_case.frames, first_block), (0,))
    assert (trial_folds(data, 5) == -1).all()


def test_subset_strokes_keeps_counts_and_validates_the_mask(encoding_case):
    frames = encoding_case.frames
    keep = (frames.strokes["direction"] == 1).to_numpy()
    part = subset_strokes(frames, keep)
    assert len(part.strokes) == keep.sum()
    assert len(part.counts) == part.strokes["n_bins"].sum()
    assert part.counts.sum() == frames.strokes.loc[keep, "spikes_in_bins"].sum()
    assert part.strokes["bin_start"].iloc[0] == 0
    with pytest.raises(ValueError, match="boolean mask"):
        subset_strokes(frames, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="no stroke"):
        subset_strokes(frames, np.zeros(len(frames.strokes), dtype=bool))


def test_parabola_vertex_and_statuses_of_a_criterion():
    lags = np.arange(0, 101, 5)
    peaked = encoding_lag._finish(lags, -((lags - 22.0) ** 2), 2.0, 20.0, 500, 50)
    assert peaked.status is LagStatus.OK and peaked.lag_ms == 20.0
    assert peaked.lag_interpolated_ms == pytest.approx(22.0)
    assert (peaked.within_drop_low_ms, peaked.within_drop_high_ms) == (20.0, 20.0)
    edge = encoding_lag._finish(lags, -lags.astype(float), 2.0, 20.0, 500, 50)
    assert edge.status is LagStatus.AT_GRID_EDGE and edge.lag_ms == 0.0 and np.isnan(edge.lag_interpolated_ms)
    flat = encoding_lag._finish(lags, -0.001 * (lags - 30.0) ** 2, 2.0, 20.0, 500, 50)
    assert flat.status is LagStatus.FLAT and np.isnan(flat.lag_interpolated_ms)
    # A flat optimum is reported as the range the drop criterion allows, not as a point.
    assert (flat.within_drop_low_ms, flat.within_drop_high_ms) == (0.0, 70.0)
    # Two neighbouring lags that cannot be told apart (5 ms) are still an estimate; 25 ms is not.
    close = encoding_lag._finish(lags, -0.05 * (lags - 32.5) ** 2, 2.0, 20.0, 500, 50)
    assert close.status is LagStatus.OK and (close.within_drop_low_ms, close.within_drop_high_ms) == (30.0, 35.0)
    assert close.lag_interpolated_ms == pytest.approx(32.5)
    wide = encoding_lag._finish(lags, -0.008 * (lags - 50.0) ** 2, 2.0, 20.0, 500, 50)
    assert wide.status is LagStatus.FLAT and wide.within_drop_high_ms - wide.within_drop_low_ms == 30.0
    reaching = encoding_lag._finish(lags, -0.02 * (lags - 6.0) ** 2, 2.0, 20.0, 500, 50)
    assert reaching.lag_ms == 5.0 and reaching.status is LagStatus.FLAT and reaching.within_drop_low_ms == 0.0


def test_decomposition_into_constant_time_and_constant_displacement():
    inverse_speed = np.array([1 / 30.0, 1 / 90.0, 1 / 180.0, 1 / 240.0])          # s per mm
    lags = 20.0 + 3.0 * 1000.0 * inverse_speed                                  # tau 20 ms, kappa 3 mm
    tau, kappa = decompose_level_lags(lags, inverse_speed)
    assert (tau, kappa) == pytest.approx((20.0, 3.0))
    with pytest.raises(ValueError, match="three levels"):
        decompose_level_lags(lags[:2], inverse_speed[:2])
    with pytest.raises(ValueError, match="distinct"):
        decompose_level_lags(lags[:3], np.full(3, 0.01))


# ----------------------------------------------------------------- model-free lag
@pytest.mark.parametrize("label, kwargs", [
    ("single hill", {}),
    ("two hotspots", {"second_hotspot": (18.0, 0.8), "ln_su0": np.log(3.0)}),
])
def test_map_lag_recovers_the_planted_lag_without_a_shape_assumption(encoding_case, lag_settings, label, kwargs):
    errors = []
    for seed in range(1, 5):
        estimate = map_lag(_planted_frames(encoding_case, lag_settings, seed, **kwargs), lag_settings)
        assert estimate.lag_ms == TRUE_LAG_MS, (label, seed)               # the grid optimum is the planted lag
        assert estimate.status is LagStatus.OK, (label, seed, estimate.status)
        errors.append(estimate.lag_interpolated_ms - TRUE_LAG_MS)
    assert np.abs(errors).max() < 3.0
    assert estimate.criterion["lag_ms"].tolist() == list(lag_settings.lag.grid_ms)
    assert estimate.within_drop_low_ms <= TRUE_LAG_MS <= estimate.within_drop_high_ms


def test_map_lag_with_the_field_cut_by_the_coverage_edge(encoding_case, lag_settings):
    data = build_encoding_data(encoding_case.frames, (0,))
    far_end = data.position_box[1] - 2.0                       # half of the hill is never touched
    estimate = map_lag(_planted_frames(encoding_case, lag_settings, 4, mu_u=far_end), lag_settings)
    assert estimate.status is LagStatus.OK
    assert abs(estimate.lag_interpolated_ms - TRUE_LAG_MS) < 5.0


def test_map_lag_reports_why_it_has_no_estimate(encoding_case, lag_settings):
    frames = encoding_case.frames
    silent = map_lag(replace(frames, counts=np.zeros_like(frames.counts)), lag_settings)
    assert silent.status is LagStatus.TOO_FEW_SPIKES and np.isnan(silent.lag_ms) and len(silent.criterion) == 0
    edge = map_lag(_planted_frames(encoding_case, lag_settings, 1, lag_ms=0), lag_settings)
    assert edge.lag_ms <= 5.0
    if edge.status is LagStatus.AT_GRID_EDGE:
        assert edge.lag_ms == 0.0 and np.isnan(edge.lag_interpolated_ms)
    one_block = subset_strokes(frames, (frames.strokes["block_order_id"] == 2).to_numpy())
    assert map_lag(one_block, lag_settings).status is LagStatus.TOO_FEW_STROKES
    # Spikes unrelated to the position: no lag may come back as an estimate with a sharp optimum.
    rng = np.random.default_rng(0)
    noise = map_lag(replace(frames, counts=rng.poisson(0.05, len(frames.counts)).astype(float)), lag_settings)
    assert noise.status in (LagStatus.FLAT, LagStatus.AT_GRID_EDGE) or noise.drop < 10.0


def test_map_lag_is_deterministic(encoding_case, lag_settings):
    frames = _planted_frames(encoding_case, lag_settings, 2)
    first, second = map_lag(frames, lag_settings), map_lag(frames, lag_settings)
    pd.testing.assert_frame_equal(first.criterion, second.criterion)
    assert first.lag_interpolated_ms == second.lag_interpolated_ms


def test_constant_displacement_lengthens_the_pooled_latency(encoding_case, lag_settings):
    """kappa = 1.5 mm adds 50, 17 and 8 ms at 30, 90 and 180 mm/s: the pooled latency is not the response time.

    (The split of the two over speed levels is tested on exact numbers in
    ``test_decomposition_into_constant_time_and_constant_displacement``; the few strokes per level of
    this session do not support it, which the per-level statuses say.)
    """
    settings = replace(lag_settings, lag=replace(lag_settings.lag, grid_ms=tuple(range(0, 61, 5))))
    pooled = []
    for seed in range(4):
        frames = _planted_frames(encoding_case, settings, seed, kappa=1.5)
        estimate = map_lag(frames, settings)
        pooled.append(estimate.lag_interpolated_ms if estimate.status is LagStatus.OK else estimate.lag_ms)
    assert min(pooled) > TRUE_LAG_MS + 5.0
    table = level_lags(frames, settings)
    assert table["level_cm_s"].tolist() == [3.0, 9.0, 18.0]
    assert set(table["status"]) <= {status.value for status in LagStatus}
    assert table["mean_inverse_speed_s_mm"].tolist() == pytest.approx([1 / 30.0, 1 / 90.0, 1 / 180.0])
    estimate, kappa = constant_time_lag(frames, settings)
    if estimate.status is LagStatus.OK:
        assert np.isfinite(estimate.lag_interpolated_ms) and np.isfinite(kappa)
    else:
        assert estimate.status is LagStatus.TOO_FEW_LEVELS and np.isnan(kappa)


def test_constant_time_lag_needs_three_levels(encoding_case, lag_settings):
    frames = _planted_frames(encoding_case, lag_settings, 3)
    two = subset_strokes(frames, (frames.strokes["speed_instructed_cm_s"] != 3.0).to_numpy())
    estimate, kappa = constant_time_lag(two, lag_settings)
    assert estimate.status is LagStatus.TOO_FEW_LEVELS and np.isnan(estimate.lag_interpolated_ms) and np.isnan(kappa)


# ----------------------------------------------------------------- block range
def _fake(status, lag):
    return LagEstimate(status, lag, lag if status is LagStatus.OK else float("nan"), 5.0,
                       pd.DataFrame({"lag_ms": [], "criterion": []}), 100, 10)


def test_block_range_re_estimates_the_lag_in_every_resample(encoding_case, lag_settings):
    frames = _planted_frames(encoding_case, lag_settings, 5)
    seen = []

    def estimator(part):
        estimate = map_lag(part, lag_settings)
        seen.append((sorted(part.strokes["block_order_id"].unique()), estimate.lag_interpolated_ms))
        return estimate

    found = block_range(frames, lag_settings, estimator, np.random.default_rng(0), 10)
    assert found.kind is IntervalKind.LEAVE_ONE_BLOCK_OUT
    assert found.n_resamples == 3 and len(seen) == 3
    assert all(blocks == [1, 2] for blocks, _ in seen)               # two blocks each, renumbered
    if found.status is RangeStatus.OK:
        assert found.n_used == 3
        assert len(set(found.lags)) == 3                              # three estimates, not one lag repeated
        assert found.low == min(found.lags) and found.high == max(found.lags)
        assert found.low < found.high and found.low - 5 < TRUE_LAG_MS < found.high + 5
    else:
        assert found.status is RangeStatus.TOO_FEW_USABLE and found.n_used < 3 and np.isnan(found.low)


def test_leave_one_block_out_range_needs_every_resample(encoding_case, lag_settings):
    answers = iter([_fake(LagStatus.OK, 20.0), _fake(LagStatus.AT_GRID_EDGE, 100.0), _fake(LagStatus.OK, 25.0)])
    found = block_range(encoding_case.frames, lag_settings, lambda part: next(answers), np.random.default_rng(0), 10)
    assert found.status is RangeStatus.TOO_FEW_USABLE
    assert np.isnan(found.low) and np.isnan(found.high) and (found.n_resamples, found.n_used) == (3, 2)


def test_bootstrap_range_needs_the_configured_usable_share_and_drops_edge_values(encoding_case, lag_settings):
    settings = replace(lag_settings, inference=replace(
        lag_settings.inference, block_bootstrap_min_blocks=3, leave_one_block_out_min_blocks=2))
    assert settings.inference.min_usable_refit_share == 0.8

    def answers(n_edge):
        values = [_fake(LagStatus.AT_GRID_EDGE, 100.0)] * n_edge + [_fake(LagStatus.OK, 20.0 + k) for k in range(10 - n_edge)]
        iterator = iter(values)
        return lambda part: next(iterator)

    enough = block_range(encoding_case.frames, settings, answers(2), np.random.default_rng(0), 10)
    assert enough.kind is IntervalKind.BLOCK_BOOTSTRAP and enough.status is RangeStatus.OK and enough.n_used == 8
    assert enough.high <= 27.0                                         # the two edge values (100 ms) never enter
    short = block_range(encoding_case.frames, settings, answers(3), np.random.default_rng(0), 10)
    assert short.status is RangeStatus.TOO_FEW_USABLE and np.isnan(short.low) and short.n_used == 7
    with pytest.raises(ValueError, match="n_bootstrap"):
        block_range(encoding_case.frames, settings, answers(0), np.random.default_rng(0), 1)


def test_no_range_with_two_blocks(encoding_case, lag_settings):
    frames = encoding_case.frames
    two = subset_strokes(frames, (frames.strokes["block_order_id"] != 2).to_numpy())
    found = block_range(two, lag_settings, lambda part: _fake(LagStatus.OK, 20.0), np.random.default_rng(0), 10)
    assert found.kind is IntervalKind.NONE and found.status is RangeStatus.TOO_FEW_BLOCKS and found.n_resamples == 0


# ----------------------------------------------------------------- model-based lag and adequacy
def test_model_lag_recovers_the_planted_lag_with_the_slopes_fixed(encoding_case, lag_settings):
    estimate, fit = model_lag(_planted_frames(encoding_case, lag_settings, 6), lag_settings, np.random.default_rng(1))
    assert fit.status is FitStatus.CONVERGED, fit.status_detail
    assert fit.fixed == {"gamma_u": 0.0, "gamma_v": 0.0}
    assert estimate.status is LagStatus.OK and estimate.lag_ms == fit.lag_ms
    assert abs(estimate.lag_interpolated_ms - TRUE_LAG_MS) < 4.0
    assert estimate.within_drop_low_ms <= TRUE_LAG_MS <= estimate.within_drop_high_ms
    assert len(estimate.criterion) == len(lag_settings.lag.grid_ms)


def test_model_lag_gives_no_number_when_the_fit_did_not_converge(encoding_case, lag_settings):
    strict = replace(lag_settings, fit=replace(lag_settings.fit, max_iterations=2))
    estimate, fit = model_lag(_planted_frames(encoding_case, lag_settings, 6), strict, np.random.default_rng(1))
    assert fit.status is not FitStatus.CONVERGED
    assert estimate.status is LagStatus.MODEL_NOT_CONVERGED
    assert np.isnan(estimate.lag_ms) and np.isnan(estimate.lag_interpolated_ms)


def test_hill_adequacy_accepts_a_single_hill_and_rejects_two_separated_hills(encoding_case, lag_settings):
    def verdict(frames):
        data = build_encoding_data(frames, (TRUE_LAG_MS,))
        fit = fit_encoding_model(data, lag_settings, smear=SmearMode.ZERO, rng=np.random.default_rng(2),
                                 fixed_lag_ms=TRUE_LAG_MS)
        return hill_adequacy(frames, fit, lag_settings, np.random.default_rng(3))

    single = verdict(_planted_frames(encoding_case, lag_settings, 7))
    assert single.verdict is AdequacyVerdict.ADEQUATE and single.difference <= 0.0
    assert single.n_folds >= 2 and single.n_held_out_spikes > 1000
    assert single.difference == pytest.approx(single.map_loglik - single.hill_loglik)
    double = verdict(_planted_frames(encoding_case, lag_settings, 8, second_hotspot=(18.0, 0.8),
                                     ln_su0=np.log(3.0), mu_u=planted_centre(encoding_case) - 9.0))
    assert double.verdict is AdequacyVerdict.NOT_ADEQUATE and double.difference > 0.0
    assert double.difference_per_spike == pytest.approx(double.difference / double.n_held_out_spikes)


def test_hill_adequacy_is_not_testable_when_a_fold_would_empty_a_cell(encoding_case, lag_settings):
    """One trial per level x contactor cell: no trial can be held out. An explicit verdict, not an error."""
    frames = _planted_frames(encoding_case, lag_settings, 7)
    one_block = subset_strokes(frames, (frames.strokes["block_order_id"] == 1).to_numpy())
    data = build_encoding_data(one_block, (TRUE_LAG_MS,))
    fit = fit_encoding_model(data, lag_settings, smear=SmearMode.ZERO, rng=np.random.default_rng(2),
                             fixed_lag_ms=TRUE_LAG_MS)
    result = hill_adequacy(one_block, fit, lag_settings, np.random.default_rng(3))
    assert result.verdict is AdequacyVerdict.NOT_TESTABLE and not result.single_hill_adequate
    assert np.isnan(result.difference) and result.n_held_out_spikes == 0
    assert {v.value for v in AdequacyVerdict} == {
        "single hill adequate", "single hill not adequate", "not testable: too few trials to hold out"}


def planted_centre(case):
    box = case.data.position_box
    return 0.5 * (box[0] + box[1]) + 1.5


# ----------------------------------------------------------------- support and reported adequacy
@pytest.mark.parametrize("status, range_status, sd, share, level", [
    (LagStatus.OK, RangeStatus.OK, 2.5, 1.0, SupportLevel.SUPPORTED_WITH_BLOCK_RANGE),
    (LagStatus.OK, RangeStatus.TOO_FEW_BLOCKS, 2.2, 1.0, SupportLevel.POINT_ONLY),
    (LagStatus.OK, RangeStatus.TOO_FEW_USABLE, 2.2, 1.0, SupportLevel.POINT_ONLY),
    (LagStatus.OK, RangeStatus.OK, 10.4, 0.98, SupportLevel.WEAK),
    (LagStatus.OK, RangeStatus.OK, 15.6, 0.78, SupportLevel.NOT_SUPPORTED),
    (LagStatus.OK, RangeStatus.OK, 3.0, 0.68, SupportLevel.NOT_SUPPORTED),
    (LagStatus.AT_GRID_EDGE, RangeStatus.OK, 2.0, 1.0, SupportLevel.NOT_SUPPORTED),
    (LagStatus.FLAT, RangeStatus.OK, float("nan"), float("nan"), SupportLevel.NOT_SUPPORTED),
])
def test_support_level_encodes_status_and_validation(status, range_status, sd, share, level):
    found, reason = support_level(status, range_status, sd, share, GOOD_NO_SHIFT, **SUPPORT_RULE)
    assert found is level and isinstance(reason, str) and reason


SUPPORT_RULE = dict(max_sd_supported_ms=6.0, max_sd_weak_ms=15.0, min_ok_share=0.7,
                    no_shift_scenarios=("single_hill", "two_hotspots", "edge_cut"), min_range_share=0.9,
                    min_range_coverage=0.9)
GOOD = ScenarioValidation(n_replicates=40, n_with_range=40, range_coverage=0.95, lag_sd_ms=3.0)
GOOD_NO_SHIFT = {"single_hill": GOOD, "two_hotspots": GOOD, "edge_cut": GOOD}


def with_scenario(name, **changes):
    return {**GOOD_NO_SHIFT, name: replace(GOOD, **changes)}


@pytest.mark.parametrize("no_shift, level, words", [
    # the boundary values pass: a range in exactly 9 of 10 runs, the planted delay held in exactly 0.90
    (with_scenario("edge_cut", n_replicates=10, n_with_range=9), SupportLevel.SUPPORTED_WITH_BLOCK_RANGE, "validated"),
    (with_scenario("edge_cut", n_with_range=36), SupportLevel.SUPPORTED_WITH_BLOCK_RANGE, "validated"),
    (with_scenario("two_hotspots", range_coverage=0.90), SupportLevel.SUPPORTED_WITH_BLOCK_RANGE, "validated"),
    (with_scenario("single_hill", lag_sd_ms=15.0), SupportLevel.SUPPORTED_WITH_BLOCK_RANGE, "validated"),
    # just below them: the range is kept but not validated, and the reason names the scenario
    (with_scenario("edge_cut", n_with_range=35), SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "edge_cut: a range in 35 of 40"),
    (with_scenario("edge_cut", n_replicates=10, n_with_range=8), SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "8 of 10"),
    (with_scenario("two_hotspots", range_coverage=0.899), SupportLevel.BLOCK_RANGE_NOT_VALIDATED,
     "two_hotspots: the range holds the planted delay in 0.90 of 40"),
    (with_scenario("edge_cut", lag_sd_ms=15.1), SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "edge_cut: planted-lag SD 15.1"),
    # the case of the recordings: precise on a single hill, 11 ranges of 40 when the field is cut by the edge
    (with_scenario("edge_cut", n_with_range=11, range_coverage=0.91, lag_sd_ms=10.9),
     SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "11 of 40"),
    # no range at all in a scenario: its coverage does not exist and is not read
    (with_scenario("edge_cut", n_with_range=0, range_coverage=float("nan"), lag_sd_ms=float("nan")),
     SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "0 of 40"),
])
def test_a_block_range_is_supported_only_if_validated_in_every_no_shift_scenario(no_shift, level, words):
    found, reason = support_level(LagStatus.OK, RangeStatus.OK, 2.5, 1.0, no_shift, **SUPPORT_RULE)
    assert found is level and words in reason


def test_no_shift_validation_does_not_touch_the_other_labels():
    """Without a block range, with a weak or failed single hill, the no-shift scenarios change nothing."""
    bad = {name: replace(GOOD, n_with_range=0, range_coverage=float("nan")) for name in GOOD_NO_SHIFT}
    for range_status, sd, share, level in (
            (RangeStatus.TOO_FEW_BLOCKS, 2.2, 1.0, SupportLevel.POINT_ONLY),
            (RangeStatus.OK, 10.4, 0.98, SupportLevel.WEAK),
            (RangeStatus.OK, 15.6, 0.78, SupportLevel.NOT_SUPPORTED)):
        assert support_level(LagStatus.OK, range_status, sd, share, bad, **SUPPORT_RULE)[0] is level
    # a scenario that is not among the configured ones is not read
    only_single = {**SUPPORT_RULE, "no_shift_scenarios": ("single_hill",)}
    assert support_level(LagStatus.OK, RangeStatus.OK, 2.5, 1.0, with_scenario("edge_cut", n_with_range=0,
                         range_coverage=float("nan")), **only_single)[0] is SupportLevel.SUPPORTED_WITH_BLOCK_RANGE


def test_support_level_is_a_closed_enum_and_validates_its_inputs():
    assert {level.value for level in SupportLevel} == {
        "supported_with_block_range", "block_range_not_validated", "point_only", "weak", "not_supported",
        "not_validated"}
    with pytest.raises(ValueError, match="max_sd_supported_ms"):
        support_level(LagStatus.OK, RangeStatus.OK, 1.0, 1.0, GOOD_NO_SHIFT,
                      **{**SUPPORT_RULE, "max_sd_supported_ms": 20.0})
    with pytest.raises(ValueError, match="validation of the session"):
        support_level(LagStatus.OK, RangeStatus.OK, float("nan"), 1.0, GOOD_NO_SHIFT, **SUPPORT_RULE)
    # a missing scenario raises whatever the estimate is, also when the label would not need it
    missing = {name: check for name, check in GOOD_NO_SHIFT.items() if name != "edge_cut"}
    for status, range_status in ((LagStatus.OK, RangeStatus.OK), (LagStatus.FLAT, RangeStatus.TOO_FEW_BLOCKS)):
        with pytest.raises(ValueError, match=r"lacks the scenario\(s\) \['edge_cut'\]"):
            support_level(status, range_status, 2.5, 1.0, missing, **SUPPORT_RULE)
    with pytest.raises(ValueError, match="min_range_share"):
        support_level(LagStatus.OK, RangeStatus.OK, 2.5, 1.0, GOOD_NO_SHIFT, **{**SUPPORT_RULE, "min_range_share": 0.0})
    with pytest.raises(ValueError, match="at least one no-shift scenario"):
        support_level(LagStatus.OK, RangeStatus.OK, 2.5, 1.0, GOOD_NO_SHIFT, **{**SUPPORT_RULE, "no_shift_scenarios": ()})
    with pytest.raises(ValueError, match="ranges but no SD"):
        support_level(LagStatus.OK, RangeStatus.OK, 2.5, 1.0, with_scenario("edge_cut", lag_sd_ms=float("nan")),
                      **SUPPORT_RULE)
    with pytest.raises(ValueError, match="n_with_range"):
        ScenarioValidation(n_replicates=10, n_with_range=11, range_coverage=1.0, lag_sd_ms=1.0)
    with pytest.raises(ValueError, match="range_coverage"):
        ScenarioValidation(n_replicates=10, n_with_range=5, range_coverage=float("nan"), lag_sd_ms=1.0)
    assert "shift" in LATENCY_CONTENT and "delay" in LATENCY_CONTENT


def test_support_thresholds_come_from_the_config_file():
    rule = load_encoding_config(DEFAULT_ENCODING_CONFIG_PATH).lag_support
    assert (rule.min_ok_share, rule.max_sd_supported_ms, rule.max_sd_weak_ms) == (0.7, 6.0, 15.0)
    assert rule.no_shift_scenarios == ("single_hill", "two_hotspots", "edge_cut")
    assert (rule.min_range_share, rule.min_range_coverage) == (0.9, 0.9)


def test_an_unflagged_neuron_is_not_called_adequate_by_a_test_without_power():
    measured = {"two hills 12 mm": 0.044, "two hills 20 mm": 0.100}
    assert reported_adequacy(AdequacyVerdict.ADEQUATE, measured, 0.5) is ReportedAdequacy.NOT_ASSESSABLE_LOW_POWER
    assert reported_adequacy(AdequacyVerdict.NOT_ADEQUATE, measured, 0.5) is ReportedAdequacy.NOT_ADEQUATE
    assert reported_adequacy(AdequacyVerdict.NOT_TESTABLE, measured, 0.5) is ReportedAdequacy.NOT_TESTABLE
    powered = {"two hills 12 mm": 0.9, "two hills 20 mm": 0.95}
    assert reported_adequacy(AdequacyVerdict.ADEQUATE, powered, 0.5) is ReportedAdequacy.ADEQUATE
    # One undetected misfit is enough to withhold 'adequate'.
    assert reported_adequacy(AdequacyVerdict.ADEQUATE, {**powered, "merged": 0.1}, 0.5) is (
        ReportedAdequacy.NOT_ASSESSABLE_LOW_POWER)
    assert {v.value for v in ReportedAdequacy} == {
        "single_hill_adequate", "single_hill_not_adequate", "not_testable_too_few_trials",
        "not_assessable_low_power"}
    with pytest.raises(ValueError, match="measured detection rates"):
        reported_adequacy(AdequacyVerdict.ADEQUATE, {}, 0.5)
    with pytest.raises(ValueError, match="must be rates"):
        reported_adequacy(AdequacyVerdict.ADEQUATE, {"x": 1.5}, 0.5)


# ----------------------------------------------------------------- independent 1 kHz generator
def test_independent_generator_lag_baseline_and_peak_on_a_5_ms_grid(lag_settings):
    """Spikes drawn per 1 kHz row by the reviewer's generator: lag in ms, baseline and peak in Hz."""
    levels = ((3.0, 30.0, 8), (9.0, 90.0, 16), (18.0, 180.0, 24))
    for planted_lag in (15, 35):
        frames = make_session(np.random.default_rng(100 + planted_lag), lag_ms=planted_lag, b_hz=5.0,
                              peak_hz=80.0, su=8.0, sv=5.0, mu=(3.0, -2.0), levels=levels)
        grid = lag_settings.lag.grid_ms
        assert planted_lag in grid and grid[1] - grid[0] == 5
        assert (frames.run_start[frames.strokes["row_start"]] == frames.strokes["row_start"]).all()
        data = build_encoding_data(frames, grid)
        fit = fit_encoding_model(data, lag_settings, smear=SmearMode.ZERO, rng=np.random.default_rng(3))
        parameters = fit.parameters
        assert fit.status is FitStatus.CONVERGED, fit.status_detail
        assert fit.lag_ms == planted_lag                                   # exact on the 5 ms grid
        assert parameters["baseline_hz"] == pytest.approx(5.0, abs=0.6)
        assert parameters["mu_u_mm"] == pytest.approx(3.0, abs=1.0)
        assert parameters["mu_v_mm"] == pytest.approx(-2.0, abs=1.0)
        assert parameters["s_u0_mm"] == pytest.approx(8.0, rel=0.15)
        assert parameters["s_v0_mm"] == pytest.approx(5.0, rel=0.25)
        # Peak rate above baseline at the reference covariates: exp(g) for the 'light' force, score 0.
        gains = np.exp([fit.x[fit.layout.index[f"g[{i}]"]] for i in range(fit.layout.n_cells)])
        assert np.median(gains) == pytest.approx(80.0, rel=0.25)
        free = map_lag(frames, lag_settings)
        assert free.status is LagStatus.OK and abs(free.lag_interpolated_ms - planted_lag) < 4.0
