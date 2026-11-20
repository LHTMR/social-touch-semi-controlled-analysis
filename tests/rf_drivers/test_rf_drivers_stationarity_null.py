"""The two surrogate nulls (within-touch stationarity, trace exchange) on known frames and synthetic sessions.

False-positive rates and power are measured quantities, obtained over hundreds of synthetic sessions by a
calibration script and reported with the results; the tests here hold the mechanics.
"""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, SurrogateSettings, load_config
from analysis.rf_drivers.describe import build_cells, mesh_geometry, session_stroke_axis, variants
from analysis.rf_drivers.flows import (
    SURROGATE_CELLS_TABLE, SURROGATE_DIRNAME, SURROGATE_TABLE, descriptive_settings, load_touch_inputs,
    run_stationarity_null, touch_strata,
)
from analysis.rf_drivers.io.frames import build_touch_frames, load_touch_frames
from analysis.rf_drivers.maps import contact_exposure_values, descriptive_map
from analysis.rf_drivers.null_calibration import (
    DEPTH_FOLLOWING_CONDITIONS, DepthFollowingValidation, attainable_level, calibration_table,
    depth_following_validation,
)
from analysis.rf_drivers.simulate import GroundTruthRF, write_synthetic_dataset
from analysis.rf_drivers.stationarity_null import (
    CALIBRATION_NULL, NULL_VALIDITY, SURROGATE_QUANTITIES, PStatus, SurrogateStatus, block_domains, cell_surrogate_rows,
    entry_operator, exchanged_traces, rank_p, rank_summary, shift_offsets, shifted_traces, stratum_path_spread,
    surrogate_entry_values, surrogate_smoothed_maps,
)
from rf_drivers_fixtures import FLAT_SPIKES, SMALL_FIELD, descriptive_specs

FINGERTIP = "one finger tip"


def small_frames():
    """Block 1: touches (1,1,1) and (1,1,2) of 4 frames; block 2: one touch of 3 frames. Listed out of order."""
    contact = [(0, -1.0)]
    touches = [
        [(5.0, False, []), (6.0, True, contact), (7.0, True, contact), (8.0, False, [(1, 0.2), (0, -0.5)])],
        [(1.0, False, []), (2.0, True, contact), (3.0, False, contact), (4.0, False, [])],
        [(9.0, False, contact), (10.0, False, contact), (11.0, False, [])],
    ]
    frames = [frame for touch in touches for frame in touch]
    entries = [entry for frame in frames for entry in frame[2]]
    return build_touch_frames(
        "2030-03-03_ST99-01", 3, [[1, 1, 2], [1, 1, 1], [2, 1, 1]], [len(t) for t in touches],
        [f[0] for f in frames], np.array([f[1] for f in frames], dtype=bool), [len(f[2]) for f in frames],
        [e[0] for e in entries], [e[1] for e in entries])


# ------------------------------------------------------------------------------ traces
def test_within_touch_rotation_keeps_each_touch_its_own_firing():
    frames = small_frames()
    traces = shifted_traces(frames, domain="touch_contact_frames", min_shift_frames=10 ** 6, n_surrogates=30,
                            rng=np.random.default_rng(4))
    base = frames.frame_iff_hz
    rotated = np.flatnonzero(np.isin(base, [6.0, 7.0, 8.0]))                 # the only touch with 3 contact frames
    others = np.setdiff1d(np.arange(11), rotated)
    np.testing.assert_array_equal(traces.iff_hz[others], np.repeat(base[others, None], 30, axis=1))
    for k in range(30):
        column = traces.iff_hz[rotated, k].astype(float).tolist()
        assert sorted(column) == [6.0, 7.0, 8.0] and column != [6.0, 7.0, 8.0]
        assert column in ([7.0, 8.0, 6.0], [8.0, 6.0, 7.0])                   # a rotation, not a shuffle
    assert traces.touches_left_unchanged.tolist() == [False, True, True] and traces.short_blocks == ()
    with pytest.raises(ValueError, match="needs the strata"):
        shifted_traces(frames, domain="trace_exchange", min_shift_frames=1, n_surrogates=2,
                       rng=np.random.default_rng(0))
    missing = dataclasses.replace(frames, frame_iff_hz=np.where(np.arange(11) == 4, np.nan, base))
    with pytest.raises(ValueError, match="no instantaneous"):
        shifted_traces(missing, domain="touch_contact_frames", min_shift_frames=1, n_surrogates=2,
                       rng=np.random.default_rng(0))


def test_block_rotation_is_kept_and_labelled_not_valid():
    frames = small_frames()
    assert NULL_VALIDITY["contact_frames"] == NULL_VALIDITY["all_frames"] == "not_valid_under_touch_locked_dynamics"
    assert NULL_VALIDITY["touch_contact_frames"] == "within_touch_stationarity"
    np.testing.assert_array_equal(frames.frame_iff_hz[block_domains(frames, "all_frames")[1]], np.arange(1.0, 9.0))
    np.testing.assert_array_equal(frames.frame_iff_hz[block_domains(frames, "contact_frames")[1]], [2, 3, 6, 7, 8])
    traces = shifted_traces(frames, domain="all_frames", min_shift_frames=2, n_surrogates=5,
                            rng=np.random.default_rng(3))
    assert traces.short_blocks == (2,) and np.isnan(traces.iff_hz[block_domains(frames, "all_frames")[2]]).all()
    assert set(shift_offsets(7, 3, 50, np.random.default_rng(0)).tolist()) == {3, 4}
    with pytest.raises(ValueError, match="admits no offset"):
        shift_offsets(6, 3, 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="shift domain must be one of"):
        block_domains(frames, "touches")


def exchange_frames():
    """Six touches of one stratum (contact lengths 2, 4, 4, 4, 4, 4) and two of another; values name the touch."""
    touches, keys = [], []
    for k, length in enumerate([2, 4, 4, 4, 4, 4, 3, 3]):
        value = 10.0 * (k + 1)
        touches.append([(0.0, False, [])] + [(value + j, False, [(k % 3, -1.0)]) for j in range(length)])
        keys.append([1, 1 if k < 6 else 2, k + 1])
    frames = [frame for touch in touches for frame in touch]
    entries = [entry for frame in frames for entry in frame[2]]
    table = build_touch_frames(
        "2030-03-03_ST99-02", 3, keys, [len(t) for t in touches], [f[0] for f in frames],
        np.array([f[1] for f in frames], dtype=bool), [len(f[2]) for f in frames], [e[0] for e in entries],
        [e[1] for e in entries])
    return table, np.array([0] * 6 + [1] * 2)


def test_trace_exchange_gives_each_touch_another_touch_of_its_stratum_at_the_same_normalised_time():
    frames, strata = exchange_frames()
    traces = exchanged_traces(frames, strata, min_stratum_touches=3, n_surrogates=40, rng=np.random.default_rng(1))
    offsets = frames.frame_offsets
    assert traces.touches_left_unchanged.tolist() == [False] * 6 + [True] * 2      # the stratum of two is too small
    sources_seen = set()
    for k in range(40):
        for touch in range(8):
            column = traces.iff_hz[offsets[touch] + 1:offsets[touch + 1], k].astype(float)
            source = int(column[0] // 10) - 1
            if touch >= 6:
                assert source == touch                                              # left as it was
                continue
            assert source != touch and source < 6                                   # another touch, same stratum
            sources_seen.add((touch, source))
            length, source_length = len(column), 2 if source == 0 else 4
            expected = 10.0 * (source + 1) + (np.arange(length) * source_length) // length
            np.testing.assert_array_equal(column, expected)                         # same normalised time
        np.testing.assert_array_equal(traces.iff_hz[offsets[:-1], k], 0.0)          # non-contact frames untouched
        # One cycle: every trace of the stratum is used exactly once.
        used = sorted(int(traces.iff_hz[offsets[t] + 1, k] // 10) - 1 for t in range(6))
        assert used == list(range(6))
    assert len(sources_seen) > 12
    with pytest.raises(ValueError, match="one integer per touch"):
        exchanged_traces(frames, strata[:-1], min_stratum_touches=3, n_surrogates=2, rng=np.random.default_rng(1))
    with pytest.raises(ValueError, match="min_stratum_touches must be >= 2"):
        exchanged_traces(frames, strata, min_stratum_touches=1, n_surrogates=2, rng=np.random.default_rng(1))


def test_path_spread_within_a_stratum_says_when_exchange_cannot_detect_a_field():
    frames, strata = exchange_frames()
    positions = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])       # vertices 0, 1, 2
    spread = stratum_path_spread(frames, strata, positions)
    centroids = positions[[0, 1, 2, 0, 1, 2]]
    expected = np.sqrt(np.mean(np.sum((centroids - centroids.mean(axis=0)) ** 2, axis=1)))
    np.testing.assert_allclose(spread[:6], expected)
    np.testing.assert_allclose(spread[6:], np.sqrt(np.mean(np.sum((positions[[0, 1]] - [1.5, 0, 0]) ** 2, axis=1))))
    # Every touch on the same vertex: no spread, exchanging traces moves nothing.
    same = stratum_path_spread(frames, strata, np.zeros((3, 3)))
    np.testing.assert_array_equal(same, 0.0)


# ------------------------------------------------------------------------------ rank test
def test_rank_p_is_equal_tailed_two_sided_with_the_plus_one_correction():
    values = np.arange(1.0, 1000.0)                                                 # 999 surrogates
    assert rank_p(5000.0, values) == pytest.approx(2 / 1000)
    assert rank_p(-1.0, values) == pytest.approx(2 / 1000)
    assert rank_p(500.0, values) == 1.0
    assert rank_p(975.0, values) == pytest.approx(2 * 26 / 1000)                    # 25 at or above, plus one
    skewed = np.concatenate([np.zeros(90), np.arange(1.0, 11.0)])                   # 90 zeros, then 1 .. 10
    assert rank_p(0.0, skewed) == 1.0 and rank_p(10.0, skewed) == pytest.approx(2 * 2 / 101)
    summary = rank_summary(5000.0, values.tolist(), 0.95, observed_indeterminate=False)
    assert summary["p_rank"] == pytest.approx(0.002) and summary["p_status"] == "ok"
    assert summary["surrogate_median"] == 500.0 and "rank_p_above_05" not in summary
    held = rank_summary(5000.0, values.tolist(), 0.95, observed_indeterminate=True)
    assert held["p_rank"] is None and held["p_status"] == PStatus.OBSERVED_INDETERMINATE.value
    assert held["surrogate_median"] == 500.0
    assert rank_summary(None, values.tolist(), 0.95, observed_indeterminate=False)["p_status"] == "no_observed_value"
    few = rank_summary(1.0, [1.0] * 19, 0.95, observed_indeterminate=False)
    assert few["p_rank"] is None and few["p_status"] == PStatus.TOO_FEW_SURROGATES.value
    with pytest.raises(ValueError, match="finite"):
        rank_summary(1.0, [1.0, np.nan] * 10, 0.95, observed_indeterminate=False)
    with pytest.raises(ValueError, match="level"):
        rank_summary(1.0, values.tolist(), 1.0, observed_indeterminate=False)


# ------------------------------------------------------------------------------ synthetic sessions
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    by_id = {spec.session_id: spec for spec in descriptive_specs()}
    tuned_field = GroundTruthRF(background_hz=2.0, peak_hz=150.0, centre_ab=(0.0, 0.0), sd_major_mm=3.0,
                                sd_minor_mm=3.0, angle_deg=0.0)
    specs = (dataclasses.replace(by_id[SMALL_FIELD], iff_mode="spikes", rf=tuned_field), by_id[FLAT_SPIKES])
    root = tmp_path_factory.mktemp("rf_drivers_nulls")
    config = load_config(write_synthetic_dataset(root, specs, load_config(DEFAULT_CONFIG_PATH)))
    settings = dataclasses.replace(config.stationarity_null, n_surrogates=40, batch_size=25)
    return dataclasses.replace(config, stationarity_null=settings)


@pytest.fixture(scope="module")
def tuned(dataset):
    maps, mesh, table = load_touch_inputs(dataset, SMALL_FIELD)
    frames = load_touch_frames(dataset.frame_table_npz(SMALL_FIELD), session_id=SMALL_FIELD,
                               n_vertices=maps.n_vertices, expected_n_touches=maps.n_touches)
    return maps, mesh_geometry(mesh), table, frames


def test_operator_reproduces_the_stored_values_and_refuses_other_weights(tuned):
    maps, _, _, frames = tuned
    operator = entry_operator(frames, maps, 1.0, max_entries_per_chunk=50_000, zero_shift_tolerance_hz=1e-6)
    identity = frames.frame_iff_hz.astype(np.float32)[:, None]
    np.testing.assert_allclose(operator.apply(identity)[:, 0], maps.values, rtol=1e-4, atol=1e-3)
    constant = operator.apply(np.full((frames.n_frames, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(constant[:, 1], 2.0 * contact_exposure_values(maps), rtol=1e-5)
    np.testing.assert_array_equal(
        surrogate_entry_values(frames, maps, identity, 1.0, max_entries_per_chunk=10 ** 7,
                               zero_shift_tolerance_hz=1e-6), operator.apply(identity))
    with pytest.raises(ValueError, match="no surrogate is built"):
        entry_operator(frames, maps, 2.0, max_entries_per_chunk=10 ** 7, zero_shift_tolerance_hz=1e-6)
    with pytest.raises(ValueError, match="traces must be"):
        operator.apply(identity[:-1])


def test_tuned_neuron_departs_from_both_nulls_and_fast_maps_equal_slow_ones(dataset, tuned):
    maps, geometry, table, frames = tuned
    cells = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}
    cell = cells[(FINGERTIP, "stroke")]
    settings = variants(dataset.descriptive_maps)[0].settings
    arguments = (geometry, session_stroke_axis(table, maps, geometry).axis_chart, settings,
                 descriptive_settings(dataset))
    operator = entry_operator(frames, maps, 1.0, max_entries_per_chunk=10 ** 7, zero_shift_tolerance_hz=1e-6)
    strata = touch_strata(frames, table)
    assert len(np.unique(strata)) > 8                                             # block x trial x direction
    rotated = shifted_traces(frames, domain="touch_contact_frames", min_shift_frames=1, n_surrogates=39,
                             rng=np.random.default_rng(5))
    exchanged = exchanged_traces(frames, strata, min_stratum_touches=3, n_surrogates=39,
                                 rng=np.random.default_rng(6))
    assert not exchanged.touches_left_unchanged.any()
    for traces in (rotated, exchanged):
        values = operator.apply(traces.iff_hz)
        status, rows = cell_surrogate_rows(maps, contact_exposure_values(maps), values, traces.short_blocks, cell,
                                           *arguments, level=0.95)
        assert status is SurrogateStatus.OK
        assert [(row["descriptor"], row["quantity"]) for row in rows] == list(SURROGATE_QUANTITIES)
        by_key = {(row["descriptor"], row["quantity"]): row for row in rows}
        peak = by_key[("peak_hz", "neural_value")]
        # A field of SD 3 mm firing up to 150 Hz: its peak is above every surrogate of either null.
        assert peak["n_surrogates_defined"] == 39 and peak["p_rank"] == pytest.approx(2 / 40)
        assert peak["observed"] > peak["surrogate_high"] and peak["rank_p_above_05"] is False
        for row in rows:
            # One criterion: the flag is the rank p restated; no p for an indeterminate ratio.
            assert (row["rank_p_above_05"] is None) == (row["p_rank"] is None)
            if row["p_rank"] is not None:
                assert row["rank_p_above_05"] == (row["p_rank"] > 0.05)
            if row["quantity"] == "log_ratio" and row["difference_kind"] == "indeterminate":
                assert row["p_rank"] is None and row["p_status"] == PStatus.OBSERVED_INDETERMINATE.value
    # The fast construction of the surrogate maps equals the map built column by column.
    values = operator.apply(rotated.iff_hz[:, :3])
    observed = descriptive_map(maps, maps.values, cell.touch_rows, geometry, settings)
    fast = surrogate_smoothed_maps(maps, values, cell.touch_rows, geometry, settings, observed)
    for k in range(3):
        slow = descriptive_map(maps, values[:, k], cell.touch_rows, geometry, settings)
        np.testing.assert_allclose(fast[:, k], slow.smoothed[observed.support], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="distinct touches of the observed map"):
        surrogate_smoothed_maps(maps, values, cell.touch_rows[:-1], geometry, settings, observed)
    with pytest.raises(ValueError, match="surrogate_values must be"):
        cell_surrogate_rows(maps, contact_exposure_values(maps), values[:-1], (), cell, *arguments, level=0.95)


def test_run_writes_both_nulls_with_their_names_statuses_and_figures(dataset):
    before = {p for p in dataset.data_root.rglob("*") if p.is_file()}
    table_path, cells_path, calibration_path, figure_dir = run_stationarity_null(dataset, overwrite=False, n_workers=1)
    folder = dataset.output_dir(SURROGATE_DIRNAME)
    assert folder.name == "80_stationarity_null"
    assert (table_path, cells_path) == (folder / SURROGATE_TABLE, folder / SURROGATE_CELLS_TABLE)
    written = {p for p in dataset.data_root.rglob("*") if p.is_file()} - before
    assert written and all(folder in p.parents for p in written)
    cells, table = pd.read_csv(cells_path), pd.read_csv(table_path)
    assert set(cells["shift_domain"]) == {"touch_contact_frames", "trace_exchange"}
    assert set(cells.loc[cells["is_primary_domain"], "null_validity"]) == {"within_touch_stationarity"}
    assert set(cells.loc[~cells["is_primary_domain"], "null_validity"]) == {
        "trace_exchange_within_trial_and_direction"}
    assert set(cells["surrogate_status"]) <= {status.value for status in SurrogateStatus}
    ok = cells[cells["surrogate_status"] == "ok"]
    assert len(ok) >= 8 and len(table) == len(ok) * len(SURROGATE_QUANTITIES)
    assert (table["n_surrogates"] == 40).all()                                     # two batches of 25 and 15
    assert (cells["stratum_path_spread_median_mm"].dropna() > 0).all()
    # Every row says whether its null keeps its level when untuned firing follows the depth of the press,
    # as measured in the calibration table written beside the results.
    calibration = pd.read_csv(calibration_path)
    assert calibration_path == folder / "null_calibration.csv"
    statuses = {status.value for status in DepthFollowingValidation}
    for frame in (cells, table):
        assert set(frame["depth_following_validation"]) <= statuses - {"not_calibrated_for_this_null_or_subset"}
        for (domain, subset), group in frame.groupby(["shift_domain", "subset"]):
            assert group["depth_following_validation"].nunique() == 1
            expected = depth_following_validation(CALIBRATION_NULL[domain], subset).value
            assert group["depth_following_validation"].iloc[0] == expected
    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    caveats = manifest["null_calibration_under_depth_following"]
    assert len(caveats["status"]) == 6 and set(caveats["status"].values()) <= statuses
    assert len(caveats["measured"]) == len(calibration[calibration["condition"].isin(DEPTH_FOLLOWING_CONDITIONS)])
    assert (ok["share_touches_unchanged"] <= 0.10).all()
    has_p = table["p_rank"].notna()
    assert table.loc[has_p, "p_rank"].between(2 / 41 - 1e-9, 1.0).all()
    assert (table.loc[has_p, "p_status"] == "ok").all() and (table.loc[~has_p, "p_status"] != "ok").all()
    assert table.loc[table["quantity"] == "neural_value", "p_rank"].notna().all()
    for session_id in (SMALL_FIELD, FLAT_SPIKES):
        for domain in ("touch_contact_frames", "trace_exchange"):
            assert (figure_dir / f"{session_id}_stationarity_null_{domain}.png").stat().st_size > 5000
    with pytest.raises(FileExistsError):
        run_stationarity_null(dataset, overwrite=False, n_workers=1)

    # A stratum floor no stratum reaches: every exchange cell gets the status, the stationarity cells do not.
    strict = dataclasses.replace(dataset.stationarity_null, exchange_min_stratum_touches=1000)
    run_stationarity_null(dataclasses.replace(dataset, stationarity_null=strict), overwrite=True, n_workers=1)
    cells = pd.read_csv(cells_path)
    exchange = cells[(cells["shift_domain"] == "trace_exchange") & (cells["surrogate_status"] != "cell_not_described")]
    assert set(exchange["surrogate_status"]) == {SurrogateStatus.STRATUM_TOO_SMALL.value}
    assert (exchange["share_touches_unchanged"] == 1.0).all()
    assert "ok" in set(cells.loc[cells["shift_domain"] == "touch_contact_frames", "surrogate_status"])
    with pytest.raises(ValueError, match="n_workers"):
        run_stationarity_null(dataset, overwrite=True, n_workers=0)


@pytest.mark.parametrize("changes, message", [
    (dict(n_surrogates=10), "n_surrogates must be >= 20"),
    (dict(batch_size=0), "batch_size must be >= 1"),
    (dict(exchange_min_stratum_touches=1), "exchange_min_stratum_touches >= 2"),
    (dict(shift_domain="touches"), "shift_domain must be one of"),
    (dict(shift_domains_also=["touch_contact_frames"]), "other than the primary"),
    (dict(families=[]), "non-empty list"),
    (dict(band_level=1.0), "band_level"),
])
def test_null_settings_refuse_invalid_values(changes, message):
    mapping = dict(n_surrogates=999, batch_size=111, min_shift_ms=10000, shift_domain="touch_contact_frames",
                   shift_domains_also=["trace_exchange"], exchange_min_stratum_touches=3,
                   exchange_max_unchanged_share=0.1, families=["gesture"], band_level=0.95,
                   zero_shift_tolerance_hz=1e-6, seed=1)
    SurrogateSettings.from_mapping(dict(mapping), "stationarity_null")
    mapping.update(changes)
    with pytest.raises(ValueError, match=message):
        SurrogateSettings.from_mapping(mapping, "stationarity_null")


def test_calibration_table_is_complete_and_gives_one_status_per_null_and_subset():
    table = calibration_table()
    conditions = set(table["condition"])
    assert set(DEPTH_FOLLOWING_CONDITIONS) < conditions and {"homogeneous", "tuned_3mm"} < conditions
    assert len(table) == len(conditions) * 2 * 3 * 2             # nulls x subsets x (peak, area at half contrast)
    assert set(table["null"]) == {"within_touch_stationarity", "trace_exchange"}
    assert table["share_p_le_05"].between(0.0, 1.0).all() and (table["sessions_with_p"] >= 150).all()
    assert not table.loc[table["condition"].isin(DEPTH_FOLLOWING_CONDITIONS), "has_spatial_tuning"].any()
    # The level a 99-surrogate rank test attains at p <= 0.05 is 0.04: the two lowest or two highest of 100.
    assert attainable_level(99) == pytest.approx(0.04) and attainable_level(999) == pytest.approx(0.05)
    assert attainable_level(19) == pytest.approx(0.0) and attainable_level(39) == pytest.approx(0.05)
    assert attainable_level(100) == pytest.approx(4 / 101) and attainable_level(99, 0.10) == pytest.approx(0.10)
    # ... checked against the rank p itself: of the 100 possible ranks of an observed value, 4 are flagged.
    surrogates = np.arange(99) + 0.5
    flagged = sum(rank_p(position, surrogates) <= 0.05 for position in range(100))
    assert flagged == 4
    with pytest.raises(ValueError, match="n_surrogates"):
        attainable_level(0)
    assert set(table["attainable_level"].round(12)) == {0.04}
    # The rule, recomputed here: flagged share minus two standard errors above that level in any
    # depth-following row.
    untuned = table[table["condition"].isin(DEPTH_FOLLOWING_CONDITIONS)]
    for (null, subset), group in untuned.groupby(["null", "subset"]):
        share = group["n_p_le_05"] / group["sessions_with_p"]
        exceeds = (share - 2.0 * np.sqrt(share * (1.0 - share) / group["sessions_with_p"]) > 0.04).any()
        expected = (DepthFollowingValidation.NOT_VALIDATED if exceeds else DepthFollowingValidation.NO_EXCESS)
        assert depth_following_validation(null, subset) is expected
    assert depth_following_validation("within_touch_stationarity", "stroke_speed_3") is (
        DepthFollowingValidation.NOT_CALIBRATED)
    assert depth_following_validation(CALIBRATION_NULL["contact_frames"], "tap") is (
        DepthFollowingValidation.NOT_CALIBRATED)
