"""Tests of the encoding config and of the stroke frame table (design 4.1)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ruamel.yaml import YAML

import analysis
from analysis.rf_drivers import encoding_config, encoding_model
from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, EncodingConfig, load_encoding_config
from analysis.rf_drivers.encoding_synthetic import series_with_contact_location
from analysis.rf_drivers.interpreter_guard import REPO_ROOT
from analysis.rf_drivers.io import stroke_frames as frames_module
from analysis.rf_drivers.io.stroke_frames import (
    STROKE_TABLE_COLUMNS,
    bin_design,
    bin_table,
    build_stroke_frames,
    direction_label_agreement,
    feasibility_row,
    read_stroke_series,
)
from analysis.rf_drivers.simulate import simulate_session
from rf_drivers_encoding_fixtures import LEVELS, encoding_case, encoding_spec  # noqa: F401
from rf_drivers_fixtures import make_spec


# ----------------------------------------------------------------- checkout
def test_encoding_modules_are_imported_from_this_worktree():
    src = (Path(REPO_ROOT) / "src").resolve()
    assert Path(__file__).resolve().parents[2] == Path(REPO_ROOT).resolve()
    for module in (analysis, encoding_config, encoding_model, frames_module):
        assert src in Path(module.__file__).resolve().parents, module.__file__


# ----------------------------------------------------------------- config
def _raw_config():
    with open(DEFAULT_ENCODING_CONFIG_PATH, "r", encoding="utf-8") as handle:
        return YAML(typ="rt").load(handle)


def test_default_encoding_config_loads_with_the_design_values():
    config = load_encoding_config(DEFAULT_ENCODING_CONFIG_PATH)
    assert config.frames.bin_width_ms == 5
    assert config.model.lag_grid_ms == tuple(range(0, 61, 5))
    assert config.model.width_bounds_mm == (0.5, 60.0)
    assert config.model.smear_bounds_ms == (0.1, 200.0)
    assert (config.model.penalty_sd.block_offset_mm, config.model.penalty_sd.block_log_gain,
            config.model.penalty_sd.width_slope, config.model.penalty_sd.gain_covariate) == (2.0, 0.3, 0.5, 1.0)
    assert config.fit.n_starts == 5
    assert (config.fit.max_loglik_gap_between_starts, config.fit.max_width_relative_gap) == (0.5, 0.05)
    assert (config.inference.block_bootstrap_min_blocks, config.inference.leave_one_block_out_min_blocks) == (7, 3)
    assert (config.diagnostics.residual_cell_mm, config.diagnostics.inadequate_patch_mm2) == (2.0, 50.0)
    assert config.gate.criteria.recovery_median_range == (0.075, 0.125)


def test_encoding_config_file_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_encoding_config(tmp_path / "absent.yaml")


@pytest.mark.parametrize("section, key", [
    (None, "seed"), (None, "gate"), ("frames", "bin_width_ms"), ("model", "lag_grid_ms"),
    ("fit", "n_starts"), ("identifiability", "hessian_step"), ("inference", "n_reference"),
    ("diagnostics", "residual_cell_mm"), ("gate", "truth"), (None, "lag"), ("lag", "grid_ms"),
    ("lag", "min_criterion_drop"), ("inference", "min_usable_refit_share"),
    ("frames", "max_bridged_dropout_ms"), ("lag", "max_within_drop_width_ms"),
    ("frames", "unbridgeable_dropout"),
])
def test_missing_key_raises(section, key):
    raw = _raw_config()
    del (raw if section is None else raw[section])[key]
    with pytest.raises(ValueError, match="missing key"):
        EncodingConfig.from_mapping(raw, "test")


@pytest.mark.parametrize("section", [None, "frames", "model", "fit", "gate"])
def test_unknown_key_raises(section):
    raw = _raw_config()
    (raw if section is None else raw[section])["surprise"] = 1
    with pytest.raises(ValueError, match="unknown key"):
        EncodingConfig.from_mapping(raw, "test")


@pytest.mark.parametrize("path, value, message", [
    (("model", "lag_grid_ms"), [0, 10, 5], "strictly increasing"),
    (("model", "lag_grid_ms"), [0, 5], "at least 3"),
    (("model", "theta_bound_deg"), 60.0, "swap"),
    (("model", "width_bounds_mm"), [0.0, 60.0], "strictly positive"),
    (("fit", "n_starts"), 1, "n_starts"),
    (("fit", "profile_function_tolerance"), 1e-12, "profile_function_tolerance"),
    (("inference", "leave_one_block_out_min_blocks"), 9, "leave_one_block_out_min_blocks"),
    (("gate", "truth", "lag_ms"), 22, "not on model.lag_grid_ms"),
    (("frames", "bin_width_ms"), 0, "> 0"),
    (("lag", "grid_ms"), [0, 5, 15], "evenly spaced"),
    (("frames", "unbridgeable_dropout"), "interpolate", "must be one of"),
    (("lag", "n_folds"), 1, "n_folds"),
    (("inference", "min_usable_refit_share"), 1.5, "between 0 and 1"),
    (("seed",), -1, "seed"),
])
def test_invalid_value_raises(path, value, message):
    raw = _raw_config()
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        EncodingConfig.from_mapping(raw, "test")


# ----------------------------------------------------------------- frame table
def test_stroke_table_holds_every_stroke_with_its_labels(encoding_case):
    frames, session = encoding_case.frames, encoding_case.session
    strokes = frames.strokes
    generated = session.touches.loc[session.touches["gesture"] == "stroke"]
    assert tuple(strokes.columns) == STROKE_TABLE_COLUMNS
    assert len(strokes) == len(generated) == 3 * sum(n for _, _, n in LEVELS)
    assert len(frames.dropped) == 0
    assert sorted(strokes["block_order_id"].unique()) == [1, 2, 3]
    assert strokes["trial"].nunique() == 9
    assert set(strokes.loc[strokes["block_order_id"] == 2, "contactor_instructed"]) == {"whole hand"}
    assert not strokes.isna().any().any()


def test_speed_is_the_contact_row_mean_and_z_is_its_log2(encoding_case):
    strokes = encoding_case.frames.strokes
    expected = {level: speed for level, speed, _ in LEVELS}
    for level, group in strokes.groupby("speed_instructed_cm_s"):
        np.testing.assert_allclose(group["speed_mm_s"], expected[level], rtol=1e-12)
        np.testing.assert_allclose(group["z_speed"], np.log2(expected[level] / 100.0), rtol=1e-12)
        np.testing.assert_allclose(group["path_speed_mm_s"], expected[level], rtol=0.02)


def test_counts_are_the_spikes_of_the_bins(encoding_case):
    frames = encoding_case.frames
    strokes = frames.strokes
    assert len(frames.counts) == strokes["n_bins"].sum() == frames.n_bins
    assert frames.counts.sum() == strokes["spikes_in_bins"].sum()
    assert (strokes["spikes_in_bins"] <= strokes["spike_count"]).all()
    assert (strokes["n_bins"] == strokes["n_rows"] // frames.bin_width_ms).all()
    first = strokes.iloc[0]
    rows = frames.spikes[first["row_start"]:first["row_start"] + 5 * first["n_bins"]]
    np.testing.assert_array_equal(frames.counts[:first["n_bins"]], rows.reshape(-1, 5).sum(axis=1))


def test_stroke_plane_recovers_the_generator_axes(encoding_case):
    frames = encoding_case.frames
    assert frames.out_of_plane_rms_mm < 1e-6
    # Strokes run along the chart b axis (y): u is +-y, v is +-x, each with a positive largest component.
    np.testing.assert_allclose(np.abs(frames.plane_axes), [[0, 1, 0], [1, 0, 0]], atol=0.05)
    assert (frames.plane_axes[np.arange(2), np.argmax(np.abs(frames.plane_axes), axis=1)] > 0).all()
    tracked = frames.uv[frames.tracked]
    assert np.isfinite(tracked).all() and np.isnan(frames.uv[~frames.tracked]).all()
    # Path spread across the axis is the generator's scatter of the touch centres (4 mm).
    assert 3.0 < frames.strokes["mean_v_mm"].std() < 5.0
    np.testing.assert_allclose(frames.strokes["span_u_mm"], 50.0, rtol=0.02)


def test_direction_alternates_and_matches_the_upstream_labels(encoding_case):
    strokes = encoding_case.frames.strokes
    assert set(strokes["direction"]) == {-1, 1}
    assert (strokes["direction"].to_numpy()[1:] != strokes["direction"].to_numpy()[:-1]).all()
    np.testing.assert_allclose(strokes["motion_u"] ** 2 + strokes["motion_v"] ** 2, 1.0, rtol=1e-12)
    assert direction_label_agreement(strokes) == 1.0


def test_footprint_is_area_over_four_pi(encoding_case):
    strokes = encoding_case.frames.strokes
    # A disc of radius R has area pi R^2, hence rho = R / 2 (the mesh discretises the disc).
    finger = strokes.loc[strokes["contactor_instructed"] == "one finger tip", "rho_median_mm"]
    hand = strokes.loc[strokes["contactor_instructed"] == "whole hand", "rho_median_mm"]
    assert abs(finger.median() - 2.0) < 0.25 and abs(hand.median() - 3.5) < 0.25
    assert (strokes["n_area_filled_rows"] == 0).all()


def test_contact_size_score_is_centred_within_contactor(encoding_case):
    strokes = encoding_case.frames.strokes
    means = strokes.groupby("contactor_instructed")["contact_size_score"].mean()
    np.testing.assert_allclose(means, 0.0, atol=1e-9)


def test_area_gaps_are_interpolated_and_counted(tmp_path):
    from rf_drivers_encoding_fixtures import encoding_trials, frames_from_spec, light_settings
    spec = encoding_spec(session_id="2030-02-01_ST93-02", trials=encoding_trials(n_blocks=1),
                         depth_dropout_fraction=0.2, seed=5)
    _, _, _, series, frames = frames_from_spec(spec, tmp_path, light_settings())
    strokes = frames.strokes
    share = strokes["n_area_filled_rows"].sum() / strokes["n_tracked_rows"].sum()
    assert 0.15 < share < 0.25
    stroke = strokes.iloc[0]
    rows = slice(stroke["row_start"], stroke["row_stop"])
    tracked = frames.tracked[rows]
    assert np.isfinite(frames.area_mm2[rows][tracked]).all()
    assert np.isnan(frames.area_mm2[rows][~tracked]).all()
    raw = series["contact_area"].to_numpy()[rows]
    kept = tracked & np.isfinite(raw)
    np.testing.assert_array_equal(frames.area_mm2[rows][kept], raw[kept])
    assert feasibility_row(frames)["area_filled_row_share"] == pytest.approx(share)


# ----------------------------------------------------------------- bins
def test_bin_design_reads_the_position_one_lag_earlier(encoding_case):
    frames = encoding_case.frames
    zero, lagged = bin_design(frames, 0), bin_design(frames, 20)
    assert zero.n_bins_total == lagged.n_bins_total == frames.n_bins
    for design in (zero, lagged):
        every = np.sort(np.concatenate([design.bin_index, design.off_bin_index, design.excluded_bin_index]))
        np.testing.assert_array_equal(every, np.arange(frames.n_bins))
    # No dropout in the generator: nothing is excluded at lag 0; with a 20 ms lag the first 4 bins of
    # every stroke read a row before the stroke and are excluded, not counted as baseline.
    assert len(zero.excluded_bin_index) == 0
    assert len(lagged.excluded_bin_index) == 4 * len(frames.strokes)
    stroke = frames.strokes.iloc[3]
    member = lagged.stroke == 3
    within = lagged.bin_index[member] - stroke["bin_start"]
    rows = stroke["row_start"] + within * 5 + 2 - 20
    np.testing.assert_array_equal(lagged.u[member], frames.uv[rows, 0])
    np.testing.assert_array_equal(lagged.rho2[member], frames.area_mm2[rows] / (4 * np.pi))
    # The 20 padding rows before contact hold 4 bins that read a row without contact at any lag.
    assert (np.bincount(lagged.off_stroke, minlength=len(frames.strokes)) >= 4).all()


def test_tracker_dropouts_are_excluded_not_modelled_as_baseline(encoding_case):
    series = encoding_case.series.copy()
    first = (series["block_order_id"] == 1) & (series["trial_id"] == 1.0) & (series["single_touch_id"] == 1.0)
    rows = np.flatnonzero((first & (series["contact_detected"] == 1)).to_numpy())[200:260]
    series.loc[rows, ["contact_location_x", "contact_location_y", "contact_location_z"]] = np.nan
    frames = _rebuild(encoding_case, series=series)
    design = bin_design(frames, 0)
    assert frames.n_bridged_rows == 0                      # 60 ms is longer than the bridged length
    assert (frames.n_unbridged_runs, frames.n_unbridged_rows) == (1, 60)     # rule 'exclude': counted
    assert len(design.excluded_bin_index) == 12            # 60 dropout rows = 12 bins of 5 ms
    # Rule 'raise': the same dropout stops the build.
    strict = replace(encoding_case.settings.frames, unbridgeable_dropout="raise")
    with pytest.raises(ValueError, match="cannot be bridged"):
        _rebuild(encoding_case, series=series, settings=strict)
    assert _rebuild(encoding_case, settings=strict).n_unbridged_runs == 0    # no dropout: nothing to raise on
    assert set(design.excluded_bin_index).isdisjoint(design.off_bin_index)
    assert len(bin_design(encoding_case.frames, 0).off_bin_index) == len(design.off_bin_index)


def test_one_lost_video_frame_is_bridged_by_interpolation_and_counted(encoding_case):
    series = encoding_case.series.copy()
    first = (series["block_order_id"] == 1) & (series["trial_id"] == 1.0) & (series["single_touch_id"] == 1.0)
    contact_rows = np.flatnonzero((first & (series["contact_detected"] == 1)).to_numpy())
    lost = contact_rows[200:233]                           # 33 ms: one video frame
    series.loc[lost, ["contact_location_x", "contact_location_y", "contact_location_z", "contact_area",
                      "contact_depth"]] = np.nan
    frames = _rebuild(encoding_case, series=series)
    assert frames.n_bridged_rows == 33 and frames.tracked[lost].all()
    assert frames.n_bridged_runs == 1 and frames.n_unbridged_runs == 0
    spikes = encoding_case.series["Nerve_spike"].to_numpy()
    assert frames.bridged_spike_share == pytest.approx(spikes[lost].sum() / spikes.sum())
    row = feasibility_row(frames)
    assert row["n_bridged_frames"] == 1 and row["bridged_spike_share"] == frames.bridged_spike_share
    # A frame one row longer than the limit is not bridged.
    tight = replace(encoding_case.settings.frames, max_bridged_dropout_ms=32)
    assert _rebuild(encoding_case, series=series, settings=tight).n_bridged_runs == 0
    assert len(bin_design(frames, 0).excluded_bin_index) == 0
    # The generator moves at constant speed: interpolation returns the positions that were removed.
    # (to 0.02 mm: the plane is refitted without the removed rows)
    np.testing.assert_allclose(frames.uv[lost], encoding_case.frames.uv[lost], atol=0.02)
    np.testing.assert_allclose(frames.area_mm2[lost[[0, -1]]], encoding_case.frames.area_mm2[lost[[0, -1]]], rtol=0.2)
    assert feasibility_row(frames)["bridged_row_share_of_contact"] > 0
    # A dropout that reaches the end of the contact has no tracked row after it: it stays excluded.
    open_ended = encoding_case.series.copy()
    open_ended.loc[contact_rows[-20:], ["contact_location_x", "contact_location_y", "contact_location_z"]] = np.nan
    left_open = _rebuild(encoding_case, series=open_ended)
    assert left_open.n_bridged_rows == 0 and (left_open.n_unbridged_runs, left_open.n_unbridged_rows) == (1, 20)


def test_lagged_position_is_read_from_the_preceding_stroke_when_the_rows_run_without_a_gap(encoding_case):
    """Real strokes follow each other without leaving the skin: the position one lag before the first
    bins of a stroke is the end of the preceding stroke, not an unknown."""
    frames = encoding_case.frames
    strokes = frames.strokes
    # In the generator every stroke is its own run: the rows before it are unknown.
    assert (frames.run_start[strokes["row_start"]] == strokes["row_start"]).all()
    assert len(bin_design(frames, 20).excluded_bin_index) == 4 * len(strokes)
    # Close the gap between the first two strokes: the second one now sees the end of the first.
    series = encoding_case.series.copy()
    first, second = strokes.iloc[0], strokes.iloc[1]
    shift = series["time"].iloc[second["row_start"]] - series["time"].iloc[first["row_stop"] - 1] - 0.001
    rows = np.arange(second["row_start"], second["row_stop"])
    series.loc[rows, "time"] = series.loc[rows, "time"] - shift
    joined = _rebuild(encoding_case, series=series)
    assert joined.run_start[second["row_start"]] == first["row_start"]
    design = bin_design(joined, 20)
    assert len(design.excluded_bin_index) == 4 * (len(strokes) - 1)
    lagged_rows = second["row_start"] + np.arange(4) * 5 + 2 - 20           # rows of the first stroke
    assert (lagged_rows < second["row_start"]).all()
    assert not joined.contact[lagged_rows].any()                            # its trailing padding: no contact
    assert set(second["bin_start"] + np.arange(4)) <= set(design.off_bin_index)


def test_zero_area_on_a_tracked_row_and_single_stroke_group_raise(encoding_case):
    series = encoding_case.series.copy()
    row = np.flatnonzero((series["contact_detected"] == 1).to_numpy())[50]
    series.loc[row, "contact_area"] = 0.0
    with pytest.raises(ValueError, match="contact area <= 0"):
        _rebuild(encoding_case, series=series)
    lonely = encoding_case.series.copy()
    hand = lonely["contact_area_metadata"] == "whole hand"
    keys = lonely.loc[hand, ["block_order_id", "trial_id", "single_touch_id"]].drop_duplicates().iloc[1:]
    drop = lonely.merge(keys, on=["block_order_id", "trial_id", "single_touch_id"], how="left", indicator=True)["_merge"] == "both"
    table = encoding_case.touch_table
    with pytest.raises(ValueError, match="holds a single stroke"):
        _rebuild(encoding_case, series=lonely.loc[~drop.to_numpy()].reset_index(drop=True), touch_table=table)


@pytest.mark.parametrize("lag", [-5, 2.5, True, "10"])
def test_bin_design_rejects_an_invalid_lag(encoding_case, lag):
    with pytest.raises(ValueError, match="lag_ms"):
        bin_design(encoding_case.frames, lag)


def test_bin_table_lists_the_driven_bins(encoding_case):
    frames = encoding_case.frames
    table = bin_table(frames, 10)
    design = bin_design(frames, 10)
    assert len(table) == len(design.bin_index)
    assert table["spike_count"].sum() == frames.counts[design.bin_index].sum()
    assert not table.isna().any().any()


def test_feasibility_row_counts(encoding_case):
    row = feasibility_row(encoding_case.frames)
    assert (row["n_strokes"], row["n_blocks"], row["n_trials"]) == (90, 3, 9)
    assert row["levels_cm_s"] == "3/9/18"
    assert row["strokes_by_level"] == "18/30/42"
    assert row["blocks_by_level"] == "3/3/3"
    assert row["direction_label_agreement"] == 1.0


# ----------------------------------------------------------------- fail-fast
def _rebuild(case, series=None, touch_table=None, settings=None):
    return build_stroke_frames(
        case.series if series is None else series, session_id=case.spec.session_id,
        settings=case.settings.frames if settings is None else settings,
        touch_table=case.touch_table if touch_table is None else touch_table)


def test_rebuild_is_deterministic(encoding_case):
    again = _rebuild(encoding_case)
    np.testing.assert_array_equal(again.counts, encoding_case.frames.counts)
    np.testing.assert_array_equal(again.uv, encoding_case.frames.uv)
    assert again.strokes.equals(encoding_case.frames.strokes)


def test_missing_series_file_and_column_raise(encoding_case, tmp_path):
    with pytest.raises(FileNotFoundError):
        read_stroke_series(tmp_path / "absent.csv")
    path = tmp_path / "no_location.csv"
    encoding_case.series.drop(columns=["contact_location_y"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing column"):
        read_stroke_series(path)
    with pytest.raises(ValueError, match="missing column"):
        _rebuild(encoding_case, series=encoding_case.series.drop(columns=["contact_area"]))


def test_series_without_strokes_raises(tmp_path):
    session = simulate_session(make_spec("2030-01-01_ST91-01", "plane"))
    series = series_with_contact_location(session)
    path = tmp_path / "taps.csv"
    series.loc[series["type_metadata"] == "tap"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no stroke row"):
        read_stroke_series(path)


def test_contact_location_needs_a_plane_session():
    session = simulate_session(make_spec("2030-01-02_ST92-01", "saddle", surface_radius_mm=25.0))
    with pytest.raises(ValueError, match="plane sessions only"):
        series_with_contact_location(session)


@pytest.mark.parametrize("column, value, message", [
    ("spike_count", 10_000, "spike_count"),
    ("n_contact_rows", 1, "n_contact_rows"),
    ("hand_speed_mm_s_contact", 1.0, "speed"),
    ("force_instructed", "none", "force_instructed"),
    ("gesture", "tap", "is a 'tap'"),
])
def test_disagreement_with_the_touch_table_raises(encoding_case, column, value, message):
    table = encoding_case.touch_table.copy()
    row = table.index[table["gesture"] == "stroke"][0]
    table.loc[row, column] = value
    with pytest.raises(ValueError, match=message):
        _rebuild(encoding_case, touch_table=table)


def test_stroke_absent_from_the_touch_table_raises(encoding_case):
    table = encoding_case.touch_table
    with pytest.raises(ValueError, match="not in the touch table"):
        _rebuild(encoding_case, touch_table=table.loc[table["gesture"] == "tap"])


@pytest.mark.parametrize("column, value, message", [
    ("Nerve_spike", 2.0, "unknown value"),
    ("force_metadata", "crushing", "unknown value"),
    ("gesture_type", "tap", "unknown value"),
    ("time", np.nan, "missing value"),
    ("single_touch_id", 1.5, "not integer-valued"),
])
def test_invalid_series_value_raises(encoding_case, column, value, message):
    series = encoding_case.series.copy()
    series.loc[series.index[40], column] = value
    with pytest.raises(ValueError, match=message):
        _rebuild(encoding_case, series=series)


def test_non_contiguous_stroke_raises(encoding_case):
    series = encoding_case.series
    first = series.loc[series["trial_id"] == series["trial_id"].iloc[0]].index
    swapped = series.drop(index=first[:10]).reset_index(drop=True)
    with pytest.raises(ValueError, match="n_rows|not contiguous"):
        _rebuild(encoding_case, series=swapped)
    keys = series[["block_order_id", "trial_id", "single_touch_id"]].drop_duplicates()
    assert len(keys) > 2
    one = (series["single_touch_id"] == 1.0) & (series["trial_id"] == 1.0) & (series["block_order_id"] == 1)
    moved = series.copy()
    moved = moved.loc[~one]._append(moved.loc[one].iloc[:5]).reset_index(drop=True)
    moved = moved._append(series.loc[one].iloc[5:]).reset_index(drop=True)
    shuffled = moved.iloc[np.r_[len(moved) - 3:len(moved), 0:len(moved) - 3]].reset_index(drop=True)
    with pytest.raises(ValueError, match="not contiguous"):
        _rebuild(encoding_case, series=shuffled)


def test_positions_far_from_a_plane_raise(encoding_case):
    settings = replace(encoding_case.settings.frames, max_out_of_plane_rms_mm=1e-9)
    series = encoding_case.series.copy()
    rng = np.random.default_rng(0)
    series["contact_location_z"] = series["contact_location_z"] + rng.normal(0.0, 0.5, len(series))
    with pytest.raises(ValueError, match="assumption A-1"):
        _rebuild(encoding_case, series=series, settings=settings)


def test_strokes_below_the_row_minimum_are_dropped_and_counted(encoding_case):
    # Fast strokes hold 278 contact rows, the others 556 and 1667.
    settings = replace(encoding_case.settings.frames, min_contact_rows=400)
    frames = _rebuild(encoding_case, settings=settings)
    assert len(frames.strokes) == 48 and len(frames.dropped) == 42
    assert set(frames.dropped["reason"]) == {"too_few_tracked_rows"}
    assert frames.n_bins == len(frames.counts)
    with pytest.raises(ValueError, match="no usable stroke"):
        _rebuild(encoding_case, settings=replace(settings, min_contact_rows=10_000))


def test_stroke_without_any_area_is_dropped(encoding_case):
    series = encoding_case.series.copy()
    first = (series["block_order_id"] == 1) & (series["trial_id"] == 1.0) & (series["single_touch_id"] == 1.0)
    series.loc[first, ["contact_area", "contact_depth"]] = np.nan
    frames = _rebuild(encoding_case, series=series)
    assert frames.dropped["reason"].tolist() == ["no_contact_area"]
    assert len(frames.strokes) == 89
