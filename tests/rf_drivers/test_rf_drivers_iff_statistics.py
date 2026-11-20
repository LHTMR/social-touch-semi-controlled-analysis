"""Frame-level statistics, their parity gate and the IFF-statistic run, on known frames."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, IFFStatisticSettings, load_config
from analysis.rf_drivers.flows import (
    FRAME_SOURCE_CACHE, FRAME_SOURCE_DEPTH_FIELD, IFF_DIRNAME, IFF_STATUS_OK, IFF_STATUS_PARITY_FAILED,
    frame_source, iff_agreement_table, session_touch_frames,
    load_touch_inputs, run_iff_statistics,
)
from analysis.rf_drivers.io.frames import build_touch_frames, load_touch_frames
from analysis.rf_drivers.io.touch_maps import load_single_touch_maps
from analysis.rf_drivers.simulate import write_synthetic_dataset
from analysis.rf_drivers.touch_vertex_stats import (
    STATISTICS, compare_with_stored, compute_touch_vertex_stats, require_stats_parity, statistics_on_stored_entries,
)
from rf_drivers_fixtures import FLAT_SPIKES, SMALL_FIELD, descriptive_specs, descriptive_trials

CHUNK = 10 ** 6


def frames_of(touches, n_vertices=6):
    """``touches``: per touch a list of frames ``(iff, spike, [(vertex, signed_depth), ...])``."""
    frames = [frame for touch in touches for frame in touch]
    entries = [entry for frame in frames for entry in frame[2]]
    return build_touch_frames(
        "2030-03-02_ST98-01", n_vertices, [[1, 1, k + 1] for k in range(len(touches))],
        [len(touch) for touch in touches], [frame[0] for frame in frames],
        np.array([frame[1] for frame in frames], dtype=bool), [len(frame[2]) for frame in frames],
        [entry[0] for entry in entries], [entry[1] for entry in entries])


# ------------------------------------------------------------------------------ statistics
def test_statistics_known_answers():
    frames = frames_of([
        [   # touch 1
            (10.0, True, [(0, -2.0), (1, -1.0)]),                    # weights 1, 0.5
            (30.0, False, [(0, -1.0), (1, -4.0), (2, 0.3)]),         # weights 0.25, 1; vertex 2 grazes
            (99.0, True, []),                                        # no contact: in no sum
            (20.0, True, [(1, -3.0), (1, -1.0), (3, 0.0)]),          # vertex 1 twice (deepest wins); 3 on the skin
        ],
        [(50.0, True, [(4, -1.0)]), (np.nan, False, [(5, -1.0)])],   # touch 2: vertex 5 has no frequency
    ])
    stats = compute_touch_vertex_stats(frames, 1.0, max_entries_per_chunk=CHUNK)
    assert stats.indptr.tolist() == [0, 2, 3] and stats.vertex_ids.tolist() == [0, 1, 4]
    assert stats.n_penetrating_frames.tolist() == [2, 3, 1]
    np.testing.assert_allclose(stats.weight_sum, [1.25, 2.5, 1.0])
    np.testing.assert_allclose(stats.values["W"], [(10 + 0.25 * 30) / 2, (0.5 * 10 + 30 + 20) / 3, 50.0])
    np.testing.assert_allclose(stats.values["X"], [30.0, 30.0, 50.0])
    np.testing.assert_allclose(stats.values["U"], [20.0, 20.0, 50.0])
    np.testing.assert_allclose(stats.values["S"], [500.0, 2000.0 / 3, 1000.0])
    assert stats.n_no_estimate_nan == 1                               # vertex 5 of touch 2

    # alpha = 0: every pressed-in frame weighs 1, so W is the plain mean and the weight sum the frame count.
    flat = compute_touch_vertex_stats(frames, 0.0, max_entries_per_chunk=CHUNK)
    np.testing.assert_allclose(flat.values["W"], flat.values["U"])
    np.testing.assert_allclose(flat.weight_sum, flat.n_penetrating_frames)

    # The chunk size bounds memory and nothing else.
    small = compute_touch_vertex_stats(frames, 1.0, max_entries_per_chunk=1)
    for code in STATISTICS:
        np.testing.assert_array_equal(small.values[code], stats.values[code])
    assert small.indptr.tolist() == stats.indptr.tolist() and small.n_no_estimate_nan == 1


def test_statistics_and_frame_table_refuse_invalid_input():
    with pytest.raises(ValueError, match="none of which is pressed in"):
        compute_touch_vertex_stats(frames_of([[(10.0, True, [(0, 0.2), (1, 0.0)])]]), 1.0,
                                   max_entries_per_chunk=CHUNK)
    frames = frames_of([[(10.0, True, [(0, -1.0)])]])
    with pytest.raises(ValueError, match="depth_weight_alpha"):
        compute_touch_vertex_stats(frames, -1.0, max_entries_per_chunk=CHUNK)
    with pytest.raises(ValueError, match="max_entries_per_chunk"):
        compute_touch_vertex_stats(frames, 1.0, max_entries_per_chunk=0)
    with pytest.raises(ValueError, match="outside"):
        frames_of([[(10.0, True, [(6, -1.0)])]])
    with pytest.raises(ValueError, match="non-finite depth"):
        frames_of([[(10.0, True, [(0, np.nan)])]])
    with pytest.raises(ValueError, match="negative instantaneous frequency"):
        frames_of([[(-1.0, True, [(0, -1.0)])]])
    with pytest.raises(ValueError, match="lists a touch twice"):
        build_touch_frames("s", 6, [[1, 1, 1], [1, 1, 1]], [0, 0], [], np.array([], dtype=bool), [], [], [])
    with pytest.raises(ValueError, match="frame_spikes must be bool"):
        build_touch_frames("s", 6, [[1, 1, 1]], [1], [1.0], [1], [0], [], [])


# ------------------------------------------------------------------------------ parity on synthetic sessions
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    by_id = {spec.session_id: spec for spec in descriptive_specs()}
    specs = (by_id[SMALL_FIELD],
             dataclasses.replace(by_id[FLAT_SPIKES], trials=descriptive_trials(n_per_trial=10)))
    root = tmp_path_factory.mktemp("rf_drivers_iff")
    return load_config(write_synthetic_dataset(root, specs, load_config(DEFAULT_CONFIG_PATH)))


def _stored(config, session_id, metric):
    return load_single_touch_maps(
        config.single_touch_maps_npz_of(session_id, metric), config.single_touch_summary_json(session_id),
        session_id=session_id, iff_metric=metric, expected_rf_estimator=config.expected_rf_estimator,
        expected_depth_weight_alpha=config.expected_depth_weight_alpha,
        expected_neuron_mode=config.expected_neuron_mode, expected_n_touches=config.expected_n_touches(session_id),
        value_range=config.plausible_ranges.iff_hz)


@pytest.mark.parametrize("session_id", [SMALL_FIELD, FLAT_SPIKES])
def test_recomputation_from_the_frames_reproduces_the_stored_values(dataset, session_id):
    mean, largest = _stored(dataset, session_id, "mean"), _stored(dataset, session_id, "max")
    frames = load_touch_frames(dataset.frame_table_npz(session_id), session_id=session_id,
                               n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    # The table lists more than what was pressed in: grazing entries and repeated vertices.
    assert np.any(frames.entry_signed_depth_mm > 0)
    stats = compute_touch_vertex_stats(frames, dataset.expected_depth_weight_alpha, max_entries_per_chunk=200_000)
    result = compare_with_stored(stats, mean, largest, tolerance_hz=dataset.iff_statistics.parity_tolerance_hz)
    assert result.passed, result
    assert result.n_entries_stored == result.n_entries_recomputed == len(mean.values)
    require_stats_parity(result)
    on_stored = statistics_on_stored_entries(stats, mean)
    np.testing.assert_allclose(on_stored["W"], mean.values, rtol=0, atol=1e-9)
    np.testing.assert_allclose(on_stored["X"], largest.values, rtol=0, atol=1e-9)
    # Order relations that hold entry by entry: W <= U <= X (weights are at most 1).
    assert np.all(on_stored["W"] <= on_stored["U"] + 1e-9) and np.all(on_stored["U"] <= on_stored["X"] + 1e-9)
    assert np.all(on_stored["S"] >= 0)

    with pytest.raises(ValueError, match="in that order"):
        compare_with_stored(stats, largest, mean, tolerance_hz=1e-9)


def test_a_wrong_exponent_or_a_changed_frame_fails_the_gate(dataset):
    mean, largest = _stored(dataset, SMALL_FIELD, "mean"), _stored(dataset, SMALL_FIELD, "max")
    frames = load_touch_frames(dataset.frame_table_npz(SMALL_FIELD), session_id=SMALL_FIELD,
                               n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    wrong = compare_with_stored(compute_touch_vertex_stats(frames, 2.0, max_entries_per_chunk=CHUNK), mean, largest,
                                tolerance_hz=1e-9)
    assert not wrong.passed and wrong.max_abs_difference_mean_hz > 1e-3
    assert wrong.max_abs_difference_max_hz == 0.0 and wrong.n_frame_count_mismatches == 0
    with pytest.raises(ValueError, match="does not reproduce the stored per-touch values"):
        require_stats_parity(wrong)

    # One contact entry less: an entry disappears or a frame count changes.
    counts = frames.entry_counts.copy()
    first = int(np.flatnonzero(counts > 1)[0])
    start = int(frames.entry_offsets[first])
    counts[first] -= 1
    shorter = dataclasses.replace(frames, entry_counts=counts, entry_vertex=np.delete(frames.entry_vertex, start),
                                  entry_signed_depth_mm=np.delete(frames.entry_signed_depth_mm, start))
    changed = compare_with_stored(compute_touch_vertex_stats(shorter, 1.0, max_entries_per_chunk=CHUNK), mean,
                                  largest, tolerance_hz=1e-9)
    assert not changed.passed

    with pytest.raises(FileNotFoundError):
        load_touch_frames(dataset.frame_table_npz(SMALL_FIELD).with_name("absent.npz"), session_id=SMALL_FIELD,
                          n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    with pytest.raises(ValueError, match="touches, expected"):
        load_touch_frames(dataset.frame_table_npz(SMALL_FIELD), session_id=SMALL_FIELD,
                          n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches + 1)


# ------------------------------------------------------------------------------ the run
def test_run_gates_then_describes_the_four_statistics_on_one_support(dataset):
    gate_path, table_path, agreement_path, maps_dir = run_iff_statistics(dataset, overwrite=False, n_workers=1)
    folder = dataset.output_dir(IFF_DIRNAME)
    assert gate_path.parent == folder and maps_dir.parent == folder
    gate = pd.read_csv(gate_path).set_index("session_id")
    assert (gate["status"] == IFF_STATUS_OK).all() and gate["passed"].all()
    assert (gate["n_entries_only_stored"] == 0).all() and (gate["max_abs_difference_mean_hz"] <= 1e-9).all()
    assert gate.loc[SMALL_FIELD, "spike_rate_gate"] == "failed_no_spike_rate_map"
    assert gate.loc[FLAT_SPIKES, "spike_rate_gate"] == "passed"
    assert gate.loc[FLAT_SPIKES, "share_intervals_consistent"] == 1.0 and gate.loc[FLAT_SPIKES, "sampling_rate_hz"] == 1000.0
    with np.load(maps_dir / f"{FLAT_SPIKES}_iff_statistic_maps.npz") as spiking:
        assert "one finger tip|stroke|neural_S" in spiking

    rows = pd.read_csv(table_path)
    assert set(rows["statistic"]) == set(STATISTICS) and set(rows["variant"]) == {"primary"}
    assert set(rows.loc[rows["session_id"] == SMALL_FIELD, "statistic"]) == {"W", "X", "U"}
    assert set(rows["family"]) == {"gesture"}
    cell = rows[(rows["session_id"] == SMALL_FIELD) & (rows["contactor"] == "one finger tip")
                & (rows["subset"] == "stroke")].set_index(["statistic", "descriptor"])
    # One support and one contact-exposure map for the four statistics.
    assert cell["neural_value"].xs("support_area_mm2", level="descriptor").nunique() == 1
    assert cell["contact_value"].xs("area_0.5", level="descriptor").nunique() == 1
    peak = cell["neural_value"].xs("peak_hz", level="descriptor")
    assert peak["W"] < peak["U"] < peak["X"]                           # noise-free: weighted < plain mean < maximum
    with np.load(maps_dir / f"{SMALL_FIELD}_iff_statistic_maps.npz") as arrays:
        support = arrays["one finger tip|stroke|support"]
        # Noise-free session: its frequency is the rate itself, not 1 / interval of its spikes, so the
        # spike train is not vouched for by the frequency trace and no spike-rate map is produced.
        assert "one finger tip|stroke|neural_S" not in arrays
        for code in ("X", "U"):
            values = arrays[f"one finger tip|stroke|neural_{code}"]
            assert np.isfinite(values[support]).all() and np.isnan(values[~support]).all()
        assert np.all(arrays["one finger tip|stroke|neural"][support]
                      <= arrays["one finger tip|stroke|neural_X"][support] + 1e-9)

    agreement = pd.read_csv(agreement_path)
    assert set(agreement["statistic"]) == {"X", "U", "S"} and set(agreement["subset"]) == {"all", "tap", "stroke"}
    row = agreement[(agreement["subset"] == "stroke") & (agreement["descriptor"] == "peak_hz")
                    & (agreement["statistic"] == "X")].iloc[0]
    assert row["n_pairs_defined"] == 2 and row["change"] == "log_ratio"
    assert row["status"] == "fewer_than_4_uncensored_pairs"             # two neurons: no rank correlation
    assert np.isnan(row["spearman_across_neurons"]) and np.isnan(row["change_median"])
    with pytest.raises(ValueError, match="No descriptor row"):
        iff_agreement_table(rows, contactor="two finger pads", subset="all")
    with pytest.raises(FileExistsError):
        run_iff_statistics(dataset, overwrite=False, n_workers=1)


def test_run_records_absent_frame_tables_and_failed_gates(dataset, tmp_path):
    # A session listed as having no frame table although the file exists: the config is wrong.
    listed = dataclasses.replace(dataset.iff_statistics, sessions_read_from_depth_field=(SMALL_FIELD,))
    with pytest.raises(ValueError, match="frame table exists"):
        run_iff_statistics(dataclasses.replace(dataset, iff_statistics=listed), overwrite=True, n_workers=1)
    # Another exponent than the one the files were written with: the loader refuses before any gate.
    with pytest.raises(ValueError, match="depth_weight_alpha"):
        run_iff_statistics(dataclasses.replace(dataset, expected_depth_weight_alpha=2.0), overwrite=True,
                           n_workers=1)
    with pytest.raises(ValueError, match="n_workers"):
        run_iff_statistics(dataset, overwrite=True, n_workers=0)
    assert IFF_STATUS_OK != IFF_STATUS_PARITY_FAILED


@pytest.mark.parametrize("changes, message", [
    (dict(parity_tolerance_hz=0.0), "parity_tolerance_hz"),
    (dict(max_entries_per_chunk=0), "max_entries_per_chunk"),
    (dict(sessions_read_from_depth_field="2030-02-01_ST94-03"), "must be a list"),
    (dict(sessions_read_from_depth_field=["a", "a"]), "repeats a session"),
])
def test_iff_statistic_settings_refuse_invalid_values(changes, message):
    mapping = dict(parity_tolerance_hz=1e-9, max_entries_per_chunk=1000, sessions_read_from_depth_field=[],
                   depth_blocks_dirname="blocks_contact_interpolated", min_share_changes_after_spike=0.95,
                   min_share_intervals_consistent=0.99)
    IFFStatisticSettings.from_mapping(dict(mapping), "iff_statistics")
    mapping.update(changes)
    with pytest.raises(ValueError, match=message):
        IFFStatisticSettings.from_mapping(mapping, "iff_statistics")


# ------------------------------------------------------------------------------ real data (opt-in)
@pytest.mark.rf_drivers_real_data
def test_real_frame_table_reproduces_the_stored_values(real_data_config):
    """ST14-04 (135 touches, 11 million contact entries): the gate on a real session."""
    session_id = "2022-06-15_ST14-04"
    mean, largest = _stored(real_data_config, session_id, "mean"), _stored(real_data_config, session_id, "max")
    frames = load_touch_frames(real_data_config.frame_table_npz(session_id), session_id=session_id,
                               n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    stats = compute_touch_vertex_stats(frames, real_data_config.expected_depth_weight_alpha,
                                       max_entries_per_chunk=real_data_config.iff_statistics.max_entries_per_chunk)
    result = compare_with_stored(stats, mean, largest,
                                 tolerance_hz=real_data_config.iff_statistics.parity_tolerance_hz)
    assert result.passed, result


# ------------------------------------------------------------------------------ agreement table and censoring
def _agreement_rows(values, kinds, descriptor="area_0.5"):
    """Rows of six neurons for one descriptor: ``values`` / ``kinds`` map a statistic to six entries."""
    from analysis.rf_drivers.flows import IFF_AGREEMENT_DESCRIPTORS

    rows = []
    for name in IFF_AGREEMENT_DESCRIPTORS:
        for code in STATISTICS:
            for k in range(6):
                mine = name == descriptor
                rows.append({"session_id": f"s{k}", "contactor": "one finger tip", "subset": "all",
                             "variant": "primary", "descriptor": name, "statistic": code,
                             "neural_value": values[code][k] if mine else float(k + 1),
                             "neural_censor_kind": kinds[code][k] if mine else "none"})
    return pd.DataFrame(rows)


def test_agreement_uses_uncensored_pairs_only_and_says_when_too_few_remain():
    base = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    values = {"W": base, "X": [2 * v for v in base], "U": base[::-1], "S": base}
    plain = ["none"] * 6
    kinds = {"W": plain, "X": plain, "U": ["none", "none", "none", "none", "right", "indeterminate"],
             "S": ["right", "right", "right", "none", "none", "none"]}
    table = iff_agreement_table(_agreement_rows(values, kinds), contactor="one finger tip", subset="all")
    area = table[table["descriptor"] == "area_0.5"].set_index("statistic")
    assert area.loc["X", ["n_pairs_defined", "n_pairs_used", "status"]].tolist() == [6, 6, "ok"]
    assert area.loc["X", "spearman_across_neurons"] == pytest.approx(1.0)
    assert area.loc["X", "change_median"] == pytest.approx(np.log(2.0))
    # Four uncensored pairs: the coefficient is over those four only (here a perfect inversion).
    assert area.loc["U", ["n_pairs_used", "status"]].tolist() == [4, "ok"]
    assert area.loc["U", "spearman_across_neurons"] == pytest.approx(-1.0)
    assert area.loc["U", "change_max"] == pytest.approx(np.log(60.0 / 10.0))
    # Three uncensored pairs: a status, no number.
    assert area.loc["S", ["n_pairs_defined", "n_pairs_used", "status"]].tolist() == [
        6, 3, "fewer_than_4_uncensored_pairs"]
    assert pd.isna(area.loc["S", "spearman_across_neurons"]) and pd.isna(area.loc["S", "change_median"])
    # A descriptor that never varies has no rank.
    constant = iff_agreement_table(_agreement_rows({code: [5.0] * 6 for code in STATISTICS},
                                                   {code: plain for code in STATISTICS}),
                                   contactor="one finger tip", subset="all")
    assert set(constant[constant["descriptor"] == "area_0.5"]["status"]) == {"a_statistic_is_constant_over_the_pairs"}


def test_agreement_refuses_duplicates_and_non_positive_ratios():
    base = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    plain = {code: ["none"] * 6 for code in STATISTICS}
    rows = _agreement_rows({code: base for code in STATISTICS}, plain)
    with pytest.raises(ValueError, match="listed twice"):
        iff_agreement_table(pd.concat([rows, rows.iloc[:1]]), contactor="one finger tip", subset="all")
    negative = _agreement_rows({"W": base, "X": [-1.0] + base[1:], "U": base, "S": base}, plain)
    with pytest.raises(ValueError, match="is not positive"):
        iff_agreement_table(negative, contactor="one finger tip", subset="all")


# ------------------------------------------------------------------------------ frames from the depth fields
def test_frames_read_from_the_depth_fields_are_the_frame_table_and_pass_the_gate(tmp_path):
    import shutil

    from analysis.rf_drivers.io.frames import depth_field_path, load_touch_frames_from_depth_field
    from analysis.rf_drivers.simulate import simulate_session, write_depth_field_source

    spec = {s.session_id: s for s in descriptive_specs()}[SMALL_FIELD]
    config = load_config(write_synthetic_dataset(tmp_path / "ds", (spec,), load_config(DEFAULT_CONFIG_PATH)))
    session = simulate_session(spec)
    write_depth_field_source(session, config.data_root, config.iff_statistics.depth_blocks_dirname)
    mean, largest = _stored(config, SMALL_FIELD, "mean"), _stored(config, SMALL_FIELD, "max")
    cached = load_touch_frames(config.frame_table_npz(SMALL_FIELD), session_id=SMALL_FIELD,
                               n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    arguments = dict(session_id=SMALL_FIELD, n_vertices=mean.n_vertices, expected_n_touches=mean.n_touches)
    read = load_touch_frames_from_depth_field(config.prepared_csv(SMALL_FIELD), config.depth_blocks_dir(SMALL_FIELD),
                                              **arguments)
    # Same touches, frames and traces; the entries of a frame may be listed in another order.
    assert sorted(map(tuple, read.touch_keys.tolist())) == sorted(map(tuple, cached.touch_keys.tolist()))
    assert read.n_frames == cached.n_frames and len(read.entry_vertex) == len(cached.entry_vertex)
    by_key = {tuple(key): k for k, key in enumerate(cached.touch_keys.tolist())}
    for k, key in enumerate(read.touch_keys.tolist()):
        mine = slice(int(read.frame_offsets[k]), int(read.frame_offsets[k + 1]))
        theirs = slice(int(cached.frame_offsets[by_key[tuple(key)]]), int(cached.frame_offsets[by_key[tuple(key)] + 1]))
        np.testing.assert_allclose(read.frame_iff_hz[mine], cached.frame_iff_hz[theirs], rtol=1e-12, atol=0)
        np.testing.assert_array_equal(read.frame_spikes[mine], cached.frame_spikes[theirs])
        np.testing.assert_array_equal(read.entry_counts[mine], cached.entry_counts[theirs])
    stats = compute_touch_vertex_stats(read, 1.0, max_entries_per_chunk=200_000)
    assert compare_with_stored(stats, mean, largest, tolerance_hz=1e-9).passed

    # The config names the source; the disk must agree with it.
    assert frame_source(config, SMALL_FIELD) == FRAME_SOURCE_CACHE
    listed = dataclasses.replace(config.iff_statistics, sessions_read_from_depth_field=(SMALL_FIELD,))
    from_fields = dataclasses.replace(config, iff_statistics=listed)
    with pytest.raises(ValueError, match="frame table exists"):
        frame_source(from_fields, SMALL_FIELD)
    config.frame_table_npz(SMALL_FIELD).unlink()
    with pytest.raises(ValueError, match="frame table is absent"):
        frame_source(config, SMALL_FIELD)
    assert frame_source(from_fields, SMALL_FIELD) == FRAME_SOURCE_DEPTH_FIELD
    assert session_touch_frames(from_fields, SMALL_FIELD, mean.n_vertices).n_frames == cached.n_frames
    gate_path, _, _, _ = run_iff_statistics(from_fields, overwrite=False, n_workers=1)
    gate = pd.read_csv(gate_path).iloc[0]
    assert gate["status"] == IFF_STATUS_OK and gate["frame_source"] == FRAME_SOURCE_DEPTH_FIELD

    # Fail-fast branches of the reader.
    with pytest.raises(ValueError, match="touches, expected"):
        load_touch_frames_from_depth_field(config.prepared_csv(SMALL_FIELD), config.depth_blocks_dir(SMALL_FIELD),
                                           **{**arguments, "expected_n_touches": 3})
    with pytest.raises(ValueError, match="indexes a scan of"):
        load_touch_frames_from_depth_field(config.prepared_csv(SMALL_FIELD), config.depth_blocks_dir(SMALL_FIELD),
                                           **{**arguments, "n_vertices": mean.n_vertices + 1})
    with pytest.raises(FileNotFoundError, match="prepared series not found"):
        load_touch_frames_from_depth_field(tmp_path / "absent.csv", config.depth_blocks_dir(SMALL_FIELD), **arguments)
    with pytest.raises(FileNotFoundError, match="depth-field folder not found"):
        load_touch_frames_from_depth_field(config.prepared_csv(SMALL_FIELD), tmp_path / "absent", **arguments)
    with pytest.raises(ValueError, match="holding '_merged_data' once"):
        depth_field_path(tmp_path, "block-order-01.csv")
    prepared = pd.read_csv(config.prepared_csv(SMALL_FIELD), dtype={"block_order_id": str})
    broken = tmp_path / "broken.csv"
    prepared.drop(columns=["block_row"]).to_csv(broken, index=False)
    with pytest.raises(ValueError, match="missing column"):
        load_touch_frames_from_depth_field(broken, config.depth_blocks_dir(SMALL_FIELD), **arguments)
    one_block = sorted(config.depth_blocks_dir(SMALL_FIELD).glob("*.parquet"))[0]
    moved = tmp_path / "blocks"
    shutil.copytree(config.depth_blocks_dir(SMALL_FIELD), moved)
    (moved / one_block.name).unlink()
    with pytest.raises(FileNotFoundError, match="interpolated contact depth field not found"):
        load_touch_frames_from_depth_field(config.prepared_csv(SMALL_FIELD), moved, **arguments)


# ------------------------------------------------------------------------------ spikes against the frequency trace
def test_spike_and_frequency_traces_are_checked_against_each_other():
    from analysis.rf_drivers.touch_vertex_stats import spike_iff_consistency

    contact = [(0, -1.0)]
    # Spikes at frames 1, 3 and 7. Between two spikes the frequency is 1 / their interval, written from the
    # frame after the first: 2 frames -> within [333, 1000] Hz, 4 frames -> within [200, 333] Hz at 1 kHz.
    good = [(0.0, False, contact), (0.0, True, contact), (480.0, False, contact), (480.0, True, contact),
            (260.0, False, contact), (260.0, False, contact), (260.0, False, contact), (260.0, True, contact),
            (260.0, False, contact)]
    result = spike_iff_consistency(frames_of([good, [(250.0, False, contact), (250.0, True, contact)]]), 1000.0)
    assert result["n_spikes"] == 4 and result["n_frequency_changes"] == 2
    assert result["share_changes_after_spike"] == 1.0
    assert (result["n_spike_intervals"], result["share_intervals_consistent"]) == (2, 1.0)   # none across touches

    # A frequency that moves with no spike on the frame before.
    drifting = list(good)
    drifting[5] = (255.0, False, contact)
    result = spike_iff_consistency(frames_of([drifting]), 1000.0)
    assert result["n_frequency_changes"] == 4 and result["share_changes_after_spike"] == 0.5
    # A frequency outside what the interval between its two spikes allows.
    wrong = list(good)
    wrong[7] = (150.0, True, contact)
    assert spike_iff_consistency(frames_of([wrong]), 1000.0)["share_intervals_consistent"] == 0.5
    # Another sampling rate puts the frequencies outside their intervals.
    assert spike_iff_consistency(frames_of([good]), 4000.0)["share_intervals_consistent"] == 0.0
    silent = spike_iff_consistency(frames_of([[(0.0, False, contact)] * 3]), 1000.0)
    assert silent["share_changes_after_spike"] is None and silent["share_intervals_consistent"] is None
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        spike_iff_consistency(frames_of([good]), 0.0)
