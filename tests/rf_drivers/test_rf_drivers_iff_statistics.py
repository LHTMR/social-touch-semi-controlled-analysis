"""Frame-level statistics, their parity gate and the IFF-statistic run, on known frames."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, IFFStatisticSettings, load_config
from analysis.rf_drivers.flows import (
    IFF_DIRNAME, IFF_STATUS_NO_FRAME_TABLE, IFF_STATUS_OK, IFF_STATUS_PARITY_FAILED, iff_agreement_table,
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

    rows = pd.read_csv(table_path)
    assert set(rows["statistic"]) == set(STATISTICS) and set(rows["variant"]) == {"primary"}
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
        for code in ("X", "U", "S"):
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
    listed = dataclasses.replace(dataset.iff_statistics, sessions_without_frame_table=(SMALL_FIELD,))
    with pytest.raises(ValueError, match="frame table exists"):
        run_iff_statistics(dataclasses.replace(dataset, iff_statistics=listed), overwrite=True, n_workers=1)
    # Another exponent than the one the files were written with: the loader refuses before any gate.
    with pytest.raises(ValueError, match="depth_weight_alpha"):
        run_iff_statistics(dataclasses.replace(dataset, expected_depth_weight_alpha=2.0), overwrite=True,
                           n_workers=1)
    with pytest.raises(ValueError, match="n_workers"):
        run_iff_statistics(dataset, overwrite=True, n_workers=0)
    assert IFF_STATUS_NO_FRAME_TABLE != IFF_STATUS_PARITY_FAILED


@pytest.mark.parametrize("changes, message", [
    (dict(parity_tolerance_hz=0.0), "parity_tolerance_hz"),
    (dict(max_entries_per_chunk=0), "max_entries_per_chunk"),
    (dict(sessions_without_frame_table="2030-02-01_ST94-03"), "must be a list"),
    (dict(sessions_without_frame_table=["a", "a"]), "repeats a session"),
])
def test_iff_statistic_settings_refuse_invalid_values(changes, message):
    mapping = dict(parity_tolerance_hz=1e-9, max_entries_per_chunk=1000, sessions_without_frame_table=[])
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
