"""The surrogate null (firing rotated in time inside each block) on known frames and synthetic sessions.

Its false-positive rate is a measured quantity, obtained over many synthetic
sessions by a script and reported with the results; the tests here hold the
mechanics and one detection.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, SurrogateSettings, load_config
from analysis.rf_drivers.describe import build_cells, mesh_geometry, session_stroke_axis, variants
from analysis.rf_drivers.flows import (
    SURROGATE_CELLS_TABLE, SURROGATE_DIRNAME, SURROGATE_TABLE, descriptive_settings, load_touch_inputs,
    run_surrogate_null,
)
from analysis.rf_drivers.io.frames import build_touch_frames, load_touch_frames
from analysis.rf_drivers.maps import contact_exposure_values
from analysis.rf_drivers.simulate import write_synthetic_dataset
from analysis.rf_drivers.surrogate import (
    SURROGATE_QUANTITIES, SurrogateStatus, block_domains, cell_surrogate_rows, rank_summary, shift_offsets,
    shifted_traces, surrogate_entry_values,
)
from rf_drivers_fixtures import FLAT_SPIKES, SMALL_FIELD, descriptive_specs

FINGERTIP = "one finger tip"


def small_frames():
    """Block 1: two touches of 4 frames (contact on frames 1, 2 of each); block 2: one touch of 3 frames."""
    contact = [(0, -1.0)]
    touches = [
        [(1.0, False, []), (2.0, True, contact), (3.0, False, contact), (4.0, False, [])],
        [(5.0, False, []), (6.0, True, contact), (7.0, True, contact), (8.0, False, [(1, 0.2), (0, -0.5)])],
        [(9.0, False, contact), (10.0, False, contact), (11.0, False, [])],
    ]
    frames = [frame for touch in touches for frame in touch]
    entries = [entry for frame in frames for entry in frame[2]]
    # Listed out of recording order on purpose: the second touch of block 1 comes first.
    keys = [[1, 1, 2], [1, 1, 1], [2, 1, 1]]
    order = [1, 0, 2]
    touches = [touches[i] for i in order]
    frames = [frame for touch in touches for frame in touch]
    entries = [entry for frame in frames for entry in frame[2]]
    return build_touch_frames(
        "2030-03-03_ST99-01", 3, keys, [len(t) for t in touches], [f[0] for f in frames],
        np.array([f[1] for f in frames], dtype=bool), [len(f[2]) for f in frames], [e[0] for e in entries],
        [e[1] for e in entries])


# ------------------------------------------------------------------------------ shifts
def test_block_domains_follow_recording_order_and_contact():
    frames = small_frames()
    everything = block_domains(frames, "all_frames")
    assert set(everything) == {1, 2}
    np.testing.assert_array_equal(frames.frame_iff_hz[everything[1]], [1, 2, 3, 4, 5, 6, 7, 8])   # touch 1 then 2
    np.testing.assert_array_equal(frames.frame_iff_hz[everything[2]], [9, 10, 11])
    contact = block_domains(frames, "contact_frames")
    np.testing.assert_array_equal(frames.frame_iff_hz[contact[1]], [2, 3, 6, 7, 8])    # frame 8: one entry pressed in
    np.testing.assert_array_equal(frames.frame_iff_hz[contact[2]], [9, 10])
    with pytest.raises(ValueError, match="shift domain must be one of"):
        block_domains(frames, "touch_frames")


def test_shift_offsets_stay_away_from_both_ends_or_raise():
    offsets = shift_offsets(100, 30, 2000, np.random.default_rng(0))
    assert offsets.min() == 30 and offsets.max() == 70
    assert set(shift_offsets(7, 3, 50, np.random.default_rng(0)).tolist()) == {3, 4}
    with pytest.raises(ValueError, match="admits no offset"):
        shift_offsets(6, 3, 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="must be >= 1"):
        shift_offsets(100, 0, 5, np.random.default_rng(0))


def test_shifted_traces_rotate_the_trace_inside_each_block_domain():
    frames = small_frames()
    traces = shifted_traces(frames, domain="all_frames", min_shift_frames=1, n_surrogates=40,
                            rng=np.random.default_rng(1))
    assert traces.iff_hz.shape == (11, 40) and traces.short_blocks == () and traces.domain_frames == {1: 8, 2: 3}
    domains = block_domains(frames, "all_frames")
    for block, base in ((1, np.arange(1.0, 9.0)), (2, np.array([9.0, 10.0, 11.0]))):
        seen = set()
        for k in range(40):
            column = traces.iff_hz[domains[block], k].astype(float)
            shift = int(np.flatnonzero(base == column[0])[0])
            np.testing.assert_array_equal(column, np.roll(base, -shift))      # a rotation, nothing else
            assert 1 <= shift <= len(base) - 1                                # never the trace itself
            seen.add(shift)
        assert len(seen) > 1

    # Contact domain: only the contact frames exchange values; the others keep theirs.
    contact = shifted_traces(frames, domain="contact_frames", min_shift_frames=1, n_surrogates=10,
                             rng=np.random.default_rng(2))
    assert contact.short_blocks == (2,)                       # two contact frames: no offset of one from both ends
    first_block = domains[1]
    inside = np.isin(first_block, block_domains(frames, "contact_frames")[1])
    np.testing.assert_array_equal(contact.iff_hz[first_block[~inside]],
                                  np.repeat(frames.frame_iff_hz[first_block[~inside], None], 10, axis=1))
    assert not np.array_equal(contact.iff_hz[first_block[inside]][:, 0], frames.frame_iff_hz[first_block[inside]])

    # A block too short for the minimum shift is named and left without a trace.
    short = shifted_traces(frames, domain="all_frames", min_shift_frames=2, n_surrogates=5,
                           rng=np.random.default_rng(3))
    assert short.short_blocks == (2,)
    assert np.isnan(short.iff_hz[domains[2]]).all() and np.isfinite(short.iff_hz[domains[1]]).all()

    # Touch domain: every touch is rotated on its own inside its contact frames; a touch with fewer
    # than three contact frames is left as it is and counted.
    per_touch = shifted_traces(frames, domain="touch_contact_frames", min_shift_frames=10 ** 6, n_surrogates=30,
                               rng=np.random.default_rng(4))
    assert per_touch.short_blocks == () and per_touch.n_touches_left_unshifted == 2
    base = frames.frame_iff_hz
    rotated = np.flatnonzero(np.isin(base, [6.0, 7.0, 8.0]))
    others = np.setdiff1d(np.arange(11), rotated)
    np.testing.assert_array_equal(per_touch.iff_hz[others], np.repeat(base[others, None], 30, axis=1))
    for k in range(30):
        column = per_touch.iff_hz[rotated, k].astype(float)
        assert sorted(column.tolist()) == [6.0, 7.0, 8.0] and column.tolist() != [6.0, 7.0, 8.0]

    missing = dataclasses.replace(frames, frame_iff_hz=np.where(np.arange(11) == 4, np.nan, frames.frame_iff_hz))
    with pytest.raises(ValueError, match="no instantaneous"):
        shifted_traces(missing, domain="all_frames", min_shift_frames=1, n_surrogates=5, rng=np.random.default_rng(0))


def test_rank_summary_known_answers():
    values = list(range(1, 100))                                             # 1 .. 99, median 50
    inside = rank_summary(50.0, values, 0.95)
    assert inside["surrogate_median"] == 50.0 and inside["p_rank"] == 1.0 and inside["inside_band"] is True
    assert inside["surrogate_low"] == pytest.approx(3.45) and inside["surrogate_high"] == pytest.approx(96.55)
    extreme = rank_summary(500.0, values, 0.95)
    assert extreme["p_rank"] == pytest.approx(1 / 100) and extreme["inside_band"] is False
    edge = rank_summary(99.0, values, 0.95)                                  # as far as 1 and 99: two surrogates
    assert edge["p_rank"] == pytest.approx(3 / 100)
    assert rank_summary(None, values, 0.95)["p_rank"] is None
    few = rank_summary(1.0, values[:19], 0.95)
    assert few["surrogate_median"] is None and few["p_rank"] is None and few["n_surrogates_defined"] == 19
    with pytest.raises(ValueError, match="finite"):
        rank_summary(1.0, [1.0, np.nan] * 10, 0.95)
    with pytest.raises(ValueError, match="level"):
        rank_summary(1.0, values, 1.0)


# ------------------------------------------------------------------------------ synthetic sessions
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    by_id = {spec.session_id: spec for spec in descriptive_specs()}
    from analysis.rf_drivers.simulate import GroundTruthRF

    # A field of SD 3 mm firing up to 150 Hz, Poisson spikes: the tuned case of the calibration runs.
    tuned_field = GroundTruthRF(background_hz=2.0, peak_hz=150.0, centre_ab=(0.0, 0.0), sd_major_mm=3.0,
                                sd_minor_mm=3.0, angle_deg=0.0)
    specs = (dataclasses.replace(by_id[SMALL_FIELD], iff_mode="spikes", rf=tuned_field), by_id[FLAT_SPIKES])
    root = tmp_path_factory.mktemp("rf_drivers_surrogate")
    config = load_config(write_synthetic_dataset(root, specs, load_config(DEFAULT_CONFIG_PATH)))
    # Synthetic blocks hold a few seconds of contact: a shorter minimum shift than for the recordings.
    settings = dataclasses.replace(config.surrogate_null, n_surrogates=39, min_shift_ms=1000)
    return dataclasses.replace(config, surrogate_null=settings)


@pytest.fixture(scope="module")
def tuned(dataset):
    maps, mesh, table = load_touch_inputs(dataset, SMALL_FIELD)
    frames = load_touch_frames(dataset.frame_table_npz(SMALL_FIELD), session_id=SMALL_FIELD,
                               n_vertices=maps.n_vertices, expected_n_touches=maps.n_touches)
    return maps, mesh_geometry(mesh), table, frames


def test_unshifted_trace_reproduces_the_stored_values_and_a_wrong_weight_is_refused(tuned):
    maps, _, _, frames = tuned
    identity = frames.frame_iff_hz.astype(np.float32)[:, None]
    values = surrogate_entry_values(frames, maps, identity, 1.0, max_entries_per_chunk=50_000,
                                    zero_shift_tolerance_hz=1e-6)
    assert values.shape == (len(maps.values), 1)
    np.testing.assert_allclose(values[:, 0], maps.values, rtol=1e-4, atol=1e-3)        # float32 surrogates
    # A constant trace gives the contact-exposure value times that constant.
    constant = surrogate_entry_values(frames, maps, np.full((frames.n_frames, 1), 2.0, dtype=np.float32), 1.0,
                                      max_entries_per_chunk=10 ** 7, zero_shift_tolerance_hz=1e-6)
    np.testing.assert_allclose(constant[:, 0], 2.0 * contact_exposure_values(maps), rtol=1e-5)
    with pytest.raises(ValueError, match="no surrogate is built"):
        surrogate_entry_values(frames, maps, identity, 2.0, max_entries_per_chunk=10 ** 7,
                               zero_shift_tolerance_hz=1e-6)
    with pytest.raises(ValueError, match="traces must be"):
        surrogate_entry_values(frames, maps, identity[:-1], 1.0, max_entries_per_chunk=10 ** 7,
                               zero_shift_tolerance_hz=1e-6)


def test_tuned_neuron_is_detected_and_a_short_block_gives_a_status(dataset, tuned):
    maps, geometry, table, frames = tuned
    settings = dataset.surrogate_null
    traces = shifted_traces(frames, domain="touch_contact_frames", min_shift_frames=settings.min_shift_ms,
                            n_surrogates=settings.n_surrogates, rng=np.random.default_rng(5))
    values = surrogate_entry_values(frames, maps, traces.iff_hz, 1.0, max_entries_per_chunk=10 ** 7,
                                    zero_shift_tolerance_hz=1e-6)
    cells = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}
    arguments = (geometry, session_stroke_axis(table, maps, geometry).axis_chart,
                 variants(dataset.descriptive_maps)[0].settings, descriptive_settings(dataset))
    status, rows = cell_surrogate_rows(maps, contact_exposure_values(maps), values, traces.short_blocks,
                                       cells[(FINGERTIP, "stroke")], *arguments, level=0.95)
    assert status is SurrogateStatus.OK
    assert [(row["descriptor"], row["quantity"]) for row in rows] == list(SURROGATE_QUANTITIES)
    by_key = {(row["descriptor"], row["quantity"]): row for row in rows}
    # With each touch's firing rotated along its own path the map loses its peak. (Measured over 30 such
    # sessions with 99 surrogates: the peak and the across-stroke width are outside the band in all 30.)
    peak = by_key[("peak_hz", "neural_value")]
    assert peak["n_surrogates_defined"] == 39 and peak["p_rank"] == pytest.approx(1 / 40)
    assert peak["inside_band"] is False and peak["observed"] > peak["surrogate_high"]
    assert by_key[("centroid_neural_to_contact_mm", "difference")]["surrogate_median"] is not None
    assert by_key[("area_0.5", "log_ratio")]["p_rank"] is not None

    # The tap block holds 4.8 s of contact: no offset of 3 s from both ends.
    long = shifted_traces(frames, domain="contact_frames", min_shift_frames=3000, n_surrogates=20,
                          rng=np.random.default_rng(5))
    assert len(long.short_blocks) >= 1
    status, rows = cell_surrogate_rows(maps, contact_exposure_values(maps), long.iff_hz[:1].repeat(len(maps.values), 0),
                                       long.short_blocks, cells[(FINGERTIP, "all")], *arguments, level=0.95)
    assert status is SurrogateStatus.BLOCK_TOO_SHORT and rows == []
    with pytest.raises(ValueError, match="surrogate_values must be"):
        cell_surrogate_rows(maps, contact_exposure_values(maps), values[:-1], (), cells[(FINGERTIP, "stroke")],
                            *arguments, level=0.95)


def test_run_writes_table_statuses_and_one_figure_per_neuron(dataset):
    before = {p for p in dataset.data_root.rglob("*") if p.is_file()}
    table_path, cells_path, figure_dir = run_surrogate_null(dataset, overwrite=False, n_workers=1)
    folder = dataset.output_dir(SURROGATE_DIRNAME)
    assert (table_path, cells_path) == (folder / SURROGATE_TABLE, folder / SURROGATE_CELLS_TABLE)
    written = {p for p in dataset.data_root.rglob("*") if p.is_file()} - before
    assert written and all(folder in p.parents for p in written)
    cells, table = pd.read_csv(cells_path), pd.read_csv(table_path)
    assert set(cells["session_id"]) == {SMALL_FIELD, FLAT_SPIKES}
    assert set(cells["surrogate_status"]) <= {status.value for status in SurrogateStatus}
    ok = cells[cells["surrogate_status"] == "ok"]
    assert len(ok) >= 4 and set(table["session_id"]) == set(ok["session_id"])
    assert set(cells["shift_domain"]) == {"touch_contact_frames", "contact_frames"}
    assert set(cells.loc[cells["is_primary_domain"], "shift_domain"]) == {"touch_contact_frames"}
    assert (cells["min_shift_ms"] == 1000).all() and (cells["n_touches_left_unshifted"] == 0).all()
    assert (cells["shortest_block_domain_ms"] > 0).all()
    assert len(table) == len(ok) * len(SURROGATE_QUANTITIES)
    assert table["p_rank"].dropna().between(1 / 40, 1.0).all()
    for session_id in (SMALL_FIELD, FLAT_SPIKES):
        for extension in ("png", "pdf"):
            for domain in ("touch_contact_frames", "contact_frames"):
                assert (figure_dir / f"{session_id}_surrogate_null_{domain}.{extension}").stat().st_size > 5000
    with pytest.raises(FileExistsError):
        run_surrogate_null(dataset, overwrite=False, n_workers=1)

    # A session listed as having no frame table although it has one: the config is wrong.
    listed = dataclasses.replace(dataset.iff_statistics, sessions_read_from_depth_field=(SMALL_FIELD,))
    with pytest.raises(ValueError, match="frame table exists"):
        run_surrogate_null(dataclasses.replace(dataset, iff_statistics=listed), overwrite=True, n_workers=1)
    with pytest.raises(ValueError, match="n_workers"):
        run_surrogate_null(dataset, overwrite=True, n_workers=0)


@pytest.mark.parametrize("changes, message", [
    (dict(n_surrogates=10), "n_surrogates must be >= 20"),
    (dict(min_shift_ms=0), "min_shift_ms must be >= 1"),
    (dict(shift_domain="touches"), "shift_domain must be one of"),
    (dict(families=[]), "non-empty list"),
    (dict(shift_domains_also=["contact_frames"]), "other than the primary"),
    (dict(shift_domains_also="all_frames"), "must be a list of shift domains"),
    (dict(families=["shape"]), "unknown or repeated family"),
    (dict(band_level=1.0), "band_level"),
])
def test_surrogate_settings_refuse_invalid_values(changes, message):
    mapping = dict(n_surrogates=200, min_shift_ms=10000, shift_domain="contact_frames",
                   shift_domains_also=["touch_contact_frames"], families=["gesture"],
                   band_level=0.95, zero_shift_tolerance_hz=1e-6, seed=1)
    SurrogateSettings.from_mapping(dict(mapping), "surrogate_null")
    mapping.update(changes)
    with pytest.raises(ValueError, match=message):
        SurrogateSettings.from_mapping(mapping, "surrogate_null")


def test_fast_surrogate_maps_equal_the_maps_built_one_by_one(dataset, tuned):
    from analysis.rf_drivers.maps import descriptive_map
    from analysis.rf_drivers.surrogate import surrogate_smoothed_maps

    maps, geometry, table, frames = tuned
    traces = shifted_traces(frames, domain="touch_contact_frames", min_shift_frames=1, n_surrogates=3,
                            rng=np.random.default_rng(8))
    values = surrogate_entry_values(frames, maps, traces.iff_hz, 1.0, max_entries_per_chunk=10 ** 7,
                                    zero_shift_tolerance_hz=1e-6)
    cell = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}[(FINGERTIP, "all")]
    settings = variants(dataset.descriptive_maps)[0].settings
    observed = descriptive_map(maps, maps.values, cell.touch_rows, geometry, settings)
    fast = surrogate_smoothed_maps(maps, values, cell.touch_rows, geometry, settings, observed)
    assert fast.shape == (int(observed.support.sum()), 3)
    for k in range(3):
        slow = descriptive_map(maps, values[:, k], cell.touch_rows, geometry, settings)
        np.testing.assert_array_equal(slow.support, observed.support)
        np.testing.assert_allclose(fast[:, k], slow.smoothed[observed.support], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="distinct touches of the observed map"):
        surrogate_smoothed_maps(maps, values, cell.touch_rows[:-1], geometry, settings, observed)
