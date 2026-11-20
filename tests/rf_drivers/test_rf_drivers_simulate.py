"""The synthetic-session generator of ``analysis.rf_drivers.simulate``.

Each property the later analyses rely on is checked against an independent
calculation: surface curvature, the per-touch estimator, the dwell of a vertex
under a stroke, the displacement a response lag produces, and the spike train.
"""
import dataclasses

import numpy as np
import pytest

from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.curvature import Surface, estimate_curvature
from analysis.rf_drivers.simulate import (
    GroundTruthRF, SessionSpec, TrialSpec, simulate_session, write_synthetic_dataset,
)
from rf_drivers_fixtures import SYNTHETIC_SESSIONS, make_spec, make_trials

SID = SYNTHETIC_SESSIONS[0]


def footprint(session, row, name="mean"):
    """(cleaned-mesh vertex ids, values) of one touch, from the pairs that are written to disk."""
    pairs = {"mean": session.rf_data["mean"], "max": session.rf_data["max"],
             "n_pen": session.rf_n_penetrating_frames, "weight_sum": session.rf_weight_sum,
             "n_eff": session.rf_n_eff}[name][row]
    clean_of_raw = np.empty(len(session.vertices), dtype=np.int64)
    clean_of_raw[session.clean_to_raw] = np.arange(len(session.vertices))
    return clean_of_raw[[p[0] for p in pairs]], np.array([p[1] for p in pairs], dtype=np.float64)


# ----------------------------------------------------------------- reproducibility, layout
def test_generator_is_deterministic_and_seed_sensitive():
    a = simulate_session(make_spec(SID, "plane", iff_mode="spikes"))
    b = simulate_session(make_spec(SID, "plane", iff_mode="spikes"))
    c = simulate_session(make_spec(SID, "plane", iff_mode="spikes", seed=8))
    assert a.series.equals(b.series) and a.rf_data == b.rf_data and np.array_equal(a.vertices, b.vertices)
    assert not a.series.equals(c.series)


def test_session_structure():
    session = simulate_session(make_spec(SID, "plane"))
    touches = session.touches
    assert len(touches) == 19 and touches["row"].tolist() == list(range(19))
    assert touches["gesture_type"].value_counts().to_dict() == {
        "stroke_proximal": 7, "stroke_distal": 6, "tap": 6}
    assert int((~touches["has_contact"]).sum()) == 2
    assert touches.loc[~touches["has_contact"], "n_footprint_vertices"].eq(0).all()
    assert touches.loc[touches["has_contact"], "n_footprint_vertices"].gt(10).all()
    assert list(session.touch_id_map)[:2] == [("01", 1, 1), ("01", 1, 2)]
    assert list(session.touch_id_map.values()) == list(range(19))
    # the raw scan is the mesh in another order
    assert np.array_equal(session.raw_vertices[session.clean_to_raw], session.vertices)
    # per-touch pairs: plain Python (int, float), sorted by raw vertex id, as the pipeline writes them
    pairs = session.rf_data["mean"][0]
    assert all(type(p[0]) is int and type(p[1]) is float for p in pairs)
    assert [p[0] for p in pairs] == sorted(p[0] for p in pairs)
    assert all(type(p[1]) is int for p in session.rf_n_penetrating_frames[0])
    # 1 kHz series: one sample per millisecond inside a touch
    first = session.series[(session.series.trial_id == 1) & (session.series.single_touch_id == 1)
                           & (session.series.block_order_id == 1)]
    assert len(first) == 540 and np.allclose(np.diff(first.time), 1e-3)
    assert first.contact_detected.sum() == 500 and first.contact_detected.iloc[:20].sum() == 0
    assert 40.0 < session.true_rate_hz.max() <= 44.0 and session.true_rate_hz.min() >= 4.0


# ----------------------------------------------------------------- surfaces
@pytest.mark.parametrize("kind,overrides,k1,k2,tolerance", [
    ("plane", {}, 0.0, 0.0, 1e-9),
    # a digit: the degree-2 fit in a 6 mm ball overestimates 1/10 per mm by a few per cent
    ("cylinder", {"surface_strip_half_width_mm": 11.0}, 0.1, 0.0, 0.012),
    ("saddle", {"surface_radius_mm": 25.0, "saddle_second_radius_mm": 40.0}, 1 / 40, -1 / 25, 3e-3),
])
def test_surface_has_the_stated_curvature(kind, overrides, k1, k2, tolerance):
    session = simulate_session(make_spec(SID, kind, **overrides))
    assert session.true_k1 == pytest.approx(k1) and session.true_k2 == pytest.approx(k2)
    surface = Surface(session.vertices, session.faces)
    assert np.all(surface.vertex_area > 0) and np.all(surface.edge_face_count <= 2)
    centre = session.vertices[int(np.argmin(np.linalg.norm(session.chart_ab, axis=1)))]
    fit = estimate_curvature(surface, centre, 6.0, centre - session.interior_xyz, method="jet", degree=2,
                             neighbourhood="euclidean", max_snap_mm=1e-6, min_points=20)
    assert fit.k1 == pytest.approx(k1, abs=tolerance) and fit.k2 == pytest.approx(k2, abs=tolerance)
    if kind == "cylinder":
        assert fit.k1 > 0.1                                             # the bias is upward
        assert np.abs(session.chart_ab[:, 0]).max() <= 11.0            # the strip


# ----------------------------------------------------------------- per-touch estimator
def brute_force_touch(session, row):
    """Per-vertex sums of one touch, frame by frame, from the touch geometry alone."""
    spec, touch = session.spec, session.touches.iloc[row]
    trial = spec.trials[int(touch.trial_index)]
    chart, n = session.chart_ab, int(touch.n_contact_frames)
    lag = int(spec.response_lag_ms)
    value_sum, weight_sum = np.zeros(len(chart)), np.zeros(len(chart))
    n_pen = np.zeros(len(chart), dtype=int)
    largest = np.full(len(chart), -np.inf)

    def contactor(frame):
        """(centre, depth) of the contactor at a contact frame."""
        if trial.gesture == "stroke":
            b = touch.centre_b + touch.direction * (trial.speed_mm_s * frame / 1000.0 - trial.stroke_length_mm / 2)
            return np.array([touch.centre_a, b]), trial.max_depth_mm
        return (np.array([touch.centre_a, touch.centre_b]),
                trial.max_depth_mm * np.sin(np.pi * (frame + 0.5) / n))

    for frame in range(n):
        centre, depth = contactor(frame)
        r = np.linalg.norm(chart - centre, axis=1)
        inside = r < trial.contactor_radius_mm
        penetration = depth * (1.0 - (r / trial.contactor_radius_mm) ** 2)
        weight = np.where(inside, (penetration / penetration[inside].max()) ** spec.depth_weight_alpha, 0.0)
        # 'rate' mode: the IFF of the frame is the rate under the contactor as it was `lag` ms
        # earlier, scaled by its depth then; the background before the contact began
        iff = spec.rf.background_hz
        if frame - lag >= 0:
            driver_centre, driver_depth = contactor(frame - lag)
            iff += (spec.rf.rate(driver_centre) - spec.rf.background_hz) * driver_depth / trial.max_depth_mm
        value_sum += weight * iff
        weight_sum += weight
        n_pen += inside
        largest[inside] = np.maximum(largest[inside], iff)
    touched = n_pen > 0
    return touched, value_sum, n_pen, weight_sum, largest


@pytest.mark.parametrize("alpha,lag_ms", ((1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (1.0, 30.0)))
@pytest.mark.parametrize("row", (0, 5, 14))                             # slow stroke, fast stroke, tap
def test_per_touch_values_are_the_settled_estimator(alpha, lag_ms, row):
    """value = sum over pressed-in frames of (weight x IFF) / number of pressed-in frames."""
    session = simulate_session(make_spec(SID, "plane", depth_weight_alpha=alpha, response_lag_ms=lag_ms))
    assert session.touches.iloc[14].gesture == "tap" and session.touches.iloc[14].has_contact
    touched, value_sum, n_pen, weight_sum, largest = brute_force_touch(session, row)
    ids, mean = footprint(session, row, "mean")
    assert np.array_equal(np.sort(ids), np.flatnonzero(touched))
    assert np.allclose(mean, value_sum[ids] / n_pen[ids], rtol=1e-10, atol=1e-10)
    assert np.array_equal(footprint(session, row, "n_pen")[1], n_pen[ids])
    assert np.allclose(footprint(session, row, "weight_sum")[1], weight_sum[ids], rtol=1e-10)
    assert np.allclose(footprint(session, row, "max")[1], largest[ids], rtol=1e-12)
    if alpha == 0.0:
        # every pressed-in frame has weight 1: the weight sum is the frame count
        assert np.allclose(weight_sum[ids], n_pen[ids]) and np.allclose(footprint(session, row, "n_eff")[1], n_pen[ids])


def test_all_map_is_highest_at_the_field_centre():
    session = simulate_session(make_spec(SID, "plane"))
    fields = session.response_fields
    heatmap, count = fields["heatmap_pre_threshold_all"], fields["unique_count_all"]
    assert np.array_equal(np.isnan(heatmap), count == 0) and int(fields["n_touches_all"]) == 19
    distance = np.linalg.norm(session.chart_ab - np.asarray(session.spec.rf.centre_ab), axis=1)
    sampled = count >= 3
    near, far = sampled & (distance < 3.0), sampled & (distance > 8.0) & (distance < 12.0)
    assert near.sum() > 5 and far.sum() > 20
    assert heatmap[near].mean() > 1.5 * heatmap[far].mean()


# ----------------------------------------------------------------- dwell, lag
def test_dwell_per_vertex_falls_with_speed():
    """A vertex on the path of a contactor of radius R dwells 2 R / speed under it."""
    session = simulate_session(make_spec(SID, "plane"))
    longest = {}
    for speed, rows in ((40.0, range(0, 4)), (160.0, range(4, 8))):
        assert set(session.touches.iloc[list(rows)].speed_mm_s) == {speed}
        expected = 2 * 4.0 / speed * 1000.0                             # frames: 200 and 50
        longest[speed] = [footprint(session, row, "n_pen")[1].max() for row in rows]
        assert all(0.9 * expected <= n <= expected + 1 for n in longest[speed])
    assert np.median(longest[40.0]) / np.median(longest[160.0]) == pytest.approx(4.0, rel=0.1)
    assert set(session.touches.iloc[0:4].n_contact_frames) == {500}
    assert set(session.touches.iloc[4:8].n_contact_frames) == {125}


def excess_centroid_b(session, row):
    """Centroid along the stroke axis of a touch's per-vertex values above the background."""
    ids, values = footprint(session, row, "mean")
    excess = values - session.spec.rf.background_hz * footprint(session, row, "weight_sum")[1] / \
        footprint(session, row, "n_pen")[1]
    return float(np.sum(excess * session.chart_ab[ids, 1]) / np.sum(excess))


def test_response_lag_displaces_the_response_along_the_stroke():
    """With a lag tau, the response to a stroke at speed v peaks when the contactor is
    tau x v past the field centre, and the per-touch map moves the same way."""
    common = dict(touch_position_sd_mm=0.0, depth_dropout_fraction=0.0)
    still = simulate_session(make_spec(SID, "plane", **common))
    lagged = simulate_session(make_spec(SID, "plane", response_lag_ms=30.0, **common))
    assert np.array_equal(still.vertices, lagged.vertices)
    assert lagged.touches.n_samples.iloc[4] == still.touches.n_samples.iloc[4] + 30
    keys = ["block_order_id", "trial_id", "single_touch_id"]
    map_shift = {}
    for rows, speed in ((range(0, 4), 40.0), (range(4, 8), 160.0)):
        map_shift[speed] = []
        for row in rows:
            touch = lagged.touches.iloc[row]
            assert touch.centre_b == 0.0 and touch.speed_mm_s == speed
            # exact, from the 1 kHz series: where the contactor is when the IFF peaks
            for session, expected_mm in ((still, 0.0), (lagged, 0.030 * speed)):      # 1.2 mm and 4.8 mm
                samples = session.series[(session.series[keys] == touch[keys].to_numpy()).all(axis=1)]
                iff = samples.Nerve_freq[samples.contact_detected == 1].to_numpy()
                travelled = speed * np.argmax(iff) / 1000.0 - 10.0                    # along the motion, from the centre
                assert travelled == pytest.approx(expected_mm, abs=1.5 * speed / 1000.0)
            # the per-touch map: its centroid sits at the centre without lag, ahead of it with lag
            assert abs(excess_centroid_b(still, row)) < 0.6
            shift = (excess_centroid_b(lagged, row) - excess_centroid_b(still, row)) * touch.direction
            assert shift > 0.5
            map_shift[speed].append(shift)
    assert np.median(map_shift[160.0]) > np.median(map_shift[40.0])
    # footprints and dwell are those of the touch geometry: the lag does not move them
    assert np.array_equal(footprint(still, 4, "n_pen")[1], footprint(lagged, 4, "n_pen")[1])


# ----------------------------------------------------------------- spikes, IFF
def test_rate_mode_writes_the_rate_and_integrate_and_fire_spikes():
    session = simulate_session(make_spec(SID, "plane"))
    for _, touch in session.series.groupby(["block_order_id", "trial_id", "single_touch_id"]):
        assert int(touch.Nerve_spike.sum()) == int(np.floor(touch.Nerve_freq.sum() / 1000.0))
    assert session.series.Nerve_freq.min() == pytest.approx(4.0) and session.series.Nerve_freq.max() <= 44.0
    assert set(session.series.Nerve_spike.unique()) == {0.0, 1.0}


def test_spike_mode_draws_poisson_spikes_and_writes_the_frequency_of_the_interval_in_progress():
    common = dict(touch_position_sd_mm=0.0, depth_dropout_fraction=0.0)
    rate = simulate_session(make_spec(SID, "plane", **common))
    spiking = simulate_session(make_spec(SID, "plane", iff_mode="spikes", **common))
    expected = rate.series.Nerve_freq.sum() / 1000.0                    # same touches, same rate
    assert abs(spiking.series.Nerve_spike.sum() - expected) < 5.0 * np.sqrt(expected)
    checked = 0
    for _, touch in spiking.series.groupby(["block_order_id", "trial_id", "single_touch_id"]):
        spikes, iff = touch.Nerve_spike.to_numpy(), touch.Nerve_freq.to_numpy()
        times = np.flatnonzero(spikes)
        if len(times) < 2:
            assert np.all(iff == 0.0)
            continue
        # As in the recordings: 0 up to the first spike, then 1 / (interval of the two spikes around the frame).
        assert np.all(iff[:times[0] + 1] == 0.0) and np.all(iff[times[-1] + 1:] == 0.0)
        for previous, current in zip(times[:-1], times[1:]):
            assert np.all(iff[previous + 1:current + 1] == 1000.0 / (current - previous))
        checked += 1
    assert checked >= 10


# ----------------------------------------------------------------- footprint and depth of a touch
def _tap_contact_samples(session):
    """Per tap: (contact_depth, contact_area, rate) over its contact samples (rate mode: the frequency is the rate)."""
    out = []
    taps = session.series[session.series.type_metadata == "tap"]
    for _, touch in taps.groupby(["block_order_id", "trial_id", "single_touch_id"]):
        contact = touch[touch.contact_detected == 1]
        if len(contact):
            out.append((contact.contact_depth.to_numpy(), contact.contact_area.to_numpy(),
                        contact.Nerve_freq.to_numpy()))
    return out


def test_footprint_that_grows_with_depth_is_small_at_the_onset_of_a_tap_and_fixed_radius_is_not():
    flat = GroundTruthRF(background_hz=5.0, peak_hz=30.0, centre_ab=(0.0, 0.0), sd_major_mm=1e5, sd_minor_mm=1e5,
                         angle_deg=0.0)
    common = dict(rf=flat, touch_position_sd_mm=0.0, depth_dropout_fraction=0.0, surface_pitch_mm=0.7)
    fixed = _tap_contact_samples(simulate_session(make_spec(SID, "plane", **common)))
    grows = _tap_contact_samples(simulate_session(make_spec(SID, "plane", footprint="grows_with_depth", **common)))
    assert len(fixed) == len(grows) == 5
    radius, nominal = 4.0, 5.0                                   # the tap trial of make_trials
    for depth, area, rate in fixed:
        assert area.max() / area.min() < 1.05                    # same disc at every depth
        assert area.mean() == pytest.approx(np.pi * radius ** 2, rel=0.1)
        assert depth.min() < 0.02 * nominal                      # half sine from zero
    for depth, area, rate in grows:
        # A rounded indenter: footprint area pi R^2 D / D_nominal, on a pedestal of 15 % of the depth.
        # (contact_depth is the penetration of the deepest vertex, a little under the depth at the centre)
        assert depth.min() == pytest.approx(0.15 * nominal, rel=0.08) and depth.max() == pytest.approx(nominal, rel=0.02)
        np.testing.assert_allclose(area, np.pi * radius ** 2 * depth / nominal, rtol=0.25, atol=3.0)
        assert area.max() / area.min() > 4.0
        # No spatial tuning: the rate is the background plus 30 Hz times depth over nominal depth.
        np.testing.assert_allclose(rate, 5.0 + 30.0 * depth / nominal, rtol=0.05)
        assert rate.max() == pytest.approx(35.0, rel=1e-3) and rate.min() == pytest.approx(5.0 + 30.0 * 0.15, rel=2e-2)
    # Strokes are pressed at one depth: the option changes nothing for them.
    a = simulate_session(make_spec(SID, "plane", **common)).series
    b = simulate_session(make_spec(SID, "plane", footprint="grows_with_depth", **common)).series
    strokes = a.type_metadata == "stroke"
    pd_equal = a.loc[strokes, ["contact_depth", "contact_area", "Nerve_freq"]].to_numpy()
    np.testing.assert_array_equal(pd_equal, b.loc[strokes, ["contact_depth", "contact_area", "Nerve_freq"]].to_numpy())


def test_depth_scatter_between_touches_scales_depth_rate_and_the_growing_footprint():
    flat = GroundTruthRF(background_hz=5.0, peak_hz=30.0, centre_ab=(0.0, 0.0), sd_major_mm=1e5, sd_minor_mm=1e5,
                         angle_deg=0.0)
    common = dict(rf=flat, touch_position_sd_mm=0.0, depth_dropout_fraction=0.0, surface_pitch_mm=0.7,
                  footprint="grows_with_depth")
    same = _tap_contact_samples(simulate_session(make_spec(SID, "plane", **common)))
    varying = _tap_contact_samples(simulate_session(make_spec(SID, "plane", touch_depth_log_sd=0.3, **common)))
    assert np.ptp([depth.max() for depth, _, _ in same]) < 1e-9
    peaks = np.array([depth.max() for depth, _, _ in varying])
    assert np.ptp(np.log(peaks)) > 0.2
    largest = np.array([area.max() for _, area, _ in varying])
    top_rate = np.array([rate.max() for _, _, rate in varying])
    np.testing.assert_allclose(top_rate, 5.0 + 30.0 * peaks / 5.0, rtol=0.02)        # deeper touch, higher rate
    np.testing.assert_allclose(largest / largest[0], peaks / peaks[0], rtol=0.2)      # and wider footprint


# ----------------------------------------------------------------- written data set
def test_written_dataset_is_complete_and_never_overwritten(synthetic_dataset):
    config, specs = synthetic_dataset
    assert config.session_ids == SYNTHETIC_SESSIONS
    assert dict(config.session_touch_counts) == {sid: 19 for sid in SYNTHETIC_SESSIONS}
    assert config.expected_rf_estimator == SINGLE_TOUCH_RF_ESTIMATOR and config.expected_depth_weight_alpha == 1.0
    shipped = load_config(DEFAULT_CONFIG_PATH)
    assert config.plausible_ranges == shipped.plausible_ranges and config.curvature == shipped.curvature
    for sid in SYNTHETIC_SESSIONS:
        for path in (config.single_touch_maps_npz(sid), config.single_touch_summary_json(sid),
                     config.slim_uv_npz(sid), config.response_fields_npz(sid), config.series_csv(sid),
                     config.raw_vertices_npy(sid)):
            assert path.is_file(), path
        assert config.single_touch_maps_npz(sid).with_name("single_touch_rf_maps_max.npz").is_file()
    for path in (config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx):
        assert path.is_file(), path
    assert not config.output_analysed_dir.exists()                      # named, never created here
    with pytest.raises(ValueError, match="non-empty folder"):
        write_synthetic_dataset(config.data_root.parent, specs, shipped)


def test_write_refuses_inconsistent_session_sets(tmp_path):
    shipped = load_config(DEFAULT_CONFIG_PATH)
    spec = make_spec(SID, "plane")
    with pytest.raises(ValueError, match="At least one session"):
        write_synthetic_dataset(tmp_path / "a", (), shipped)
    with pytest.raises(ValueError, match="Duplicate session ids"):
        write_synthetic_dataset(tmp_path / "b", (spec, spec), shipped)
    with pytest.raises(ValueError, match="share a unit name"):
        write_synthetic_dataset(tmp_path / "c", (spec, make_spec("2031-05-05_ST91-01", "plane")), shipped)
    with pytest.raises(ValueError, match="share one depth_weight_alpha"):
        write_synthetic_dataset(
            tmp_path / "d", (spec, make_spec(SYNTHETIC_SESSIONS[1], "plane", depth_weight_alpha=0.0)), shipped)
    assert not any((tmp_path / name).exists() for name in "abcd")       # nothing was written


# ----------------------------------------------------------------- fail-fast on specifications
def test_generation_fails_fast():
    off_mesh = GroundTruthRF(background_hz=4.0, peak_hz=40.0, centre_ab=(100.0, 0.0), sd_major_mm=6.0,
                             sd_minor_mm=4.0, angle_deg=0.0)
    with pytest.raises(ValueError, match="presses no vertex"):
        simulate_session(make_spec(SID, "plane", rf=off_mesh))
    too_fast = GroundTruthRF(background_hz=4.0, peak_hz=2000.0, centre_ab=(0.0, 0.0), sd_major_mm=6.0,
                             sd_minor_mm=4.0, angle_deg=0.0)
    with pytest.raises(ValueError, match="cannot be sampled"):
        simulate_session(make_spec(SID, "plane", rf=too_fast))
    one_frame = dataclasses.replace(make_trials()[0], speed_mm_s=20000.0)
    with pytest.raises(ValueError, match="at least 2 contact samples"):
        simulate_session(make_spec(SID, "plane", trials=(one_frame,)))


@pytest.mark.parametrize("changes,match", [
    ({"gesture": "pinch"}, "gesture must be one of"),
    ({"n_touches": 0}, "n_touches >= 1"),
    ({"speed_mm_s": 0.0}, "must be > 0"),
    ({"tap_duration_s": 0.3}, "A stroke trial needs"),
    ({"stroke_length_mm": None}, "A stroke trial needs"),
    ({"gesture": "tap"}, "A tap trial needs"),
    ({"speed_instructed_cm_s": 5.0}, "speed_instructed_cm_s"),
    ({"contactor_instructed": "palm"}, "contactor_instructed"),
    ({"force_instructed": "hard"}, "force_instructed"),
])
def test_trial_spec_fails_fast(changes, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(make_trials()[0], **changes)


@pytest.mark.parametrize("changes,match", [
    ({"session_id": "ST91-01"}, "does not follow"),
    ({"unit_type": "Muscle"}, "unit_type"),
    ({"surface_kind": "sphere"}, "surface_kind"),
    ({"surface_pitch_mm": 0.0}, "must be > 0"),
    ({"surface_strip_half_width_mm": -1.0}, "surface_strip_half_width_mm"),
    ({"response_lag_ms": 0.5}, "whole number"),
    ({"response_lag_ms": -1.0}, ">= 0"),
    ({"iff_mode": "burst"}, "iff_mode"),
    ({"depth_dropout_fraction": 1.0}, "depth_dropout_fraction"),
    ({"footprint": "ellipse"}, "footprint must be one of"),
    ({"touch_depth_log_sd": -0.1}, "touch_depth_log_sd"),
    ({"trials": ()}, "at least one trial"),
    ({"site": " "}, "non-empty"),
])
def test_session_spec_fails_fast(changes, match):
    with pytest.raises(ValueError, match=match):
        make_spec(**{"session_id": SID, "surface_kind": "plane", **changes})


@pytest.mark.parametrize("changes,match", [
    ({"peak_hz": 0.0}, "peak_hz > 0"),
    ({"background_hz": -1.0}, "background_hz >= 0"),
    ({"sd_minor_mm": 9.0}, "sd_major_mm >= sd_minor_mm"),
    ({"sd_minor_mm": 0.0}, "sd_minor_mm > 0"),
])
def test_ground_truth_rf_fails_fast(changes, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(make_spec(SID, "plane").rf, **changes)


def test_ground_truth_rf_rate():
    rf = GroundTruthRF(background_hz=2.0, peak_hz=10.0, centre_ab=(1.0, -2.0), sd_major_mm=4.0,
                       sd_minor_mm=2.0, angle_deg=90.0)
    assert rf.rate(np.array([1.0, -2.0])) == pytest.approx(12.0)
    # major axis along b: one major SD along b and one minor SD along a give the same rate
    along_b, along_a = rf.rate(np.array([1.0, 2.0])), rf.rate(np.array([3.0, -2.0]))
    assert along_b == pytest.approx(2.0 + 10.0 * np.exp(-0.5)) and along_a == pytest.approx(along_b)
    assert rf.rate(np.array([[1.0, -2.0], [100.0, 100.0]])).tolist() == pytest.approx([12.0, 2.0])
    assert isinstance(make_spec(SID, "plane"), SessionSpec) and isinstance(make_trials()[0], TrialSpec)
