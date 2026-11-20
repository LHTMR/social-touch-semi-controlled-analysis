"""The 2 x 2 per-touch RF maps and their touch-keyed stores.

1. **Hand-computed values** -- a 3-frame synthetic touch whose four maps
   (mean / max x basic / depthw) are worked out by hand below.
2. **The historical file is untouched** -- the mean depth-weighted values and the
   key set of ``single_touch_rf_maps_{mean,max}.npz`` are those of the estimator
   chosen 2026-09-24.
3. **Stores round-trip** -- the stage's four stores give back, per touch UID, the
   exact values ``_compute_touch_rf`` produced; UIDs are unique; missing,
   duplicate or malformed UIDs raise.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.pipeline.shared_constants import single_touch_rf_store_filename
from analysis.receptive_field_mapping.data.single_touch_rf_store import (
    load_touch_rf,
    load_touch_rfs,
    read_store_metadata,
    write_touch_rf_store,
)
from analysis.receptive_field_mapping.data.touch_playback_data import (
    TouchEvent,
    load_playback_data,
)
from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import (
    _compute_touch_rf,
)

from test_single_touch_rf_streaming import _run_stage, session  # noqa: F401  (fixture)
from interpolated_depth_field_fixtures import SESSION


# ----------------------------------------------------------------------
# 1. Hand-computed synthetic touch, alpha = 1
# ----------------------------------------------------------------------
#
# frame 0, IFF 40: v0 p=2 (w=1),   v1 p=1 (w=0.5)
# frame 1, IFF 80: v0 p=1 (w=.25), v1 p=4 (w=1),  v2 p=2 (w=0.5)
# frame 2, IFF 20: v1 p=3 (w=1),   v2 grazing (dropped), v3 grazing only
#
#            n_pen  mean_depthw          mean_basic        max_basic  max_depthw
# v0           2    (40+20)/2 = 30       (40+80)/2 = 60        80        40
# v1           3    (20+80+20)/3 = 40    (40+80+20)/3          80        80
# v2           1    40/1 = 40            80/1 = 80             80        40
# v3: listed but never pressed in -> absent from every map, counted.

EXPECTED = {
    "mean_depthw": {0: 30.0, 1: 40.0, 2: 40.0},
    "mean_basic": {0: 60.0, 1: 140.0 / 3.0, 2: 80.0},
    "max_basic": {0: 80.0, 1: 80.0, 2: 80.0},
    "max_depthw": {0: 40.0, 1: 80.0, 2: 40.0},
}
EXPECTED_N_PEN = {0: 2, 1: 3, 2: 1}


def _hand_touch() -> TouchEvent:
    verts = [np.array([0, 1]), np.array([0, 1, 2]), np.array([1, 2, 3])]
    depths = [np.array([-2.0, -1.0]), np.array([-1.0, -4.0, -2.0]),
              np.array([-3.0, 0.5, 1.0])]
    return TouchEvent(
        block_order_id="03", trial_id=2, single_touch_id=7, gesture_type="tap",
        frame_contact_pts=None,
        frame_vertex_indices=[v.astype(np.int64) for v in verts],
        frame_depths=depths,
        frame_is_measured=None,
        frame_spikes=np.zeros(3, dtype=bool),
        frame_iff=np.array([40.0, 80.0, 20.0]),
    )


class TestHandComputedTouch:
    @pytest.fixture()
    def maps(self):
        return _compute_touch_rf(_hand_touch(), 5, "iff", 1.0)

    @pytest.mark.parametrize("variant, field", [
        ("mean_depthw", "mean_pairs"),
        ("max_basic", "max_pairs"),
        ("mean_basic", "mean_basic_pairs"),
        ("max_depthw", "max_depthw_pairs"),
    ])
    def test_each_map_equals_the_hand_value(self, maps, variant, field):
        assert dict(getattr(maps, field)) == EXPECTED[variant]

    def test_all_maps_share_one_vertex_set_and_n_pen(self, maps):
        for field in ("mean_pairs", "max_pairs", "mean_basic_pairs", "max_depthw_pairs",
                      "weight_sum_pairs", "n_eff_pairs", "n_penetrating_frames_pairs"):
            assert [v for v, _ in getattr(maps, field)] == [0, 1, 2], field
        assert dict(maps.n_penetrating_frames_pairs) == EXPECTED_N_PEN
        assert maps.n_no_estimate_no_penetrating_frame == 1  # v3

    def test_alpha_zero_collapses_weighting(self):
        maps = _compute_touch_rf(_hand_touch(), 5, "iff", 0.0)
        assert maps.mean_pairs == maps.mean_basic_pairs
        assert maps.max_pairs == maps.max_depthw_pairs


# ----------------------------------------------------------------------
# 2 + 3. The stage: historical files and the four stores
# ----------------------------------------------------------------------

_HISTORICAL_KEYS = {
    "touch_id_map", "rf_data", "neuron_mode", "rf_estimator", "rf_weight_sum",
    "rf_n_eff", "rf_n_penetrating_frames", "depth_weight_alpha",
}
_FIELD = {("mean", "depthw"): "mean_pairs", ("max", "basic"): "max_pairs",
          ("mean", "basic"): "mean_basic_pairs", ("max", "depthw"): "max_depthw_pairs"}


@pytest.fixture()
def stage(session):  # noqa: F811
    out = _run_stage(session, "iff")
    session_dir = session["output_dir"] / SESSION
    playback = load_playback_data(session["prepared"], session["ply"],
                                  depth_blocks_dir=session["blocks_dir"], session_id=SESSION)
    n_vertices = len(playback.session_data.forearm_vertices)
    ref = {}
    for bid in playback.block_order_ids:
        for trial in playback.trial_ids_by_block[bid]:
            for touch in playback.touches_by_block_trial[(bid, trial)]:
                uid = (int(touch.block_order_id), touch.trial_id, touch.single_touch_id)
                ref[uid] = _compute_touch_rf(touch, n_vertices, "iff", 1.0)
    return out, session_dir, ref


class TestStage:
    def test_historical_files_keep_their_exact_key_set(self, stage):
        out, session_dir, _ = stage
        for metric in ("mean", "max"):
            with np.load(session_dir / f"single_touch_rf_maps_{metric}.npz",
                         allow_pickle=True) as z:
                assert set(z.files) == _HISTORICAL_KEYS

    @pytest.mark.parametrize("variant", sorted(_FIELD))
    def test_store_round_trips_every_touch_by_uid(self, stage, variant):
        _, session_dir, ref = stage
        loaded = load_touch_rfs(session_dir, *variant)
        assert set(loaded) == set(ref) and len(ref) > 3
        for uid, maps in ref.items():
            pairs = getattr(maps, _FIELD[variant])
            got = loaded[uid]
            assert got.vertex_index.tolist() == [v for v, _ in pairs]
            want = np.array([x for _, x in pairs], dtype=np.float64)
            assert np.array_equal(got.value.view(np.int64), want.view(np.int64))
            assert got.n_penetrating_frames.tolist() == [
                n for _, n in maps.n_penetrating_frames_pairs]
        uid = next(iter(ref))
        one = load_touch_rf(session_dir, uid, *variant)
        assert np.array_equal(one.value, loaded[uid].value)

    def test_historical_mean_equals_the_mean_depthw_store(self, stage):
        out, session_dir, _ = stage
        store = load_touch_rfs(session_dir, "mean", "depthw")
        tid = out["mean"]["touch_id_map"]
        for key, t in tid.items():
            uid = (int(key[0]), key[1], key[2])
            assert [v for v, _ in out["mean"]["rf_data"][t]] == store[uid].vertex_index.tolist()
            assert [x for _, x in out["mean"]["rf_data"][t]] == store[uid].value.tolist()

    def test_metadata_describes_the_variant_and_the_mesh(self, stage):
        _, session_dir, _ = stage
        meta = read_store_metadata(session_dir, "max", "depthw")
        assert meta["definition"]["formula"] == "max_{f: p_f(v) > 0} w_f(v) * x_f"
        assert meta["definition"]["units"].startswith("Hz")
        assert meta["session_id"] == SESSION
        assert meta["mesh"]["n_vertices"] > 0 and len(meta["mesh"]["ply_sha256"]) == 64
        assert len(meta["source"]["commit"]) == 40

    def test_missing_uid_raises(self, stage):
        _, session_dir, _ = stage
        with pytest.raises(KeyError, match="no touch"):
            load_touch_rf(session_dir, (99, 99, 99), "mean", "basic")

    def test_duplicate_request_raises(self, stage):
        _, session_dir, ref = stage
        uid = next(iter(ref))
        with pytest.raises(ValueError, match="duplicate"):
            load_touch_rfs(session_dir, "mean", "basic", [uid, uid])

    def test_string_block_id_is_refused(self, stage):
        _, session_dir, _ = stage
        with pytest.raises(TypeError, match="three ints"):
            load_touch_rf(session_dir, ("02", 1, 1), "mean", "basic")


# ----------------------------------------------------------------------
# The writer refuses malformed stores
# ----------------------------------------------------------------------

def _write(tmp_path, touch_keys, **over):
    kw = dict(
        statistic="mean", weighting="basic", touch_keys=touch_keys,
        touch_gesture_type=["tap"] * len(touch_keys),
        touch_n_frames=[3] * len(touch_keys),
        offsets=[0] + [1 * (i + 1) for i in range(len(touch_keys))],
        vertex_index=list(range(len(touch_keys))),
        value=[1.0] * len(touch_keys),
        n_penetrating_frames=[1] * len(touch_keys),
        provenance={"session_id": "S", "neuron_mode": "iff", "mesh": {"n_vertices": 10}},
    )
    kw.update(over)
    path = tmp_path / "S" / single_touch_rf_store_filename(kw["statistic"], kw["weighting"])
    write_touch_rf_store(path, **kw)
    return path


def test_writer_refuses_duplicate_uids(tmp_path):
    with pytest.raises(ValueError, match="duplicate touch UIDs"):
        _write(tmp_path, [(1, 1, 1), (1, 1, 1)])


def test_writer_refuses_a_vertex_outside_the_mesh(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        _write(tmp_path, [(1, 1, 1)], vertex_index=[10])


def test_writer_refuses_nan(tmp_path):
    with pytest.raises(ValueError, match="NaN"):
        _write(tmp_path, [(1, 1, 1)], value=[np.nan])


def test_minimal_store_round_trips(tmp_path):
    path = _write(tmp_path, [(1, 1, 1), (2, 1, 1)])
    got = load_touch_rfs(path.parent, "mean", "basic")
    assert set(got) == {(1, 1, 1), (2, 1, 1)}
    assert got[(2, 1, 1)].vertex_index.tolist() == [1]
    with pytest.raises(ValueError, match="holds mean/basic"):
        path.rename(path.with_name(single_touch_rf_store_filename("max", "basic")))
        load_touch_rfs(path.parent, "max", "basic")
