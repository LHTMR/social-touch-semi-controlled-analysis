"""The single-touch estimator, pinned by hand and against the unweighted baseline.

The estimator (``weighted_sum_over_penetrating_frames``)
---------------------------------------------------------
Per touch and vertex: ``sum(w * IFF)`` over the frames in which the vertex was
pressed in (penetration > 0), divided by ``n_pen``, the number of those frames.
Duplicate entries of a vertex on one frame are collapsed to the deepest first, and
frames on which the vertex was listed but not pressed in (grazing) count in
neither sum. ``TestTheEstimatorByHand`` pins it on a hand-computed touch.

What the baseline tests prove
-----------------------------
At ``depth_weight_alpha = 0`` every penetrating weight is exactly ``1.0``, so the
estimator is the plain unweighted mean over the frames in which each vertex was
pressed in. It therefore reproduces the frozen pre-weighting transcription of the
estimator (``test_vertex_accumulator._legacy_compute_touch_rf``) **byte for
byte** once that transcription is handed the same frame set — the touch with
duplicates collapsed to the deepest and grazing entries removed
(``_penetrating_only``). On a touch with neither (the worked example) no
preprocessing is needed at all. The claim is checked at the function level and,
through a legacy-backed run of the real stage, at the **artifact** level.

What these tests do **not** prove
--------------------------------
They say **nothing** about agreement with maps produced before Phase 2.5. That
phase deleted the KDTree vertex snapping in ``touch_playback_data`` and took each
contact point's ``vertex_id`` off the depth-field sidecar row instead, which
moves credit between vertices **on purpose**. The baseline these tests compare
against is the one re-pinned after that change (``tests/rf_accumulator_fixtures``
— see its "Baseline status after Phase 2.5" note): it pins the *reduction*, and
its vertex indices are sidecar ``vertex_id`` values.

So a passing suite here means "the weighting machinery is a genuine no-op at
alpha = 0". It does not mean "these are the maps the pipeline used to produce",
and setting ``depth_weight_alpha: 0.0`` in config is therefore a **baseline**,
not a rollback of the branch. How far the Phase 2.5 vertex fix actually moved
the maps is a property of the real data and is measured by
``scripts/diagnose_vertex_reassignment.py``, which must be run on a session
before any result from this branch is trusted.

The last class closes the gap the plan's manual-verification item names — "open a
viewer window and the saved map for the same touch; confirm they now agree". It
is checked here headlessly instead, at four alphas, so it cannot silently rot.

Nothing here reads the experimental database. Every array is built in code.
"""

import inspect
import json
from typing import List, Tuple

import numpy as np
import pytest

import rf_accumulator_fixtures as fixtures

# The frozen pre-weighting transcription of the estimator. It is imported rather
# than copied: a second copy is a second thing to keep frozen, and the whole
# value of a characterization baseline is that exactly one of it exists.
from test_vertex_accumulator import _legacy_compute_touch_rf

from analysis.pipeline.output_dirs import (
    SPATIAL_MAP_SINGLE_TOUCH,
    TOUCH_PREPARE_SESSIONS,
    analysed_dir,
)
from analysis.pipeline.shared_constants import (
    SINGLE_TOUCH_RF_ESTIMATOR,
    require_single_touch_rf_estimator,
)
from analysis.receptive_field_mapping.data.touch_frame_weights import (
    touch_frame_penetrating_contacts,
)
from analysis.receptive_field_mapping.data.touch_playback_data import (
    DepthFieldProvenance,
    PlaybackData,
    PlaybackSessionData,
    TouchEvent,
)
from analysis.receptive_field_mapping.data.vertex_weights import vertex_weights
from analysis.receptive_field_mapping.gui.touch_playback_explorer import (
    TouchPlaybackExplorer,
    contacted_vertices,
    mean_heatmap_scalars,
    no_estimate_summary,
    replay_touch_frames,
)
from analysis.receptive_field_mapping.pipelines import rf_single_touch_pipeline as pipe
from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import (
    TouchRFMaps,
    _compute_touch_rf,
)


# ----------------------------------------------------------------------
# Exact-equality helpers (modelled on tests/test_rf_response_fields_parity.py)
# ----------------------------------------------------------------------

def _assert_exactly_equal(name: str, a, b) -> None:
    """Byte-for-byte for arrays, ``==`` for scalars; never a tolerance.

    ``equal_nan=True``: a NaN in the same cell counts as identical. NaN is a
    legitimate value in these maps (a unit not held during the touch window),
    and it must land in exactly the same cells as before.
    """
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert np.array_equal(a, b, equal_nan=True), (
            f"{name} differs (array not byte-identical)"
        )
    else:
        assert a == b, f"{name} differs: {a!r} != {b!r}"


def _split_pairs(pairs: List[Tuple[int, float]]):
    """``[(idx, value), ...]`` -> ``(int64 indices, float64 values)``.

    Comparing the two channels as arrays rather than as lists of tuples is what
    lets ``np.array_equal(..., equal_nan=True)`` treat NaN as identical while
    keeping every other comparison exact.
    """
    if not pairs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    idx = np.array([p[0] for p in pairs], dtype=np.int64)
    val = np.array([p[1] for p in pairs], dtype=np.float64)
    return idx, val


def _assert_pairs_exactly_equal(name: str, got, want) -> None:
    got_idx, got_val = _split_pairs(got)
    want_idx, want_val = _split_pairs(want)
    _assert_exactly_equal(f"{name} vertex indices", got_idx, want_idx)
    _assert_exactly_equal(f"{name} values", got_val, want_val)


_TOUCHES = [
    ("worked_example", fixtures.worked_example_touch, fixtures.WORKED_EXAMPLE_N_VERTICES),
    (
        "nan_and_duplicate",
        fixtures.nan_and_duplicate_touch,
        fixtures.NAN_AND_DUPLICATE_N_VERTICES,
    ),
]


_penetrating_only = fixtures.penetrating_only_touch


# ----------------------------------------------------------------------
# The estimator, by hand
# ----------------------------------------------------------------------

def _hand_touch(*, grazing_frame: bool, duplicate: bool) -> TouchEvent:
    """v0 pressed in on four frames at weights 1, 1, 0.25, 0.25 (alpha = 1).

    ================  =========  ===============================  =====
    frame             IFF (Hz)   signed depths (negative = in)    w(v0)
    ================  =========  ===============================  =====
    0                 40         v0 -2.0                          1
    1                 40         v0 -2.0                          1
    2                 10         v0 -1.0, v1 -4.0                 0.25
    3                 10         v0 -0.5, v1 -2.0, v2 0.0         0.25
    4 (optional)      50         v0 +0.3, v1 -3.0, v2 +0.1        (grazing)
    ================  =========  ===============================  =====

    ``duplicate`` adds a second, shallower v0 entry (-0.5) to frame 2; collapsed
    to the deepest it changes nothing. v2 is listed but never pressed in.
    """
    verts = [[0], [0], [0, 1], [0, 1, 2]]
    depths = [[-2.0], [-2.0], [-1.0, -4.0], [-0.5, -2.0, 0.0]]
    iff = [40.0, 40.0, 10.0, 10.0]
    if duplicate:
        verts[2] = [0, 1, 0]
        depths[2] = [-1.0, -4.0, -0.5]
    if grazing_frame:
        verts.append([0, 1, 2])
        depths.append([0.3, -3.0, 0.1])
        iff.append(50.0)
    frame_vertices = [np.array(v, dtype=np.int64) for v in verts]
    return TouchEvent(
        block_order_id="9",
        trial_id=1,
        single_touch_id=1,
        gesture_type="tap",
        frame_contact_pts=[np.zeros((len(v), 3)) for v in frame_vertices],
        frame_vertex_indices=frame_vertices,
        frame_depths=[np.array(d, dtype=np.float64) for d in depths],
        frame_is_measured=[np.ones(len(v), dtype=bool) for v in frame_vertices],
        frame_spikes=np.zeros(len(iff), dtype=bool),
        frame_iff=np.array(iff, dtype=np.float64),
    )


class TestTheEstimatorByHand:
    """``sum(w * IFF) / n_pen`` on numbers small enough to check on paper."""

    @pytest.mark.parametrize("grazing_frame", [False, True])
    @pytest.mark.parametrize("duplicate", [False, True])
    def test_weighted_sum_over_penetrating_frames(self, grazing_frame, duplicate):
        """(1*40 + 1*40 + 0.25*10 + 0.25*10) / 4 = 85 / 4 = 21.25.

        Unchanged by a grazing frame (IFF 50: neither numerator nor count) and
        by a duplicate entry (counted once). The weight-sum estimator this
        replaced gave 85 / 2.5 = 34 Hz.
        """
        touch = _hand_touch(grazing_frame=grazing_frame, duplicate=duplicate)
        maps = _compute_touch_rf(touch, 3, "iff", 1.0)
        mean = dict(maps.mean_pairs)
        n_pen = dict(maps.n_penetrating_frames_pairs)
        assert mean[0] == 21.25
        assert n_pen[0] == 4
        assert dict(maps.weight_sum_pairs)[0] == 2.5
        # v1 is the deepest point of every frame it is in -> w = 1 each.
        if grazing_frame:
            assert mean[1] == (10.0 + 10.0 + 50.0) / 3
            assert n_pen[1] == 3
        else:
            assert mean[1] == 10.0
            assert n_pen[1] == 2

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
    def test_a_grazing_only_vertex_has_no_estimate_and_is_counted(self, alpha):
        """v2 is listed (depth 0.0 and +0.1) but never pressed in: NaN, counted.

        At every alpha — including 0, where its *weight* would be 1.
        """
        touch = _hand_touch(grazing_frame=True, duplicate=True)
        maps = _compute_touch_rf(touch, 3, "iff", alpha)
        assert [i for i, _ in maps.mean_pairs] == [0, 1]
        assert maps.n_no_estimate_no_penetrating_frame == 1
        assert maps.n_no_estimate_nan_value == 0

    def test_alpha_zero_is_the_plain_mean_over_penetrating_frames(self):
        """w = 1 for every penetrating vertex: (40 + 40 + 10 + 10) / 4 = 25."""
        touch = _hand_touch(grazing_frame=True, duplicate=True)
        maps = _compute_touch_rf(touch, 3, "iff", 0.0)
        mean = dict(maps.mean_pairs)
        assert mean[0] == 25.0
        assert mean[1] == (10.0 + 10.0 + 50.0) / 3
        # ... and weight_sum is n_pen at alpha = 0.
        assert dict(maps.weight_sum_pairs)[0] == 4.0
        assert dict(maps.n_eff_pairs)[0] == 4.0

    def test_the_max_is_over_the_penetrating_frames_only(self):
        """v0's grazing frame had IFF 50; its max is 40, not 50."""
        touch = _hand_touch(grazing_frame=True, duplicate=False)
        maps = _compute_touch_rf(touch, 3, "iff", 1.0)
        assert dict(maps.max_pairs)[0] == 40.0
        assert dict(maps.max_pairs)[1] == 50.0

    def test_the_duplicate_collapses_to_the_deepest_entry(self):
        """Frame 2's v0 entries (-1.0, -0.5) become one entry at -1.0 -> w 0.25."""
        touch = _hand_touch(grazing_frame=False, duplicate=True)
        contacts = touch_frame_penetrating_contacts(touch, 2, 1.0)
        _assert_exactly_equal("verts", contacts.vertex_idx, np.array([0, 1]))
        _assert_exactly_equal("weights", contacts.weights, np.array([0.25, 1.0]))


# ----------------------------------------------------------------------
# 6.1 — the unweighted baseline at alpha = 0
# ----------------------------------------------------------------------

class TestAlphaZeroReproducesTheBaselineExactly:
    """At ``alpha = 0`` == the frozen unweighted estimator over penetrating frames."""

    @pytest.mark.parametrize("neuron_mode", ["iff", "spike"])
    @pytest.mark.parametrize("name,make_touch,n_verts", _TOUCHES)
    def test_mean_and_max_are_byte_identical(
        self, name, make_touch, n_verts, neuron_mode
    ):
        touch = make_touch()
        maps = _compute_touch_rf(touch, n_verts, neuron_mode, 0.0)
        want_mean, want_max = _legacy_compute_touch_rf(
            _penetrating_only(touch), n_verts, neuron_mode
        )
        _assert_pairs_exactly_equal(f"{name}/{neuron_mode} mean", maps.mean_pairs, want_mean)
        _assert_pairs_exactly_equal(f"{name}/{neuron_mode} max", maps.max_pairs, want_max)

    def test_the_worked_example_needs_no_preprocessing(self):
        """No duplicates and no grazing: identical to the untouched legacy run."""
        touch = fixtures.worked_example_touch()
        n_verts = fixtures.WORKED_EXAMPLE_N_VERTICES
        maps = _compute_touch_rf(touch, n_verts, "iff", 0.0)
        want_mean, want_max = _legacy_compute_touch_rf(touch, n_verts, "iff")
        _assert_pairs_exactly_equal("mean", maps.mean_pairs, want_mean)
        _assert_pairs_exactly_equal("max", maps.max_pairs, want_max)

    @pytest.mark.parametrize("name,make_touch,n_verts", _TOUCHES)
    def test_every_weight_is_exactly_one(self, name, make_touch, n_verts):
        """The mechanism, not just the result: every penetrating weight is 1."""
        touch = make_touch()
        for fi, verts in enumerate(touch.frame_vertex_indices):
            if len(verts) == 0:
                continue
            contacts = touch_frame_penetrating_contacts(touch, fi, 0.0)
            _assert_exactly_equal(
                f"{name} frame {fi} weights",
                contacts.weights,
                np.ones(len(contacts.vertex_idx), dtype=np.float64),
            )

    @pytest.mark.parametrize("name,make_touch,n_verts", _TOUCHES)
    def test_n_pen_counts_each_frame_once(self, name, make_touch, n_verts):
        """``n_pen`` = distinct penetrating (frame, vertex) pairs; at ``alpha = 0``
        ``weight_sum`` equals it."""
        touch = make_touch()
        maps = _compute_touch_rf(touch, n_verts, "iff", 0.0)
        counts = np.zeros(n_verts, dtype=np.int64)
        for verts in _penetrating_only(touch).frame_vertex_indices:
            np.add.at(counts, verts, 1)
        idx, n_pen = _split_pairs(maps.n_penetrating_frames_pairs)
        _assert_exactly_equal(f"{name} n_pen", n_pen, counts[idx].astype(np.float64))
        _, weight_sums = _split_pairs(maps.weight_sum_pairs)
        _assert_exactly_equal(f"{name} weight_sum", weight_sums, n_pen)

    def test_the_duplicate_fixture_really_has_a_duplicate(self):
        """Non-vacuity: frame 1 of the NaN/duplicate fixture lists v3 twice, so
        collapsing it must change ``n_pen`` relative to the entry count."""
        touch = fixtures.nan_and_duplicate_touch()
        maps = _compute_touch_rf(touch, fixtures.NAN_AND_DUPLICATE_N_VERTICES, "iff", 0.0)
        n_pen = dict(maps.n_penetrating_frames_pairs)
        # v5 is listed 3x on frame 4 and once on frame 3 -> 2 frames, not 4.
        assert n_pen[5] == 2


# ----------------------------------------------------------------------
# 6.2 — clamped grazing contacts at alpha = 0
# ----------------------------------------------------------------------

def _grazing_touch() -> TouchEvent:
    """Three vertices, two frames, v3 grazing in **both** frames.

    ``signed_depth_mm`` is positive-or-zero for v3 — the point sat on or just
    above the surface — so its penetration is ``<= 0`` and clamps to ``0``.

    v3 is never pressed in, so ``n_pen = 0`` and it has **no estimate** at every
    alpha — even at ``alpha = 0``, where ``0.0 ** 0.0 == 1.0`` gives its entries a
    weight of 1: grazing entries are dropped before the reduction, not weighted
    to zero.
    """
    frame_vertices = [
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
    ]
    return TouchEvent(
        block_order_id="7",
        trial_id=2,
        single_touch_id=5,
        gesture_type="stroke_distal",
        frame_contact_pts=[
            np.zeros((3, 3), dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
        ],
        frame_vertex_indices=frame_vertices,
        # Negative = penetrating. v3 is +0.5 mm (above the surface) then exactly
        # 0.0 mm (touching it): a grazing contact and a zero-depth contact, both
        # of which clamp to zero penetration.
        frame_depths=[
            np.array([-2.0, -1.0, 0.5], dtype=np.float64),
            np.array([-4.0, -2.0, 0.0], dtype=np.float64),
        ],
        frame_is_measured=[np.ones(3, dtype=bool), np.ones(3, dtype=bool)],
        frame_spikes=np.array([True, False], dtype=bool),
        frame_iff=np.array([10.0, 30.0], dtype=np.float64),
    )


class TestGrazingContactsHaveNoEstimateAtEveryAlpha:
    """A vertex never pressed in has no estimate — at ``alpha = 0`` too."""

    def test_zero_penetration_still_weighs_one_in_vertex_weights(self):
        """The unit fact is unchanged; the reduction, not the weight, drops it."""
        weights = vertex_weights(np.array([2.0, 1.0, 0.0, -0.5]), 0.0)
        _assert_exactly_equal(
            "grazing weights", weights, np.ones(4, dtype=np.float64)
        )

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
    def test_the_grazing_vertex_is_dropped_and_counted(self, alpha):
        touch = _grazing_touch()
        maps = _compute_touch_rf(touch, 3, "iff", alpha)
        assert [i for i, _ in maps.mean_pairs] == [0, 1]
        assert maps.n_no_estimate_no_penetrating_frame == 1
        assert maps.n_no_estimate_nan_value == 0


# ----------------------------------------------------------------------
# 6.1 — the same claim at the artifact level
# ----------------------------------------------------------------------

def _fake_playback(n_vertices: int, touches, sidecar: str) -> PlaybackData:
    """A ``PlaybackData`` over *touches*, one (block, trial) key each.

    Several keys rather than one so ``touch_id_map`` is non-trivial: the stage
    numbers touches in block/trial iteration order, and a single-entry map would
    not notice if that ordering moved.
    """
    return PlaybackData(
        session_data=PlaybackSessionData(
            forearm_vertices=np.zeros((n_vertices, 3), dtype=np.float64),
            forearm_vertex_colors=None,
        ),
        block_order_ids=[t.block_order_id for t in touches],
        trial_ids_by_block={t.block_order_id: [t.trial_id] for t in touches},
        touches_by_block_trial={
            (t.block_order_id, t.trial_id): [t] for t in touches
        },
        depth_field_provenance=[
            DepthFieldProvenance(
                source_block_file=(
                    "ST99-01_semicontrolled_block-order-02_merged_data.csv"
                ),
                sidecar_path=sidecar,
                coordinate_space="rf_centered",
            )
        ],
    )


def _legacy_backed_compute(touch, n_vertices, neuron_mode, depth_weight_alpha):
    """Stand-in for ``_compute_touch_rf`` that runs the **frozen** estimator.

    It is handed the touch reduced to its penetrating frame set
    (``_penetrating_only``), which is the set the current estimator averages
    over at ``alpha = 0``. The confidence channel did not exist before the
    weighting, so it is returned empty and is not part of the comparison: the
    parity claim is about ``rf_data``. The no-estimate counts are ``0`` for the
    same reason.
    """
    assert depth_weight_alpha == 0.0, (
        "the legacy estimator has no alpha; this shim is only valid at 0.0"
    )
    mean_pairs, max_pairs = _legacy_compute_touch_rf(
        _penetrating_only(touch), n_vertices, neuron_mode
    )
    return TouchRFMaps(mean_pairs, max_pairs, [], [], [], 0, 0)


@pytest.fixture
def rf_stage(tmp_path, monkeypatch):
    """Run the real stage over a synthetic session and hand back the saved maps.

    The playback loader and the PLY resolver are replaced, so no experimental
    data is read and what is exercised is the stage itself: the loop over
    touches, the ``.npz`` writer, and the sentinel.
    """
    session_id = "ST99-01"
    merged_root = tmp_path / "3_merged" / session_id
    (merged_root / "blocks_rf_centered").mkdir(parents=True)
    csv_path = merged_root / f"{session_id}_semicontrolled_aggregated.csv"
    csv_path.write_text("placeholder\n", encoding="utf-8")

    preparation_dir = analysed_dir(tmp_path, TOUCH_PREPARE_SESSIONS)
    preparation_dir.mkdir(parents=True)
    (preparation_dir / f"{session_id}_prepared.csv").write_text("x\n", encoding="utf-8")

    ply = merged_root / f"{session_id}_forearm.ply"
    ply.write_text("ply\n", encoding="utf-8")
    sidecar = str(merged_root / "blocks_rf_centered" / "block-order-02.parquet")

    n_vertices = fixtures.NAN_AND_DUPLICATE_N_VERTICES
    # The grazing touch is in the stage fixture on purpose: it is the only one
    # that produces a contacted vertex that was never pressed in, so without it
    # the sentinel's ``no_estimate_vertices`` block could only ever be pinned at
    # 0 and a counter that never counted would pass.
    touches = [
        fixtures.worked_example_touch(),
        fixtures.nan_and_duplicate_touch(),
        _grazing_touch(),
    ]

    monkeypatch.setattr(pipe, "resolve_forearm_ply", lambda *_a, **_k: ply)
    monkeypatch.setattr(
        pipe,
        "load_playback_data",
        lambda **_k: _fake_playback(n_vertices, touches, sidecar),
    )

    def _run(
        alpha: float, run_name: str, legacy: bool = False, force: bool = True
    ) -> dict:
        output_dir = analysed_dir(tmp_path, SPATIAL_MAP_SINGLE_TOUCH) / run_name
        if legacy:
            monkeypatch.setattr(pipe, "_compute_touch_rf", _legacy_backed_compute)
        pipe.run_single_touch_rf_mapping(
            input_items=[(csv_path, tmp_path)],
            output_dir=output_dir,
            depth_weight_alpha=alpha,
            force=force,
            preparation_dir=preparation_dir,
            contact_depth_field={
                "blocks_stage_dir": "blocks_rf_centered",
            },
        )
        if legacy:
            monkeypatch.undo()
            monkeypatch.setattr(pipe, "resolve_forearm_ply", lambda *_a, **_k: ply)
            monkeypatch.setattr(
                pipe,
                "load_playback_data",
                lambda **_k: _fake_playback(n_vertices, touches, sidecar),
            )
        out = {}
        for metric in ("mean", "max"):
            npz = output_dir / session_id / f"single_touch_rf_maps_{metric}.npz"
            with np.load(npz, allow_pickle=True) as data:
                out[metric] = {
                    "touch_id_map": data["touch_id_map"].item(),
                    "rf_data": data["rf_data"].item(),
                    "rf_weight_sum": data["rf_weight_sum"].item(),
                    "rf_n_penetrating_frames": data[
                        "rf_n_penetrating_frames"
                    ].item(),
                    "rf_estimator": str(data["rf_estimator"]),
                }
        out["output_dir"] = output_dir / session_id
        out["summary"] = json.loads(
            (output_dir / session_id / "single_touch_rf_summary.json").read_text(
                encoding="utf-8"
            )
        )
        return out

    return _run


class TestSavedMapsAreByteIdenticalAtAlphaZero:
    """``single_touch_rf_maps_*.npz`` at ``alpha = 0`` == the unweighted stage's,
    run over the penetrating frame set."""

    def test_rf_data_is_byte_identical(self, rf_stage):
        weighted = rf_stage(0.0, "weighted_alpha0")
        legacy = rf_stage(0.0, "legacy_baseline", legacy=True)

        # Non-vacuity: prove the frozen estimator really replaced the weighted one
        # for the baseline run. The frozen one predates the confidence channel and
        # emits none, so an empty ``rf_weight_sum`` is the fingerprint of the
        # substitution having taken effect. Without this, a monkeypatch that
        # silently failed to apply would make every assertion below compare the
        # weighted run against itself and pass.
        assert all(not v for v in legacy["mean"]["rf_weight_sum"].values()), (
            "the legacy estimator was not substituted — this comparison is vacuous"
        )
        assert any(v for v in weighted["mean"]["rf_weight_sum"].values()), (
            "the weighted run emitted no confidence channel at all"
        )

        for metric in ("mean", "max"):
            assert weighted[metric]["touch_id_map"] == legacy[metric]["touch_id_map"], (
                f"{metric}: touch_id_map differs"
            )
            got, want = weighted[metric]["rf_data"], legacy[metric]["rf_data"]
            assert sorted(got) == sorted(want), f"{metric}: touch ids differ"
            for touch_id in sorted(want):
                _assert_pairs_exactly_equal(
                    f"{metric} touch {touch_id}", got[touch_id], want[touch_id]
                )

    def test_the_run_is_identifiable_as_a_baseline_on_disk(self, rf_stage):
        """A parity run must be distinguishable from a shipped run.

        ``alpha`` is in the sentinel precisely so that "these maps are
        byte-identical to the unweighted ones" is a recorded fact about the run
        rather than an inference someone makes later from the numbers.
        """
        assert rf_stage(0.0, "recorded")["summary"]["depth_weight_alpha"] == 0.0

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_the_sentinel_counts_the_never_pressed_vertices(self, rf_stage, alpha):
        """Excluded *and reported*, at every alpha.

        The grazing touch contributes exactly one vertex never pressed in (v2,
        grazing in both its frames).
        """
        summary = rf_stage(alpha, f"no_estimate_alpha{alpha}")["summary"]
        block = summary["no_estimate_vertices"]
        assert block["no_penetrating_frame"] == 1
        assert block["touches_with_no_penetrating_frame"] == 1
        assert block["total"] == (
            block["no_penetrating_frame"] + block["nan_neuron_value"]
        )
        assert summary["depth_weight_alpha"] == alpha

    def test_the_estimator_is_recorded_in_every_artifact(self, rf_stage):
        run = rf_stage(1.0, "provenance")
        assert run["summary"]["rf_estimator"] == SINGLE_TOUCH_RF_ESTIMATOR
        for metric in ("mean", "max"):
            assert run[metric]["rf_estimator"] == SINGLE_TOUCH_RF_ESTIMATOR
            # n_pen is vertex-aligned with rf_data, touch by touch.
            for tid, pairs in run[metric]["rf_data"].items():
                n_pen = run[metric]["rf_n_penetrating_frames"][tid]
                assert [i for i, _ in n_pen] == [i for i, _ in pairs]
                assert all(isinstance(n, int) and n >= 1 for _, n in n_pen)

    def test_a_stale_sentinel_is_recomputed_not_skipped(self, rf_stage):
        """Outputs newer than their input, but from another estimator, are stale."""
        first = rf_stage(1.0, "stale")
        sentinel = first["output_dir"] / "single_touch_rf_summary.json"
        summary = first["summary"]
        del summary["rf_estimator"]
        sentinel.write_text(json.dumps(summary), encoding="utf-8")
        rerun = rf_stage(1.0, "stale", force=False)
        assert rerun["summary"]["rf_estimator"] == SINGLE_TOUCH_RF_ESTIMATOR

    def test_readers_refuse_a_file_without_the_estimator(self, rf_stage, tmp_path):
        run = rf_stage(1.0, "reader_check")
        npz_path = run["output_dir"] / "single_touch_rf_maps_mean.npz"
        with np.load(npz_path, allow_pickle=True) as data:
            require_single_touch_rf_estimator(data, npz_path)
            old = {k: data[k] for k in data.files if k != "rf_estimator"}
        old_path = tmp_path / "old_maps.npz"
        np.savez(old_path, **old)
        with np.load(old_path, allow_pickle=True) as data:
            with pytest.raises(ValueError, match="rf_estimator"):
                require_single_touch_rf_estimator(data, old_path)
        other_path = tmp_path / "other_maps.npz"
        np.savez(other_path, rf_estimator="weighted_mean", **old)
        with np.load(other_path, allow_pickle=True) as data:
            with pytest.raises(ValueError, match="weighted_mean"):
                require_single_touch_rf_estimator(data, other_path)

    def test_alpha_one_actually_moves_the_map(self, rf_stage):
        """The negative control.

        Without this, every assertion above would also pass against an
        implementation that ignored ``alpha`` entirely.
        """
        at_zero = rf_stage(0.0, "control_alpha0")["mean"]["rf_data"]
        at_one = rf_stage(1.0, "control_alpha1")["mean"]["rf_data"]
        differing = [
            tid
            for tid in at_zero
            if not np.array_equal(
                _split_pairs(at_zero[tid])[1],
                _split_pairs(at_one[tid])[1],
                equal_nan=True,
            )
        ]
        assert differing, "alpha = 1 produced the alpha = 0 map; weights are inert"


# ----------------------------------------------------------------------
# The viewer draws the saved map
# ----------------------------------------------------------------------

class TestPlaybackViewerAgreesWithTheSavedMap:
    """The heatmap on screen and the map on disk are the same numbers.

    The plan's manual-verification item — "open a viewer window and the saved map
    for the same touch; confirm they now agree" — is checked here instead, at
    four alphas and with no ``QApplication``. It is worth automating because the
    divergence it guards against is invisible: the window would simply draw a
    plausible, wrong map.

    One difference of *representation* remains, and it is a presentation choice
    rather than a numeric one: a vertex with **no estimate** is *dropped* by
    ``_compute_touch_rf`` (so a "no neural data" touch reports zero vertices
    instead of an invisible heatmap), while the viewer leaves it NaN in the
    scalar array and paints it grey. The value comparisons below are therefore
    over the vertices the saved map contains. Which vertices those are is not
    left to chance:
    ``test_the_viewer_and_the_estimator_agree_on_which_vertices_have_no_estimate``
    pins that the grey set and the omitted set are identical, at every alpha and
    for both causes of "no estimate" — the NaN fixture and the grazing fixture
    are both included so each cause is exercised rather than avoided.
    """

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize("name,make_touch,n_verts", _TOUCHES)
    def test_replayed_heatmap_equals_the_pipeline_mean(
        self, name, make_touch, n_verts, alpha
    ):
        touch = make_touch()
        n_frames = len(touch.frame_iff)

        iff_accum, _ = replay_touch_frames(touch, n_frames, n_verts, alpha)
        drawn = mean_heatmap_scalars(iff_accum.value_sum, iff_accum.point_count)

        maps = _compute_touch_rf(touch, n_verts, "iff", alpha)
        idx, saved = _split_pairs(maps.mean_pairs)
        _assert_exactly_equal(f"{name} alpha={alpha}", drawn[idx], saved)

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_the_viewers_n_pen_is_the_saved_n_pen(self, alpha):
        touch = fixtures.nan_and_duplicate_touch()
        n_verts = fixtures.NAN_AND_DUPLICATE_N_VERTICES
        iff_accum, spike_accum = replay_touch_frames(
            touch, len(touch.frame_iff), n_verts, alpha
        )
        _assert_exactly_equal(
            "channel n_pen", iff_accum.point_count, spike_accum.point_count
        )
        maps = _compute_touch_rf(touch, n_verts, "iff", alpha)
        idx, saved = _split_pairs(maps.n_penetrating_frames_pairs)
        _assert_exactly_equal(
            f"n_pen alpha={alpha}", iff_accum.point_count[idx].astype(np.float64), saved
        )

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_the_viewers_weight_sum_is_the_saved_weight_sum(self, alpha):
        """The confidence channel agrees too, so a dimmed vertex on screen is a
        thin-evidence vertex in the file."""
        touch = fixtures.worked_example_touch()
        n_verts = fixtures.WORKED_EXAMPLE_N_VERTICES
        iff_accum, spike_accum = replay_touch_frames(
            touch, len(touch.frame_iff), n_verts, alpha
        )
        # Both displayed channels are fed the same weights, which is what makes
        # ``iff_accum.weight_sum`` usable as *the* weight sum for either.
        _assert_exactly_equal(
            "channel weight sums", iff_accum.weight_sum, spike_accum.weight_sum
        )
        maps = _compute_touch_rf(touch, n_verts, "iff", alpha)
        idx, saved = _split_pairs(maps.weight_sum_pairs)
        _assert_exactly_equal(
            f"weight_sum alpha={alpha}", iff_accum.weight_sum[idx], saved
        )

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize(
        "name,make_touch,n_verts",
        _TOUCHES
        + [
            ("grazing", _grazing_touch, 3),
            ("hand", lambda: _hand_touch(grazing_frame=True, duplicate=True), 3),
        ],
    )
    def test_the_viewer_and_the_estimator_agree_on_which_vertices_have_no_estimate(
        self, name, make_touch, n_verts, alpha
    ):
        """Same touch, same alpha: the grey vertices and the missing rows match.

        This is the claim the two sides used to fail. The estimator *raised* on a
        contacted vertex whose weights all came out zero while the viewer quietly
        painted it grey, so a session the screen rendered without complaint was a
        session the pipeline refused. Both now call the same predicate, and this
        pins the consequence: over the contacted vertices, "NaN on screen" and
        "absent from the saved map" are the same set — including the grazing
        fixture, which is the only one that produces a zero-weight vertex.
        """
        touch = make_touch()
        n_frames = len(touch.frame_iff)

        iff_accum, _ = replay_touch_frames(touch, n_frames, n_verts, alpha)
        drawn = mean_heatmap_scalars(iff_accum.value_sum, iff_accum.point_count)

        contacted = contacted_vertices(touch, n_frames)
        grey_on_screen = set(contacted[np.isnan(drawn[contacted])].tolist())

        maps = _compute_touch_rf(touch, n_verts, "iff", alpha)
        in_the_file = {i for i, _ in maps.mean_pairs}
        missing_from_the_file = set(contacted.tolist()) - in_the_file

        assert grey_on_screen == missing_from_the_file, (
            f"{name} alpha={alpha}: the viewer paints {sorted(grey_on_screen)} "
            f"grey but the saved map omits {sorted(missing_from_the_file)}"
        )
        # Painted grey, and *counted* — the exclusion is reported on both sides,
        # split the same way, so neither is silent about it.
        counts = no_estimate_summary(
            iff_accum.value_sum, iff_accum.point_count, touch, n_frames
        )
        assert counts.no_penetrating_frame == maps.n_no_estimate_no_penetrating_frame
        assert counts.nan_value == maps.n_no_estimate_nan_value
        assert counts.total == len(missing_from_the_file)

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0])
    def test_a_grazing_only_vertex_is_grey_and_never_a_low_value(self, alpha):
        """Painting "never pressed in" as "weak response" is the failure guarded.

        v2 of the grazing fixture is never pressed in. It must be NaN, which the
        plotter paints grey, at every alpha.
        """
        touch = _grazing_touch()
        iff_accum, _ = replay_touch_frames(touch, len(touch.frame_iff), 3, alpha)
        drawn = mean_heatmap_scalars(iff_accum.value_sum, iff_accum.point_count)
        assert np.isnan(drawn[2])
        assert not np.isnan(drawn[0]) and not np.isnan(drawn[1])

    def test_the_window_cannot_be_opened_without_an_alpha(self):
        """No default, at the window boundary too.

        A default here would be the exact reintroduction of the bug this closes:
        the window would open, draw the unweighted map, and disagree with the
        file without anyone being told.
        """
        params = inspect.signature(TouchPlaybackExplorer.__init__).parameters
        alpha = params["depth_weight_alpha"]
        assert alpha.default is inspect.Parameter.empty
        assert alpha.kind is inspect.Parameter.KEYWORD_ONLY
