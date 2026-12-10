"""The single-touch RF stage streams a session one block at a time.

``spatial_map_single_touch`` used to load the whole session through
``load_playback_data`` (positions upcast to float64, is_measured, a playback
cache write) before computing a single map. It now reads each block's vertex ids
and depths only, computes that block's touches, and releases the block before
the next one is read. These tests pin that:

1. **Equivalence** — on a synthetic multi-block session the stage's saved maps
   (``touch_id_map``, ``rf_data``, the confidence channel) and the summary's
   counts and provenance equal, exactly, what the previous code path produced:
   ``load_playback_data`` + ``_compute_touch_rf`` over every touch in
   block -> trial -> touch order.
2. **One block alive at a time** — when the next block's depth field is read,
   no array of the previous block is still referenced.
3. **No cache** — the stage writes no playback cache.
4. **Cache writes fail loudly** — ``_save_playback_cache`` propagates a write
   failure and leaves no partial file.

Every fixture is synthetic, built in ``tmp_path``. No experimental data is read.
"""

from __future__ import annotations

import json
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline.shared_constants import NERVE_FREQ_COL, NERVE_SPIKE_COL
from analysis.receptive_field_mapping.data import touch_playback_data as tpd
from analysis.receptive_field_mapping.data.touch_playback_data import (
    _playback_cache_path,
    load_playback_data,
    open_playback_stream,
)
from analysis.receptive_field_mapping.pipelines import rf_single_touch_pipeline as pipe
from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import (
    _compute_touch_rf,
)

from interpolated_depth_field_fixtures import (
    BLOCKS_STAGE_DIR,
    N_FOREARM_VERTICES,
    SESSION,
    block_csv_name,
    block_parquet_name,
    write_block_parquet,
    write_forearm,
)

# Zero-padded like the real CSVs. "10" after "09" checks numeric block order.
BLOCK_IDS = ("02", "09", "10")
ALPHA = 1.0


def _block_tables(block_id: str, rng: np.random.Generator, n_rows: int = 400):
    """One block's prepared-CSV rows and its interpolated depth-field entries.

    Several trials of several touches separated by non-touch rows; on touch rows
    0..6 entries (duplicates of a vertex allowed, some grazing, at least one
    penetrating per non-empty row so no frame is entirely grazing), NaN IFF on a
    few rows. Some entries also sit on non-touch rows, which must be ignored.
    """
    csv_rows = []
    trial_id, touch_id, in_touch = 1, 0, False
    for row in range(n_rows):
        # Alternate touch / gap segments of random length.
        if row % 37 == 0:
            in_touch = not in_touch
            if in_touch:
                touch_id += 1
                if touch_id > 3:
                    trial_id, touch_id = trial_id + 1, 1
        csv_rows.append({
            "block_order_id": block_id,
            "trial_id": trial_id if in_touch else 0,
            "single_touch_id": touch_id if in_touch else 0,
            NERVE_SPIKE_COL: int(rng.random() < 0.2),
            NERVE_FREQ_COL: float("nan") if rng.random() < 0.05 else float(rng.uniform(0, 80)),
            "gesture_type": "tap" if trial_id % 2 else "stroke_proximal",
            "block_row": row,
            "source_block_file": block_csv_name(block_id),
            "unused_wide_column": "x" * 8,
        })

    e_rows, e_vid, e_depth = [], [], []
    for row in range(n_rows):
        k = int(rng.integers(0, 7))
        if k == 0:
            continue
        vids = rng.integers(0, N_FOREARM_VERTICES, size=k)
        if k > 2:
            vids[1] = vids[0]  # a measured duplicate
        depths = rng.uniform(-3.0, -0.01, size=k)
        graze = rng.random(k) < 0.25
        graze[0] = False  # keep one penetrating entry per row
        depths[graze] = rng.uniform(0.0, 0.5, size=int(graze.sum()))
        e_rows.extend([row] * k)
        e_vid.extend(vids.tolist())
        e_depth.extend(depths.tolist())
    n = len(e_rows)
    vid = np.asarray(e_vid, dtype=np.int32)
    entries = {
        "row": np.asarray(e_rows, dtype=np.int32),
        "time_nerve": np.asarray(e_rows, dtype=np.float64) * 0.001,
        "x": vid.astype(np.float32),
        "y": rng.normal(size=n).astype(np.float32),
        "z": rng.normal(size=n).astype(np.float32),
        "signed_depth_mm": np.asarray(e_depth, dtype=np.float64),
        "vertex_id": vid,
        "is_measured": rng.random(n) < 0.5,
        "touch_id": np.ones(n, dtype=np.int32),
        "is_edge_projected": rng.random(n) < 0.1,
    }
    return csv_rows, entries


@pytest.fixture()
def session(tmp_path: Path):
    """A synthetic three-block session laid out the way the DAG resolves it."""
    rng = np.random.default_rng(20261004)
    merged_root = tmp_path / "3_merged" / SESSION
    blocks_dir = merged_root / BLOCKS_STAGE_DIR
    blocks_dir.mkdir(parents=True)
    write_forearm(merged_root / f"{SESSION}_forearm.ply")
    aggregated = merged_root / f"{SESSION}_semicontrolled_aggregated.csv"
    aggregated.write_text("placeholder\n", encoding="utf-8")

    all_rows = []
    for bid in BLOCK_IDS:
        csv_rows, entries = _block_tables(bid, rng)
        all_rows.extend(csv_rows)
        write_block_parquet(blocks_dir / block_parquet_name(bid), entries, row_group_size=97)
    preparation_dir = tmp_path / "prepared"
    preparation_dir.mkdir()
    prepared = preparation_dir / f"{SESSION}_prepared.csv"
    pd.DataFrame(all_rows).to_csv(prepared, index=False)
    return {
        "merged_root": merged_root,
        "blocks_dir": blocks_dir,
        "ply": merged_root / f"{SESSION}_forearm.ply",
        "aggregated": aggregated,
        "preparation_dir": preparation_dir,
        "prepared": prepared,
        "output_dir": tmp_path / "out",
    }


def _run_stage(session, neuron_mode: str) -> dict:
    pipe.run_single_touch_rf_mapping(
        input_items=[(session["aggregated"], session["merged_root"])],
        output_dir=session["output_dir"],
        depth_weight_alpha=ALPHA,
        force=True,
        neuron_mode=neuron_mode,
        preparation_dir=session["preparation_dir"],
        contact_depth_field={"blocks_stage_dir": BLOCKS_STAGE_DIR},
    )
    out_dir = session["output_dir"] / SESSION
    out = {"summary": json.loads((out_dir / "single_touch_rf_summary.json").read_text())}
    for metric in ("mean", "max"):
        with np.load(out_dir / f"single_touch_rf_maps_{metric}.npz", allow_pickle=True) as d:
            out[metric] = {k: d[k].item() if d[k].dtype == object else d[k][()]
                           for k in d.files}
    return out


def _old_path(session, neuron_mode: str) -> dict:
    """What the stage computed before streaming: whole-session PlaybackData."""
    playback = load_playback_data(
        session["prepared"], session["ply"],
        depth_blocks_dir=session["blocks_dir"], session_id=SESSION,
    )
    n_vertices = len(playback.session_data.forearm_vertices)
    ref = {k: {} for k in ("touch_id_map", "mean", "max", "rf_weight_sum", "rf_n_eff",
                           "rf_n_penetrating_frames")}
    no_pen = nan_val = touches_no_pen = 0
    tid = 0
    for bid in playback.block_order_ids:
        for trial in playback.trial_ids_by_block[bid]:
            for touch in playback.touches_by_block_trial[(bid, trial)]:
                ref["touch_id_map"][(touch.block_order_id, touch.trial_id,
                                     touch.single_touch_id)] = tid
                maps = _compute_touch_rf(touch, n_vertices, neuron_mode, ALPHA)
                ref["mean"][tid] = maps.mean_pairs
                ref["max"][tid] = maps.max_pairs
                ref["rf_weight_sum"][tid] = maps.weight_sum_pairs
                ref["rf_n_eff"][tid] = maps.n_eff_pairs
                ref["rf_n_penetrating_frames"][tid] = maps.n_penetrating_frames_pairs
                no_pen += maps.n_no_estimate_no_penetrating_frame
                nan_val += maps.n_no_estimate_nan_value
                touches_no_pen += bool(maps.n_no_estimate_no_penetrating_frame)
                tid += 1
    ref["n_touches"] = tid
    ref["no_estimate"] = {"no_penetrating_frame": no_pen, "nan_neuron_value": nan_val,
                          "total": no_pen + nan_val,
                          "touches_with_no_penetrating_frame": touches_no_pen}
    ref["provenance"] = [
        {"source_block_file": pv.source_block_file, "sidecar_path": pv.sidecar_path,
         "coordinate_space": pv.coordinate_space}
        for pv in playback.depth_field_provenance
    ]
    return ref


def _assert_pairs_identical(label, got, want):
    assert sorted(got) == sorted(want), f"{label}: touch ids differ"
    for t in want:
        g, w = got[t], want[t]
        assert [i for i, _ in g] == [i for i, _ in w], f"{label} touch {t}: vertices differ"
        assert all(type(i) is int for i, _ in g), f"{label} touch {t}: non-int index"
        gv = np.array([v for _, v in g], dtype=np.float64)
        wv = np.array([v for _, v in w], dtype=np.float64)
        # Bitwise: same float64 bit patterns (NaN-safe, -0.0 distinguished).
        assert np.array_equal(gv.view(np.int64), wv.view(np.int64)), (
            f"{label} touch {t}: values differ"
        )


class TestStreamingEqualsWholeSessionPath:
    @pytest.mark.parametrize("neuron_mode", ["iff", "spike"])
    def test_saved_maps_and_summary_are_identical(self, session, neuron_mode):
        new = _run_stage(session, neuron_mode)
        # The stage itself writes no playback cache.
        assert not _playback_cache_path(session["prepared"]).exists()
        old = _old_path(session, neuron_mode)

        # Non-vacuity: several blocks, many touches, real exclusions.
        assert old["n_touches"] >= 3 * len(BLOCK_IDS)
        assert old["no_estimate"]["no_penetrating_frame"] > 0
        assert any(old["mean"][t] for t in old["mean"])

        for metric in ("mean", "max"):
            assert new[metric]["touch_id_map"] == old["touch_id_map"]
            _assert_pairs_identical(metric, new[metric]["rf_data"], old[metric])
            for key in ("rf_weight_sum", "rf_n_eff", "rf_n_penetrating_frames"):
                _assert_pairs_identical(f"{metric}/{key}", new[metric][key], old[key])
        summary = new["summary"]
        assert summary["n_touches"] == old["n_touches"]
        assert summary["no_estimate_vertices"] == old["no_estimate"]
        assert summary["contact_depth_field"]["blocks"] == old["provenance"]
        assert summary["n_vertices"] == N_FOREARM_VERTICES

    def test_streamed_touches_carry_the_same_ids_and_depths(self, session):
        old = load_playback_data(session["prepared"], session["ply"],
                                 depth_blocks_dir=session["blocks_dir"], session_id=SESSION)
        old_touches = [t for bid in old.block_order_ids
                       for tid in old.trial_ids_by_block[bid]
                       for t in old.touches_by_block_trial[(bid, tid)]]
        stream = open_playback_stream(session["prepared"], session["ply"],
                                      depth_blocks_dir=session["blocks_dir"])
        new_touches = [t for b in stream.iter_blocks(with_geometry=False) for t in b.touches]
        assert len(new_touches) == len(old_touches)
        for a, b in zip(new_touches, old_touches):
            assert (a.block_order_id, a.trial_id, a.single_touch_id, a.gesture_type) == (
                b.block_order_id, b.trial_id, b.single_touch_id, b.gesture_type)
            assert a.frame_contact_pts is None and a.frame_is_measured is None
            np.testing.assert_array_equal(a.frame_iff, b.frame_iff)
            np.testing.assert_array_equal(a.frame_spikes, b.frame_spikes)
            assert len(a.frame_vertex_indices) == len(b.frame_vertex_indices)
            for va, vb, da, db in zip(a.frame_vertex_indices, b.frame_vertex_indices,
                                      a.frame_depths, b.frame_depths):
                assert va.dtype == np.int32 and vb.dtype == np.int64
                np.testing.assert_array_equal(va.astype(np.int64), vb)
                assert da.dtype == db.dtype == np.float64
                assert np.array_equal(da.view(np.int64), db.view(np.int64))


class TestOneBlockAliveAtATime:
    def test_previous_block_is_released_before_the_next_is_read(self, session, monkeypatch):
        """Every array of block k is unreferenced when block k+1's parquet is read."""
        live: list[weakref.ref] = []
        reads: list[str] = []
        real_load = tpd.load_block_contacts
        real_events = tpd._touch_events_of_block

        def load_spy(*args, **kwargs):
            alive = sum(r() is not None for r in live)
            assert alive == 0, (
                f"{alive} array(s) of a previous block still referenced while "
                f"reading block {args[2]!r}"
            )
            reads.append(args[2])
            contacts = real_load(*args, **kwargs)
            live.extend(weakref.ref(a) for a in (contacts.rows, contacts.vertex_id,
                                                  contacts.signed_depth_mm))
            return contacts

        def events_spy(*args, **kwargs):
            events = real_events(*args, **kwargs)
            for ev in events:
                live.extend(weakref.ref(a) for a in ev.frame_vertex_indices)
                live.extend(weakref.ref(a) for a in ev.frame_depths)
            return events

        monkeypatch.setattr(tpd, "load_block_contacts", load_spy)
        monkeypatch.setattr(tpd, "_touch_events_of_block", events_spy)
        _run_stage(session, "iff")
        assert reads == list(BLOCK_IDS)
        assert live and all(r() is None for r in live)


class TestBlocksAreRefusedWhenAmbiguous:
    def test_a_block_id_carried_by_two_files_raises(self, session):
        df = pd.read_csv(session["prepared"], dtype={"block_order_id": str})
        mask = (df["block_order_id"] == "09") & (df["trial_id"] == 2)
        df.loc[mask, "source_block_file"] = block_csv_name("09").replace(
            "merged_data", "merged_data_rerun")
        df.to_csv(session["prepared"], index=False)
        stream = open_playback_stream(session["prepared"], session["ply"],
                                      depth_blocks_dir=session["blocks_dir"])
        with pytest.raises(ValueError, match="several 'source_block_file'"):
            list(stream.iter_blocks(with_geometry=False))

    def test_a_touch_spanning_two_blocks_raises(self, session):
        df = pd.read_csv(session["prepared"], dtype={"block_order_id": str})
        first = df.index[(df["block_order_id"] == "09") & (df["single_touch_id"] > 0)][0]
        df.loc[first, "source_block_file"] = block_csv_name("10")
        df.to_csv(session["prepared"], index=False)
        with pytest.raises(ValueError, match="spans several"):
            open_playback_stream(session["prepared"], session["ply"],
                                 depth_blocks_dir=session["blocks_dir"])


class TestCacheWriteFailsLoudly:
    def test_write_error_propagates_and_leaves_no_file(self, session, monkeypatch):
        # the cache is written array by array into a zip archive (np.lib.format.write_array per member)
        def failing_write_array(fp, array, *args, **kwargs):
            fp.write(b"partial")
            raise MemoryError("synthetic")

        monkeypatch.setattr(tpd.np.lib.format, "write_array", failing_write_array)
        with pytest.raises(MemoryError, match="synthetic"):
            load_playback_data(session["prepared"], session["ply"],
                               depth_blocks_dir=session["blocks_dir"], session_id=SESSION)
        cache = _playback_cache_path(session["prepared"])
        assert not cache.exists()
        assert not cache.with_name(cache.name + ".tmp").exists()

    def test_successful_write_round_trips(self, session):
        cold = load_playback_data(session["prepared"], session["ply"],
                                  depth_blocks_dir=session["blocks_dir"], session_id=SESSION)
        cache = _playback_cache_path(session["prepared"])
        assert cache.exists() and not cache.with_name(cache.name + ".tmp").exists()
        warm = tpd._load_playback_cache(session["prepared"], session["ply"],
                                        session["blocks_dir"])
        assert warm is not None
        assert warm.block_order_ids == cold.block_order_ids == list(BLOCK_IDS)
