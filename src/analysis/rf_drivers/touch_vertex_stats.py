"""Per-touch, per-vertex statistics recomputed from the frames, and their parity gate.

The RF value on disk is one particular statistic of the instantaneous firing
frequency (IFF). To see how much a map descriptor owes to that choice, four
statistics are computed here for every touch and vertex over the same frames,
those in which the vertex was pressed in (penetration ``p > 0``), ``n`` of them:

====  =================================  ==========================================
``W``  ``sum(w x IFF) / n``               the settled estimator (depth-weighted)
``X``  ``max(IFF)``                       the per-vertex maximum
``U``  ``sum(IFF) / n``                   the plain mean IFF
``S``  ``1000 x sum(spike) / n``          spikes per second of contact
====  =================================  ==========================================

and ``C = sum(w) / n``, the contact-exposure value. ``w`` is the frame's depth
weight ``(p / deepest p of the frame) ** alpha``. A vertex listed twice in one
frame counts once, with its deepest entry; an entry on or above the skin
(``p <= 0``) is in no sum. This repeats the pipeline's reduction
(``touch_frame_penetrating_contacts``) in vectorised form.

Nothing is changed in the settled estimator: ``W`` and ``X`` are recomputed
only to be compared with the stored values (:func:`compare_with_stored`). The
gate passes when the recomputation keeps exactly the stored (touch, vertex)
entries and reproduces their mean, maximum, frame count and weight sum. Only
then do ``U`` and ``S`` mean anything, because they are read off the same
frames by the same code.

A vertex whose weighted sum is NaN (the unit was not held on one of its frames)
has no estimate in the stored file; it has none here either, for any statistic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy import ndarray

from analysis.rf_drivers.io.frames import TouchFrames
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps

logger = logging.getLogger(__name__)

STATISTICS: tuple[str, ...] = ("W", "X", "U", "S")
SAMPLING_RATE_HZ = 1000.0


@dataclass(frozen=True)
class TouchVertexStats:
    """Statistics per (touch, vertex) with an estimate, compressed-row by touch of the frame table."""

    session_id: str
    touch_keys: ndarray             # (T, 3) as in the frame table
    indptr: ndarray                 # (T + 1,)
    vertex_ids: ndarray             # (nnz,) ascending within a touch
    n_penetrating_frames: ndarray   # (nnz,) int64
    weight_sum: ndarray             # (nnz,)
    values: dict                    # code -> (nnz,) float64 for W, X, U, S
    n_no_estimate_nan: int          # pressed-in (touch, vertex) pairs dropped for a NaN frequency


def compute_touch_vertex_stats(
    frames: TouchFrames, depth_weight_alpha: float, *, max_entries_per_chunk: int,
) -> TouchVertexStats:
    """The four statistics and the contact-exposure sums of every touch and pressed-in vertex.

    Touches are processed in runs holding at most ``max_entries_per_chunk``
    contact entries (a single touch larger than that forms its own run), which
    bounds the memory and changes no result: no sum crosses a touch.
    ``depth_weight_alpha`` is checked by :func:`pressed_pairs`.

    Raises when a frame lists contact entries none of which is pressed in: the
    pipeline refuses such a frame, and a table holding one is not the table the
    stored values came from.
    """
    parts = [_chunk_stats(run.frames, depth_weight_alpha)
             for run in touch_runs(frames, max_entries_per_chunk=max_entries_per_chunk)]
    sizes = np.concatenate([np.diff(part.indptr) for part in parts])
    return TouchVertexStats(
        session_id=frames.session_id, touch_keys=frames.touch_keys,
        indptr=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        vertex_ids=np.concatenate([part.vertex_ids for part in parts]),
        n_penetrating_frames=np.concatenate([part.n_penetrating_frames for part in parts]),
        weight_sum=np.concatenate([part.weight_sum for part in parts]),
        values={code: np.concatenate([part.values[code] for part in parts]) for code in STATISTICS},
        n_no_estimate_nan=int(sum(part.n_no_estimate_nan for part in parts)))


@dataclass(frozen=True)
class TouchRun:
    """Consecutive touches of a frame table, cut out to be processed at once."""

    touch_start: int                # first touch of the run in the whole table
    frame_start: int                # first frame of the run in the whole table
    frames: TouchFrames             # the run as a frame table of its own


def touch_runs(frames: TouchFrames, *, max_entries_per_chunk: int) -> list[TouchRun]:
    """Cut a frame table into runs of touches holding at most ``max_entries_per_chunk`` contact entries."""
    if max_entries_per_chunk < 1:
        raise ValueError(f"max_entries_per_chunk must be >= 1, got {max_entries_per_chunk}.")
    frame_offsets, entry_offsets = frames.frame_offsets, frames.entry_offsets
    entries_before_touch = entry_offsets[frame_offsets]
    runs = []
    start = 0
    while start < frames.n_touches:
        stop = int(np.searchsorted(entries_before_touch, entries_before_touch[start] + max_entries_per_chunk,
                                   side="right")) - 1
        stop = min(max(stop, start + 1), frames.n_touches)
        f0, f1 = int(frame_offsets[start]), int(frame_offsets[stop])
        e0, e1 = int(entry_offsets[f0]), int(entry_offsets[f1])
        runs.append(TouchRun(start, f0, TouchFrames(
            frames.session_id, frames.n_vertices, frames.touch_keys[start:stop], frames.frame_counts[start:stop],
            frames.frame_iff_hz[f0:f1], frames.frame_spikes[f0:f1], frames.entry_counts[f0:f1],
            frames.entry_vertex[e0:e1], frames.entry_signed_depth_mm[e0:e1])))
        start = stop
    return runs


def pressed_pairs(frames: TouchFrames, depth_weight_alpha: float) -> tuple[ndarray, ndarray, ndarray]:
    """``(frame, vertex, weight)`` of every pressed-in (frame, vertex) pair, one per pair.

    The pipeline's reduction of a frame: a vertex listed twice keeps its
    deepest entry, entries on or above the skin are dropped, and the weight is
    ``(p / deepest p of the frame) ** alpha``. Raises on a frame that lists
    entries none of which is pressed in.
    """
    if not (np.isfinite(depth_weight_alpha) and depth_weight_alpha >= 0):
        raise ValueError(f"depth_weight_alpha must be finite and >= 0, got {depth_weight_alpha}.")
    n_frames, n_vertices = frames.n_frames, frames.n_vertices
    frame_of_entry = np.repeat(np.arange(n_frames, dtype=np.int64), frames.entry_counts)
    penetration = -frames.entry_signed_depth_mm

    # One entry per (frame, vertex): the deepest.
    key = frame_of_entry * n_vertices + frames.entry_vertex
    order = np.lexsort((-penetration, key))
    key_sorted = key[order]
    first = np.ones(len(key_sorted), dtype=bool)
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    keep = order[first]
    frame, vertex, depth = frame_of_entry[keep], frames.entry_vertex[keep], np.maximum(penetration[keep], 0.0)

    deepest = np.zeros(n_frames)
    np.maximum.at(deepest, frame, depth)
    listed = np.zeros(n_frames, dtype=bool)
    listed[frame] = True
    grazing_only = listed & ~(deepest > 0)
    if grazing_only.any():
        raise ValueError(
            f"{frames.session_id}: {int(grazing_only.sum())} frame(s) list contact entries none of which is "
            f"pressed in (first: frame {int(np.flatnonzero(grazing_only)[0])}).")
    pressed = depth > 0
    frame, vertex, depth = frame[pressed], vertex[pressed], depth[pressed]
    return frame, vertex, (depth / deepest[frame]) ** depth_weight_alpha


def _chunk_stats(frames: TouchFrames, depth_weight_alpha: float) -> TouchVertexStats:
    """:func:`compute_touch_vertex_stats` for a run of touches held in memory at once."""
    n_touches, n_vertices = frames.n_touches, frames.n_vertices
    touch_of_frame = np.repeat(np.arange(n_touches, dtype=np.int64), frames.frame_counts)
    frame, vertex, weight = pressed_pairs(frames, depth_weight_alpha)
    iff = frames.frame_iff_hz[frame]
    spike = frames.frame_spikes[frame].astype(np.float64)

    # Group by (touch, vertex); frames stay in time order inside a group (stable sort).
    group_key = touch_of_frame[frame] * n_vertices + vertex
    order = np.argsort(group_key, kind="stable")
    group_key = group_key[order]
    starts = np.flatnonzero(np.concatenate([[True], group_key[1:] != group_key[:-1]])) if len(group_key) else (
        np.empty(0, dtype=np.int64))
    weight, iff, spike = weight[order], iff[order], spike[order]

    def total(values: ndarray) -> ndarray:
        return np.add.reduceat(values, starts) if len(starts) else np.empty(0)

    n_pen = np.diff(np.concatenate([starts, [len(group_key)]])).astype(np.int64)
    weighted_sum = total(weight * iff)
    estimated = ~np.isnan(weighted_sum)
    touch = (group_key[starts] // n_vertices)[estimated]
    values = {
        "W": (weighted_sum / n_pen)[estimated],
        "X": (np.maximum.reduceat(iff, starts) if len(starts) else np.empty(0))[estimated],
        "U": (total(iff) / n_pen)[estimated],
        "S": (SAMPLING_RATE_HZ * total(spike) / n_pen)[estimated],
    }
    return TouchVertexStats(
        session_id=frames.session_id, touch_keys=frames.touch_keys,
        indptr=np.concatenate([[0], np.cumsum(np.bincount(touch, minlength=n_touches))]).astype(np.int64),
        vertex_ids=(group_key[starts] % n_vertices)[estimated], n_penetrating_frames=n_pen[estimated],
        weight_sum=total(weight)[estimated], values=values, n_no_estimate_nan=int(np.sum(~estimated)))


@dataclass(frozen=True)
class StatsParity:
    """Outcome of the gate for one session: recomputed against stored per-touch values."""

    session_id: str
    n_touches: int
    n_entries_stored: int
    n_entries_recomputed: int
    n_entries_only_stored: int
    n_entries_only_recomputed: int
    max_abs_difference_mean_hz: float       # W against the stored 'mean' file, common entries
    max_abs_difference_max_hz: float        # X against the stored 'max' file
    max_abs_difference_weight_sum: float
    n_frame_count_mismatches: int
    tolerance_hz: float

    @property
    def passed(self) -> bool:
        return (self.n_entries_only_stored == 0 and self.n_entries_only_recomputed == 0
                and self.n_frame_count_mismatches == 0
                and self.max_abs_difference_mean_hz <= self.tolerance_hz
                and self.max_abs_difference_max_hz <= self.tolerance_hz
                and self.max_abs_difference_weight_sum <= self.tolerance_hz)


def _entry_keys(touch_row: ndarray, vertex_ids: ndarray, n_vertices: int) -> ndarray:
    return touch_row * n_vertices + vertex_ids


def align_to_stored(stats: TouchVertexStats, stored: SingleTouchMaps) -> tuple[ndarray, ndarray, ndarray]:
    """``(keys of the stored entries, keys of the recomputed entries, stored row of each recomputed touch)``.

    A key is ``stored touch row x n_vertices + vertex id``. Raises unless the
    two files hold the same touches.
    """
    row_of_key = {tuple(key): row for row, key in enumerate(stored.touch_keys.tolist())}
    mine = [tuple(key) for key in stats.touch_keys.tolist()]
    if set(mine) != set(row_of_key) or len(mine) != len(row_of_key):
        raise ValueError(f"{stats.session_id}: the frame table and the per-touch file do not hold the same touches.")
    stored_row = np.array([row_of_key[key] for key in mine], dtype=np.int64)
    touch_of_entry = np.repeat(np.arange(len(mine), dtype=np.int64), np.diff(stats.indptr))
    return (_entry_keys(stored.touch_index_of_entry, stored.vertex_ids, stored.n_vertices),
            _entry_keys(stored_row[touch_of_entry], stats.vertex_ids, stored.n_vertices), stored_row)


def compare_with_stored(
    stats: TouchVertexStats, stored_mean: SingleTouchMaps, stored_max: SingleTouchMaps, *, tolerance_hz: float,
) -> StatsParity:
    """Measure how far the recomputation is from the stored 'mean' and 'max' files."""
    if stored_mean.iff_metric != "mean" or stored_max.iff_metric != "max":
        raise ValueError("compare_with_stored needs the 'mean' file and the 'max' file, in that order.")
    if not (np.array_equal(stored_mean.indptr, stored_max.indptr)
            and np.array_equal(stored_mean.vertex_ids, stored_max.vertex_ids)
            and np.array_equal(stored_mean.touch_keys, stored_max.touch_keys)):
        raise ValueError(f"{stats.session_id}: the stored 'mean' and 'max' files do not list the same entries.")
    stored_keys, my_keys, _ = align_to_stored(stats, stored_mean)
    if len(np.unique(stored_keys)) != len(stored_keys) or len(np.unique(my_keys)) != len(my_keys):
        raise AssertionError("A (touch, vertex) entry is listed twice.")
    common, in_stored, in_mine = np.intersect1d(stored_keys, my_keys, return_indices=True)

    def largest(a: ndarray, b: ndarray) -> float:
        return float(np.max(np.abs(a - b))) if len(common) else float("inf")

    return StatsParity(
        session_id=stats.session_id, n_touches=stored_mean.n_touches, n_entries_stored=len(stored_keys),
        n_entries_recomputed=len(my_keys), n_entries_only_stored=len(stored_keys) - len(common),
        n_entries_only_recomputed=len(my_keys) - len(common),
        max_abs_difference_mean_hz=largest(stats.values["W"][in_mine], stored_mean.values[in_stored]),
        max_abs_difference_max_hz=largest(stats.values["X"][in_mine], stored_max.values[in_stored]),
        max_abs_difference_weight_sum=largest(stats.weight_sum[in_mine], stored_mean.weight_sum[in_stored]),
        n_frame_count_mismatches=int(np.sum(
            stats.n_penetrating_frames[in_mine] != stored_mean.n_penetrating_frames[in_stored])),
        tolerance_hz=float(tolerance_hz))


def require_stats_parity(result: StatsParity) -> None:
    """Raise unless the recomputation reproduces the stored per-touch values."""
    if not result.passed:
        raise ValueError(
            f"{result.session_id}: the frame-level recomputation does not reproduce the stored per-touch values "
            f"({result.n_entries_only_stored} entries only stored, {result.n_entries_only_recomputed} only "
            f"recomputed, {result.n_frame_count_mismatches} frame-count mismatches, largest difference "
            f"{result.max_abs_difference_mean_hz:.3e} Hz on the mean, {result.max_abs_difference_max_hz:.3e} Hz "
            f"on the maximum, {result.max_abs_difference_weight_sum:.3e} on the weight sum; tolerance "
            f"{result.tolerance_hz:.1e}). No alternative statistic is produced for this session.")


def statistics_on_stored_entries(stats: TouchVertexStats, stored: SingleTouchMaps) -> dict:
    """``{code: (nnz,) values in the entry order of the stored file}`` for the four statistics.

    Raises unless the recomputation holds exactly the stored entries (the gate
    must have passed).
    """
    stored_keys, my_keys, _ = align_to_stored(stats, stored)
    if len(stored_keys) != len(my_keys):
        raise ValueError(f"{stats.session_id}: {len(my_keys)} recomputed entries, {len(stored_keys)} stored.")
    order_stored, order_mine = np.argsort(stored_keys, kind="stable"), np.argsort(my_keys, kind="stable")
    if not np.array_equal(stored_keys[order_stored], my_keys[order_mine]):
        raise ValueError(f"{stats.session_id}: the recomputed entries are not the stored entries.")
    position = np.empty(len(stored_keys), dtype=np.int64)
    position[order_stored] = order_mine
    return {code: stats.values[code][position] for code in STATISTICS}


def spike_iff_consistency(frames: TouchFrames, sampling_rate_hz: float) -> dict:
    """How far the spike train and the instantaneous-frequency trace of the frames agree.

    The stored maps are gated on the frequency trace only; the spike-count
    rate ``S`` reads the spike train, which no stored map checks. In the
    recordings the frequency between two spikes is ``1 / interval`` of **those
    two** spikes (times at their original resolution): it is written from the
    frame after the first spike up to the frame of the second, so it does not
    trail the firing.
    Two properties follow, both counted inside touches (a touch boundary is a
    jump in time):

    * the frequency changes only at the frame after a spike frame
      (``share_changes_after_spike``);
    * at a spike that follows another spike of the same touch by ``d``
      frames, the frequency lies between ``rate / (d + 1)`` and
      ``rate / (d - 1)`` (any value for ``d = 1`` above ``rate / 2``): the
      interval in frames is known to one frame (``share_intervals_consistent``).

    Returns the counts and the two shares (``None`` when there is nothing to
    count). Raises on a sampling rate that is not positive.
    """
    if not (np.isfinite(sampling_rate_hz) and sampling_rate_hz > 0):
        raise ValueError(f"sampling_rate_hz must be finite and > 0, got {sampling_rate_hz}.")
    iff, spikes = frames.frame_iff_hz, frames.frame_spikes
    touch = np.repeat(np.arange(frames.n_touches, dtype=np.int64), frames.frame_counts)
    same_touch = touch[1:] == touch[:-1]
    with np.errstate(invalid="ignore"):
        changed = same_touch & (iff[1:] != iff[:-1]) & ~(np.isnan(iff[1:]) & np.isnan(iff[:-1]))
    n_changes = int(changed.sum())
    n_after_spike = int(np.sum(changed & spikes[:-1]))          # change at frame k, spike at frame k - 1
    at = np.flatnonzero(spikes)
    usable = touch[at[1:]] == touch[at[:-1]] if len(at) > 1 else np.zeros(0, dtype=bool)
    later, interval = at[1:][usable], (at[1:] - at[:-1])[usable].astype(np.float64)
    value = iff[later] if len(later) else np.empty(0)
    low = sampling_rate_hz / (interval + 1.0)
    high = np.where(interval > 1, sampling_rate_hz / np.maximum(interval - 1.0, 1.0), np.inf)
    with np.errstate(invalid="ignore"):
        consistent = int(np.sum((value >= low * (1 - 1e-9)) & (value <= high * (1 + 1e-9))))
    return {
        "n_spikes": int(len(at)), "n_frequency_changes": n_changes,
        "n_frequency_changes_after_spike": n_after_spike,
        "share_changes_after_spike": (n_after_spike / n_changes) if n_changes else None,
        "n_spike_intervals": int(len(later)), "n_spike_intervals_consistent": consistent,
        "share_intervals_consistent": (consistent / len(later)) if len(later) else None,
    }
