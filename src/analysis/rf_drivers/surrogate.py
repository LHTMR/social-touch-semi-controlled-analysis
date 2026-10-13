"""A noise null for the neural-against-contact comparison: circularly shifted firing.

A neural descriptor that departs from the contact-exposure one is necessary for
spatial tuning and not sufficient: a neuron with no tuning and noisy firing
gives a neural map whose maximum is a noise maximum, and the part of the map
holding it is a fraction of the contact region. The reference built here says
how far a descriptor moves **when the firing keeps its statistics and loses its
link to where the skin was touched**.

Surrogate
---------
The contact trajectories are kept as they are. Inside each block, the frames of
the shift domain are laid end to end in recording order (touches ordered by
block, trial and touch id) and the neural trace on them is rotated by a random
offset of at least ``min_shift_frames`` and at most the domain length minus
that: frame ``i`` of the domain receives the instantaneous frequency of frame
``i + offset`` (modulo the length). The instantaneous frequency is a function
of the spike train alone, so rotating it is rotating the spikes; every
inter-spike interval of the block is kept, except the one cut at the seam.

Three shift domains:

* ``contact_frames``: only the frames in which something is pressed in. The
  firing stays inside contact and loses only its position.
* ``all_frames``: every frame of the block's touches. The firing also loses its
  locking to the contact itself, so a surrogate map mixes contact and
  between-contact rates.

* ``touch_contact_frames``: the contact frames of **each touch** are rotated on
  their own, by an offset drawn anew for every touch between 1 and the length
  minus 1 (``min_shift_frames`` does not apply; a touch with fewer than 3
  contact frames is left as it is and counted). Each touch keeps its own
  firing; only when, along its path, it fired is lost.

Why the third exists: touches are delivered as near-identical repeats (strokes
back and forth over the same strip). A rotation of the whole block moves every
burst by the same time, hence by the same distance along every stroke: the hot
spot is displaced, not dissolved, and the block-level surrogates look like the
observed map. Measured on synthetic sessions, the block-level domains keep the
false-positive rate at or below nominal but detect a tuned field in 0 to 3 % of
sessions on the size descriptors; see the calibration table shipped with the
results.

A block whose domain is shorter than ``2 x min_shift_frames + 1`` has no
admissible offset: :func:`shift_offsets` raises, and
:func:`shifted_traces` reports such blocks so that the cells holding them carry
a status instead of a number.

Each surrogate trace goes through the settled estimator unchanged
(``sum(w x IFF) / pressed-in frames`` per touch and vertex), the same support,
smoothing and descriptors as the observed map, and is compared with the same
contact-exposure map. The estimator is applied by the same weights as the
stored values: with a zero shift it must reproduce the stored per-touch file
(:func:`surrogate_entry_values` raises otherwise).

Per descriptor: the observed value, the surrogate median and percentile band,
and the two-sided rank p ``(1 + #{|s - median| >= |observed - median|}) /
(n + 1)``. This is one neuron against its own noise; nothing is pooled.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy import ndarray
import dataclasses

from scipy.sparse import csr_matrix

from analysis.rf_drivers.describe import Cell, cell_maps
from analysis.rf_drivers.descriptors import DescriptorSettings
from analysis.rf_drivers.io.frames import TouchFrames
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps
from analysis.rf_drivers.maps import (
    DescriptiveMap, MapSettings, MeshGeometry, describe_descriptive_map, pair_rows, smoothing_operator,
)
from analysis.rf_drivers.touch_vertex_stats import pressed_pairs, touch_runs

logger = logging.getLogger(__name__)

SHIFT_DOMAINS: tuple[str, ...] = ("contact_frames", "all_frames", "touch_contact_frames")
#: The domain rotated touch by touch instead of block by block.
TOUCH_DOMAIN = "touch_contact_frames"
#: (descriptor, field of the pair row) whose observed value is placed in the surrogate distribution.
SURROGATE_QUANTITIES: tuple[tuple[str, str], ...] = (
    ("area_0.5", "neural_value"), ("area_0.5", "log_ratio"), ("area_eff", "neural_value"),
    ("area_eff", "log_ratio"), ("sigma_major", "neural_value"), ("sigma_major", "log_ratio"),
    ("sigma_minor", "neural_value"), ("sigma_minor", "log_ratio"), ("sigma_along", "neural_value"),
    ("sigma_along", "log_ratio"), ("sigma_across", "neural_value"), ("sigma_across", "log_ratio"),
    ("centroid_neural_to_contact_mm", "difference"), ("peak_hz", "neural_value"),
)


class SurrogateStatus(str, Enum):
    """Whether a cell has a surrogate reference."""

    OK = "ok"
    BLOCK_TOO_SHORT = "a_block_of_the_cell_is_too_short_for_the_minimum_shift"
    CELL_NOT_DESCRIBED = "cell_not_described"
    MISSING_FREQUENCY = "neural_trace_has_frames_without_a_frequency"


@dataclass(frozen=True)
class ShiftedTraces:
    """Surrogate neural traces of a session."""

    iff_hz: ndarray                 # (F, K) float32; column k is surrogate k. Frames of a too-short block are NaN
    short_blocks: tuple[int, ...]   # block ids without an admissible offset
    n_touches_left_unshifted: int   # touch domain only: touches with fewer than 3 contact frames
    domain_frames: dict             # block id -> number of frames of its shift domain


def block_domains(frames: TouchFrames, domain: str) -> dict[int, ndarray]:
    """``{block id: frame indices of its shift domain, in recording order}``."""
    if domain not in SHIFT_DOMAINS:
        raise ValueError(f"shift domain must be one of {SHIFT_DOMAINS}, got {domain!r}.")
    offsets = frames.frame_offsets
    order = np.lexsort((frames.touch_keys[:, 2], frames.touch_keys[:, 1], frames.touch_keys[:, 0]))
    in_contact = np.ones(frames.n_frames, dtype=bool)
    if domain != "all_frames":
        frame_of_entry = np.repeat(np.arange(frames.n_frames, dtype=np.int64), frames.entry_counts)
        in_contact = np.zeros(frames.n_frames, dtype=bool)
        in_contact[frame_of_entry[frames.entry_signed_depth_mm < 0]] = True
    out: dict[int, list] = {}
    for touch in order.tolist():
        indices = np.arange(offsets[touch], offsets[touch + 1], dtype=np.int64)
        out.setdefault(int(frames.touch_keys[touch, 0]), []).append(indices[in_contact[indices]])
    return {block: np.concatenate(parts) for block, parts in out.items()}


def shift_offsets(domain_length: int, min_shift_frames: int, n_surrogates: int, rng: np.random.Generator) -> ndarray:
    """``n_surrogates`` offsets in ``[min_shift_frames, domain_length - min_shift_frames]``.

    Raises when the domain is too short to hold one: a rotation by less than
    the minimum would leave the firing close to where it was.
    """
    if min_shift_frames < 1 or n_surrogates < 1:
        raise ValueError(f"min_shift_frames and n_surrogates must be >= 1, got {min_shift_frames}, {n_surrogates}.")
    if domain_length < 2 * min_shift_frames + 1:
        raise ValueError(
            f"A shift domain of {domain_length} frames admits no offset of at least {min_shift_frames} frames "
            f"from either end (it needs {2 * min_shift_frames + 1}).")
    return rng.integers(min_shift_frames, domain_length - min_shift_frames + 1, size=n_surrogates)


def shifted_traces(
    frames: TouchFrames, *, domain: str, min_shift_frames: int, n_surrogates: int, rng: np.random.Generator,
) -> ShiftedTraces:
    """Surrogate traces: the neural trace rotated inside the shift domain of every block.

    Frames outside the domain keep their own value (no pressed-in vertex reads
    them when the domain is ``contact_frames``). Blocks too short for the
    minimum shift are listed and their frames left NaN in every surrogate.
    Raises when the observed trace holds a frame without a frequency.
    """
    if not np.all(np.isfinite(frames.frame_iff_hz)):
        raise ValueError(
            f"{frames.session_id}: {int(np.sum(~np.isfinite(frames.frame_iff_hz)))} frame(s) have no instantaneous "
            f"frequency; a rotated trace would move the gap onto other touches.")
    traces = np.repeat(frames.frame_iff_hz.astype(np.float32)[:, None], n_surrogates, axis=1)
    short, lengths = [], {}
    if domain == TOUCH_DOMAIN:
        lengths = {block: len(indices) for block, indices in block_domains(frames, domain).items()}
        frame_of_entry = np.repeat(np.arange(frames.n_frames, dtype=np.int64), frames.entry_counts)
        in_contact = np.zeros(frames.n_frames, dtype=bool)
        in_contact[frame_of_entry[frames.entry_signed_depth_mm < 0]] = True
        starts = frames.frame_offsets
        unshifted = 0
        for touch in range(frames.n_touches):
            indices = np.arange(starts[touch], starts[touch + 1], dtype=np.int64)
            indices = indices[in_contact[indices]]
            length = len(indices)
            if length == 0:
                continue
            if length < 3:
                unshifted += 1
                continue
            offsets = rng.integers(1, length, size=n_surrogates)
            source = indices[(np.arange(length)[:, None] + offsets[None, :]) % length]
            traces[indices] = frames.frame_iff_hz[source].astype(np.float32)
        return ShiftedTraces(iff_hz=traces, short_blocks=(), domain_frames=lengths,
                             n_touches_left_unshifted=unshifted)
    for block, indices in sorted(block_domains(frames, domain).items()):
        length = len(indices)
        lengths[block] = length
        if length < 2 * min_shift_frames + 1:
            short.append(block)
            continue
        offsets = shift_offsets(length, min_shift_frames, n_surrogates, rng)
        source = indices[(np.arange(length)[:, None] + offsets[None, :]) % length]
        traces[indices] = frames.frame_iff_hz[source].astype(np.float32)
    if short:
        every = block_domains(frames, "all_frames")
        for block in short:
            traces[every[block]] = np.nan
    return ShiftedTraces(iff_hz=traces, short_blocks=tuple(short), domain_frames=lengths,
                         n_touches_left_unshifted=0)


def surrogate_entry_values(
    frames: TouchFrames,
    stored: SingleTouchMaps,
    traces: ndarray,
    depth_weight_alpha: float,
    *,
    max_entries_per_chunk: int,
    zero_shift_tolerance_hz: float,
) -> ndarray:
    """``(nnz, K)`` per-touch values of every surrogate trace, in the entry order of the stored file.

    Row ``e`` is ``sum_frames(w x trace) / n_pressed_in_frames`` over the frames
    in which the vertex of entry ``e`` was pressed in during its touch. The
    same weights applied to the observed trace must give the stored values
    within ``zero_shift_tolerance_hz``; otherwise the frames are not the frames
    the stored map was computed from, and this raises.
    """
    traces = np.asarray(traces)
    if traces.ndim != 2 or traces.shape[0] != frames.n_frames:
        raise ValueError(f"traces must be ({frames.n_frames}, K), got {traces.shape}.")
    row_of_key = {tuple(key): row for row, key in enumerate(stored.touch_keys.tolist())}
    mine = [tuple(key) for key in frames.touch_keys.tolist()]
    if set(mine) != set(row_of_key) or len(mine) != len(row_of_key):
        raise ValueError(f"{frames.session_id}: the frame table and the per-touch file do not hold the same touches.")
    stored_row = np.array([row_of_key[key] for key in mine], dtype=np.int64)
    stored_keys = stored.touch_index_of_entry * stored.n_vertices + stored.vertex_ids
    by_key = np.argsort(stored_keys, kind="stable")
    sorted_keys = stored_keys[by_key]
    out = np.full((len(stored_keys), traces.shape[1]), np.nan, dtype=np.float32)
    covered = np.zeros(len(stored_keys), dtype=bool)
    largest = 0.0
    for run in touch_runs(frames, max_entries_per_chunk=max_entries_per_chunk):
        sub = run.frames
        frame, vertex, weight = pressed_pairs(sub, depth_weight_alpha)
        if len(frame) == 0:
            continue
        touch = np.repeat(np.arange(sub.n_touches, dtype=np.int64), sub.frame_counts)[frame] + run.touch_start
        keys = stored_row[touch] * stored.n_vertices + vertex
        position = np.searchsorted(sorted_keys, keys)
        position = np.minimum(position, len(sorted_keys) - 1)
        if not np.array_equal(sorted_keys[position], keys):
            raise ValueError(
                f"{frames.session_id}: {int(np.sum(sorted_keys[position] != keys))} pressed-in (frame, vertex) "
                f"pair(s) belong to no entry of the stored per-touch file.")
        entry = by_key[position]
        entries, local = np.unique(entry, return_inverse=True)
        operator = csr_matrix(
            (weight / stored.n_penetrating_frames[entry], (local, frame)), shape=(len(entries), sub.n_frames))
        observed = operator @ sub.frame_iff_hz
        largest = max(largest, float(np.max(np.abs(observed - stored.values[entries]))))
        out[entries] = operator.astype(np.float32) @ traces[run.frame_start:run.frame_start + sub.n_frames]
        covered[entries] = True
    if not covered.all():
        raise ValueError(
            f"{frames.session_id}: {int(np.sum(~covered))} stored entries have no pressed-in frame in the frame table.")
    if not largest <= zero_shift_tolerance_hz:
        raise ValueError(
            f"{frames.session_id}: with no shift the frame weights give values up to {largest:.3e} Hz away from the "
            f"stored per-touch file (tolerance {zero_shift_tolerance_hz:.1e}); no surrogate is built on them.")
    return out


def rank_summary(observed: Optional[float], surrogates: list, level: float) -> dict:
    """Observed value against its surrogate distribution.

    ``surrogates`` holds one value per surrogate in which the quantity exists.
    Returns the median, the central ``level`` band, the number of surrogates
    used, the two-sided rank p and whether the observed value lies inside the
    band. With no observed value, or fewer than 20 surrogate values, the
    numbers are ``None`` and ``n_surrogates_defined`` says why.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}.")
    values = np.asarray(surrogates, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("surrogate values must be a finite 1-D sequence.")
    out = {"observed": observed, "surrogate_median": None, "surrogate_low": None, "surrogate_high": None,
           "n_surrogates_defined": int(len(values)), "p_rank": None, "inside_band": None}
    if len(values) < 20:
        return out
    tail = 0.5 * (1.0 - level)
    median = float(np.median(values))
    low, high = (float(q) for q in np.quantile(values, [tail, 1.0 - tail]))
    out.update({"surrogate_median": median, "surrogate_low": low, "surrogate_high": high})
    if observed is None:
        return out
    as_extreme = int(np.sum(np.abs(values - median) >= abs(observed - median)))
    out.update({"p_rank": (1 + as_extreme) / (len(values) + 1), "inside_band": bool(low <= observed <= high)})
    return out


def surrogate_smoothed_maps(
    maps: SingleTouchMaps,
    surrogate_values: ndarray,
    touch_rows: ndarray,
    geometry: MeshGeometry,
    map_settings: MapSettings,
    observed: DescriptiveMap,
) -> ndarray:
    """``(support vertices, K)`` smoothed maps of every surrogate column over one set of touches.

    The same construction as :func:`~analysis.rf_drivers.maps.descriptive_map`
    (mean over the touches per raw vertex, carried to the cleaned mesh,
    smoothed on the support with exposure x area weights), with the exposure,
    the support and the smoothing operator of the observed map built once for
    all columns. ``touch_rows`` must be the distinct touches the observed map
    was built from.
    """
    touch_rows = np.asarray(touch_rows)
    if len(np.unique(touch_rows)) != len(touch_rows) or len(touch_rows) != observed.n_touches:
        raise ValueError("touch_rows must be the distinct touches of the observed map.")
    selected = np.zeros(maps.n_touches, dtype=bool)
    selected[touch_rows] = True
    used = np.flatnonzero(selected[maps.touch_index_of_entry])
    columns = np.asarray(surrogate_values)[used]
    if not np.all(np.isfinite(columns)):
        raise ValueError(f"{int(np.sum(~np.isfinite(columns)))} surrogate value(s) of the cell are not finite.")
    to_vertex = csr_matrix((np.ones(len(used), dtype=np.float32), (maps.vertex_ids[used], np.arange(len(used)))),
                           shape=(maps.n_vertices, len(used)))
    ids = np.flatnonzero(observed.support)
    exposure = observed.exposure[ids].astype(np.float64)
    if np.any(np.asarray(to_vertex.sum(axis=1)).ravel()[geometry.clean_to_raw[ids]] != exposure):
        raise AssertionError("The observed map was not built from these touches.")
    raw = (to_vertex @ columns)[geometry.clean_to_raw[ids]] / exposure[:, None]
    operator = smoothing_operator(observed.support, observed.exposure * geometry.vertex_area_mm2,
                                  geometry.points_mm, sigma_mm=map_settings.smoothing_sigma_mm,
                                  truncate=map_settings.smoothing_truncate)
    return operator @ raw


def cell_surrogate_rows(
    maps: SingleTouchMaps,
    contact_values: ndarray,
    surrogate_values: ndarray,
    short_blocks: tuple,
    cell: Cell,
    geometry: MeshGeometry,
    axis_chart: Optional[ndarray],
    map_settings: MapSettings,
    descriptor_settings: DescriptorSettings,
    *,
    level: float,
) -> tuple[SurrogateStatus, list[dict]]:
    """One row per quantity of ``SURROGATE_QUANTITIES`` for a cell, or a status without rows.

    The observed maps are those of the descriptive layer (stored per-touch
    values). Every surrogate column of surrogate_values (aligned with the
    entries of *maps*) is mapped on the same touches with the same settings
    and compared with the cell's one contact-exposure map.
    """
    surrogate_values = np.asarray(surrogate_values)
    if surrogate_values.ndim != 2 or surrogate_values.shape[0] != len(maps.values):
        raise ValueError(
            f"surrogate_values must be ({len(maps.values)}, K), got {surrogate_values.shape}.")
    if np.isin(cell.blocks, np.asarray(short_blocks, dtype=np.int64)).any():
        return SurrogateStatus.BLOCK_TOO_SHORT, []
    observed = cell_maps(maps, maps.values, contact_values, cell.touch_rows, geometry, axis_chart, map_settings,
                         descriptor_settings)
    if observed.neural_description is None:
        return SurrogateStatus.CELL_NOT_DESCRIBED, []
    observed_rows = {row["descriptor"]: row
                     for row in pair_rows(observed.neural_description, observed.contact_description)}
    collected: dict[tuple[str, str], list[float]] = {quantity: [] for quantity in SURROGATE_QUANTITIES}
    n_surrogates = surrogate_values.shape[1]
    smoothed = surrogate_smoothed_maps(maps, surrogate_values, cell.touch_rows, geometry, map_settings,
                                       observed.neural)
    support = observed.neural.support
    for k in range(n_surrogates):
        values = np.full(geometry.n_vertices, np.nan)
        values[support] = smoothed[:, k]
        neural = dataclasses.replace(observed.neural, raw=values, smoothed=values)
        description = describe_descriptive_map(neural, geometry, axis_chart, descriptor_settings)
        rows = {row["descriptor"]: row for row in pair_rows(description, observed.contact_description)}
        for name, field in SURROGATE_QUANTITIES:
            value = rows[name][field]
            if value is not None:
                collected[(name, field)].append(float(value))
    out = []
    for name, field in SURROGATE_QUANTITIES:
        value = observed_rows[name][field]
        summary = rank_summary(None if value is None else float(value), collected[(name, field)], level)
        out.append({"descriptor": name, "quantity": field, "n_surrogates": n_surrogates,
                    "observed_censor_kind": observed_rows[name]["neural_censor_kind"],
                    "difference_kind": observed_rows[name]["difference_kind"], **summary})
    return SurrogateStatus.OK, out
