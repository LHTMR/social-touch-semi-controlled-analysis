"""Two surrogate references for a neural map: within-touch stationarity, and trace exchange.

A neural descriptor that departs from the contact-exposure one is necessary for
spatial tuning and not sufficient. Two nulls are built here by re-pairing the
recorded firing with the recorded contact; the contact trajectories are never
changed, and every surrogate trace goes through the settled estimator, the same
support, smoothing and descriptors as the observed map.

**Within-touch stationarity null** (domain ``touch_contact_frames``, the primary
one). The neural trace of each touch is rotated inside that touch's contact
frames by an offset drawn anew for every touch (between 1 and the length minus
1; a touch with fewer than 3 contact frames is left as it is and counted).
What it tests is named by what it destroys: *when, within a touch, the neuron
fired*. A neuron whose firing is locked to anything that varies within a touch
(position, but also onset, depth, adaptation) departs from it. It is **not** a
test of spatial tuning: measured on synthetic neurons without any spatial
tuning whose rate follows the depth of the press, the peak is flagged in
82 % of tap cells when the contact footprint grows with depth (87 % when
the depth also differs between touches), against 4 % with a fixed-radius
footprint (:mod:`analysis.rf_drivers.null_calibration`).

**Trace-exchange null** (domain ``trace_exchange``). The contact-frame trace of
each touch is replaced by the trace of another touch of the same stratum (same
block, trial and direction label, hence same contactor and instructed speed),
read at the same normalised time in contact. Each touch keeps a real
time-in-touch firing profile; only the link to *where that particular touch
went* is broken. It addresses spatial tuning proper, and it has no power by
construction when the touches of a stratum follow the same path: exchanging
then changes nothing. :func:`stratum_path_spread` measures that per stratum.
It is not valid either when touches of a stratum differ in depth and a deeper
touch presses a wider footprint: the firing of a depth-following neuron is then
tied to its own touch without any field. Measured without spatial tuning: peak
flagged in 12 % of stroke cells, 13 % of "all" cells and 8 % of tap cells
(attainable level with the 99 surrogates of the calibration: 4 %); 6 %, 9 %
and 5 % when the touches are equally deep. Every
result row carries ``depth_following_validation`` for this reason.
Touches of a stratum with fewer than ``min_stratum_touches`` touches are left
unexchanged and counted; a cell with too large a share of them gets a status.

**Block rotations** (domains ``contact_frames``, ``all_frames``: the whole block
rotated by at least ``min_shift_frames``) are kept for reference only. They are
labelled ``not_valid_under_touch_locked_dynamics``: with an onset burst and no
spatial tuning they flag the peak in 74 % of cells (measured), and they cannot
dissolve a field under repeated touches.

One decision criterion: the equal-tailed two-sided rank p with the +1
correction, ``p = min(1, 2 min((1 + #{s <= obs}) / (n + 1), (1 + #{s >= obs}) /
(n + 1)))``. The surrogate median and central quantiles are written as a
description of the distribution; nothing is decided on them. No p is written
for a neural / contact ratio whose observed value is indeterminate.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy import ndarray
from scipy.sparse import csr_matrix

from analysis.rf_drivers.describe import Cell, CellMaps, cell_maps
from analysis.rf_drivers.descriptors import DescriptorSettings
from analysis.rf_drivers.io.frames import TouchFrames
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps
from analysis.rf_drivers.maps import (
    DescriptiveMap, MapSettings, MeshGeometry, describe_descriptive_map, pair_rows, smoothing_operator,
)
from analysis.rf_drivers.touch_vertex_stats import pressed_pairs, touch_runs

logger = logging.getLogger(__name__)

TOUCH_DOMAIN = "touch_contact_frames"
EXCHANGE_DOMAIN = "trace_exchange"
BLOCK_DOMAINS: tuple[str, ...] = ("contact_frames", "all_frames")
SHIFT_DOMAINS: tuple[str, ...] = (TOUCH_DOMAIN, EXCHANGE_DOMAIN, *BLOCK_DOMAINS)
#: What each domain is a null of, written beside every row.
NULL_VALIDITY: dict[str, str] = {
    TOUCH_DOMAIN: "within_touch_stationarity",
    EXCHANGE_DOMAIN: "trace_exchange_within_trial_and_direction",
    "contact_frames": "not_valid_under_touch_locked_dynamics",
    "all_frames": "not_valid_under_touch_locked_dynamics",
}
#: Name of each domain in the calibration table (:mod:`analysis.rf_drivers.null_calibration`).
CALIBRATION_NULL: dict[str, str] = {
    TOUCH_DOMAIN: "within_touch_stationarity",
    EXCHANGE_DOMAIN: "trace_exchange",
    "contact_frames": "block_rotation_not_calibrated",
    "all_frames": "block_rotation_not_calibrated",
}
MIN_SURROGATES_FOR_P = 20
#: (descriptor, field of the pair row) whose observed value is placed in the surrogate distribution.
SURROGATE_QUANTITIES: tuple[tuple[str, str], ...] = (
    ("area_0.5", "neural_value"), ("area_0.5", "log_ratio"), ("area_eff", "neural_value"),
    ("area_eff", "log_ratio"), ("sigma_major", "neural_value"), ("sigma_major", "log_ratio"),
    ("sigma_minor", "neural_value"), ("sigma_minor", "log_ratio"), ("sigma_along", "neural_value"),
    ("sigma_along", "log_ratio"), ("sigma_across", "neural_value"), ("sigma_across", "log_ratio"),
    ("centroid_neural_to_contact_mm", "difference"), ("peak_hz", "neural_value"),
)


class SurrogateStatus(str, Enum):
    """Whether a cell has a surrogate reference under a domain."""

    OK = "ok"
    BLOCK_TOO_SHORT = "a_block_of_the_cell_is_too_short_for_the_minimum_shift"
    STRATUM_TOO_SMALL = "too_many_touches_in_strata_too_small_to_exchange"
    CELL_NOT_DESCRIBED = "cell_not_described"
    MISSING_FREQUENCY = "neural_trace_has_frames_without_a_frequency"


class PStatus(str, Enum):
    """Whether a rank p is written for a quantity."""

    OK = "ok"
    NO_OBSERVED_VALUE = "no_observed_value"
    OBSERVED_INDETERMINATE = "observed_ratio_indeterminate_no_p"
    TOO_FEW_SURROGATES = "fewer_than_20_surrogates_define_the_quantity"


@dataclass(frozen=True)
class ShiftedTraces:
    """Surrogate neural traces of a session under one domain."""

    iff_hz: ndarray                 # (F, K) float32; frames of a too-short block are NaN
    short_blocks: tuple[int, ...]   # block domains: blocks without an admissible offset
    domain_frames: dict             # block id -> frames of its contact (or whole) domain
    touches_left_unchanged: ndarray  # (T,) bool: touches whose trace no surrogate changes


def contact_frame_mask(frames: TouchFrames) -> ndarray:
    """(F,) bool: frames in which at least one vertex is pressed in."""
    frame_of_entry = np.repeat(np.arange(frames.n_frames, dtype=np.int64), frames.entry_counts)
    mask = np.zeros(frames.n_frames, dtype=bool)
    mask[frame_of_entry[frames.entry_signed_depth_mm < 0]] = True
    return mask


def touch_contact_frames(frames: TouchFrames) -> list[ndarray]:
    """Contact-frame indices of every touch, in time order."""
    mask, offsets = contact_frame_mask(frames), frames.frame_offsets
    out = []
    for touch in range(frames.n_touches):
        indices = np.arange(offsets[touch], offsets[touch + 1], dtype=np.int64)
        out.append(indices[mask[indices]])
    return out


def block_domains(frames: TouchFrames, domain: str) -> dict[int, ndarray]:
    """``{block id: frame indices of its domain, in recording order}`` (contact frames unless ``all_frames``)."""
    if domain not in SHIFT_DOMAINS:
        raise ValueError(f"shift domain must be one of {SHIFT_DOMAINS}, got {domain!r}.")
    offsets = frames.frame_offsets
    order = np.lexsort((frames.touch_keys[:, 2], frames.touch_keys[:, 1], frames.touch_keys[:, 0]))
    keep = np.ones(frames.n_frames, dtype=bool) if domain == "all_frames" else contact_frame_mask(frames)
    out: dict[int, list] = {}
    for touch in order.tolist():
        indices = np.arange(offsets[touch], offsets[touch + 1], dtype=np.int64)
        out.setdefault(int(frames.touch_keys[touch, 0]), []).append(indices[keep[indices]])
    return {block: np.concatenate(parts) for block, parts in out.items()}


def shift_offsets(domain_length: int, min_shift_frames: int, n_surrogates: int, rng: np.random.Generator) -> ndarray:
    """``n_surrogates`` offsets in ``[min_shift_frames, domain_length - min_shift_frames]``; raises when none exists."""
    if min_shift_frames < 1 or n_surrogates < 1:
        raise ValueError(f"min_shift_frames and n_surrogates must be >= 1, got {min_shift_frames}, {n_surrogates}.")
    if domain_length < 2 * min_shift_frames + 1:
        raise ValueError(
            f"A shift domain of {domain_length} frames admits no offset of at least {min_shift_frames} frames "
            f"from either end (it needs {2 * min_shift_frames + 1}).")
    return rng.integers(min_shift_frames, domain_length - min_shift_frames + 1, size=n_surrogates)


def _require_complete_trace(frames: TouchFrames) -> None:
    if not np.all(np.isfinite(frames.frame_iff_hz)):
        raise ValueError(
            f"{frames.session_id}: {int(np.sum(~np.isfinite(frames.frame_iff_hz)))} frame(s) have no instantaneous "
            f"frequency; a re-paired trace would move the gap onto other touches.")


def shifted_traces(
    frames: TouchFrames, *, domain: str, min_shift_frames: int, n_surrogates: int, rng: np.random.Generator,
) -> ShiftedTraces:
    """Rotated traces: per touch (``touch_contact_frames``) or per block (``contact_frames``, ``all_frames``)."""
    if domain == EXCHANGE_DOMAIN:
        raise ValueError("The trace-exchange domain needs the strata of the touches: use exchanged_traces.")
    _require_complete_trace(frames)
    traces = np.repeat(frames.frame_iff_hz.astype(np.float32)[:, None], n_surrogates, axis=1)
    lengths = {block: len(indices) for block, indices in block_domains(frames, domain).items()}
    unchanged = np.zeros(frames.n_touches, dtype=bool)
    if domain == TOUCH_DOMAIN:
        for touch, indices in enumerate(touch_contact_frames(frames)):
            length = len(indices)
            if length < 3:
                unchanged[touch] = length > 0
                continue
            offsets = rng.integers(1, length, size=n_surrogates)
            source = indices[(np.arange(length)[:, None] + offsets[None, :]) % length]
            traces[indices] = frames.frame_iff_hz[source].astype(np.float32)
        return ShiftedTraces(traces, (), lengths, unchanged)
    short = []
    for block, indices in sorted(block_domains(frames, domain).items()):
        length = len(indices)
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
    return ShiftedTraces(traces, tuple(short), lengths, unchanged)


def exchanged_traces(
    frames: TouchFrames, stratum_of_touch: ndarray, *, min_stratum_touches: int, n_surrogates: int,
    rng: np.random.Generator,
) -> ShiftedTraces:
    """Trace-exchange surrogates: each touch receives the contact trace of another touch of its stratum.

    ``stratum_of_touch`` gives one integer per touch of the frame table (same
    block, trial and direction label). Within a stratum of at least
    ``min_stratum_touches`` touches with contact, every surrogate draws a
    random cyclic order, so that no touch keeps its own trace; frame ``j`` of
    a touch of ``L`` contact frames reads frame ``floor(j M / L)`` of the
    ``M`` contact frames of its source (same normalised time in contact).
    Touches of smaller strata are left unchanged and flagged.
    """
    stratum_of_touch = np.asarray(stratum_of_touch)
    if stratum_of_touch.shape != (frames.n_touches,) or not np.issubdtype(stratum_of_touch.dtype, np.integer):
        raise ValueError(f"stratum_of_touch must be one integer per touch ({frames.n_touches},).")
    if min_stratum_touches < 2 or n_surrogates < 1:
        raise ValueError("min_stratum_touches must be >= 2 and n_surrogates >= 1.")
    _require_complete_trace(frames)
    contact = touch_contact_frames(frames)
    base = frames.frame_iff_hz.astype(np.float32)
    traces = np.repeat(base[:, None], n_surrogates, axis=1)
    with_contact = np.array([len(indices) > 0 for indices in contact])
    unchanged = with_contact.copy()
    for stratum in np.unique(stratum_of_touch[with_contact]).tolist():
        members = np.flatnonzero(with_contact & (stratum_of_touch == stratum))
        n = len(members)
        if n < min_stratum_touches:
            continue
        unchanged[members] = False
        for k in range(n_surrogates):
            order = rng.permutation(n)
            source_of = np.empty(n, dtype=np.int64)
            source_of[order] = order[(np.arange(n) + 1) % n]        # one cycle: nobody keeps its own trace
            for position, touch in enumerate(members.tolist()):
                target, source = contact[touch], contact[int(members[source_of[position]])]
                traces[target, k] = base[source[(np.arange(len(target)) * len(source)) // len(target)]]
    lengths = {block: len(indices) for block, indices in block_domains(frames, TOUCH_DOMAIN).items()}
    return ShiftedTraces(traces, (), lengths, unchanged)


def stratum_path_spread(frames: TouchFrames, stratum_of_touch: ndarray, positions_mm: ndarray) -> ndarray:
    """(T,) for each touch: RMS distance (mm) of the footprint centroids of its stratum from their mean.

    ``positions_mm`` are the raw-scan vertex positions. The centroid of a
    touch is the mean position of its pressed-in entries. When this spread is
    small against the width of the field, exchanging traces within the stratum
    changes almost nothing and the trace-exchange null cannot detect the
    field. NaN for a touch without contact or alone in its stratum.
    """
    positions_mm = np.asarray(positions_mm, dtype=np.float64)
    frame_of_entry = np.repeat(np.arange(frames.n_frames, dtype=np.int64), frames.entry_counts)
    touch_of_frame = np.repeat(np.arange(frames.n_touches, dtype=np.int64), frames.frame_counts)
    pressed = frames.entry_signed_depth_mm < 0
    touch = touch_of_frame[frame_of_entry[pressed]]
    count = np.bincount(touch, minlength=frames.n_touches).astype(np.float64)
    centroid = np.stack([np.bincount(touch, weights=positions_mm[frames.entry_vertex[pressed], axis],
                                     minlength=frames.n_touches) for axis in range(positions_mm.shape[1])], axis=1)
    has = count > 0
    centroid[has] /= count[has, None]
    out = np.full(frames.n_touches, np.nan)
    for stratum in np.unique(np.asarray(stratum_of_touch)[has]).tolist():
        members = np.flatnonzero(has & (np.asarray(stratum_of_touch) == stratum))
        if len(members) < 2:
            continue
        centred = centroid[members] - centroid[members].mean(axis=0)
        out[members] = float(np.sqrt(np.mean(np.sum(centred ** 2, axis=1))))
    return out


# ---------------------------------------------------------------------------
# From traces to per-touch values
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EntryOperator:
    """The settled estimator as matrices: per-touch values of the stored entries from a neural trace."""

    n_entries: int
    n_frames: int
    chunks: tuple                   # (entry indices, first frame, number of frames, csr (entries, frames) float32)

    def apply(self, traces: ndarray) -> ndarray:
        """``(nnz, K)`` float32 values of every column of ``traces`` (F, K), in the stored entry order."""
        traces = np.asarray(traces)
        if traces.ndim != 2 or traces.shape[0] != self.n_frames:
            raise ValueError(f"traces must be ({self.n_frames}, K), got {traces.shape}.")
        out = np.full((self.n_entries, traces.shape[1]), np.nan, dtype=np.float32)
        for entries, start, n_frames, matrix in self.chunks:
            out[entries] = matrix @ traces[start:start + n_frames]
        return out


def entry_operator(
    frames: TouchFrames, stored: SingleTouchMaps, depth_weight_alpha: float, *, max_entries_per_chunk: int,
    zero_shift_tolerance_hz: float,
) -> EntryOperator:
    """Build the estimator of the stored entries from the frames, and check it on the observed trace.

    Row ``e`` holds ``w / n_pressed_in_frames`` on the frames in which the
    vertex of entry ``e`` was pressed in during its touch. Applied to the
    observed trace it must give the stored values within
    ``zero_shift_tolerance_hz``; otherwise the frames are not the frames the
    stored map was computed from, and this raises.
    """
    row_of_key = {tuple(key): row for row, key in enumerate(stored.touch_keys.tolist())}
    mine = [tuple(key) for key in frames.touch_keys.tolist()]
    if set(mine) != set(row_of_key) or len(mine) != len(row_of_key):
        raise ValueError(f"{frames.session_id}: the frame table and the per-touch file do not hold the same touches.")
    stored_row = np.array([row_of_key[key] for key in mine], dtype=np.int64)
    stored_keys = stored.touch_index_of_entry * stored.n_vertices + stored.vertex_ids
    by_key = np.argsort(stored_keys, kind="stable")
    sorted_keys = stored_keys[by_key]
    covered = np.zeros(len(stored_keys), dtype=bool)
    chunks, largest = [], 0.0
    for run in touch_runs(frames, max_entries_per_chunk=max_entries_per_chunk):
        sub = run.frames
        frame, vertex, weight = pressed_pairs(sub, depth_weight_alpha)
        if len(frame) == 0:
            continue
        touch = np.repeat(np.arange(sub.n_touches, dtype=np.int64), sub.frame_counts)[frame] + run.touch_start
        keys = stored_row[touch] * stored.n_vertices + vertex
        position = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
        if not np.array_equal(sorted_keys[position], keys):
            raise ValueError(
                f"{frames.session_id}: {int(np.sum(sorted_keys[position] != keys))} pressed-in (frame, vertex) "
                f"pair(s) belong to no entry of the stored per-touch file.")
        entry = by_key[position]
        entries, local = np.unique(entry, return_inverse=True)
        matrix = csr_matrix(
            (weight / stored.n_penetrating_frames[entry], (local, frame)), shape=(len(entries), sub.n_frames))
        largest = max(largest, float(np.max(np.abs(matrix @ sub.frame_iff_hz - stored.values[entries]))))
        chunks.append((entries, run.frame_start, sub.n_frames, matrix.astype(np.float32)))
        covered[entries] = True
    if not covered.all():
        raise ValueError(
            f"{frames.session_id}: {int(np.sum(~covered))} stored entries have no pressed-in frame in the frame table.")
    if not largest <= zero_shift_tolerance_hz:
        raise ValueError(
            f"{frames.session_id}: with no shift the frame weights give values up to {largest:.3e} Hz away from the "
            f"stored per-touch file (tolerance {zero_shift_tolerance_hz:.1e}); no surrogate is built on them.")
    return EntryOperator(len(stored_keys), frames.n_frames, tuple(chunks))


def surrogate_entry_values(
    frames: TouchFrames, stored: SingleTouchMaps, traces: ndarray, depth_weight_alpha: float, *,
    max_entries_per_chunk: int, zero_shift_tolerance_hz: float,
) -> ndarray:
    """``(nnz, K)`` per-touch values of every surrogate trace (:func:`entry_operator` applied once)."""
    traces = np.asarray(traces)
    if traces.ndim != 2 or traces.shape[0] != frames.n_frames:
        raise ValueError(f"traces must be ({frames.n_frames}, K), got {traces.shape}.")
    return entry_operator(frames, stored, depth_weight_alpha, max_entries_per_chunk=max_entries_per_chunk,
                          zero_shift_tolerance_hz=zero_shift_tolerance_hz).apply(traces)


# ---------------------------------------------------------------------------
# Rank test
# ---------------------------------------------------------------------------

def rank_p(observed: float, surrogates: ndarray) -> float:
    """Equal-tailed two-sided rank p with the +1 correction."""
    n = len(surrogates)
    lower = (1 + int(np.sum(surrogates <= observed))) / (n + 1)
    upper = (1 + int(np.sum(surrogates >= observed))) / (n + 1)
    return float(min(1.0, 2.0 * min(lower, upper)))


def rank_summary(observed: Optional[float], surrogates: list, level: float, *, observed_indeterminate: bool) -> dict:
    """Observed value against its surrogate distribution.

    Returns the surrogate median and central ``level`` quantiles (a
    description of the distribution), the number of surrogates in which the
    quantity exists, ``p_rank`` (:func:`rank_p`) and ``p_status``. No p is
    written without an observed value, with fewer than
    :data:`MIN_SURROGATES_FOR_P` surrogate values, or when
    ``observed_indeterminate`` (the observed value is not a number one can
    rank).
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}.")
    values = np.asarray(surrogates, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("surrogate values must be a finite 1-D sequence.")
    out = {"observed": observed, "surrogate_median": None, "surrogate_low": None, "surrogate_high": None,
           "n_surrogates_defined": int(len(values)), "p_rank": None, "p_status": PStatus.OK.value}
    if len(values) < MIN_SURROGATES_FOR_P:
        out["p_status"] = PStatus.TOO_FEW_SURROGATES.value
        return out
    tail = 0.5 * (1.0 - level)
    low, high = (float(q) for q in np.quantile(values, [tail, 1.0 - tail]))
    out.update({"surrogate_median": float(np.median(values)), "surrogate_low": low, "surrogate_high": high})
    if observed is None:
        out["p_status"] = PStatus.NO_OBSERVED_VALUE.value
    elif observed_indeterminate:
        out["p_status"] = PStatus.OBSERVED_INDETERMINATE.value
    else:
        out["p_rank"] = rank_p(float(observed), values)
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def surrogate_smoothed_maps(
    maps: SingleTouchMaps, surrogate_values: ndarray, touch_rows: ndarray, geometry: MeshGeometry,
    map_settings: MapSettings, observed: DescriptiveMap,
) -> ndarray:
    """``(support vertices, K)`` smoothed maps of every surrogate column over one set of touches.

    The construction of :func:`~analysis.rf_drivers.maps.descriptive_map` with
    the exposure, the support and the smoothing operator of the observed map
    built once for all columns. ``touch_rows`` must be the distinct touches
    the observed map was built from.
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


@dataclass
class CellNull:
    """A cell's observed description and the surrogate values gathered for it, batch by batch."""

    cell: Cell
    observed: CellMaps
    observed_rows: dict
    collected: dict                 # (descriptor, field) -> list of surrogate values
    n_surrogates: int = 0


def observe_cell(maps, contact_values, cell: Cell, geometry, axis_chart, map_settings, descriptor_settings
                 ) -> Optional[CellNull]:
    """The observed maps of a cell (stored per-touch values), or ``None`` when it has no described map."""
    observed = cell_maps(maps, maps.values, contact_values, cell.touch_rows, geometry, axis_chart, map_settings,
                         descriptor_settings)
    if observed.neural_description is None:
        return None
    rows = {row["descriptor"]: row for row in pair_rows(observed.neural_description, observed.contact_description)}
    return CellNull(cell, observed, rows, {quantity: [] for quantity in SURROGATE_QUANTITIES})


def add_surrogates(state: CellNull, maps, surrogate_values: ndarray, geometry, axis_chart, map_settings,
                   descriptor_settings: DescriptorSettings) -> None:
    """Describe every surrogate column for the cell and add its quantities to ``state``."""
    surrogate_values = np.asarray(surrogate_values)
    if surrogate_values.ndim != 2 or surrogate_values.shape[0] != len(maps.values):
        raise ValueError(f"surrogate_values must be ({len(maps.values)}, K), got {surrogate_values.shape}.")
    neural = state.observed.neural
    smoothed = surrogate_smoothed_maps(maps, surrogate_values, state.cell.touch_rows, geometry, map_settings, neural)
    for k in range(surrogate_values.shape[1]):
        values = np.full(geometry.n_vertices, np.nan)
        values[neural.support] = smoothed[:, k]
        description = describe_descriptive_map(dataclasses.replace(neural, raw=values, smoothed=values), geometry,
                                               axis_chart, descriptor_settings)
        rows = {row["descriptor"]: row for row in pair_rows(description, state.observed.contact_description)}
        for name, field in SURROGATE_QUANTITIES:
            value = rows[name][field]
            if value is not None:
                state.collected[(name, field)].append(float(value))
    state.n_surrogates += surrogate_values.shape[1]


def cell_null_rows(state: CellNull, *, level: float) -> list[dict]:
    """One row per quantity of ``SURROGATE_QUANTITIES``: observed value, surrogate distribution, rank p."""
    out = []
    for name, field in SURROGATE_QUANTITIES:
        observed_row = state.observed_rows[name]
        value = observed_row[field]
        indeterminate = field in ("log_ratio", "difference") and observed_row["difference_kind"] == "indeterminate"
        summary = rank_summary(None if value is None else float(value), state.collected[(name, field)], level,
                               observed_indeterminate=indeterminate)
        # ``rank_p_above_05`` restates the one criterion for the stages that read a flag.
        out.append({"descriptor": name, "quantity": field, "n_surrogates": state.n_surrogates,
                    "observed_censor_kind": observed_row["neural_censor_kind"],
                    "difference_kind": observed_row["difference_kind"], **summary,
                    "rank_p_above_05": None if summary["p_rank"] is None else bool(summary["p_rank"] > 0.05)})
    return out


def cell_surrogate_rows(
    maps: SingleTouchMaps, contact_values: ndarray, surrogate_values: ndarray, short_blocks: tuple, cell: Cell,
    geometry: MeshGeometry, axis_chart: Optional[ndarray], map_settings: MapSettings,
    descriptor_settings: DescriptorSettings, *, level: float,
) -> tuple[SurrogateStatus, list[dict]]:
    """All surrogates of a cell at once: a status, and one row per quantity when it is ``ok``."""
    surrogate_values = np.asarray(surrogate_values)
    if surrogate_values.ndim != 2 or surrogate_values.shape[0] != len(maps.values):
        raise ValueError(f"surrogate_values must be ({len(maps.values)}, K), got {surrogate_values.shape}.")
    if np.isin(cell.blocks, np.asarray(short_blocks, dtype=np.int64)).any():
        return SurrogateStatus.BLOCK_TOO_SHORT, []
    state = observe_cell(maps, contact_values, cell, geometry, axis_chart, map_settings, descriptor_settings)
    if state is None:
        return SurrogateStatus.CELL_NOT_DESCRIBED, []
    add_surrogates(state, maps, surrogate_values, geometry, axis_chart, map_settings, descriptor_settings)
    return SurrogateStatus.OK, cell_null_rows(state, level=level)
