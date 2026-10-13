"""Read-only loader of a session's frame-level contact table.

Source: ``<sid>_prepared_playback_cache.npz`` in the ``touch_prepare_sessions``
folder, the frame table the pipeline itself builds from the interpolated contact
depth field (joined to the 1 kHz series on block and row) and from which
``spatial_map_single_touch`` computed the stored per-touch values. Layout
(schema version 6), flat:

* per touch: ``touch_block_ids`` (zero-padded label), ``touch_keys``
  ``(trial_id, single_touch_id)``, ``frame_spikes_counts`` (its number of 1 kHz
  frames);
* per frame, touches concatenated: ``frame_iff_data`` (Hz),
  ``frame_spikes_data`` (bool), ``cp_counts`` (contact entries of the frame);
* per contact entry, frames concatenated: ``cp_vtx`` (raw scan vertex id),
  ``cp_depth`` (``signed_depth_mm``, negative = pressed in).

This module never calls the pipeline's own loader, which writes the cache when
it is absent or stale: here an absent file, another schema version or arrays
that disagree raise. The contact positions (``cp_pts``) are not read.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy import ndarray

logger = logging.getLogger(__name__)

FRAME_CACHE_SCHEMA_VERSION = 6
FRAME_CACHE_KEYS: tuple[str, ...] = (
    "cache_schema_version", "touch_keys", "touch_block_ids", "frame_spikes_data", "frame_spikes_counts",
    "frame_iff_data", "cp_counts", "cp_vtx", "cp_depth",
)


@dataclass(frozen=True)
class TouchFrames:
    """Every 1 kHz frame of every touch of a session, with its contact entries."""

    session_id: str
    n_vertices: int                 # raw scan vertices the ids index
    touch_keys: ndarray             # (T, 3) int64: block_order_id, trial_id, single_touch_id
    frame_counts: ndarray           # (T,) int64 frames per touch
    frame_iff_hz: ndarray           # (F,) float64, may be NaN where the unit was not held
    frame_spikes: ndarray           # (F,) bool
    entry_counts: ndarray           # (F,) int64 contact entries per frame
    entry_vertex: ndarray           # (P,) int64 raw scan vertex id
    entry_signed_depth_mm: ndarray  # (P,) float64, negative = pressed in

    @property
    def n_touches(self) -> int:
        return len(self.touch_keys)

    @property
    def n_frames(self) -> int:
        return len(self.entry_counts)

    @property
    def frame_offsets(self) -> ndarray:
        """(T + 1,) first frame of every touch."""
        return np.concatenate([[0], np.cumsum(self.frame_counts)])

    @property
    def entry_offsets(self) -> ndarray:
        """(F + 1,) first contact entry of every frame."""
        return np.concatenate([[0], np.cumsum(self.entry_counts)])


def build_touch_frames(
    session_id: str, n_vertices: int, touch_keys, frame_counts, frame_iff_hz, frame_spikes, entry_counts,
    entry_vertex, entry_signed_depth_mm,
) -> TouchFrames:
    """Validate the arrays of a frame table and return it."""
    touch_keys = np.asarray(touch_keys, dtype=np.int64)
    frame_counts = np.asarray(frame_counts, dtype=np.int64)
    frame_iff_hz = np.asarray(frame_iff_hz, dtype=np.float64)
    frame_spikes = np.asarray(frame_spikes)
    entry_counts = np.asarray(entry_counts, dtype=np.int64)
    entry_vertex = np.asarray(entry_vertex, dtype=np.int64)
    entry_signed_depth_mm = np.asarray(entry_signed_depth_mm, dtype=np.float64)
    if touch_keys.ndim != 2 or touch_keys.shape[1] != 3 or len(touch_keys) == 0:
        raise ValueError(f"{session_id}: touch_keys must be (T >= 1, 3), got {touch_keys.shape}.")
    if len(np.unique(touch_keys, axis=0)) != len(touch_keys):
        raise ValueError(f"{session_id}: the frame table lists a touch twice.")
    if frame_counts.shape != (len(touch_keys),) or np.any(frame_counts < 0):
        raise ValueError(f"{session_id}: frame_counts must be non-negative ({len(touch_keys)},).")
    n_frames = int(frame_counts.sum())
    if frame_spikes.dtype != np.bool_:
        raise ValueError(f"{session_id}: frame_spikes must be bool, got {frame_spikes.dtype}.")
    for name, array in (("frame_iff_hz", frame_iff_hz), ("frame_spikes", frame_spikes),
                        ("entry_counts", entry_counts)):
        if array.shape != (n_frames,):
            raise ValueError(f"{session_id}: {name} has shape {array.shape}, expected ({n_frames},).")
    if np.any(entry_counts < 0):
        raise ValueError(f"{session_id}: entry_counts holds a negative count.")
    n_entries = int(entry_counts.sum())
    for name, array in (("entry_vertex", entry_vertex), ("entry_signed_depth_mm", entry_signed_depth_mm)):
        if array.shape != (n_entries,):
            raise ValueError(f"{session_id}: {name} has shape {array.shape}, expected ({n_entries},).")
    if not np.all(np.isfinite(entry_signed_depth_mm)):
        raise ValueError(f"{session_id}: the frame table holds a non-finite depth.")
    if n_entries and (entry_vertex.min() < 0 or entry_vertex.max() >= n_vertices):
        raise ValueError(f"{session_id}: a contact entry names a vertex outside [0, {n_vertices}).")
    finite = frame_iff_hz[np.isfinite(frame_iff_hz)]
    if len(finite) and finite.min() < 0:
        raise ValueError(f"{session_id}: negative instantaneous frequency in the frame table.")
    return TouchFrames(session_id, int(n_vertices), touch_keys, frame_counts, frame_iff_hz, frame_spikes,
                       entry_counts, entry_vertex, entry_signed_depth_mm)


def load_touch_frames(cache_npz_path: Path, *, session_id: str, n_vertices: int, expected_n_touches: int) -> TouchFrames:
    """Read one session's frame table; raises on an absent file or another schema version."""
    cache_npz_path = Path(cache_npz_path)
    if not cache_npz_path.is_file():
        raise FileNotFoundError(f"{session_id}: frame table not found: {cache_npz_path}")
    with np.load(cache_npz_path, allow_pickle=False) as npz:
        missing = [key for key in FRAME_CACHE_KEYS if key not in npz]
        if missing:
            raise ValueError(f"{cache_npz_path}: missing key(s) {missing}.")
        version = int(npz["cache_schema_version"])
        if version != FRAME_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"{cache_npz_path}: schema version {version}, this reader understands "
                f"{FRAME_CACHE_SCHEMA_VERSION} only.")
        trial_touch = npz["touch_keys"]
        block_labels = npz["touch_block_ids"]
        if trial_touch.ndim != 2 or trial_touch.shape[1] != 2 or block_labels.shape != (len(trial_touch),):
            raise ValueError(f"{cache_npz_path}: touch_keys / touch_block_ids have unexpected shapes.")
        if len(trial_touch) != expected_n_touches:
            raise ValueError(f"{cache_npz_path}: {len(trial_touch)} touches, expected {expected_n_touches}.")
        blocks = np.array([int(label) for label in block_labels.tolist()], dtype=np.int64)
        keys = np.column_stack([blocks, trial_touch.astype(np.int64)])
        frames = build_touch_frames(
            session_id, n_vertices, keys, npz["frame_spikes_counts"], npz["frame_iff_data"],
            npz["frame_spikes_data"], npz["cp_counts"], npz["cp_vtx"], npz["cp_depth"])
    logger.info("[RF drivers] %s: frame table of %d touches, %d frames, %d contact entries.",
                session_id, frames.n_touches, frames.n_frames, len(frames.entry_vertex))
    return frames
