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

A session without that file can be read from what the file is built from
(:func:`load_touch_frames_from_depth_field`): the per-block interpolated contact
depth fields (parquet: ``row``, ``vertex_id``, ``signed_depth_mm``) joined to
``<sid>_prepared.csv`` on the block and ``block_row``. Either source is only as
good as the parity gate says: the statistics recomputed from it must reproduce
the stored per-touch values.

This module never calls the pipeline's own loader, which writes the cache when
it is absent or stale: here an absent file, another schema version or arrays
that disagree raise. The contact positions (``cp_pts``) are not read.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy import ndarray

from analysis.pipeline.shared_constants import NERVE_FREQ_COL, NERVE_SPIKE_COL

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


#: Columns of ``<sid>_prepared.csv`` the depth-field reader needs.
PREPARED_COLUMNS: tuple[str, ...] = (
    "block_order_id", "trial_id", "single_touch_id", "block_row", "source_block_file", NERVE_SPIKE_COL,
    NERVE_FREQ_COL,
)
DEPTH_FIELD_COLUMNS: tuple[str, ...] = ("row", "vertex_id", "signed_depth_mm")
_MERGED_DATA_MARKER = "_merged_data"
_DEPTH_FIELD_MARKER = "_contact_depth_field_interpolated"
_VERTEX_COUNT_KEY = b"reference_ply_vertex_count"


def depth_field_path(depth_blocks_dir: Path, source_block_file: str) -> Path:
    """The interpolated depth field of the block whose merged CSV is ``source_block_file``."""
    name = Path(str(source_block_file).replace("\\", "/")).name
    stem, suffix = Path(name).stem, Path(name).suffix
    if suffix != ".csv" or stem.count(_MERGED_DATA_MARKER) != 1:
        raise ValueError(
            f"source_block_file {source_block_file!r} is not a '.csv' name holding {_MERGED_DATA_MARKER!r} once.")
    return Path(depth_blocks_dir) / (stem.replace(_MERGED_DATA_MARKER, _DEPTH_FIELD_MARKER) + ".parquet")


def load_touch_frames_from_depth_field(
    prepared_csv_path: Path, depth_blocks_dir: Path, *, session_id: str, n_vertices: int, expected_n_touches: int,
) -> TouchFrames:
    """Build the frame table of a session from its depth fields and its prepared series.

    The rows of the series with a trial and a touch id are the frames; a
    frame's contact entries are the depth-field entries of its block whose
    ``row`` equals the frame's ``block_row``. Raises on a missing file or
    column, a touch spread over two blocks, rows that are not strictly
    increasing inside a touch, a depth field indexing another scan, or a depth
    field whose rows are not sorted.
    """
    prepared_csv_path, depth_blocks_dir = Path(prepared_csv_path), Path(depth_blocks_dir)
    if not prepared_csv_path.is_file():
        raise FileNotFoundError(f"{session_id}: prepared series not found: {prepared_csv_path}")
    if not depth_blocks_dir.is_dir():
        raise FileNotFoundError(f"{session_id}: depth-field folder not found: {depth_blocks_dir}")
    header = pd.read_csv(prepared_csv_path, nrows=0).columns
    missing = [column for column in PREPARED_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"{prepared_csv_path}: missing column(s) {missing}.")
    series = pd.read_csv(prepared_csv_path, usecols=list(PREPARED_COLUMNS), dtype={"block_order_id": str},
                         low_memory=False)
    series = series[(series["trial_id"] > 0) & (series["single_touch_id"] > 0)].reset_index(drop=True)
    if len(series) == 0:
        raise ValueError(f"{prepared_csv_path}: no row belongs to a touch.")
    for column in ("block_order_id", "source_block_file", "block_row", NERVE_SPIKE_COL):
        if series[column].isna().any():
            raise ValueError(f"{prepared_csv_path}: column {column!r} has missing values on touch rows.")
    if not pd.api.types.is_integer_dtype(series["block_row"]):
        raise ValueError(f"{prepared_csv_path}: block_row has dtype {series['block_row'].dtype}, expected integers.")
    spikes = series[NERVE_SPIKE_COL].to_numpy()
    if not np.all((spikes == 0) | (spikes == 1)):
        raise ValueError(f"{prepared_csv_path}: {NERVE_SPIKE_COL} holds values other than 0 and 1.")
    series["_block"] = series["block_order_id"].astype(int)
    series["_trial"] = series["trial_id"].astype(np.int64)
    series["_touch"] = series["single_touch_id"].astype(np.int64)
    keys = ["_block", "_trial", "_touch"]
    if (series.groupby(keys)["source_block_file"].nunique() != 1).any():
        raise ValueError(f"{prepared_csv_path}: a touch spans several source block files.")

    parts = {name: [] for name in ("keys", "n_frames", "iff", "spikes", "counts", "vertex", "depth")}
    for source_block_file, block in series.groupby("source_block_file", sort=True):
        if block["_block"].nunique() != 1:
            raise ValueError(f"{prepared_csv_path}: {source_block_file!r} carries several block ids.")
        path = depth_field_path(depth_blocks_dir, source_block_file)
        if not path.is_file():
            raise FileNotFoundError(f"{session_id}: interpolated contact depth field not found: {path}")
        parquet = pq.ParquetFile(path)
        absent = [column for column in DEPTH_FIELD_COLUMNS if column not in parquet.schema_arrow.names]
        if absent:
            raise ValueError(f"{path}: missing column(s) {absent}.")
        metadata = parquet.schema_arrow.metadata or {}
        if _VERTEX_COUNT_KEY not in metadata:
            raise ValueError(f"{path}: the file does not declare the vertex count of its reference scan.")
        if int(metadata[_VERTEX_COUNT_KEY]) != n_vertices:
            raise ValueError(
                f"{path}: indexes a scan of {int(metadata[_VERTEX_COUNT_KEY])} vertices, the session's has "
                f"{n_vertices}.")
        table = parquet.read(columns=list(DEPTH_FIELD_COLUMNS))
        rows = table.column("row").to_numpy().astype(np.int64)
        if len(rows) > 1 and np.any(np.diff(rows) < 0):
            raise ValueError(f"{path}: rows are not sorted.")
        vertex = table.column("vertex_id").to_numpy().astype(np.int64)
        depth = table.column("signed_depth_mm").to_numpy().astype(np.float64)
        del table
        if block["block_row"].duplicated().any():
            raise ValueError(f"{prepared_csv_path}: duplicated block_row in block {source_block_file!r}.")
        block = block.sort_values(keys + ["block_row"], kind="stable")
        frame_rows = block["block_row"].to_numpy(dtype=np.int64)
        touch_id = block.groupby(keys, sort=True).ngroup().to_numpy()
        same_touch = touch_id[1:] == touch_id[:-1]
        if np.any(np.diff(frame_rows)[same_touch] <= 0):
            raise ValueError(f"{prepared_csv_path}: block_row is not strictly increasing inside a touch.")
        start = np.searchsorted(rows, frame_rows, side="left")
        counts = np.searchsorted(rows, frame_rows, side="right") - start
        offsets = np.cumsum(counts) - counts
        entry = np.repeat(start, counts) + (np.arange(int(counts.sum())) - np.repeat(offsets, counts))
        sizes = block.groupby(keys, sort=True).size()
        parts["keys"].append(np.array(sizes.index.tolist(), dtype=np.int64).reshape(-1, 3))
        parts["n_frames"].append(sizes.to_numpy(dtype=np.int64))
        parts["iff"].append(block[NERVE_FREQ_COL].to_numpy(dtype=np.float64))
        parts["spikes"].append(block[NERVE_SPIKE_COL].to_numpy().astype(bool))
        parts["counts"].append(counts.astype(np.int64))
        parts["vertex"].append(vertex[entry])
        parts["depth"].append(depth[entry])
    touch_keys = np.concatenate(parts["keys"])
    if len(touch_keys) != expected_n_touches:
        raise ValueError(f"{prepared_csv_path}: {len(touch_keys)} touches, expected {expected_n_touches}.")
    frames = build_touch_frames(
        session_id, n_vertices, touch_keys, np.concatenate(parts["n_frames"]), np.concatenate(parts["iff"]),
        np.concatenate(parts["spikes"]), np.concatenate(parts["counts"]), np.concatenate(parts["vertex"]),
        np.concatenate(parts["depth"]))
    logger.info("[RF drivers] %s: frame table from the depth fields: %d touches, %d frames, %d contact entries.",
                session_id, frames.n_touches, frames.n_frames, len(frames.entry_vertex))
    return frames
