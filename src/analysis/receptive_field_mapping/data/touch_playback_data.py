"""Per-touch data model and loader for the Touch Playback Explorer GUI."""

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .contact_depth_field_interpolated_io import COORDINATE_SPACES
from .interpolated_contacts import (
    BLOCK_ROW_COL,
    SOURCE_BLOCK_FILE_COL,
    BlockContacts,
    load_block_contacts,
    require_block_row_column,
)
from .rf_data_loader import load_forearm_vertex_colors, load_forearm_vertices
from analysis.pipeline.shared_constants import NERVE_SPIKE_COL, NERVE_FREQ_COL

logger = logging.getLogger(__name__)

# v6: contact geometry, vertex identity, depth and the new per-point
# ``is_measured`` flag are read off the *interpolated* contact depth field, joined
# on (``block_order_id``, ``block_row``); nothing is forward-filled. The layout is
# flat (one count per frame, one entry per contact point). A v5 cache holds
# forward-filled frames from the measured sidecar — a different answer on every
# gap row — so it must not be reused.
#
# v5: every contact frame additionally carries its ``signed_depth_mm`` values.
# v4: vertex identity read off the measured sidecar instead of a KDTree.
#
# Public, not ``_``-prefixed: ``rf_single_touch_pipeline`` records it in
# ``single_touch_rf_summary.json`` so a saved run states which cache layout its
# vertex identities and depths came off.
PLAYBACK_CACHE_SCHEMA_VERSION = 6

_REQUIRED_COLUMNS = (
    "block_order_id",
    "trial_id",
    "single_touch_id",
    NERVE_SPIKE_COL,
    NERVE_FREQ_COL,
    "gesture_type",
    # Half of the join key to the interpolated depth field: the row's position in
    # its block CSV, added by preparation before any row was dropped.
    BLOCK_ROW_COL,
    # The basename of the block CSV this row came from; the parquet is named from
    # it, and its ``block-order-NN`` must equal ``block_order_id``.
    SOURCE_BLOCK_FILE_COL,
)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class PlaybackSessionData:
    forearm_vertices: np.ndarray              # (N, 3) raw coordinates
    forearm_vertex_colors: Optional[np.ndarray]  # (N, 3) uint8 RGB, or None


@dataclass
class TouchEvent:
    block_order_id: str                     # zero-padded label as in the CSV, e.g. '04'
    trial_id: int
    single_touch_id: int
    gesture_type: str                       # 'tap', 'stroke_proximal', etc.
    # Per 1kHz row, all four lists aligned element-for-element and read off the
    # SAME interpolated-depth-field entries of that row (block_order_id, block_row).
    # A row without entries has no contact: empty arrays, never a held frame.
    frame_contact_pts: list                 # list of (K_i, 3) float64 x/y/z of the entries
                                            # (measured: the sidecar's coordinates;
                                            # filled: the forearm vertex position)
    frame_vertex_indices: list              # list of (K_i,) int64 vertex_id
    frame_depths: list                      # list of (K_i,) float64 signed_depth_mm,
                                            # verbatim: negative = penetrating. Not
                                            # negated, clamped or normalised here —
                                            # ``penetration_mm`` is the single
                                            # documented negation point and it lives
                                            # in the weighting stage, not in transport
    frame_is_measured: list                 # list of (K_i,) bool: True on a Kinect
                                            # anchor row, False on an interpolated one
    frame_spikes: np.ndarray               # (n_frames,) bool — per-row Nerve_spike
    frame_iff: np.ndarray                  # (n_frames,) float64 — per-row Nerve_freq (Hz)


@dataclass(frozen=True)
class DepthFieldProvenance:
    """Which interpolated contact depth field supplied one block's contacts.

    ``sidecar_path`` is the ``..._contact_depth_field_interpolated_...parquet``
    read for the block. ``coordinate_space`` is the value **declared in its
    metadata** (``rf_centered`` or ``pca_calibrated``), never inferred from the
    directory name, so a passthrough session surfaces in the run record.
    """

    source_block_file: str
    sidecar_path: str
    coordinate_space: str


@dataclass
class PlaybackData:
    session_data: PlaybackSessionData
    block_order_ids: list                   # sorted unique strings (by numeric value)
    trial_ids_by_block: dict                # block_order_id -> sorted list[int]
    touches_by_block_trial: dict            # (block_order_id, trial_id) -> sorted list[TouchEvent]
    depth_field_provenance: list            # sorted list[DepthFieldProvenance], one per block


# ------------------------------------------------------------------
# Sidecar cache helpers
# ------------------------------------------------------------------

def _playback_cache_path(series_csv_path: Path) -> Path:
    """Return the .npz sidecar cache path for *series_csv_path*."""
    return series_csv_path.parent / f"{series_csv_path.stem}_playback_cache.npz"


def _all_touches(data: PlaybackData) -> list:
    """Every touch in a stable order (block → trial → touch_id)."""
    out: list[TouchEvent] = []
    for bid in data.block_order_ids:
        for tid in data.trial_ids_by_block[bid]:
            out.extend(data.touches_by_block_trial[(bid, tid)])
    return out


def _save_playback_cache(
    series_csv_path: Path,
    data: PlaybackData,
) -> None:
    """Persist *data* to a compressed .npz sidecar next to *series_csv_path*.

    Flat layout: ``cp_counts`` holds the number of contact points of every frame
    of every touch, in touch order then frame order; ``cp_pts`` / ``cp_vtx`` /
    ``cp_depth`` / ``cp_measured`` hold the points themselves, concatenated in the
    same order. Nothing is shared between frames, so no frame can inherit another
    frame's depth or provenance.

    Write failures are logged as warnings and NOT raised, so callers stay on the
    happy path. That leniency covers the **write** only: every consistency check
    on the per-frame arrays runs *before* the ``try`` and raises.
    """
    cache_path = _playback_cache_path(series_csv_path)
    all_touches = _all_touches(data)
    n_touches = len(all_touches)

    touch_keys = np.array(
        [[t.trial_id, t.single_touch_id] for t in all_touches], dtype=np.int64,
    ).reshape(n_touches, 2)
    touch_block_ids = np.array([t.block_order_id for t in all_touches], dtype=str)
    gesture_types = np.array([t.gesture_type for t in all_touches], dtype=str)

    frame_spikes_counts = np.array([len(t.frame_spikes) for t in all_touches], dtype=np.int64)
    frame_spikes_data = np.concatenate(
        [t.frame_spikes for t in all_touches]
    ).astype(bool) if n_touches > 0 else np.array([], dtype=bool)
    frame_iff_data = np.concatenate(
        [t.frame_iff for t in all_touches]
    ).astype(np.float64) if n_touches > 0 else np.array([], dtype=np.float64)

    counts: list[int] = []
    pts_parts: list[np.ndarray] = []
    vtx_parts: list[np.ndarray] = []
    depth_parts: list[np.ndarray] = []
    measured_parts: list[np.ndarray] = []
    for touch in all_touches:
        n_frames = len(touch.frame_spikes)
        lists = (touch.frame_contact_pts, touch.frame_vertex_indices,
                 touch.frame_depths, touch.frame_is_measured)
        if any(len(lst) != n_frames for lst in lists):
            raise ValueError(
                f"_save_playback_cache: touch (block={touch.block_order_id}, "
                f"trial={touch.trial_id}, touch={touch.single_touch_id}) has "
                f"{n_frames} frame(s) but per-frame lists of lengths "
                f"{[len(lst) for lst in lists]} (pts, vertex, depth, is_measured)."
            )
        for fi, (pts, vtx, depths, measured) in enumerate(zip(*lists)):
            k = len(vtx)
            if not (len(pts) == len(depths) == len(measured) == k):
                raise ValueError(
                    f"_save_playback_cache: frame {fi} of touch "
                    f"(block={touch.block_order_id}, trial={touch.trial_id}, "
                    f"touch={touch.single_touch_id}) carries {len(pts)} point(s), {k} "
                    f"vertex id(s), {len(depths)} depth(s) and {len(measured)} "
                    f"is_measured flag(s); they come off the same entries and must "
                    f"be aligned element-for-element."
                )
            counts.append(k)
            if k:
                pts_parts.append(np.asarray(pts, dtype=np.float64).reshape(k, 3))
                vtx_parts.append(np.asarray(vtx, dtype=np.int64))
                depth_parts.append(np.asarray(depths, dtype=np.float64))
                measured_parts.append(np.asarray(measured, dtype=bool))

    cp_counts = np.asarray(counts, dtype=np.int64)
    if pts_parts:
        # float32 and int32 are the parquet's own dtypes: no information is lost.
        cp_pts = np.concatenate(pts_parts, axis=0).astype(np.float32)
        cp_vtx = np.concatenate(vtx_parts).astype(np.int32)
        cp_depth = np.concatenate(depth_parts).astype(np.float64)
        cp_measured = np.concatenate(measured_parts).astype(bool)
    else:
        cp_pts = np.empty((0, 3), dtype=np.float32)
        cp_vtx = np.empty(0, dtype=np.int32)
        cp_depth = np.empty(0, dtype=np.float64)
        cp_measured = np.empty(0, dtype=bool)

    provenance = list(data.depth_field_provenance)
    optional_arrays: dict = {}
    if data.session_data.forearm_vertex_colors is not None:
        optional_arrays["forearm_vertex_colors"] = data.session_data.forearm_vertex_colors

    try:
        np.savez_compressed(
            cache_path,
            cache_schema_version=np.array(PLAYBACK_CACHE_SCHEMA_VERSION, dtype=np.int64),
            touch_keys=touch_keys,
            touch_block_ids=touch_block_ids,
            gesture_types=gesture_types,
            frame_spikes_data=frame_spikes_data,
            frame_spikes_counts=frame_spikes_counts,
            frame_iff_data=frame_iff_data,
            cp_counts=cp_counts,
            cp_pts=cp_pts,
            cp_vtx=cp_vtx,
            cp_depth=cp_depth,
            cp_measured=cp_measured,
            forearm_vertices=data.session_data.forearm_vertices,
            depth_provenance_block_files=np.array(
                [pv.source_block_file for pv in provenance], dtype=str),
            depth_provenance_sidecar_paths=np.array(
                [pv.sidecar_path for pv in provenance], dtype=str),
            depth_provenance_spaces=np.array(
                [pv.coordinate_space for pv in provenance], dtype=str),
            **optional_arrays,
        )
    except Exception as exc:
        logger.warning(
            "_save_playback_cache: could not write cache %s — %s", cache_path, exc
        )


_CACHE_KEYS = (
    "touch_keys", "touch_block_ids", "gesture_types",
    "frame_spikes_data", "frame_spikes_counts", "frame_iff_data",
    "cp_counts", "cp_pts", "cp_vtx", "cp_depth", "cp_measured",
    "forearm_vertices",
    "depth_provenance_block_files", "depth_provenance_sidecar_paths",
    "depth_provenance_spaces",
)


def _load_playback_cache(
    series_csv_path: Path,
    forearm_ply_path: Path,
    depth_blocks_dir: Path,
) -> Optional[PlaybackData]:
    """Load the .npz sidecar cache for *series_csv_path* when it is fresh.

    Returns ``None`` (recompute) when the cache does not exist, is older than the
    CSV, the PLY or any depth-field parquet it was built from, was built from
    another blocks directory, or carries another schema version. Raises
    ``ValueError`` on a cache whose arrays disagree with each other (corrupt), so
    stale data never reaches the GUI or the maps.
    """
    cache_path = _playback_cache_path(series_csv_path)
    if not cache_path.exists():
        return None

    cache_mtime = cache_path.stat().st_mtime
    if cache_mtime < max(series_csv_path.stat().st_mtime, forearm_ply_path.stat().st_mtime):
        logger.debug("_load_playback_cache: stale cache for %s — recomputing",
                     series_csv_path.name)
        return None

    npz = np.load(cache_path, allow_pickle=False)
    if "cache_schema_version" not in npz or int(npz["cache_schema_version"]) != PLAYBACK_CACHE_SCHEMA_VERSION:
        logger.debug("_load_playback_cache: schema version mismatch for %s — recomputing",
                     series_csv_path.name)
        return None
    missing_keys = [k for k in _CACHE_KEYS if k not in npz]
    if missing_keys:
        # A version check that passes while the payload is missing is exactly the
        # failure a version bump is meant to prevent, so it is an error, not a miss.
        raise ValueError(
            f"_load_playback_cache: cache declares schema version "
            f"{PLAYBACK_CACHE_SCHEMA_VERSION} but lacks {missing_keys}: {cache_path}"
        )

    sidecar_paths = [Path(str(p)) for p in npz["depth_provenance_sidecar_paths"]]
    depth_blocks_dir = Path(depth_blocks_dir)
    for parquet in sidecar_paths:
        if parquet.parent != depth_blocks_dir:
            logger.debug("_load_playback_cache: cache built from %s, not %s — recomputing",
                         parquet.parent, depth_blocks_dir)
            return None
        if not parquet.exists() or parquet.stat().st_mtime > cache_mtime:
            logger.debug("_load_playback_cache: depth field %s changed — recomputing", parquet)
            return None

    touch_keys = npz["touch_keys"]
    touch_block_ids = npz["touch_block_ids"]
    gesture_types = npz["gesture_types"]
    frame_spikes_data = npz["frame_spikes_data"]
    frame_spikes_counts = npz["frame_spikes_counts"]
    frame_iff_data = npz["frame_iff_data"]
    cp_counts = npz["cp_counts"]
    cp_pts = npz["cp_pts"]
    cp_vtx = npz["cp_vtx"]
    cp_depth = npz["cp_depth"]
    cp_measured = npz["cp_measured"]
    forearm_vertices = npz["forearm_vertices"]
    provenance_files = npz["depth_provenance_block_files"]
    provenance_spaces = npz["depth_provenance_spaces"]
    forearm_vertex_colors: Optional[np.ndarray] = (
        npz["forearm_vertex_colors"] if "forearm_vertex_colors" in npz else None
    )

    def _corrupt(msg: str) -> ValueError:
        return ValueError(f"_load_playback_cache: {msg}: {cache_path}")

    if touch_keys.ndim != 2 or touch_keys.shape[1] != 2:
        raise _corrupt(f"'touch_keys' has shape {touch_keys.shape}, expected (n_touches, 2)")
    n_touches = len(touch_keys)
    for name, arr in (("touch_block_ids", touch_block_ids), ("gesture_types", gesture_types),
                      ("frame_spikes_counts", frame_spikes_counts)):
        if arr.ndim != 1 or len(arr) != n_touches:
            raise _corrupt(f"'{name}' has shape {arr.shape}, expected ({n_touches},)")
    n_frames_total = int(frame_spikes_counts.sum())
    for name, arr in (("frame_spikes_data", frame_spikes_data),
                      ("frame_iff_data", frame_iff_data), ("cp_counts", cp_counts)):
        if arr.ndim != 1 or len(arr) != n_frames_total:
            raise _corrupt(f"'{name}' has length {len(arr)}, expected {n_frames_total}")
    n_points = int(cp_counts.sum()) if len(cp_counts) else 0
    if (cp_counts < 0).any():
        raise _corrupt("'cp_counts' holds a negative count")
    if cp_pts.ndim != 2 or cp_pts.shape != (n_points, 3):
        raise _corrupt(f"'cp_pts' has shape {cp_pts.shape}, expected ({n_points}, 3)")
    for name, arr in (("cp_vtx", cp_vtx), ("cp_depth", cp_depth), ("cp_measured", cp_measured)):
        if arr.ndim != 1 or len(arr) != n_points:
            raise _corrupt(f"'{name}' has length {len(arr)}, expected {n_points}")
    if not np.isfinite(cp_depth).all():
        raise _corrupt("'cp_depth' holds a non-finite depth; delete the cache and recompute")
    if forearm_vertices.ndim != 2 or forearm_vertices.shape[1] != 3:
        raise _corrupt(f"'forearm_vertices' has shape {forearm_vertices.shape}, expected (N, 3)")
    if n_points and (int(cp_vtx.min()) < 0 or int(cp_vtx.max()) >= len(forearm_vertices)):
        raise _corrupt("'cp_vtx' references a vertex outside the cached forearm")
    if not (len(provenance_files) == len(sidecar_paths) == len(provenance_spaces)):
        raise _corrupt("depth-field provenance arrays disagree in length")
    unknown_spaces = sorted({str(v) for v in provenance_spaces} - set(COORDINATE_SPACES))
    if unknown_spaces:
        raise _corrupt(f"provenance declares coordinate space(s) {unknown_spaces}, not in "
                       f"{sorted(COORDINATE_SPACES)}")

    depth_field_provenance = [
        DepthFieldProvenance(
            source_block_file=str(provenance_files[i]),
            sidecar_path=str(sidecar_paths[i]),
            coordinate_space=str(provenance_spaces[i]),
        )
        for i in range(len(provenance_files))
    ]

    point_offsets = np.zeros(len(cp_counts) + 1, dtype=np.int64)
    np.cumsum(cp_counts, out=point_offsets[1:])
    pts64 = cp_pts.astype(np.float64)
    vtx64 = cp_vtx.astype(np.int64)

    touches_by_block_trial: dict[tuple[str, int], list[TouchEvent]] = {}
    frame_offset = 0
    for ti in range(n_touches):
        n_frames = int(frame_spikes_counts[ti])
        starts = point_offsets[frame_offset: frame_offset + n_frames]
        ends = point_offsets[frame_offset + 1: frame_offset + n_frames + 1]
        block_order_id = str(touch_block_ids[ti])
        trial_id = int(touch_keys[ti, 0])
        event = TouchEvent(
            block_order_id=block_order_id,
            trial_id=trial_id,
            single_touch_id=int(touch_keys[ti, 1]),
            gesture_type=str(gesture_types[ti]),
            frame_contact_pts=[pts64[s:e] for s, e in zip(starts, ends)],
            frame_vertex_indices=[vtx64[s:e] for s, e in zip(starts, ends)],
            frame_depths=[cp_depth[s:e] for s, e in zip(starts, ends)],
            frame_is_measured=[cp_measured[s:e] for s, e in zip(starts, ends)],
            frame_spikes=frame_spikes_data[frame_offset: frame_offset + n_frames].astype(bool),
            frame_iff=frame_iff_data[frame_offset: frame_offset + n_frames].astype(np.float64),
        )
        frame_offset += n_frames
        touches_by_block_trial.setdefault((block_order_id, trial_id), []).append(event)

    return _assemble(
        touches_by_block_trial,
        PlaybackSessionData(forearm_vertices=forearm_vertices,
                            forearm_vertex_colors=forearm_vertex_colors),
        depth_field_provenance,
    )


def _assemble(
    touches_by_block_trial: dict,
    session_data: PlaybackSessionData,
    depth_field_provenance: list,
) -> PlaybackData:
    """Sort touches and trials and build the :class:`PlaybackData`."""
    for key in touches_by_block_trial:
        touches_by_block_trial[key].sort(key=lambda e: e.single_touch_id)
    trial_ids_by_block: dict[str, list[int]] = {}
    for bid, tid in touches_by_block_trial:
        trial_ids_by_block.setdefault(bid, []).append(tid)
    for bid in trial_ids_by_block:
        trial_ids_by_block[bid].sort()
    return PlaybackData(
        session_data=session_data,
        block_order_ids=sorted(trial_ids_by_block.keys(), key=int),
        trial_ids_by_block=trial_ids_by_block,
        touches_by_block_trial=touches_by_block_trial,
        depth_field_provenance=sorted(depth_field_provenance,
                                      key=lambda pv: pv.source_block_file),
    )


# ------------------------------------------------------------------
# Main loader
# ------------------------------------------------------------------

def _touch_events_of_block(
    block_df: pd.DataFrame,
    contacts: BlockContacts,
    series_csv_path: Path,
) -> list[TouchEvent]:
    """Build the :class:`TouchEvent` of every touch of one block."""
    pts = contacts.xyz.astype(np.float64)
    vtx = contacts.vertex_id.astype(np.int64)
    depth = contacts.signed_depth_mm
    measured = contacts.is_measured
    events: list[TouchEvent] = []
    group_keys = ["block_order_id", "trial_id", "single_touch_id"]
    for (block_order_id, trial_id, single_touch_id), group_df in block_df.groupby(
        group_keys, sort=True
    ):
        rows = group_df[BLOCK_ROW_COL].to_numpy(dtype=np.int64)
        if len(rows) > 1 and (np.diff(rows) <= 0).any():
            raise ValueError(
                f"load_playback_data: touch (block={block_order_id}, trial={trial_id}, "
                f"touch={single_touch_id}) has {BLOCK_ROW_COL} values that are not "
                f"strictly increasing in {series_csv_path}; its rows are not the "
                f"consecutive block-CSV rows the key assumes."
            )
        starts, ends = contacts.bounds(rows)
        events.append(TouchEvent(
            block_order_id=str(block_order_id),
            trial_id=int(trial_id),
            single_touch_id=int(single_touch_id),
            gesture_type=str(group_df["gesture_type"].iloc[0]),
            frame_contact_pts=[pts[s:e] for s, e in zip(starts, ends)],
            frame_vertex_indices=[vtx[s:e] for s, e in zip(starts, ends)],
            frame_depths=[depth[s:e] for s, e in zip(starts, ends)],
            frame_is_measured=[measured[s:e] for s, e in zip(starts, ends)],
            frame_spikes=group_df[NERVE_SPIKE_COL].to_numpy(dtype=bool),
            frame_iff=group_df[NERVE_FREQ_COL].to_numpy(dtype=np.float64),
        ))
    return events


def load_playback_data(
    series_csv_path: Path,
    forearm_ply_path: Path,
    *,
    depth_blocks_dir: Path,
    session_id: str,
) -> PlaybackData:
    """Load per-touch data at 1kHz frame rate from *series_csv_path* + *forearm_ply_path*.

    Each CSV row of a touch becomes one frame. Its contact points are the entries
    of the block's **interpolated contact depth field** on that row, joined on
    (``block_order_id``, ``block_row``): position, ``vertex_id``,
    ``signed_depth_mm`` and ``is_measured`` all come off the same entries, in file
    order, measured duplicates included. A row without entries has no contact and
    gets empty arrays — onset, offset, frame-skip and no-contact gaps are not
    filled, and nothing is forward-filled. Nothing is re-snapped to the mesh.

    Depth is carried **verbatim** (negative is penetrating); the weighting stage
    owns the negation (``penetration_mm``).

    Parameters
    ----------
    depth_blocks_dir:
        The configured blocks stage directory holding the block CSVs and their
        interpolated depth fields, composed by the caller from the session merged
        root and config. This module composes no path fragment from repo knowledge.
    session_id:
        Session identifier, for diagnostics.

    Raises ``ValueError`` on missing columns, a missing or non-integer
    ``block_row``, a touch spanning two block files, a block id that disagrees with
    its file, a forearm that is not the parquet's reference, or any contract
    violation of the parquet; ``FileNotFoundError`` when a block parquet is absent.
    """
    t_session = time.perf_counter()
    depth_blocks_dir = Path(depth_blocks_dir)
    cached = _load_playback_cache(series_csv_path, forearm_ply_path, depth_blocks_dir)
    if cached is not None:
        print(
            f"{_ts()} | [Touch Playback] [{series_csv_path.stem}]: cache hit "
            f"({time.perf_counter() - t_session:.2f}s)",
            flush=True,
        )
        return cached

    tag = series_csv_path.stem
    print(f"{_ts()} | [Touch Playback] [{tag}] ({session_id}): computing (cache miss)...",
          flush=True)

    t = time.perf_counter()
    # block_order_id is a zero-padded label ('04') and half of the join key.
    df = pd.read_csv(series_csv_path, dtype={"block_order_id": str})
    print(
        f"{_ts()} | [Touch Playback] [{tag}]   CSV read: {time.perf_counter() - t:.1f}s  "
        f"rows={len(df)}",
        flush=True,
    )
    missing_cols = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"load_playback_data: required column(s) missing from {series_csv_path}: "
            f"{missing_cols}"
        )

    df = df[(df["trial_id"] > 0) & (df["single_touch_id"] > 0)].reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"load_playback_data: no rows with trial_id > 0 and single_touch_id > 0 "
            f"in {series_csv_path}"
        )
    for col in ("block_order_id", SOURCE_BLOCK_FILE_COL):
        if df[col].isna().any():
            raise ValueError(
                f"load_playback_data: {col} is NaN for {int(df[col].isna().sum())} "
                f"touch row(s) in {series_csv_path}"
            )
    require_block_row_column(df, f"load_playback_data ({series_csv_path})")

    touch_keys = ["block_order_id", "trial_id", "single_touch_id"]
    files_per_touch = df.groupby(touch_keys)[SOURCE_BLOCK_FILE_COL].nunique()
    if (files_per_touch != 1).any():
        bad = files_per_touch[files_per_touch != 1].index[0]
        raise ValueError(
            f"load_playback_data: touch (block={bad[0]}, trial={bad[1]}, touch={bad[2]}) "
            f"spans several {SOURCE_BLOCK_FILE_COL!r} values in {series_csv_path}. One "
            f"touch must come from exactly one block."
        )

    t = time.perf_counter()
    vertices = load_forearm_vertices(forearm_ply_path)
    if vertices is None:
        raise ValueError(
            f"load_playback_data: could not load forearm vertices from {forearm_ply_path}"
        )
    vertex_colors = load_forearm_vertex_colors(forearm_ply_path)
    print(
        f"{_ts()} | [Touch Playback] [{tag}]   forearm mesh: {time.perf_counter() - t:.1f}s  "
        f"verts={len(vertices)}  colors={'yes' if vertex_colors is not None else 'none'}",
        flush=True,
    )

    # One block at a time: read only that block's touch rows off its parquet, build
    # its touches, release the block's parquet columns with the next iteration.
    t = time.perf_counter()
    touches_by_block_trial: dict[tuple[str, int], list[TouchEvent]] = {}
    provenance: list[DepthFieldProvenance] = []
    for source_block_file, block_df in df.groupby(SOURCE_BLOCK_FILE_COL, sort=True):
        block_ids = block_df["block_order_id"].unique()
        if len(block_ids) != 1:
            raise ValueError(
                f"load_playback_data: {SOURCE_BLOCK_FILE_COL}={source_block_file!r} "
                f"carries block_order_id values {sorted(block_ids)} in {series_csv_path}."
            )
        rows = block_df[BLOCK_ROW_COL].to_numpy(dtype=np.int64)
        unique_rows = np.unique(rows)
        if len(unique_rows) != len(rows):
            raise ValueError(
                f"load_playback_data: {len(rows) - len(unique_rows)} duplicated "
                f"{BLOCK_ROW_COL} value(s) in block {source_block_file!r} of "
                f"{series_csv_path}; each CSV row has one position in its block."
            )
        contacts = load_block_contacts(
            depth_blocks_dir, str(source_block_file), str(block_ids[0]), unique_rows,
            len(vertices), with_geometry=True,
        )
        provenance.append(DepthFieldProvenance(
            source_block_file=str(source_block_file),
            sidecar_path=str(contacts.parquet_path),
            coordinate_space=contacts.coordinate_space,
        ))
        for event in _touch_events_of_block(block_df, contacts, series_csv_path):
            touches_by_block_trial.setdefault(
                (event.block_order_id, event.trial_id), []
            ).append(event)
    print(
        f"{_ts()} | [Touch Playback] [{tag}]   depth-field join: "
        f"{time.perf_counter() - t:.1f}s",
        flush=True,
    )

    if not touches_by_block_trial:
        raise ValueError(
            f"load_playback_data: no touch events found after filtering for {series_csv_path}"
        )
    result = _assemble(
        touches_by_block_trial,
        PlaybackSessionData(forearm_vertices=vertices, forearm_vertex_colors=vertex_colors),
        provenance,
    )

    t = time.perf_counter()
    _save_playback_cache(series_csv_path, result)
    print(
        f"{_ts()} | [Touch Playback] [{tag}]   cache saved: {time.perf_counter() - t:.1f}s",
        flush=True,
    )
    total_touches = sum(len(v) for v in touches_by_block_trial.values())
    print(
        f"{_ts()} | [Touch Playback] [{tag}]: done in "
        f"{time.perf_counter() - t_session:.1f}s  "
        f"blocks={len(result.block_order_ids)}  touches={total_touches}",
        flush=True,
    )
    return result
