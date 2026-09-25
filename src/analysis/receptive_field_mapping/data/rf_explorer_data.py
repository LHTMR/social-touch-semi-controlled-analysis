"""Per-frame data model and loader for the RF Feature-Space Explorer GUI."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import time
from datetime import datetime

import numpy as np
import pandas as pd

from .interpolated_contacts import (
    BLOCK_ROW_COL,
    SOURCE_BLOCK_FILE_COL,
    load_block_contacts,
    require_block_row_column,
)
from .rf_data_loader import load_forearm_vertices
from .rf_extraction_io import RF_CAMERA_SETTINGS_FILENAME, load_rf_camera_rotation
from analysis.pipeline.shared_constants import NERVE_SPIKE_COL, NERVE_FREQ_COL

logger = logging.getLogger(__name__)

# v2: ``cp_vertex_idx`` comes off the interpolated contact depth field, joined on
# (block_order_id, block_row), instead of KDTree snapping of forward-filled
# contact_points with a 15 mm cut-off. Unversioned (v1) caches are not reused.
_EXPLORER_CACHE_SCHEMA_VERSION = 2

_REQUIRED_COLUMNS = (
    "block_order_id",
    "pressure",
    "hand_velocity_signed",
    "gesture_type",
    NERVE_SPIKE_COL,
    NERVE_FREQ_COL,
    BLOCK_ROW_COL,
    SOURCE_BLOCK_FILE_COL,
)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


@dataclass
class ExplorerSessionData:
    forearm_vertices: np.ndarray
    tangent_rotation: np.ndarray


@dataclass
class ExplorerData:
    """Per-frame scatter data and per-contact-point vertex mapping.

    Source-frame arrays (``pressure``, ``velocity_signed``, ``gesture_types``,
    ``spikes``, ``iff``) are indexed 0 … n_frames-1: one per CSV row that has at
    least one contact.

    Contact-point arrays (``cp_frame_idx``, ``cp_vertex_idx``) have length
    n_contact_pts ≥ n_frames.  ``cp_frame_idx[i]`` is the index into the
    source-frame arrays for contact point ``i``; ``cp_vertex_idx[i]`` is its
    ``vertex_id`` in the interpolated contact depth field.
    """

    pressure: np.ndarray
    velocity_signed: np.ndarray
    gesture_types: np.ndarray
    spikes: np.ndarray
    iff: np.ndarray
    cp_frame_idx: np.ndarray
    cp_vertex_idx: np.ndarray
    session_data: ExplorerSessionData
    depth_field_paths: list                  # list[str], one per block read
    coordinate_spaces: list                  # list[str], declared, aligned with the above

    @property
    def n_frames(self) -> int:
        return len(self.pressure)


# ------------------------------------------------------------------
# Sidecar cache helpers
# ------------------------------------------------------------------

def _explorer_cache_path(cache_dir: Path, series_csv_path: Path) -> Path:
    """Return the .npz cache path for *series_csv_path* inside *cache_dir*."""
    return Path(cache_dir) / f"{series_csv_path.stem}_explorer_cache.npz"


def _save_explorer_cache(cache_path: Path, data: ExplorerData) -> None:
    """Persist *data* to the compressed .npz cache at *cache_path*.

    gesture_types (object array of strings) are encoded as integer codes plus a
    labels array so they survive the round-trip through numpy's .npz format.
    A failed write raises: the cache directory is supplied by the caller and
    must be writable.
    """
    unique_labels, codes = np.unique(data.gesture_types, return_inverse=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        cache_schema_version=np.array(_EXPLORER_CACHE_SCHEMA_VERSION, dtype=np.int64),
        depth_field_paths=np.array(data.depth_field_paths, dtype=str),
        coordinate_spaces=np.array(data.coordinate_spaces, dtype=str),
        pressure=data.pressure,
        velocity_signed=data.velocity_signed,
        gesture_type_codes=codes.astype(np.int32),
        gesture_type_labels=np.array(unique_labels, dtype=str),
        spikes=data.spikes,
        iff=data.iff,
        cp_frame_idx=data.cp_frame_idx,
        cp_vertex_idx=data.cp_vertex_idx,
        forearm_vertices=data.session_data.forearm_vertices,
        tangent_rotation=data.session_data.tangent_rotation,
    )


def _load_explorer_cache(
    cache_path: Path,
    series_csv_path: Path,
    forearm_ply_path: Path,
    camera_settings_json: Path,
    depth_blocks_dir: Path,
) -> Optional[ExplorerData]:
    """Load the .npz cache at *cache_path* when it is fresh.

    Returns an ``ExplorerData`` on a valid cache hit, or ``None`` when:
    - the cache file does not exist,
    - the cache is older than any source file (mtime check),
    - the loaded arrays have unexpected shapes (raises ``ValueError``).

    A ``ValueError`` on shape mismatch propagates to the caller so that corrupt
    cache files fail loudly rather than silently returning wrong data.

    Raises ``FileNotFoundError`` when *camera_settings_json* is missing: the
    camera rotation is an input of the cache, so freshness cannot be judged
    without it (run ``spatial_set_camera`` first).
    """
    if not camera_settings_json.exists():
        raise FileNotFoundError(
            f"_load_explorer_cache: camera settings not found: {camera_settings_json}. "
            f"Run 'spatial_set_camera' first."
        )

    if not cache_path.exists():
        return None

    cache_mtime = cache_path.stat().st_mtime
    csv_mtime = series_csv_path.stat().st_mtime
    ply_mtime = forearm_ply_path.stat().st_mtime
    cam_mtime = camera_settings_json.stat().st_mtime

    if cache_mtime < max(csv_mtime, ply_mtime, cam_mtime):
        logger.debug(
            "_load_explorer_cache: stale cache for %s — recomputing", series_csv_path.name
        )
        return None

    npz = np.load(cache_path, allow_pickle=True)

    if ("cache_schema_version" not in npz
            or int(npz["cache_schema_version"]) != _EXPLORER_CACHE_SCHEMA_VERSION):
        logger.debug(
            "_load_explorer_cache: schema version mismatch for %s — recomputing",
            series_csv_path.name,
        )
        return None

    depth_field_paths = [str(p) for p in npz["depth_field_paths"]]
    coordinate_spaces = [str(s) for s in npz["coordinate_spaces"]]
    if len(depth_field_paths) != len(coordinate_spaces):
        raise ValueError(
            f"_load_explorer_cache: depth-field provenance arrays disagree in length: "
            f"{cache_path}"
        )
    for parquet in map(Path, depth_field_paths):
        if parquet.parent != Path(depth_blocks_dir):
            return None
        if not parquet.exists() or parquet.stat().st_mtime > cache_mtime:
            return None

    pressure = npz["pressure"]
    velocity_signed = npz["velocity_signed"]
    gesture_type_codes = npz["gesture_type_codes"]
    gesture_type_labels = npz["gesture_type_labels"]
    spikes = npz["spikes"]
    iff = npz["iff"]
    cp_frame_idx = npz["cp_frame_idx"]
    cp_vertex_idx = npz["cp_vertex_idx"]
    forearm_vertices = npz["forearm_vertices"]
    tangent_rotation = npz["tangent_rotation"]

    # Validate frame-level arrays before trusting the cache.
    n = len(pressure)
    for name, arr in [
        ("velocity_signed", velocity_signed),
        ("gesture_type_codes", gesture_type_codes),
        ("spikes", spikes),
        ("iff", iff),
    ]:
        if arr.ndim != 1 or len(arr) != n:
            raise ValueError(
                f"_load_explorer_cache: cached array '{name}' has shape {arr.shape}, "
                f"expected 1-D array of length {n}: {cache_path}"
            )

    # Validate contact-point arrays (lengths must agree with each other but
    # are ≥ n_frames, so we cannot check against n directly).
    if cp_frame_idx.ndim != 1:
        raise ValueError(
            f"_load_explorer_cache: cached 'cp_frame_idx' has shape {cp_frame_idx.shape}, "
            f"expected 1-D array: {cache_path}"
        )
    if cp_vertex_idx.ndim != 1 or len(cp_vertex_idx) != len(cp_frame_idx):
        raise ValueError(
            f"_load_explorer_cache: cached 'cp_vertex_idx' has shape {cp_vertex_idx.shape}, "
            f"expected 1-D array of length {len(cp_frame_idx)}: {cache_path}"
        )

    if forearm_vertices.ndim != 2 or forearm_vertices.shape[1] != 3:
        raise ValueError(
            f"_load_explorer_cache: cached 'forearm_vertices' has shape "
            f"{forearm_vertices.shape} (expected (N, 3)): {cache_path}"
        )
    if tangent_rotation.ndim != 2 or tangent_rotation.shape != (3, 3):
        raise ValueError(
            f"_load_explorer_cache: cached 'tangent_rotation' has shape "
            f"{tangent_rotation.shape} (expected (3, 3)): {cache_path}"
        )

    gesture_types = gesture_type_labels[gesture_type_codes]

    session_data = ExplorerSessionData(
        forearm_vertices=forearm_vertices,
        tangent_rotation=tangent_rotation,
    )
    return ExplorerData(
        pressure=pressure,
        velocity_signed=velocity_signed,
        gesture_types=gesture_types,
        spikes=spikes,
        iff=iff.astype(np.float64),
        cp_frame_idx=cp_frame_idx.astype(np.int64),
        cp_vertex_idx=cp_vertex_idx.astype(np.int64),
        session_data=session_data,
        depth_field_paths=depth_field_paths,
        coordinate_spaces=coordinate_spaces,
    )


def load_explorer_data(
    series_csv_path: Path,
    forearm_ply_path: Path,
    camera_settings_dir: Path,
    cache_dir: Path,
    *,
    depth_blocks_dir: Path,
) -> ExplorerData:
    """Per-frame scatter data and per-contact-point vertex ids for the RF explorer.

    One source frame per CSV row that has at least one entry in its block's
    interpolated contact depth field (joined on ``block_order_id``,
    ``block_row``); one contact point per entry, carrying that entry's
    ``vertex_id``. No nearest-vertex snapping, no distance cut-off, no
    forward-fill: rows without entries are not frames. *depth_blocks_dir* is the
    configured blocks stage directory under the session merged root.

    *camera_settings_dir* is the resolved ``spatial_set_camera`` folder holding
    ``rf_camera_settings.json``; *cache_dir* is the resolved explorer-cache
    folder the ``.npz`` is read from and written to. Both are supplied by the
    caller — this loader does not know the output layout.

    Raises ``ValueError`` on missing columns, a session without contacts or any
    depth-field contract violation; ``FileNotFoundError`` for a missing parquet.
    """
    session_id = series_csv_path.stem.removesuffix("_series_augmented")
    camera_settings_json = Path(camera_settings_dir) / RF_CAMERA_SETTINGS_FILENAME
    cache_path = _explorer_cache_path(cache_dir, series_csv_path)
    depth_blocks_dir = Path(depth_blocks_dir)

    t_session = time.perf_counter()
    cached = _load_explorer_cache(
        cache_path, series_csv_path, forearm_ply_path, camera_settings_json,
        depth_blocks_dir,
    )
    if cached is not None:
        print(f"{_ts()} | [RF Explorer] [{series_csv_path.stem}]: cache hit ({time.perf_counter() - t_session:.2f}s)", flush=True)
        return cached

    tag = series_csv_path.stem
    print(f"{_ts()} | [RF Explorer] [{tag}]: computing (cache miss)...", flush=True)
    t = time.perf_counter()
    # block_order_id is a zero-padded label ('04') and half of the join key.
    df = pd.read_csv(series_csv_path, dtype={"block_order_id": str})
    print(f"{_ts()} | [RF Explorer] [{tag}]   CSV read: {time.perf_counter() - t:.1f}s  rows={len(df)}", flush=True)

    missing_cols = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"load_explorer_data: required column(s) missing from {series_csv_path}: "
            f"{missing_cols}"
        )
    for col in ("block_order_id", SOURCE_BLOCK_FILE_COL):
        if df[col].isna().any():
            raise ValueError(
                f"load_explorer_data: {col} is NaN for {int(df[col].isna().sum())} "
                f"row(s) in {series_csv_path}"
            )
    require_block_row_column(df, f"load_explorer_data ({series_csv_path})")

    t = time.perf_counter()
    vertices = load_forearm_vertices(forearm_ply_path)
    if vertices is None:
        raise ValueError(
            f"load_explorer_data: could not load forearm vertices from {forearm_ply_path}"
        )
    print(f"{_ts()} | [RF Explorer] [{tag}]   forearm mesh: {time.perf_counter() - t:.1f}s  verts={len(vertices)}", flush=True)

    # --- Join every row to its block's interpolated depth field ---
    t = time.perf_counter()
    positions_parts: list[np.ndarray] = []   # df positions of rows with contact
    counts_parts: list[np.ndarray] = []      # entries per such row
    vertex_parts: list[np.ndarray] = []      # their vertex ids, row by row
    depth_field_paths: list[str] = []
    coordinate_spaces: list[str] = []
    for source_block_file, block_df in df.groupby(SOURCE_BLOCK_FILE_COL, sort=True):
        block_ids = block_df["block_order_id"].unique()
        if len(block_ids) != 1:
            raise ValueError(
                f"load_explorer_data: {SOURCE_BLOCK_FILE_COL}={source_block_file!r} "
                f"carries block_order_id values {sorted(block_ids)} in {series_csv_path}."
            )
        rows = block_df[BLOCK_ROW_COL].to_numpy(dtype=np.int64)
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        if len(sorted_rows) > 1 and (np.diff(sorted_rows) == 0).any():
            raise ValueError(
                f"load_explorer_data: duplicated {BLOCK_ROW_COL} value(s) in block "
                f"{source_block_file!r} of {series_csv_path}."
            )
        contacts = load_block_contacts(
            depth_blocks_dir, str(source_block_file), str(block_ids[0]), sorted_rows,
            len(vertices), with_geometry=False,
        )
        depth_field_paths.append(str(contacts.parquet_path))
        coordinate_spaces.append(contacts.coordinate_space)
        starts, ends = contacts.bounds(rows)          # in CSV order
        counts = (ends - starts).astype(np.int64)
        has = counts > 0
        positions = block_df.index.to_numpy()[has]
        positions_parts.append(positions)
        counts_parts.append(counts[has])
        vertex_parts.extend(
            contacts.vertex_id[s:e].astype(np.int64) for s, e in zip(starts[has], ends[has])
        )
    print(f"{_ts()} | [RF Explorer] [{tag}]   depth-field join: {time.perf_counter() - t:.1f}s", flush=True)

    positions = np.concatenate(positions_parts) if positions_parts else np.empty(0, np.int64)
    if len(positions) == 0:
        raise ValueError(
            f"load_explorer_data: no row of {series_csv_path} has an entry in its "
            f"interpolated contact depth field."
        )
    counts = np.concatenate(counts_parts)
    # Back to CSV row order: frames are sorted by their position in the CSV.
    frame_order = np.argsort(positions, kind="stable")
    positions = positions[frame_order]
    counts = counts[frame_order]
    cp_vertex_idx = np.concatenate([vertex_parts[i] for i in frame_order])
    cp_frame_idx = np.repeat(np.arange(len(positions), dtype=np.int64), counts)

    frames = df.loc[positions]
    pressure = frames["pressure"].to_numpy(dtype=np.float64)
    velocity_signed = frames["hand_velocity_signed"].to_numpy(dtype=np.float64)
    gesture_types = frames["gesture_type"].to_numpy(dtype=object)
    spikes = frames[NERVE_SPIKE_COL].to_numpy(dtype=bool)
    iff = frames[NERVE_FREQ_COL].to_numpy(dtype=np.float64)

    t = time.perf_counter()
    rotation = load_rf_camera_rotation(camera_settings_dir, session_id)
    rotated_vertices = (rotation @ vertices.T).T
    print(f"{_ts()} | [RF Explorer] [{tag}]   rotation: {time.perf_counter() - t:.1f}s", flush=True)

    result = ExplorerData(
        pressure=pressure,
        velocity_signed=velocity_signed,
        gesture_types=gesture_types,
        spikes=spikes,
        iff=iff,
        cp_frame_idx=cp_frame_idx,
        cp_vertex_idx=cp_vertex_idx,
        session_data=ExplorerSessionData(
            forearm_vertices=rotated_vertices,
            tangent_rotation=rotation,
        ),
        depth_field_paths=depth_field_paths,
        coordinate_spaces=coordinate_spaces,
    )

    t = time.perf_counter()
    _save_explorer_cache(cache_path, result)
    print(f"{_ts()} | [RF Explorer] [{tag}]   cache saved: {time.perf_counter() - t:.1f}s", flush=True)

    print(
        f"{_ts()} | [RF Explorer] [{tag}]: done in "
        f"{time.perf_counter() - t_session:.1f}s  frames={len(result.pressure)}  "
        f"contact_pts={len(result.cp_frame_idx)}",
        flush=True,
    )
    return result
