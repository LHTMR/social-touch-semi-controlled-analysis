"""Per-touch population data model and loader for the Touch Population Explorer GUI.

Groups 1kHz frame-level contact points, IFF, and spike values by single touch
and stores them in flat numpy arrays for vectorised heatmap aggregation. The
contact vertices of each CSV row are the interpolated contact depth field's
entries on that row, joined on (``block_order_id``, ``block_row``) — see
:mod:`.interpolated_contacts`. There is no nearest-vertex snapping and no
forward-fill: a row without entries has no contact.
"""

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from .interpolated_contacts import (
    BLOCK_ROW_COL,
    SOURCE_BLOCK_FILE_COL,
    load_block_contacts,
    require_block_row_column,
)
from .rf_data_loader import load_forearm_vertices
from analysis.pipeline.shared_constants import (
    NERVE_SPIKE_COL,
    NERVE_FREQ_COL,
    require_single_touch_rf_estimator,
)
from analysis.touch_analytics.non_feature_columns import raise_on_non_feature_summary_columns

logger = logging.getLogger(__name__)

# v7: contact vertices come off the interpolated contact depth field instead of
# KDTree snapping of forward-filled contact_points (15 mm cut-off); a v6 cache is a
# different answer on every gap row and at every touch boundary.
# v8: a Stage 3 summary newer than the cache now invalidates it, so a v7 cache may
# hold features from before contact_depth_along_normal existed.
_CACHE_SCHEMA_VERSION = 8

_REQUIRED_COLUMNS = (
    "block_order_id",
    "trial_id",
    "single_touch_id",
    NERVE_SPIKE_COL,
    NERVE_FREQ_COL,
    "gesture_type",
    BLOCK_ROW_COL,
    SOURCE_BLOCK_FILE_COL,
)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------

@dataclass
class PopulationData:
    """All-numpy data model for the Touch Population Explorer.

    Per-touch arrays have length T (one entry per single touch).
    Per-contact-point arrays have length C (all touches concatenated).
    """

    # Session geometry
    forearm_vertices: np.ndarray        # (V, 3) raw mesh

    # Per-touch arrays (length T = n_touches)
    touch_triple_keys: np.ndarray       # (T, 3) int64 — (block_order_id, trial_id, single_touch_id)
    gesture_types: np.ndarray           # (T,) object — gesture type strings
    spike_elicited: np.ndarray          # (T,) bool

    # Features from Stage 3 CSVs (optional; empty when not available)
    feature_names: list                  # list[str], length F
    feature_matrix: np.ndarray          # (T, F) float64

    # Per-contact-point flat arrays (all touches concatenated, length C)
    cp_vertex_idx: np.ndarray           # (C,) int64 — forearm vertex per contact pt
    cp_touch_idx: np.ndarray            # (C,) int64 — owning touch index (0..T-1)
    cp_iff: np.ndarray                  # (C,) float32 — IFF at that frame
    cp_spike: np.ndarray                # (C,) bool — spike at that frame

    # Provenance, one entry per block: the interpolated depth field read and the
    # coordinate space its metadata declares ('rf_centered' or 'pca_calibrated').
    depth_field_paths: list             # list[str]
    coordinate_spaces: list             # list[str], aligned with depth_field_paths

    def get_feature_array(self, name: str) -> np.ndarray:
        """Return the per-touch array for *name*.

        Names are looked up in ``feature_names`` (sourced from Stage 3 CSVs).
        Raises ``KeyError`` if *name* is not recognised.
        """
        if name in self.feature_names:
            col = self.feature_names.index(name)
            return self.feature_matrix[:, col]
        raise KeyError(
            f"get_feature_array: unknown feature '{name}'. "
            f"Available: {self.feature_names if self.feature_names else '(none — run Stage 3 feature extraction)'}"
        )


class ViewerSessionData(NamedTuple):
    """Lightweight data for the RF Camera Settings viewer."""
    forearm_vertices: np.ndarray
    vertex_contact_count: Optional[np.ndarray]


# ------------------------------------------------------------------
# Sidecar cache helpers
# ------------------------------------------------------------------

def _population_cache_path(series_csv_path: Path) -> Path:
    return series_csv_path.parent / f"{series_csv_path.stem}_population_cache.npz"


def _save_population_cache(series_csv_path: Path, data: PopulationData) -> None:
    """Persist *data* to a compressed .npz sidecar next to *series_csv_path*.

    gesture_types (object array of strings) are encoded as integer codes + labels
    so they survive the numpy .npz round-trip.  A failed write raises: the
    sidecar sits next to the series CSV, whose directory must be writable.
    """
    cache_path = _population_cache_path(series_csv_path)

    unique_labels, codes = np.unique(data.gesture_types, return_inverse=True)
    feature_names_arr = np.array(data.feature_names, dtype=str)

    np.savez_compressed(
        cache_path,
        cache_schema_version=np.array(_CACHE_SCHEMA_VERSION, dtype=np.int64),
        forearm_vertices=data.forearm_vertices,
        touch_triple_keys=data.touch_triple_keys,
        gesture_type_codes=codes.astype(np.int32),
        gesture_type_labels=np.array(unique_labels, dtype=str),
        spike_elicited=data.spike_elicited,
        feature_names=feature_names_arr,
        feature_matrix=data.feature_matrix,
        cp_vertex_idx=data.cp_vertex_idx,
        cp_touch_idx=data.cp_touch_idx,
        cp_iff=data.cp_iff,
        cp_spike=data.cp_spike,
        vertex_contact_count=np.bincount(
            data.cp_vertex_idx, minlength=len(data.forearm_vertices),
        ).astype(np.float64),
        depth_field_paths=np.array(data.depth_field_paths, dtype=str),
        coordinate_spaces=np.array(data.coordinate_spaces, dtype=str),
    )


def _stage3_csv_paths(touch_features_dir: Path, series_csv_path: Path) -> list[Path]:
    """Return the Stage 3 summary CSVs of the session of *series_csv_path*."""
    session_stem = series_csv_path.stem.removesuffix('_series_augmented')
    return list(touch_features_dir.rglob(f"{session_stem}*.csv"))


def _load_population_cache(
    series_csv_path: Path,
    forearm_ply_path: Path,
    depth_blocks_dir: Path,
    touch_features_dir: Optional[Path],
) -> Optional[PopulationData]:
    """Load the .npz sidecar cache for *series_csv_path* when it is fresh.

    Returns a ``PopulationData`` on a valid cache hit, or ``None`` when:
    - the cache file does not exist,
    - the cache is older than either source file or any depth-field parquet it
      was built from (mtime check), or was built from another blocks directory,
    - *touch_features_dir* is given and a Stage 3 CSV of this session in it is
      newer than the cache,
    - the schema version does not match.

    ``None`` for *touch_features_dir* means the caller needs no Stage 3 features,
    so their file times are not compared.

    Raises ``ValueError`` on shape mismatches (corrupt cache).
    """
    cache_path = _population_cache_path(series_csv_path)

    if not cache_path.exists():
        return None

    cache_mtime = cache_path.stat().st_mtime
    source_mtimes = [
        series_csv_path.stat().st_mtime,
        forearm_ply_path.stat().st_mtime,
    ]
    if touch_features_dir is not None:
        source_mtimes.extend(
            p.stat().st_mtime
            for p in _stage3_csv_paths(touch_features_dir, series_csv_path)
        )

    if cache_mtime < max(source_mtimes):
        logger.debug(
            "_load_population_cache: stale cache for %s — recomputing",
            series_csv_path.name,
        )
        return None

    npz = np.load(cache_path, allow_pickle=True)

    if "cache_schema_version" not in npz or int(npz["cache_schema_version"]) != _CACHE_SCHEMA_VERSION:
        logger.debug(
            "_load_population_cache: schema version mismatch for %s — recomputing",
            series_csv_path.name,
        )
        return None

    required_keys = (
        "forearm_vertices",
        "touch_triple_keys",
        "gesture_type_codes", "gesture_type_labels",
        "spike_elicited",
        "feature_names", "feature_matrix",
        "cp_vertex_idx", "cp_touch_idx", "cp_iff", "cp_spike",
        "depth_field_paths", "coordinate_spaces",
    )
    missing = [k for k in required_keys if k not in npz]
    if missing:
        raise ValueError(
            f"_load_population_cache: cache declares schema version "
            f"{_CACHE_SCHEMA_VERSION} but lacks {missing}: {cache_path}"
        )

    depth_field_paths = [str(p) for p in npz["depth_field_paths"]]
    coordinate_spaces = [str(s) for s in npz["coordinate_spaces"]]
    if len(depth_field_paths) != len(coordinate_spaces):
        raise ValueError(
            f"_load_population_cache: depth-field provenance arrays disagree in "
            f"length: {cache_path}"
        )
    for parquet in map(Path, depth_field_paths):
        if parquet.parent != Path(depth_blocks_dir):
            return None
        if not parquet.exists() or parquet.stat().st_mtime > cache_mtime:
            return None

    forearm_vertices = npz["forearm_vertices"]
    touch_triple_keys = npz["touch_triple_keys"]
    gesture_type_codes = npz["gesture_type_codes"]
    gesture_type_labels = npz["gesture_type_labels"]
    spike_elicited = npz["spike_elicited"]
    feature_names_arr = npz["feature_names"]
    feature_matrix = npz["feature_matrix"]
    cp_vertex_idx = npz["cp_vertex_idx"]
    cp_touch_idx = npz["cp_touch_idx"]
    cp_iff = npz["cp_iff"]
    cp_spike = npz["cp_spike"]

    if forearm_vertices.ndim != 2 or forearm_vertices.shape[1] != 3:
        raise ValueError(
            f"_load_population_cache: 'forearm_vertices' has shape "
            f"{forearm_vertices.shape} (expected (V, 3)): {cache_path}"
        )

    T = len(spike_elicited)

    if touch_triple_keys.ndim != 2 or touch_triple_keys.shape != (T, 3):
        raise ValueError(
            f"_load_population_cache: 'touch_triple_keys' has shape "
            f"{touch_triple_keys.shape} (expected ({T}, 3)): {cache_path}"
        )

    for arr_name, arr in [
        ("gesture_type_codes", gesture_type_codes),
        ("spike_elicited", spike_elicited),
    ]:
        if arr.ndim != 1 or len(arr) != T:
            raise ValueError(
                f"_load_population_cache: '{arr_name}' has shape {arr.shape}, "
                f"expected ({T},): {cache_path}"
            )

    C = len(cp_vertex_idx)
    for arr_name, arr in [
        ("cp_touch_idx", cp_touch_idx),
        ("cp_iff", cp_iff),
        ("cp_spike", cp_spike),
    ]:
        if arr.ndim != 1 or len(arr) != C:
            raise ValueError(
                f"_load_population_cache: '{arr_name}' has shape {arr.shape}, "
                f"expected ({C},): {cache_path}"
            )

    F = len(feature_names_arr)
    if feature_matrix.ndim != 2 or feature_matrix.shape != (T, F):
        raise ValueError(
            f"_load_population_cache: 'feature_matrix' has shape "
            f"{feature_matrix.shape} (expected ({T}, {F})): {cache_path}"
        )

    gesture_types = gesture_type_labels[gesture_type_codes]
    feature_names = [str(n) for n in feature_names_arr]

    return PopulationData(
        forearm_vertices=forearm_vertices.astype(np.float64, copy=False),
        touch_triple_keys=touch_triple_keys.astype(np.int64, copy=False),
        gesture_types=gesture_types.astype(object),
        spike_elicited=spike_elicited.astype(bool, copy=False),
        feature_names=feature_names,
        feature_matrix=feature_matrix.astype(np.float64, copy=False),
        cp_vertex_idx=cp_vertex_idx.astype(np.int64, copy=False),
        cp_touch_idx=cp_touch_idx.astype(np.int64, copy=False),
        cp_iff=cp_iff.astype(np.float32, copy=False),
        cp_spike=cp_spike.astype(bool, copy=False),
        depth_field_paths=depth_field_paths,
        coordinate_spaces=coordinate_spaces,
    )


def _ranges_to_index(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Concatenate ``arange(s, e)`` for every ``(s, e)`` pair, vectorised."""
    counts = (ends - starts).astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    offsets = np.zeros(len(counts), dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])
    return np.repeat(starts.astype(np.int64) - offsets, counts) + np.arange(total, dtype=np.int64)


def load_viewer_session_data(
    series_csv_path: Path,
    forearm_ply_path: Path,
) -> ViewerSessionData:
    """Load only the data needed by RFCameraSettingsViewer.

    Loads forearm_vertices (~240 KB) and a per-vertex contact-count heatmap
    (~80 KB).  Never loads the full cp_* arrays unless falling back from a
    cache that lacks the precomputed vertex_contact_count.
    """
    vertices = load_forearm_vertices(forearm_ply_path)
    if vertices is None:
        raise ValueError(
            f"load_viewer_session_data: could not load forearm from {forearm_ply_path}"
        )
    V = len(vertices)

    cache_path = _population_cache_path(series_csv_path)
    if not cache_path.exists():
        logger.warning(
            "load_viewer_session_data: no cache for %s — showing mesh without heatmap",
            series_csv_path.name,
        )
        return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=None)

    npz = np.load(cache_path, allow_pickle=True)

    if "cache_schema_version" not in npz or int(npz["cache_schema_version"]) != _CACHE_SCHEMA_VERSION:
        logger.warning(
            "load_viewer_session_data: schema mismatch for %s — showing mesh without heatmap",
            series_csv_path.name,
        )
        return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=None)

    if "vertex_contact_count" in npz:
        vcc = npz["vertex_contact_count"].astype(np.float64)
        if vcc.shape != (V,):
            raise ValueError(
                f"load_viewer_session_data: 'vertex_contact_count' shape {vcc.shape} "
                f"!= ({V},) in {cache_path}"
            )
        return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=vcc)

    if "cp_vertex_idx" in npz:
        try:
            cp_vertex_idx = npz["cp_vertex_idx"].astype(np.int64)
            vcc = np.bincount(cp_vertex_idx, minlength=V).astype(np.float64)
            del cp_vertex_idx
            return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=vcc)
        except MemoryError:
            logger.warning(
                "load_viewer_session_data: MemoryError loading cp_vertex_idx for %s "
                "— showing mesh without heatmap",
                series_csv_path.name,
            )
            return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=None)

    logger.warning(
        "load_viewer_session_data: cache has neither vertex_contact_count nor "
        "cp_vertex_idx for %s — showing mesh without heatmap",
        series_csv_path.name,
    )
    return ViewerSessionData(forearm_vertices=vertices, vertex_contact_count=None)


# ------------------------------------------------------------------
# Stage 3 CSV merge
# ------------------------------------------------------------------

def _merge_stage3_features(
    touch_keys: np.ndarray,
    touch_features_dir: Path,
    series_csv_path: Path,
) -> tuple[list, np.ndarray]:
    """Scan *touch_features_dir* recursively for CSVs matching the session and merge on touch key.

    Returns ``(feature_names, feature_matrix)`` where
    ``feature_matrix`` has shape ``(T, F)`` with ``T = len(touch_keys)``
    and ``F = len(feature_names)``.

    Touch keys are matched on ``(trial_id, single_touch_id)`` columns.
    Rows in Stage 3 CSVs that do not match a touch key are silently skipped.
    On any error, logs a warning and returns an empty result rather than raising,
    because Stage 3 enrichment is explicitly optional. The exception is a summary
    holding a non-feature column: it was written by older code, so that raises.
    """
    T = len(touch_keys)

    candidates = _stage3_csv_paths(touch_features_dir, series_csv_path)
    if not candidates:
        logger.debug(
            "_merge_stage3_features: no Stage 3 CSVs for '%s' in %s",
            series_csv_path.name, touch_features_dir,
        )
        return [], np.empty((T, 0), dtype=np.float64)

    merged_dfs = []
    for csv_path in candidates:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            logger.warning(
                "_merge_stage3_features: could not read %s — %s", csv_path, exc
            )
            continue

        raise_on_non_feature_summary_columns(df.columns, str(csv_path))

        if "trial_id" not in df.columns or "single_touch_id" not in df.columns:
            logger.warning(
                "_merge_stage3_features: skipping %s — missing trial_id or single_touch_id",
                csv_path.name,
            )
            continue

        merged_dfs.append(df)

    if not merged_dfs:
        return [], np.empty((T, 0), dtype=np.float64)

    # Join all Stage 3 CSVs column-wise on the touch key so that features
    # from every family are present in one row per touch.  A naive concat+
    # drop_duplicates would silently discard all but the first CSV's data.
    try:
        combined = merged_dfs[0].drop_duplicates(subset=["trial_id", "single_touch_id"])
        for extra in merged_dfs[1:]:
            extra = extra.drop_duplicates(subset=["trial_id", "single_touch_id"])
            new_cols = [c for c in extra.columns if c not in set(combined.columns)]
            if not new_cols:
                continue
            combined = pd.merge(
                combined,
                extra[["trial_id", "single_touch_id"] + new_cols],
                on=["trial_id", "single_touch_id"],
                how="outer",
            )
    except Exception as exc:
        logger.warning("_merge_stage3_features: join failed — %s", exc)
        return [], np.empty((T, 0), dtype=np.float64)

    key_cols = {"trial_id", "single_touch_id"}
    feature_cols = [c for c in combined.columns if c not in key_cols]
    numeric_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(combined[c])
    ]
    if not numeric_cols:
        return [], np.empty((T, 0), dtype=np.float64)

    combined = combined.set_index(["trial_id", "single_touch_id"])

    matrix = np.full((T, len(numeric_cols)), np.nan, dtype=np.float64)
    for ti in range(T):
        key = (int(touch_keys[ti, 0]), int(touch_keys[ti, 1]))
        if key in combined.index:
            row = combined.loc[key]
            for ci, col in enumerate(numeric_cols):
                val = row[col]
                if pd.notna(val):
                    matrix[ti, ci] = float(val)

    return numeric_cols, matrix


# ------------------------------------------------------------------
# Main loader
# ------------------------------------------------------------------

def load_population_data(
    series_csv_path: Path,
    forearm_ply_path: Path,
    touch_features_dir: Optional[Path] = None,
    *,
    depth_blocks_dir: Path,
) -> PopulationData:
    """Load per-touch population data from *series_csv_path* + *forearm_ply_path*.

    Every CSV row of a touch contributes one contact point per entry of the
    block's interpolated contact depth field on that row (joined on
    ``block_order_id``, ``block_row``), each carrying that row's IFF and spike.
    ``vertex_id`` is the upstream answer — no nearest-vertex snapping, no 15 mm
    cut-off, no forward-fill; a row without entries contributes nothing.
    Per-touch scalars (``spike_elicited``) are derived from the rows of each touch.

    *depth_blocks_dir* is the configured blocks stage directory
    (``blocks_contact_interpolated``) under the session merged root.

    When *touch_features_dir* is provided, scans recursively for matching
    Stage 3 CSVs and merges numeric feature columns into ``feature_matrix``;
    the folder must then exist (``FileNotFoundError`` otherwise). ``None``
    means the caller needs no Stage 3 features and none are merged.

    Results are cached in a ``.npz`` sidecar next to *series_csv_path*.
    Subsequent calls with an up-to-date cache skip all computation.

    Raises ``ValueError`` on missing required columns, empty data after
    filtering, forearm loading failure or any depth-field contract violation;
    ``FileNotFoundError`` when a block's interpolated depth field is absent.
    """
    if touch_features_dir is not None and not Path(touch_features_dir).is_dir():
        raise FileNotFoundError(
            f"load_population_data: touch-feature folder not found for "
            f"{series_csv_path.name}: {touch_features_dir}. The feature-space "
            "views need 'stimulus_extract_features' output; run it first."
        )

    t_session = time.perf_counter()
    depth_blocks_dir = Path(depth_blocks_dir)

    cached = _load_population_cache(
        series_csv_path, forearm_ply_path, depth_blocks_dir, touch_features_dir,
    )
    if cached is not None:
        needs_features = (
            touch_features_dir is not None
            and len(cached.feature_names) == 0
        )
        if needs_features:
            tag = series_csv_path.stem
            print(
                f"{_ts()} | [Population] [{tag}]: cache hit — supplementing "
                f"Stage 3 features...",
                flush=True,
            )
            touch_keys = cached.touch_triple_keys[:, 1:]
            t_feat = time.perf_counter()
            feature_names, feature_matrix = _merge_stage3_features(
                touch_keys, touch_features_dir, series_csv_path,
            )
            print(
                f"{_ts()} | [Population] [{tag}]   stage3 merge: "
                f"{time.perf_counter() - t_feat:.1f}s  features={len(feature_names)}",
                flush=True,
            )
            if feature_names:
                cached.feature_names = feature_names
                cached.feature_matrix = feature_matrix
                _save_population_cache(series_csv_path, cached)
            print(
                f"{_ts()} | [Population] [{tag}]: cache hit "
                f"(+features: {time.perf_counter() - t_session:.2f}s)",
                flush=True,
            )
        else:
            print(
                f"{_ts()} | [Population] [{series_csv_path.stem}]: cache hit "
                f"({time.perf_counter() - t_session:.2f}s)",
                flush=True,
            )
        return cached

    tag = series_csv_path.stem
    print(f"{_ts()} | [Population] [{tag}]: computing (cache miss)...", flush=True)

    # --- Read CSV ---
    t = time.perf_counter()
    # block_order_id is a zero-padded label ('04') and half of the join key.
    df = pd.read_csv(series_csv_path, dtype={"block_order_id": str})
    print(
        f"{_ts()} | [Population] [{tag}]   CSV read: {time.perf_counter() - t:.1f}s  "
        f"rows={len(df)}",
        flush=True,
    )

    missing_cols = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"load_population_data: required column(s) missing from {series_csv_path}: "
            f"{missing_cols}"
        )

    # Filter rows: keep only real touches (trial_id > 0 AND single_touch_id > 0).
    df = df[(df["trial_id"] > 0) & (df["single_touch_id"] > 0)].reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"load_population_data: no rows with trial_id > 0 and single_touch_id > 0 "
            f"in {series_csv_path}"
        )
    for col in ("block_order_id", SOURCE_BLOCK_FILE_COL):
        if df[col].isna().any():
            raise ValueError(
                f"load_population_data: {col} is NaN for {int(df[col].isna().sum())} "
                f"touch row(s) in {series_csv_path}"
            )
    require_block_row_column(df, f"load_population_data ({series_csv_path})")

    print(
        f"{_ts()} | [Population] [{tag}]   after filter: {len(df)} rows", flush=True
    )

    # --- Load forearm mesh ---
    t = time.perf_counter()
    vertices = load_forearm_vertices(forearm_ply_path)
    if vertices is None:
        raise ValueError(
            f"load_population_data: could not load forearm vertices from {forearm_ply_path}"
        )
    print(
        f"{_ts()} | [Population] [{tag}]   forearm mesh: {time.perf_counter() - t:.1f}s  "
        f"verts={len(vertices)}",
        flush=True,
    )

    # --- Join every touch row to its block's interpolated depth field ---
    t = time.perf_counter()
    group_keys = ["block_order_id", "trial_id", "single_touch_id"]
    touch_records: list[dict] = []
    depth_field_paths: list[str] = []
    coordinate_spaces: list[str] = []
    for source_block_file, block_df in df.groupby(SOURCE_BLOCK_FILE_COL, sort=True):
        block_ids = block_df["block_order_id"].unique()
        if len(block_ids) != 1:
            raise ValueError(
                f"load_population_data: {SOURCE_BLOCK_FILE_COL}={source_block_file!r} "
                f"carries block_order_id values {sorted(block_ids)} in {series_csv_path}."
            )
        rows = block_df[BLOCK_ROW_COL].to_numpy(dtype=np.int64)
        unique_rows = np.unique(rows)
        if len(unique_rows) != len(rows):
            raise ValueError(
                f"load_population_data: duplicated {BLOCK_ROW_COL} value(s) in block "
                f"{source_block_file!r} of {series_csv_path}."
            )
        contacts = load_block_contacts(
            depth_blocks_dir, str(source_block_file), str(block_ids[0]), unique_rows,
            len(vertices), fields="ids",
        )
        depth_field_paths.append(str(contacts.parquet_path))
        coordinate_spaces.append(contacts.coordinate_space)

        for (block_order_id, trial_id, single_touch_id), grp in block_df.groupby(
            group_keys, sort=True
        ):
            touch_rows = grp[BLOCK_ROW_COL].to_numpy(dtype=np.int64)
            if len(touch_rows) > 1 and (np.diff(touch_rows) <= 0).any():
                raise ValueError(
                    f"load_population_data: touch (block={block_order_id}, "
                    f"trial={trial_id}, touch={single_touch_id}) has {BLOCK_ROW_COL} "
                    f"values that are not strictly increasing in {series_csv_path}."
                )
            spikes_arr = grp[NERVE_SPIKE_COL].to_numpy(dtype=bool)
            iff_arr = grp[NERVE_FREQ_COL].to_numpy(dtype=np.float64)
            starts, ends = contacts.bounds(touch_rows)
            counts = ends - starts
            touch_records.append({
                "block_order_id": int(block_order_id),
                "trial_id": int(trial_id),
                "single_touch_id": int(single_touch_id),
                "gesture_type": str(grp["gesture_type"].iloc[0]),
                "spike_elicited": bool(spikes_arr.any()),
                "cp_vertex_idx": contacts.vertex_id[_ranges_to_index(starts, ends)].astype(np.int64),
                "cp_iff": np.repeat(iff_arr, counts).astype(np.float32),
                "cp_spike": np.repeat(spikes_arr, counts),
            })
    touch_records.sort(key=lambda r: (r["block_order_id"], r["trial_id"], r["single_touch_id"]))
    print(
        f"{_ts()} | [Population] [{tag}]   depth-field join: "
        f"{time.perf_counter() - t:.1f}s  touches={len(touch_records)}",
        flush=True,
    )

    T = len(touch_records)
    gesture_types_arr = np.empty(T, dtype=object)
    spike_elicited_arr = np.empty(T, dtype=bool)
    for ti, rec in enumerate(touch_records):
        gesture_types_arr[ti] = rec["gesture_type"]
        spike_elicited_arr[ti] = rec["spike_elicited"]

    cp_vertex_idx = np.concatenate([r["cp_vertex_idx"] for r in touch_records])
    if len(cp_vertex_idx) == 0:
        raise ValueError(
            f"load_population_data: no touch row of {series_csv_path} has an entry in "
            f"its interpolated contact depth field; a session without a single contact "
            f"is not a population to map."
        )
    cp_touch_idx = np.concatenate([
        np.full(len(r["cp_vertex_idx"]), ti, dtype=np.int64)
        for ti, r in enumerate(touch_records)
    ])
    cp_iff = np.concatenate([r["cp_iff"] for r in touch_records]).astype(np.float32, copy=False)
    cp_spike = np.concatenate([r["cp_spike"] for r in touch_records]).astype(bool)

    # --- Stage 3 feature merge (optional) ---
    touch_keys = np.array(
        [[rec["trial_id"], rec["single_touch_id"]] for rec in touch_records],
        dtype=np.int64,
    )

    if touch_features_dir is not None:
        t = time.perf_counter()
        feature_names, feature_matrix = _merge_stage3_features(
            touch_keys, touch_features_dir, series_csv_path
        )
        print(
            f"{_ts()} | [Population] [{tag}]   stage3 merge: "
            f"{time.perf_counter() - t:.1f}s  features={len(feature_names)}",
            flush=True,
        )
    else:
        feature_names = []
        feature_matrix = np.empty((T, 0), dtype=np.float64)

    touch_triple_keys = np.array(
        [
            [rec["block_order_id"], rec["trial_id"], rec["single_touch_id"]]
            for rec in touch_records
        ],
        dtype=np.int64,
    )

    result = PopulationData(
        forearm_vertices=vertices,
        touch_triple_keys=touch_triple_keys,
        gesture_types=gesture_types_arr,
        spike_elicited=spike_elicited_arr,
        feature_names=feature_names,
        feature_matrix=feature_matrix,
        cp_vertex_idx=cp_vertex_idx,
        cp_touch_idx=cp_touch_idx,
        cp_iff=cp_iff,
        cp_spike=cp_spike,
        depth_field_paths=depth_field_paths,
        coordinate_spaces=coordinate_spaces,
    )

    t = time.perf_counter()
    _save_population_cache(series_csv_path, result)
    print(
        f"{_ts()} | [Population] [{tag}]   cache saved: {time.perf_counter() - t:.1f}s",
        flush=True,
    )

    print(
        f"{_ts()} | [Population] [{tag}]: done in "
        f"{time.perf_counter() - t_session:.1f}s  touches={T}  "
        f"contact_pts={len(cp_vertex_idx)}",
        flush=True,
    )
    return result


# ------------------------------------------------------------------
# RF companion data model and loader
# ------------------------------------------------------------------

@dataclass
class PopulationRFData:
    """Pre-loaded per-touch RF maps aligned to a ``PopulationData`` instance.

    Arrays have length T matching ``PopulationData.touch_triple_keys``.
    Each entry corresponds to one touch; the index space is shared.

    Attributes
    ----------
    rf_vertex_indices:
        List of length T.  Entry ``i`` is a 1-D int64 array of vertex indices
        that were contacted during touch ``i``.  Empty array when the touch had
        no contacted vertices in the RF map.
    rf_values:
        List of length T.  Entry ``i`` is a 1-D float64 array of mean neuron
        values for each vertex in ``rf_vertex_indices[i]``.  Parallel to
        ``rf_vertex_indices``.
    neuron_mode:
        ``"iff"`` or ``"spike"`` — the accumulation mode used when the RF maps
        were computed by ``run_single_touch_rf_mapping()``.
    session_max_value:
        Maximum value across all ``rf_values`` entries in the session.  Used as
        a stable per-session colour scale upper bound.  At least 1.0 even when
        all RF maps are empty.
    """

    rf_vertex_indices: list   # list[np.ndarray] length T — per-touch vertex indices
    rf_values: list           # list[np.ndarray] length T — per-touch mean neuron values
    neuron_mode: str          # "iff" or "spike"
    session_max_value: float  # stable colour-scale upper bound (>= 1.0)


def load_population_rf_data(
    npz_path: Path,
    touch_triple_keys: np.ndarray,
    n_vertices: int,
) -> "PopulationRFData":
    """Load per-touch RF maps from *npz_path* and align to *touch_triple_keys*.

    Reads the ``.npz`` produced by ``run_single_touch_rf_mapping()``, recovers
    the ``touch_id_map`` dict, and looks up each touch in *touch_triple_keys*
    (shape T×3, columns: block_order_id / trial_id / single_touch_id) to get
    the corresponding RF row from the file.  Per-touch sparse pairs are
    pre-converted to numpy arrays for fast per-touch lookup during drag.

    Parameters
    ----------
    npz_path:
        Full path to the ``single_touch_rf_maps.npz`` file.
    touch_triple_keys:
        Shape ``(T, 3)`` int64 array from ``PopulationData.touch_triple_keys``.
    n_vertices:
        Total number of vertices in the forearm mesh (unused here but checked
        for documentation — indices from the RF file are trusted as valid).

    Returns
    -------
    ``PopulationRFData`` with T entries aligned to *touch_triple_keys*.

    Raises
    ------
    ValueError
        If *npz_path* does not exist, required fields are missing from the
        file, or any touch key in *touch_triple_keys* is not found in the
        ``touch_id_map`` stored in the file.
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise ValueError(
            f"load_population_rf_data: RF .npz not found: {npz_path}"
        )

    npz = np.load(npz_path, allow_pickle=True)

    required_fields = ("touch_id_map", "rf_data", "neuron_mode")
    missing = [f for f in required_fields if f not in npz]
    if missing:
        raise ValueError(
            f"load_population_rf_data: .npz at {npz_path} is missing required "
            f"field(s): {missing}"
        )

    require_single_touch_rf_estimator(npz, npz_path)

    touch_id_map_raw: dict = npz["touch_id_map"].item()
    rf_data: dict = npz["rf_data"].item()
    neuron_mode: str = str(npz["neuron_mode"])

    # Normalize touch_id_map keys: numpy pickle preserves numpy scalar types
    # (numpy.str_, numpy.int64, etc.) rather than plain Python types. All three
    # become int here: block_order_id is compared as a number because the npz
    # keys carry the CSV's zero-padded label ('04') and the population keys an
    # int64 (4).
    touch_id_map: dict = {
        (int(k[0]), int(k[1]), int(k[2])): int(v)
        for k, v in touch_id_map_raw.items()
    }
    if len(touch_id_map) != len(touch_id_map_raw):
        raise ValueError(
            f"load_population_rf_data: touch_id_map of {npz_path} holds block ids "
            f"that collide once read as numbers (e.g. '4' and '04')."
        )

    T = len(touch_triple_keys)
    rf_vertex_indices: list = []
    rf_values: list = []

    for ti in range(T):
        row = touch_triple_keys[ti]
        key = (int(row[0]), int(row[1]), int(row[2]))
        if key not in touch_id_map:
            raise ValueError(
                f"load_population_rf_data: touch key {key} (touch index {ti}) "
                f"not found in touch_id_map of {npz_path}. "
                f"Available keys (sample): {list(touch_id_map)[:5]}. "
                f"The RF .npz may have been computed from a different session or "
                f"preparation run."
            )
        row_idx = touch_id_map[key]
        pairs = rf_data.get(row_idx, [])
        if pairs:
            vtx_arr = np.array([p[0] for p in pairs], dtype=np.int64)
            val_arr = np.array([p[1] for p in pairs], dtype=np.float64)
            # Strip NaN entries left over from legacy .npz files written before
            # the NaN-filter fix in _compute_touch_rf. NaN means "no neural
            # signal during that touch"; carrying it here would poison
            # _compute_rf_heatmap's accumulator and erase aggregated heatmaps.
            valid = ~np.isnan(val_arr)
            if not valid.all():
                vtx_arr = vtx_arr[valid]
                val_arr = val_arr[valid]
        else:
            vtx_arr = np.empty(0, dtype=np.int64)
            val_arr = np.empty(0, dtype=np.float64)
        rf_vertex_indices.append(vtx_arr)
        rf_values.append(val_arr)

    # Compute session_max_value — stable colour scale upper bound.
    all_max = 0.0
    for val_arr in rf_values:
        if len(val_arr) > 0:
            local_max = float(val_arr.max())
            if local_max > all_max:
                all_max = local_max
    session_max_value = max(all_max, 1.0)

    return PopulationRFData(
        rf_vertex_indices=rf_vertex_indices,
        rf_values=rf_values,
        neuron_mode=neuron_mode,
        session_max_value=session_max_value,
    )
