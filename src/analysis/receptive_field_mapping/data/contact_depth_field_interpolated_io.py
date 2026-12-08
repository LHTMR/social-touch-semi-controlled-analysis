"""Strict, streaming reader for the *interpolated* contact depth fields.

The parent repository's terminal postprocessing stage,
``3_merged/<session>/blocks_contact_interpolated/``, fills the nerve-rate CSV rows
between two consecutive contacting Kinect frames with the contact morphed along
the forearm surface, and delivers the result as long-form parquet. The
authoritative description is ``docs/data-contracts/contact-depth-field.md``
(section *Interpolated contact depth field*); this module is its reader.

Two artifacts:

1. **Per block**, ``<block>_contact_depth_field_interpolated_pca-xyz.parquet``,
   schema ``contact_depth_field_interpolated`` version ``4``
   (:data:`BLOCK_COLUMN_DTYPES`, exact names, order and dtypes)::

       row              int32    0-based positional row of the block CSV
       time_nerve       float64  the CSV's time_nerve on that row
       x, y, z          float32  measured: as the sidecar; filled: the PLY vertex
       signed_depth_mm  float64  negative = penetrating
       vertex_id        int32    index into the reference forearm PLY
       is_measured      bool     True on anchor (Kinect-frame) rows
       touch_id         int32    the stage CSV's ``in_valid_touch`` on that row:
                                 the validated touch it belongs to, 0 = none
       is_edge_projected bool    True when the contact point was projected onto the
                                 scan's edge (the contact lay beyond the scanned
                                 surface); such a point is a contact point like any
                                 other for this pipeline (decision 2026-12-08)

   Sorted by ``row``. Measured rows are the measured sidecar's rows verbatim,
   duplicates of ``(row, vertex_id)`` included; filled rows hold one entry per
   distinct ``(row, vertex_id)``. A CSV row with no entry has **no contact** (a
   gap left empty, or outside the nerve-recorded span); it is not missing data.
   Version 2 is the producer's output before its Decision 54 (no ``touch_id``, and
   gaps filled across touch boundaries) and version 3 is the one before the edge
   projection (no ``is_edge_projected``); both are refused with a message to recompute.

2. **Per session**, ``<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet``,
   schema ``contact_depth_field_interpolated_session`` version ``3`` (version 1:
   before Decision 54, no ``touch_id``; version 2: before the edge projection, no
   ``is_edge_projected``; both refused, with a message to recompute): the block
   tables concatenated in block order, ``row`` kept per block, plus
   ``source_block_file`` and ``block_order_id`` (a string such as ``"04"``).

**The join key is ``(block_order_id, row)``**, where ``row`` is the position of
the CSV row inside its block: on the aggregated session CSV,
``groupby("block_order_id", sort=False).cumcount()``, computed before any row is
dropped. ``frame_index`` is not a key of these files.

The schema constants and validation rules mirror the producer,
``code/src/postprocessing/contact_interpolation/interpolated_depth_field_io.py`` of
the parent repository (branch ``feature/contact-interpolation``). The producer is
not importable from here (unmerged, and its package root pulls in Open3D and
PyQt5), so the rules are restated and pinned by tests; a change upstream must be
mirrored here, never absorbed by a lenient read. Every reader raises on an unknown
schema, version, column, dtype or metadata value.

**Streaming.** A whole-hand block holds 100-150 M rows, so nothing here reads a
whole table. :func:`read_block_rows` reads only the parquet row groups whose
``row`` statistics intersect the requested rows (the table is sorted by ``row``,
so the statistics partition it), and only the requested columns. The statistics
are required: a row group without them raises rather than being read blind.

This module knows parquet, the two schemas and their metadata. It knows no
session, folder, DAG or GUI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__all__ = [
    "BLOCK_ARROW_SCHEMA",
    "BLOCK_COLUMN_DTYPES",
    "BLOCK_ORDER_ID_COL",
    "BLOCK_REQUIRED_KEYS",
    "BLOCK_SCHEMA",
    "BLOCK_SCHEMA_VERSION",
    "CARRIED_KEYS",
    "CONTACT_MODES",
    "COORDINATE_SPACES",
    "INTERPOLATED_DEPTH_FIELD_MARKER",
    "InterpolatedDepthFieldError",
    "ROW_COL",
    "SESSION_ARROW_SCHEMA",
    "SESSION_COLUMNS",
    "SESSION_REQUIRED_KEYS",
    "SESSION_SCHEMA",
    "SESSION_SCHEMA_VERSION",
    "SIGN_CONVENTION",
    "SOURCE_BLOCK_FILE_COL",
    "UNITS",
    "interpolated_depth_field_path_for_csv",
    "iter_block_row_groups",
    "read_block_metadata",
    "read_block_rows",
    "read_session_metadata",
    "read_session_rows",
]

BLOCK_SCHEMA = "contact_depth_field_interpolated"
BLOCK_SCHEMA_VERSION = "4"
# Version 1 of the same schema name is the standalone tool's output (per-vertex
# aggregated anchors, its own morph); it is refused, as the producer refuses it.
SUPPORTED_BLOCK_SCHEMA_VERSIONS = frozenset({BLOCK_SCHEMA_VERSION})
SESSION_SCHEMA = "contact_depth_field_interpolated_session"
SESSION_SCHEMA_VERSION = "3"
SUPPORTED_SESSION_SCHEMA_VERSIONS = frozenset({SESSION_SCHEMA_VERSION})
# The producer's own earlier outputs, from before its Decision 54 (touch_id column,
# gaps filled within one validated touch only). Refused with a message to
# recompute, never read. Block version 1 is the standalone tool's, refused above.
OUTDATED_BLOCK_SCHEMA_VERSIONS = frozenset({"2", "3"})
OUTDATED_SESSION_SCHEMA_VERSIONS = frozenset({"1", "2"})
RECOMPUTE_HINT = (
    "it was written before the producer's edge projection (version 3 and older: no "
    "is_edge_projected column) or before its Decision 54 (version 2 and older: no touch_id "
    "column; gaps filled across touch boundaries). Recompute it in the parent repository: "
    "rerun interpolate_contacts_on_forearm with force_processing: true, then aggregate_session"
)

UNITS = "mm"
SIGN_CONVENTION = "negative_is_penetrating"
# The only two spaces the producer accepts: ``rf_centered``, or ``pca_calibrated``
# when RF centring passed the session through (no RF cluster found). Read from the
# metadata, never from a directory name.
COORDINATE_SPACES = frozenset({"pca_calibrated", "rf_centered"})
# "none": no gap of the block was interpolable.
CONTACT_MODES = frozenset({"single", "multi", "none"})
# Carried verbatim from the measured sidecar by the producer.
CARRIED_KEYS: Tuple[str, ...] = (
    "coordinate_space", "reference_ply", "reference_ply_vertex_count",
    "dedup_epsilon", "units", "sign_convention", "pipeline_stage",
)
BLOCK_REQUIRED_KEYS: Tuple[str, ...] = CARRIED_KEYS + (
    "schema", "schema_version", "source_schema_version", "produced_by",
    "source_commit", "merged_csv", "contact_mode", "gap_counts",
)
SESSION_REQUIRED_KEYS: Tuple[str, ...] = CARRIED_KEYS + (
    "schema", "schema_version", "produced_by", "blocks",
)

ROW_COL = "row"
SOURCE_BLOCK_FILE_COL = "source_block_file"
BLOCK_ORDER_ID_COL = "block_order_id"
BLOCK_COLUMN_DTYPES: Dict[str, np.dtype] = {
    ROW_COL: np.dtype(np.int32),
    "time_nerve": np.dtype(np.float64),
    "x": np.dtype(np.float32),
    "y": np.dtype(np.float32),
    "z": np.dtype(np.float32),
    "signed_depth_mm": np.dtype(np.float64),
    "vertex_id": np.dtype(np.int32),
    "is_measured": np.dtype(bool),
    "touch_id": np.dtype(np.int32),
    "is_edge_projected": np.dtype(bool),
}
BLOCK_ARROW_SCHEMA = pa.schema([
    pa.field(ROW_COL, pa.int32()),
    pa.field("time_nerve", pa.float64()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("z", pa.float32()),
    pa.field("signed_depth_mm", pa.float64()),
    pa.field("vertex_id", pa.int32()),
    pa.field("is_measured", pa.bool_()),
    pa.field("touch_id", pa.int32()),
    pa.field("is_edge_projected", pa.bool_()),
])
SESSION_COLUMNS: Tuple[str, ...] = tuple(BLOCK_COLUMN_DTYPES) + (
    SOURCE_BLOCK_FILE_COL, BLOCK_ORDER_ID_COL,
)
SESSION_ARROW_SCHEMA = pa.schema(list(BLOCK_ARROW_SCHEMA) + [
    pa.field(SOURCE_BLOCK_FILE_COL, pa.string()),
    pa.field(BLOCK_ORDER_ID_COL, pa.string()),
])

# The name rule is a substitution of this marker, as for the measured sidecar:
# ``<block>_merged_data_pca-xyz.csv`` ->
# ``<block>_contact_depth_field_interpolated_pca-xyz.parquet``.
_MERGED_DATA_MARKER = "_merged_data"
INTERPOLATED_DEPTH_FIELD_MARKER = "_contact_depth_field_interpolated"


class InterpolatedDepthFieldError(ValueError):
    """An interpolated depth field violates its contract."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def interpolated_depth_field_path_for_csv(csv_path: Path) -> Path:
    """Return the interpolated depth field that pairs with the block CSV *csv_path*.

    Same directory; the ``_merged_data`` marker of the stem becomes
    ``_contact_depth_field_interpolated`` and the extension ``.parquet``. Existence
    is not checked. Raises ``ValueError`` when the name is not a block CSV name
    with exactly one marker, since no pairing can be derived from it.
    """
    csv_path = Path(csv_path)
    if csv_path.suffix != ".csv":
        raise ValueError(
            f"interpolated_depth_field_path_for_csv: {csv_path.name!r} is not a .csv file."
        )
    stem = csv_path.stem
    if stem.count(_MERGED_DATA_MARKER) != 1:
        raise ValueError(
            f"interpolated_depth_field_path_for_csv: stem {stem!r} must contain the "
            f"{_MERGED_DATA_MARKER!r} marker exactly once: {csv_path}."
        )
    return csv_path.parent / (
        stem.replace(_MERGED_DATA_MARKER, INTERPOLATED_DEPTH_FIELD_MARKER) + ".parquet"
    )


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def _decode_metadata(schema: pa.Schema, source: str) -> Dict[str, str]:
    raw = schema.metadata
    if not raw:
        raise InterpolatedDepthFieldError(
            f"{source}: the parquet carries no file-level metadata, so its schema, "
            f"version and coordinate space cannot be read."
        )
    return {k.decode(): v.decode() for k, v in raw.items() if k != b"pandas"}


def _require_keys(metadata: Mapping[str, str], keys: Sequence[str], source: str) -> None:
    missing = [key for key in keys if key not in metadata]
    if missing:
        raise InterpolatedDepthFieldError(
            f"{source}: metadata lacks {missing}. Keys found: {sorted(metadata)}"
        )


def _require_value(metadata: Mapping[str, str], key: str, allowed, source: str) -> None:
    allowed = {allowed} if isinstance(allowed, str) else set(allowed)
    if metadata[key] not in allowed:
        raise InterpolatedDepthFieldError(
            f"{source}: metadata declares {key}={metadata[key]!r}, expected one of "
            f"{sorted(allowed)}"
        )


def _require_carried_values(metadata: Mapping[str, str], source: str) -> None:
    _require_value(metadata, "units", UNITS, source)
    _require_value(metadata, "sign_convention", SIGN_CONVENTION, source)
    _require_value(metadata, "coordinate_space", COORDINATE_SPACES, source)
    count = metadata["reference_ply_vertex_count"]
    if not count.isdigit() or int(count) <= 0:
        raise InterpolatedDepthFieldError(
            f"{source}: reference_ply_vertex_count={count!r} is not a positive integer"
        )


def _refuse_outdated_version(version: str, supported, outdated, source: str) -> None:
    if version in outdated:
        raise InterpolatedDepthFieldError(
            f"{source}: schema_version {version!r} is outdated (this reader accepts "
            f"only {sorted(supported)}); {RECOMPUTE_HINT}"
        )


def _validate_block_metadata(metadata: Mapping[str, str], source: str) -> None:
    _require_keys(metadata, BLOCK_REQUIRED_KEYS, source)
    _require_value(metadata, "schema", BLOCK_SCHEMA, source)
    _refuse_outdated_version(metadata["schema_version"], SUPPORTED_BLOCK_SCHEMA_VERSIONS,
                             OUTDATED_BLOCK_SCHEMA_VERSIONS, source)
    if metadata["schema_version"] not in SUPPORTED_BLOCK_SCHEMA_VERSIONS:
        raise InterpolatedDepthFieldError(
            f"{source}: schema_version {metadata['schema_version']!r} not in "
            f"{sorted(SUPPORTED_BLOCK_SCHEMA_VERSIONS)}; refusing to decode it on a guess"
        )
    _require_carried_values(metadata, source)
    _require_value(metadata, "contact_mode", CONTACT_MODES, source)
    counts = json.loads(metadata["gap_counts"])
    if not isinstance(counts, dict) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in counts.values()
    ):
        raise InterpolatedDepthFieldError(
            f"{source}: gap_counts {metadata['gap_counts']!r} is not a mapping of counts"
        )


def _validate_session_metadata(metadata: Mapping[str, str], source: str) -> List[dict]:
    _require_keys(metadata, SESSION_REQUIRED_KEYS, source)
    _require_value(metadata, "schema", SESSION_SCHEMA, source)
    _refuse_outdated_version(metadata["schema_version"], SUPPORTED_SESSION_SCHEMA_VERSIONS,
                             OUTDATED_SESSION_SCHEMA_VERSIONS, source)
    if metadata["schema_version"] not in SUPPORTED_SESSION_SCHEMA_VERSIONS:
        raise InterpolatedDepthFieldError(
            f"{source}: schema_version {metadata['schema_version']!r} not in "
            f"{sorted(SUPPORTED_SESSION_SCHEMA_VERSIONS)}; refusing to decode it on a guess"
        )
    _require_carried_values(metadata, source)
    blocks = json.loads(metadata["blocks"])
    if not isinstance(blocks, list) or not blocks or not all(
        isinstance(b, dict) and isinstance(b.get(BLOCK_ORDER_ID_COL), str)
        and isinstance(b.get(SOURCE_BLOCK_FILE_COL), str)
        for b in blocks
    ):
        raise InterpolatedDepthFieldError(
            f"{source}: 'blocks' metadata is not a non-empty list of blocks with string "
            f"{BLOCK_ORDER_ID_COL!r} and {SOURCE_BLOCK_FILE_COL!r}"
        )
    ids = [b[BLOCK_ORDER_ID_COL] for b in blocks]
    if len(set(ids)) != len(ids):
        raise InterpolatedDepthFieldError(f"{source}: repeated block_order_id in {ids}")
    return blocks


def _require_file(path: Path, what: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{what} not found: {path}. A missing file means the artifact was never "
            f"produced; a CSV row without an entry means no contact, which is a "
            f"different thing."
        )
    return path


def read_block_metadata(path: Path) -> Dict[str, str]:
    """The validated metadata of a block table, without reading any row."""
    path = _require_file(path, "interpolated contact depth field")
    metadata = _decode_metadata(pq.read_schema(path), path.name)
    _validate_block_metadata(metadata, path.name)
    return metadata


def read_session_metadata(path: Path) -> Dict[str, str]:
    """The validated metadata of a session table, without reading any row."""
    path = _require_file(path, "aggregated interpolated contact depth field")
    metadata = _decode_metadata(pq.read_schema(path), path.name)
    _validate_session_metadata(metadata, path.name)
    return metadata


# ---------------------------------------------------------------------------
# Row groups
# ---------------------------------------------------------------------------

def _require_schema(file: pq.ParquetFile, expected: pa.Schema, source: str) -> None:
    found = file.schema_arrow.remove_metadata()
    if not found.equals(expected):
        raise InterpolatedDepthFieldError(
            f"{source}: schema {found} is not exactly {expected} (names, order and "
            f"types are all part of the contract; nothing is cast)"
        )


def _require_columns(columns: Sequence[str], known: Sequence[str], source: str) -> List[str]:
    columns = list(columns)
    unknown = [c for c in columns if c not in known]
    if unknown or ROW_COL not in columns or len(set(columns)) != len(columns):
        raise ValueError(
            f"{source}: columns {columns} must be distinct columns of {list(known)} "
            f"including {ROW_COL!r}"
        )
    return columns


def _check_group_values(
    arrays: Mapping[str, np.ndarray],
    dtypes: Mapping[str, np.dtype],
    vertex_count: int,
    source: str,
    group: int,
) -> None:
    for column, values in arrays.items():
        expected = dtypes[column]
        if values.dtype != expected:
            raise InterpolatedDepthFieldError(
                f"{source}: column {column!r} has dtype {values.dtype}, expected "
                f"{expected} (row group {group})"
            )
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise InterpolatedDepthFieldError(
                f"{source}: column {column!r} holds a non-finite value (row group {group})"
            )
    if "vertex_id" in arrays and len(arrays["vertex_id"]):
        vid = arrays["vertex_id"]
        lo, hi = int(vid.min()), int(vid.max())
        if lo < 0 or hi >= vertex_count:
            raise InterpolatedDepthFieldError(
                f"{source}: vertex_id in [{lo}, {hi}] but the reference forearm has "
                f"{vertex_count} vertices (reference_ply_vertex_count; row group {group})"
            )
    if "touch_id" in arrays and len(arrays["touch_id"]) and int(arrays["touch_id"].min()) < 0:
        raise InterpolatedDepthFieldError(
            f"{source}: negative touch_id (row group {group}); 0 means no validated touch"
        )
    rows = arrays[ROW_COL]
    if len(rows) and (int(rows[0]) < 0 or (np.diff(rows) < 0).any()):
        raise InterpolatedDepthFieldError(
            f"{source}: {ROW_COL!r} must be non-negative and sorted (row group {group})"
        )


def _row_group_row_ranges(file: pq.ParquetFile, source: str) -> List[Tuple[int, int, int]]:
    """``(group, min_row, max_row)`` of every non-empty row group of a block table.

    Read from the footer statistics only. They must exist and be non-decreasing
    across groups — together that proves the whole table is sorted by ``row``
    without reading it, which is what lets a reader skip groups.
    """
    meta = file.metadata
    row_idx = file.schema_arrow.get_field_index(ROW_COL)
    ranges: List[Tuple[int, int, int]] = []
    previous_max = -1
    for group in range(meta.num_row_groups):
        rg = meta.row_group(group)
        if rg.num_rows == 0:
            continue
        stats = rg.column(row_idx).statistics
        if stats is None or not stats.has_min_max:
            raise InterpolatedDepthFieldError(
                f"{source}: row group {group} carries no min/max statistics for "
                f"{ROW_COL!r}; the streaming reader relies on them and will not read "
                f"the group blind"
            )
        lo, hi = int(stats.min), int(stats.max)
        if lo < 0 or hi < lo or lo < previous_max:
            raise InterpolatedDepthFieldError(
                f"{source}: row group {group} spans {ROW_COL} [{lo}, {hi}] after a group "
                f"ending at {previous_max}; the table must be sorted by {ROW_COL!r}"
            )
        previous_max = hi
        ranges.append((group, lo, hi))
    return ranges


def _as_wanted_rows(rows, source: str) -> np.ndarray:
    wanted = np.asarray(rows)
    if wanted.ndim != 1 or (len(wanted) and wanted.dtype.kind not in "iu"):
        raise ValueError(f"{source}: rows must be a 1-D integer array, got {wanted.dtype} "
                         f"with shape {wanted.shape}")
    wanted = wanted.astype(np.int64)
    if len(wanted) and (int(wanted[0]) < 0 or (np.diff(wanted) <= 0).any()):
        raise ValueError(f"{source}: rows must be non-negative and strictly increasing")
    return wanted


def _member_mask(values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """``values[i] in wanted``, for a sorted, duplicate-free *wanted*."""
    if not len(wanted):
        return np.zeros(len(values), dtype=bool)
    pos = np.searchsorted(wanted, values)
    pos_clipped = np.minimum(pos, len(wanted) - 1)
    return (pos < len(wanted)) & (wanted[pos_clipped] == values)


def _empty(columns: Sequence[str], dtypes: Mapping[str, np.dtype]) -> Dict[str, np.ndarray]:
    return {c: np.empty(0, dtype=dtypes[c]) for c in columns}


def iter_block_row_groups(
    path: Path, columns: Sequence[str]
) -> Iterator[Dict[str, np.ndarray]]:
    """Some columns of a block table, one parquet row group at a time, in file order.

    Metadata and schema are validated once; each group's columns get the value
    checks (dtypes, finite floats, ``vertex_id`` inside the reference forearm,
    ``row`` sorted within and across groups).
    """
    path = Path(path)
    columns = _require_columns(columns, tuple(BLOCK_COLUMN_DTYPES), path.name)
    metadata = read_block_metadata(path)
    vertex_count = int(metadata["reference_ply_vertex_count"])
    with pq.ParquetFile(path) as file:
        _require_schema(file, BLOCK_ARROW_SCHEMA, path.name)
        for group, _, _ in _row_group_row_ranges(file, path.name):
            table = file.read_row_group(group, columns=columns)
            arrays = {c: table.column(c).to_numpy() for c in columns}
            _check_group_values(arrays, BLOCK_COLUMN_DTYPES, vertex_count, path.name, group)
            yield arrays


def read_block_rows(
    path: Path, rows, columns: Sequence[str]
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """The entries of a block table whose ``row`` is in *rows*, in file order.

    Only the row groups whose ``row`` statistics can contain a requested row are
    read, and only *columns*. Duplicate entries are returned as they are — each
    measured duplicate is one contact point, and choosing a survivor is not this
    reader's decision.

    Args:
        path: The block's ``..._contact_depth_field_interpolated_...parquet``.
        rows: The CSV rows wanted, non-negative and strictly increasing.
        columns: Columns to return, a subset of :data:`BLOCK_COLUMN_DTYPES`
            including ``row``.

    Returns:
        ``({column: array}, metadata)``. Arrays are at the schema dtypes and
        aligned; the metadata is the validated file metadata.
    """
    path = Path(path)
    columns = _require_columns(columns, tuple(BLOCK_COLUMN_DTYPES), path.name)
    wanted = _as_wanted_rows(rows, path.name)
    metadata = read_block_metadata(path)
    vertex_count = int(metadata["reference_ply_vertex_count"])
    parts: Dict[str, List[np.ndarray]] = {c: [] for c in columns}
    with pq.ParquetFile(path) as file:
        _require_schema(file, BLOCK_ARROW_SCHEMA, path.name)
        for group, lo, hi in _row_group_row_ranges(file, path.name):
            first = int(np.searchsorted(wanted, lo, side="left"))
            if first == len(wanted) or int(wanted[first]) > hi:
                continue
            table = file.read_row_group(group, columns=columns)
            arrays = {c: table.column(c).to_numpy() for c in columns}
            del table
            _check_group_values(arrays, BLOCK_COLUMN_DTYPES, vertex_count, path.name, group)
            group_rows = arrays[ROW_COL]
            if int(group_rows[0]) != lo or int(group_rows[-1]) != hi:
                raise InterpolatedDepthFieldError(
                    f"{path.name}: row group {group} holds {ROW_COL} "
                    f"[{int(group_rows[0])}, {int(group_rows[-1])}] but its statistics "
                    f"say [{lo}, {hi}]"
                )
            keep = _member_mask(group_rows.astype(np.int64), wanted)
            for c in columns:
                parts[c].append(arrays[c][keep])
    if not parts[ROW_COL]:
        return _empty(columns, BLOCK_COLUMN_DTYPES), metadata
    return {c: np.concatenate(parts[c]) for c in columns}, metadata


# ---------------------------------------------------------------------------
# Session table
# ---------------------------------------------------------------------------

_SESSION_DTYPES: Dict[str, np.dtype] = {
    **BLOCK_COLUMN_DTYPES,
    SOURCE_BLOCK_FILE_COL: np.dtype(object),
    BLOCK_ORDER_ID_COL: np.dtype(object),
}


def read_session_rows(
    path: Path, block_order_id: str, rows, columns: Sequence[str]
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """The entries of one block of a session table whose ``row`` is in *rows*.

    The session table joins on ``(block_order_id, row)``; ``row`` restarts in
    every block. *block_order_id* must be a string (``"04"``, not ``4``) listed in
    the metadata's ``blocks``. Row groups are skipped by their ``block_order_id``
    and ``row`` statistics; the statistics are required. Within the requested
    block, ``row`` must be sorted in file order.

    Returns ``({column: array}, metadata)``; ``block_order_id`` and
    ``source_block_file`` come back as object arrays of ``str`` when requested.
    """
    path = Path(path)
    if not isinstance(block_order_id, str):
        raise TypeError(
            f"{path.name}: block_order_id must be a str such as '04', got "
            f"{block_order_id!r} ({type(block_order_id).__name__}); reading it as a "
            f"number turns '04' into 4 and the join silently misses"
        )
    columns = _require_columns(columns, SESSION_COLUMNS, path.name)
    wanted = _as_wanted_rows(rows, path.name)
    metadata = read_session_metadata(path)
    blocks = json.loads(metadata["blocks"])
    known = {b[BLOCK_ORDER_ID_COL] for b in blocks}
    if block_order_id not in known:
        raise InterpolatedDepthFieldError(
            f"{path.name}: block_order_id {block_order_id!r} is not listed in the "
            f"metadata's blocks {sorted(known)}"
        )
    vertex_count = int(metadata["reference_ply_vertex_count"])
    read_cols = list(dict.fromkeys(list(columns) + [BLOCK_ORDER_ID_COL]))
    parts: Dict[str, List[np.ndarray]] = {c: [] for c in columns}
    last_row = -1
    with pq.ParquetFile(path) as file:
        _require_schema(file, SESSION_ARROW_SCHEMA, path.name)
        meta = file.metadata
        row_idx = file.schema_arrow.get_field_index(ROW_COL)
        bid_idx = file.schema_arrow.get_field_index(BLOCK_ORDER_ID_COL)
        for group in range(meta.num_row_groups):
            rg = meta.row_group(group)
            if rg.num_rows == 0:
                continue
            row_stats = rg.column(row_idx).statistics
            bid_stats = rg.column(bid_idx).statistics
            if (row_stats is None or not row_stats.has_min_max
                    or bid_stats is None or not bid_stats.has_min_max):
                raise InterpolatedDepthFieldError(
                    f"{path.name}: row group {group} carries no min/max statistics for "
                    f"{ROW_COL!r} or {BLOCK_ORDER_ID_COL!r}"
                )
            if not (str(bid_stats.min) <= block_order_id <= str(bid_stats.max)):
                continue
            lo, hi = int(row_stats.min), int(row_stats.max)
            first = int(np.searchsorted(wanted, lo, side="left"))
            if first == len(wanted) or int(wanted[first]) > hi:
                continue
            table = file.read_row_group(group, columns=read_cols)
            bids = table.column(BLOCK_ORDER_ID_COL).to_numpy(zero_copy_only=False)
            unknown = set(bids.tolist()) - known
            if unknown:
                raise InterpolatedDepthFieldError(
                    f"{path.name}: block_order_id(s) {sorted(unknown)} are not listed "
                    f"in the metadata (row group {group})"
                )
            in_block = bids == block_order_id
            arrays = {
                c: table.column(c).to_numpy(zero_copy_only=False)[in_block]
                for c in columns
            }
            del table
            numeric = {c: a for c, a in arrays.items() if c in BLOCK_COLUMN_DTYPES}
            _check_group_values(numeric, BLOCK_COLUMN_DTYPES, vertex_count, path.name, group)
            block_rows = arrays[ROW_COL]
            if len(block_rows) and int(block_rows[0]) < last_row:
                raise InterpolatedDepthFieldError(
                    f"{path.name}: {ROW_COL!r} of block {block_order_id!r} is not sorted "
                    f"across row groups (row group {group})"
                )
            if len(block_rows):
                last_row = int(block_rows[-1])
            keep = _member_mask(block_rows.astype(np.int64), wanted)
            for c in columns:
                parts[c].append(arrays[c][keep])
    if not parts[ROW_COL]:
        return _empty(columns, _SESSION_DTYPES), metadata
    return {c: np.concatenate(parts[c]) for c in columns}, metadata
