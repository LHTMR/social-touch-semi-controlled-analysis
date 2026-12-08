"""Per-row contacts of one block, read off the interpolated contact depth field.

The single join every receptive-field loader uses to get contact geometry for a
CSV row: the prepared/series CSV row ``(block_order_id, block_row)`` is looked up
in the block's interpolated depth field
(``<block>_contact_depth_field_interpolated_pca-xyz.parquet``, see
:mod:`.contact_depth_field_interpolated_io`) on its ``row`` column.

* The parquet is named from the CSV's own ``source_block_file`` in the configured
  blocks directory, and the ``block-order-NN`` in that name must equal the row's
  ``block_order_id`` string — a block file and a block id that disagree raise.
* A CSV row with no parquet entry has **no contact**. Nothing is forward-filled:
  onset, offset, frame-skip and no-contact gaps stay empty, as upstream left them.
* Measured duplicates of ``(row, vertex_id)`` are kept, each one a contact point.
* ``vertex_id`` is the upstream answer; nothing is re-snapped to the mesh here.
* ``coordinate_space`` comes from the parquet metadata (``rf_centered`` or
  ``pca_calibrated``), never from a directory name, and is handed back to the
  caller to record.

This module knows the block file naming and the join; it knows no GUI, DAG or
cache.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from .contact_depth_field_interpolated_io import (
    interpolated_depth_field_path_for_csv,
    read_block_rows,
)
from .contact_depth_field_io import ReferencePlyMismatchError

__all__ = [
    "BLOCK_ROW_COL",
    "CONTACT_FIELDS",
    "SOURCE_BLOCK_FILE_COL",
    "BlockContacts",
    "block_order_id_of_file",
    "depth_blocks_dir_for",
    "load_block_contacts",
    "require_block_row_column",
    "require_blocks_stage_dir",
]

#: The positional per-block row key of the prepared/series CSVs (the parquet's
#: ``row``), added by preparation before any row is dropped.
BLOCK_ROW_COL = "block_row"
#: The basename of the block CSV a row came from; the parquet is named from it.
SOURCE_BLOCK_FILE_COL = "source_block_file"

_BLOCK_ID_IN_FILE = re.compile(r"_block-order-(\d+)_")


#: Column sets :func:`load_block_contacts` can read, by ``fields`` name.
CONTACT_FIELDS = {
    "ids": ("row", "vertex_id"),
    "depth": ("row", "signed_depth_mm", "vertex_id"),
    "geometry": ("row", "x", "y", "z", "signed_depth_mm", "vertex_id", "is_measured"),
}


#: Key of the ``contact_depth_field`` config block naming the blocks stage
#: subdirectory (under the session merged root) that holds the interpolated
#: contact depth fields.
BLOCKS_STAGE_DIR_KEY = "blocks_stage_dir"


def require_blocks_stage_dir(contact_depth_field, caller: str) -> str:
    """Validate a ``contact_depth_field`` config block and return its stage dir.

    The block is ``{"blocks_stage_dir": "blocks_contact_interpolated"}``, set once
    per DAG config under ``parameters.contact_depth_field``. There is deliberately
    no default: guessing a blocks stage would silently decide which vertices every
    contact point is credited to. Raises ``ValueError`` naming *caller* when the
    block is absent, lacks the key, or the value is empty.
    """
    if not isinstance(contact_depth_field, dict):
        raise ValueError(
            f"{caller}: the 'contact_depth_field' config block is required, got "
            f"{contact_depth_field!r}. Set parameters.contact_depth_field."
            f"{BLOCKS_STAGE_DIR_KEY} in the DAG config (the stage holding the "
            f"interpolated contact depth fields, e.g. 'blocks_contact_interpolated')."
        )
    if BLOCKS_STAGE_DIR_KEY not in contact_depth_field:
        raise ValueError(
            f"{caller}: 'contact_depth_field' is missing key {BLOCKS_STAGE_DIR_KEY!r}. "
            f"Present keys: {sorted(contact_depth_field)}."
        )
    blocks_stage_dir = str(contact_depth_field[BLOCKS_STAGE_DIR_KEY])
    if not blocks_stage_dir:
        raise ValueError(f"{caller}: {BLOCKS_STAGE_DIR_KEY!r} is empty.")
    return blocks_stage_dir


def depth_blocks_dir_for(session_merged_root: Path, contact_depth_field, caller: str) -> Path:
    """``<session merged root>/<blocks_stage_dir>``, which must exist.

    *session_merged_root* is the directory of the aggregated session CSV the DAG
    resolved (``csv_path.parent``); the stage subdirectory under it comes from
    config. Nothing is composed from repo knowledge of the layout.
    """
    from analysis.pipeline.session_input_variant import blocks_stage_dir_for_session

    blocks_stage_dir = require_blocks_stage_dir(contact_depth_field, caller)
    # The session id is the merged root's folder name; a session declared as manually aligned reads its own stage folder.
    blocks_stage_dir = blocks_stage_dir_for_session(Path(session_merged_root).name, blocks_stage_dir)
    depth_blocks_dir = Path(session_merged_root) / blocks_stage_dir
    if not depth_blocks_dir.is_dir():
        raise ValueError(
            f"{caller}: contact-depth-field blocks directory not found: "
            f"{depth_blocks_dir} (session merged root {session_merged_root}, "
            f"{BLOCKS_STAGE_DIR_KEY}={blocks_stage_dir!r})."
        )
    return depth_blocks_dir


def block_order_id_of_file(source_block_file: str) -> str:
    """The ``NN`` of ``..._block-order-NN_...`` in a block file name, as a string.

    Raises ``ValueError`` when the name carries no such fragment.
    """
    match = _BLOCK_ID_IN_FILE.search(Path(source_block_file).name)
    if match is None:
        raise ValueError(
            f"block_order_id_of_file: {source_block_file!r} carries no "
            f"'_block-order-NN_' fragment."
        )
    return match.group(1)


def require_block_row_column(df: pd.DataFrame, source: str) -> None:
    """Raise unless *df* carries an integer, non-null ``block_row`` column."""
    if BLOCK_ROW_COL not in df.columns:
        raise ValueError(
            f"{source}: column {BLOCK_ROW_COL!r} is missing. It is the join key to the "
            f"interpolated contact depth field and is added by the preparation stage; "
            f"rerun touch_prepare_sessions (and every stage after it)."
        )
    if not pd.api.types.is_integer_dtype(df[BLOCK_ROW_COL]):
        raise ValueError(
            f"{source}: column {BLOCK_ROW_COL!r} has dtype {df[BLOCK_ROW_COL].dtype}, "
            f"expected integers with no missing value."
        )


@dataclass(frozen=True)
class BlockContacts:
    """The depth-field entries of one block for a set of CSV rows.

    Arrays are aligned and in file order (sorted by ``rows``); ``xyz``,
    ``signed_depth_mm`` and ``is_measured`` are ``None`` when not requested.
    """

    source_block_file: str
    parquet_path: Path
    coordinate_space: str
    rows: np.ndarray                    # (N,) int64, non-decreasing
    vertex_id: np.ndarray               # (N,) int32
    xyz: np.ndarray | None              # (N, 3) float32
    signed_depth_mm: np.ndarray | None  # (N,) float64, verbatim (negative = penetrating)
    is_measured: np.ndarray | None      # (N,) bool

    def bounds(self, csv_rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(start, end)`` of each CSV row's entries; ``start == end`` means no contact."""
        csv_rows = np.asarray(csv_rows, dtype=np.int64)
        return (
            np.searchsorted(self.rows, csv_rows, side="left"),
            np.searchsorted(self.rows, csv_rows, side="right"),
        )


def load_block_contacts(
    depth_blocks_dir: Path,
    source_block_file: str,
    block_order_id: str,
    csv_rows: np.ndarray,
    n_forearm_vertices: int,
    *,
    fields: str,
) -> BlockContacts:
    """Read the entries of *csv_rows* from one block's interpolated depth field.

    Parameters
    ----------
    depth_blocks_dir:
        The configured blocks stage directory (``blocks_contact_interpolated``),
        composed by the caller from the session merged root and config.
    source_block_file:
        The CSV's ``source_block_file`` value for these rows.
    block_order_id:
        The rows' ``block_order_id`` as a string; must equal the file's ``NN``.
    csv_rows:
        The ``block_row`` values wanted, strictly increasing.
    n_forearm_vertices:
        Vertex count of the forearm PLY the caller loaded; must equal the
        parquet's ``reference_ply_vertex_count`` or the ids index another mesh.
    fields:
        Which columns to read besides ``row`` and ``vertex_id``, one of
        :data:`CONTACT_FIELDS`: ``"ids"`` reads nothing else, ``"depth"`` adds
        ``signed_depth_mm``, ``"geometry"`` adds ``x, y, z``, ``signed_depth_mm``
        and ``is_measured``. Unrequested arrays are ``None`` on the result.

    Raises ``FileNotFoundError`` for a missing parquet, ``ValueError`` for a block
    id that disagrees with the file name, and
    :class:`~.contact_depth_field_io.ReferencePlyMismatchError` for a forearm
    vertex-count mismatch; the reader raises on any contract violation.
    """
    if not isinstance(block_order_id, str):
        raise TypeError(
            f"load_block_contacts: block_order_id must be a str such as '04', got "
            f"{block_order_id!r} ({type(block_order_id).__name__})."
        )
    file_block_id = block_order_id_of_file(source_block_file)
    if file_block_id != block_order_id:
        raise ValueError(
            f"load_block_contacts: rows with block_order_id={block_order_id!r} name "
            f"source_block_file {source_block_file!r}, whose block is {file_block_id!r}. "
            f"The join key (block_order_id, row) would address another block."
        )
    stage_csv = Path(depth_blocks_dir) / Path(source_block_file).name
    parquet_path = interpolated_depth_field_path_for_csv(stage_csv)
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"load_block_contacts: interpolated contact depth field not found: "
            f"{parquet_path} | blocks dir (config): {depth_blocks_dir} | "
            f"source_block_file (CSV column): {source_block_file}. A missing file means "
            f"the upstream interpolation stage was not run for this block."
        )
    if fields not in CONTACT_FIELDS:
        raise ValueError(
            f"load_block_contacts: fields={fields!r}, expected one of "
            f"{sorted(CONTACT_FIELDS)}."
        )
    columns: Sequence[str] = CONTACT_FIELDS[fields]
    with_geometry = fields == "geometry"
    with_depth = fields in ("depth", "geometry")
    data, metadata = read_block_rows(parquet_path, csv_rows, columns)
    expected = int(metadata["reference_ply_vertex_count"])
    if expected != int(n_forearm_vertices):
        raise ReferencePlyMismatchError(
            f"load_block_contacts: {parquet_path.name} indexes a forearm of {expected} "
            f"vertices (reference_ply={metadata['reference_ply']!r}) but the forearm "
            f"PLY loaded for this session has {int(n_forearm_vertices)}. The vertex ids "
            f"would address another mesh."
        )
    return BlockContacts(
        source_block_file=str(source_block_file),
        parquet_path=parquet_path,
        coordinate_space=metadata["coordinate_space"],
        rows=data["row"].astype(np.int64),
        vertex_id=data["vertex_id"],
        xyz=(np.column_stack([data["x"], data["y"], data["z"]]) if with_geometry else None),
        signed_depth_mm=data["signed_depth_mm"] if with_depth else None,
        is_measured=data["is_measured"] if with_geometry else None,
    )
