"""Synthetic interpolated contact depth fields, built the way the producer writes them.

Shared by the reader, playback, population and explorer tests. Everything is
written into ``tmp_path``: parquet files through ``pyarrow`` with the producer's
exact schema and metadata keys, and a small forearm PLY. No real data is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.receptive_field_mapping.data.contact_depth_field_interpolated_io import (  # noqa: E402
    BLOCK_ARROW_SCHEMA,
    SESSION_ARROW_SCHEMA,
)

SESSION = "2022-01-01_ST99-99"   # a made-up session: every real session is declared as manually aligned (configs/session_input_variants.yaml), the fixtures write the plain file names
BLOCK_ID = "04"
BLOCK_CSV = f"{SESSION}_semicontrolled_block-order-{BLOCK_ID}_merged_data_pca-xyz.csv"
BLOCK_PARQUET = (
    f"{SESSION}_semicontrolled_block-order-{BLOCK_ID}"
    f"_contact_depth_field_interpolated_pca-xyz.parquet"
)
BLOCKS_STAGE_DIR = "blocks_contact_interpolated"
N_FOREARM_VERTICES = 40


def block_csv_name(block_id: str) -> str:
    return f"{SESSION}_semicontrolled_block-order-{block_id}_merged_data_pca-xyz.csv"


def block_parquet_name(block_id: str) -> str:
    return (
        f"{SESSION}_semicontrolled_block-order-{block_id}"
        f"_contact_depth_field_interpolated_pca-xyz.parquet"
    )


def forearm_vertices(n: int = N_FOREARM_VERTICES) -> np.ndarray:
    """A line of vertices at x = 0, 1, 2, ... (vertex k sits at x = k)."""
    return np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n), np.zeros(n)])


def write_forearm(ply_path: Path, n: int = N_FOREARM_VERTICES) -> np.ndarray:
    import open3d as o3d  # type: ignore

    ply_path.parent.mkdir(parents=True, exist_ok=True)
    verts = forearm_vertices(n)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(verts)
    o3d.io.write_point_cloud(str(ply_path), cloud)
    return verts


def block_metadata(**overrides: str) -> dict[str, str]:
    """The metadata the producer writes for a block table (all str -> str)."""
    meta = {
        "coordinate_space": "rf_centered",
        "reference_ply": f"{SESSION}_forearm.ply",
        "reference_ply_vertex_count": str(N_FOREARM_VERTICES),
        "dedup_epsilon": "0.001",
        "units": "mm",
        "sign_convention": "negative_is_penetrating",
        "pipeline_stage": "postprocessing",
        "schema": "contact_depth_field_interpolated",
        "schema_version": "4",
        "source_schema_version": "2",
        "produced_by": "postprocessing.contact_interpolation.pipeline_stage",
        "source_commit": "0000000",
        "merged_csv": BLOCK_CSV,
        "contact_mode": "single",
        "gap_counts": json.dumps({"interpolated": 1, "onset": 0, "offset": 1}),
        "param_k_neighbours": "10",
    }
    meta.update(overrides)
    return meta


def entries(
    rows: Sequence[int],
    vertex_ids: Sequence[int],
    depths: Sequence[float] | None = None,
    measured: Sequence[bool] | None = None,
    touch_ids: Sequence[int] | None = None,
    edge_projected: Sequence[bool] | None = None,
) -> dict[str, np.ndarray]:
    """Column arrays of a block table; x is the vertex position (vertex k at x=k)."""
    n = len(rows)
    vid = np.asarray(vertex_ids, dtype=np.int32)
    return {
        "row": np.asarray(rows, dtype=np.int32),
        "time_nerve": np.asarray(rows, dtype=np.float64) * 0.001,
        "x": vid.astype(np.float32),
        "y": np.zeros(n, dtype=np.float32),
        "z": np.zeros(n, dtype=np.float32),
        "signed_depth_mm": np.asarray(
            depths if depths is not None else [-1.0] * n, dtype=np.float64
        ),
        "vertex_id": vid,
        "is_measured": np.asarray(
            measured if measured is not None else [True] * n, dtype=bool
        ),
        "touch_id": np.asarray(
            touch_ids if touch_ids is not None else [1] * n, dtype=np.int32
        ),
        "is_edge_projected": np.asarray(
            edge_projected if edge_projected is not None else [False] * n, dtype=bool
        ),
    }


def write_block_parquet(
    path: Path,
    columns: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
    row_group_size: int | None = None,
    schema: pa.Schema = BLOCK_ARROW_SCHEMA,
    write_statistics: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [pa.array(columns[f.name], type=f.type) for f in schema]
    table = pa.Table.from_arrays(arrays, schema=schema).replace_schema_metadata(
        metadata if metadata is not None else block_metadata()
    )
    pq.write_table(table, path, row_group_size=row_group_size,
                   write_statistics=write_statistics)
    return path


def session_metadata(block_ids: Sequence[str], **overrides: str) -> dict[str, str]:
    carried = {k: v for k, v in block_metadata().items() if k in (
        "coordinate_space", "reference_ply", "reference_ply_vertex_count",
        "dedup_epsilon", "units", "sign_convention", "pipeline_stage")}
    blocks = [{"block_order_id": b, "source_block_file": block_parquet_name(b),
               "merged_csv": block_csv_name(b), "contact_mode": "single",
               "gap_counts": {}, "n_rows": 0} for b in block_ids]
    meta = {**carried, "schema": "contact_depth_field_interpolated_session",
            "schema_version": "3", "produced_by": "_4_merging.aggregate_blocks_session",
            "blocks": json.dumps(blocks)}
    meta.update(overrides)
    return meta


def write_session_parquet(
    path: Path,
    blocks: dict[str, dict[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
    row_group_size: int | None = None,
) -> Path:
    """Concatenate block tables in the given order, adding the two string columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = []
    for block_id, cols in blocks.items():
        n = len(cols["row"])
        full = dict(cols)
        full["source_block_file"] = np.array([block_parquet_name(block_id)] * n, dtype=object)
        full["block_order_id"] = np.array([block_id] * n, dtype=object)
        arrays = [pa.array(full[f.name], type=f.type) for f in SESSION_ARROW_SCHEMA]
        tables.append(pa.Table.from_arrays(arrays, schema=SESSION_ARROW_SCHEMA))
    table = pa.concat_tables(tables).replace_schema_metadata(
        metadata if metadata is not None else session_metadata(list(blocks))
    )
    pq.write_table(table, path, row_group_size=row_group_size)
    return path
