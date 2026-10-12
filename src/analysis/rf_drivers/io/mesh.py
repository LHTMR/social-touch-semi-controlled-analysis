"""Loader of the per-session skin mesh.

Two files describe a session's surface:

* ``<sid>_slim_uv.npz`` (``spatial_precompute_slim_uv``): the cleaned,
  triangulated mesh ``V`` / ``F`` and its flattening ``uv``. Every stored RF map
  and every boundary lives on these vertices.
* ``<sid>_forearm_vertices.npy`` (merged session folder): the raw scan
  vertices. The row number is the ``vertex_id`` of the per-touch footprints.

The two vertex sets differ (cleaning drops and adds vertices), so the loader
also builds the pipeline's link between them: **each cleaned vertex takes the
value of its nearest raw vertex** (``clean_to_raw``). That is the direction
``spatial_build_response_fields`` uses; the reverse map would send several raw
vertices to one cleaned vertex and is not the stored maps' rule.

Lengths are millimetres. The file name says "forearm"; the scans are of the hand.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy import ndarray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from analysis.rf_drivers.curvature import Surface

logger = logging.getLogger(__name__)

#: Exact key set of ``<sid>_slim_uv.npz``.
SLIM_UV_KEYS: frozenset[str] = frozenset({
    "V", "F", "uv", "center_vid", "boundary_vid", "ply_mtime", "ply_hash",
    "rf_npz_mtime", "centroid_3d", "mesh_method", "config_hash",
})

VALID_MESH_METHODS: tuple[str, ...] = ("bpa", "delaunay")

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_DEGENERATE_FACE_AREA_MM2 = 1e-9


@dataclass(frozen=True)
class Chart:
    """The flattening of a mesh as 2-D positions in millimetres."""

    positions_mm: ndarray          # (N, 2): uv times ``mm_per_uv_unit``
    mm_per_uv_unit: float          # median over edges of 3-D length / uv length
    edge_ratio_p05: float          # 5th and 95th percentile of (3-D length / chart length) over edges:
    edge_ratio_p95: float          # 1 for an isometric chart; the spread is the distortion of the flattening


@dataclass(frozen=True)
class SessionMesh:
    """Cleaned session mesh, its flattening, and its link to the raw scan."""

    session_id: str
    surface: Surface                     # cleaned mesh: points, faces, areas, boundary, edge graph
    uv: ndarray                          # (N, 2) SLIM flattening of the cleaned vertices
    mesh_method: str                     # 'bpa' or 'delaunay'
    ply_hash: str                        # sha256 of the scan the mesh was built from
    raw_vertices: ndarray                # (R, 3) mm; row = vertex_id of the per-touch footprints
    clean_to_raw: ndarray                # (N,) int64, nearest raw vertex of each cleaned vertex
    clean_to_raw_distance_mm: ndarray    # (N,) distance to that raw vertex

    @property
    def vertices(self) -> ndarray:
        return self.surface.points

    @property
    def faces(self) -> ndarray:
        return self.surface.faces

    @property
    def n_vertices(self) -> int:
        return len(self.surface.points)

    @property
    def n_raw_vertices(self) -> int:
        return len(self.raw_vertices)

    @property
    def vertex_area_mm2(self) -> ndarray:
        """One third of the summed 3-D areas of the triangles around each vertex."""
        return self.surface.vertex_area

    @property
    def boundary_vertex_mask(self) -> ndarray:
        """True on the vertices of the mesh boundary loop (where the scan ends)."""
        return self.surface.boundary_vertex_mask

    def chart(self) -> Chart:
        """The flattening scaled to millimetres by one factor for the whole mesh."""
        edges = self.surface.edges
        uv_length = np.linalg.norm(self.uv[edges[:, 0]] - self.uv[edges[:, 1]], axis=1)
        if not np.all(uv_length > 0):
            raise ValueError(
                f"{self.session_id}: {int(np.sum(uv_length <= 0))} mesh edge(s) have zero length in the flattening.")
        ratio = self.surface.edge_length / uv_length
        scale = float(np.median(ratio))
        low, high = np.percentile(ratio / scale, [5.0, 95.0])
        return Chart(positions_mm=self.uv * scale, mm_per_uv_unit=scale,
                     edge_ratio_p05=float(low), edge_ratio_p95=float(high))

    def geodesic_distance_to_boundary_mm(self) -> ndarray:
        """Edge-graph distance (mm) from every cleaned vertex to the scan edge."""
        boundary = np.flatnonzero(self.surface.boundary_vertex_mask)
        distance = dijkstra(self.surface.graph, directed=False, indices=boundary, min_only=True)
        if not np.all(np.isfinite(distance)):
            raise ValueError(
                f"{self.session_id}: {int(np.sum(~np.isfinite(distance)))} vertices are not "
                f"connected to the mesh boundary."
            )
        return distance


def _require_in_range(value: float, bounds: tuple[float, float], what: str) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{what} = {value:.4g} is outside [{low}, {high}].")


def _require_disc_topology(surface: Surface, session_id: str) -> None:
    """Raise unless the mesh is one manifold component with one boundary loop."""
    n = len(surface.points)
    unreferenced = int(np.sum(surface.vertex_area <= 0))
    if unreferenced:
        raise ValueError(f"{session_id}: {unreferenced} mesh vertices belong to no face.")
    degenerate = int(np.sum(surface.face_area < _DEGENERATE_FACE_AREA_MM2))
    if degenerate:
        raise ValueError(f"{session_id}: {degenerate} degenerate (zero-area) faces.")
    non_manifold = int(np.sum(surface.edge_face_count > 2))
    if non_manifold:
        raise ValueError(f"{session_id}: {non_manifold} non-manifold edges (shared by > 2 faces).")
    n_components, _ = connected_components(surface.graph, directed=False)
    if n_components != 1:
        raise ValueError(f"{session_id}: mesh has {n_components} connected components, expected 1.")
    boundary_edges = surface.edges[surface.edge_face_count == 1]
    if len(boundary_edges) == 0:
        raise ValueError(f"{session_id}: mesh has no boundary edge; a single-view scan has one.")
    boundary_vertices = np.unique(boundary_edges)
    remap = -np.ones(n, dtype=np.int64)
    remap[boundary_vertices] = np.arange(len(boundary_vertices))
    loop_graph = coo_matrix(
        (np.ones(len(boundary_edges)), (remap[boundary_edges[:, 0]], remap[boundary_edges[:, 1]])),
        shape=(len(boundary_vertices), len(boundary_vertices)),
    )
    n_loops, _ = connected_components(loop_graph, directed=False)
    if n_loops != 1:
        raise ValueError(f"{session_id}: mesh has {n_loops} boundary loops, expected 1 (holes are filled upstream).")


def load_session_mesh(
    slim_uv_npz_path: Path,
    raw_vertices_npy_path: Path,
    *,
    session_id: str,
    expected_n_raw_vertices: int,
    clean_to_raw_max_distance_mm: float,
    mesh_extent_range_mm: tuple[float, float],
    mesh_edge_median_range_mm: tuple[float, float],
) -> SessionMesh:
    """Read and validate one session's cleaned mesh and raw scan vertices.

    Parameters
    ----------
    expected_n_raw_vertices:
        ``n_vertices`` recorded by ``spatial_map_single_touch`` for the session:
        the per-touch footprints index a scan of exactly that many vertices.
    clean_to_raw_max_distance_mm:
        A cleaned vertex further than this from every raw vertex raises: the
        mesh and the scan are then not the same surface.
    mesh_extent_range_mm, mesh_edge_median_range_mm:
        Unit checks (millimetres) on the largest bounding-box side and on the
        median edge length.
    """
    slim_uv_npz_path = Path(slim_uv_npz_path)
    raw_vertices_npy_path = Path(raw_vertices_npy_path)
    for path in (slim_uv_npz_path, raw_vertices_npy_path):
        if not path.is_file():
            raise FileNotFoundError(f"{session_id}: mesh input not found: {path}")

    with np.load(slim_uv_npz_path, allow_pickle=False) as npz:
        keys = set(npz.keys())
        if keys != SLIM_UV_KEYS:
            raise ValueError(
                f"{slim_uv_npz_path}: unexpected key set. Missing {sorted(SLIM_UV_KEYS - keys)}, "
                f"unknown {sorted(keys - SLIM_UV_KEYS)}."
            )
        vertices = npz["V"]
        faces = npz["F"]
        uv = npz["uv"]
        mesh_method = str(npz["mesh_method"])
        ply_hash = str(npz["ply_hash"])

    if vertices.dtype != np.float64 or uv.dtype != np.float64:
        raise ValueError(
            f"{slim_uv_npz_path}: V and uv must be float64, got {vertices.dtype} and {uv.dtype}."
        )
    if uv.ndim != 2 or uv.shape != (len(vertices), 2) or not np.all(np.isfinite(uv)):
        raise ValueError(
            f"{slim_uv_npz_path}: uv must be finite ({len(vertices)}, 2), got shape {uv.shape}."
        )
    if mesh_method not in VALID_MESH_METHODS:
        raise ValueError(
            f"{slim_uv_npz_path}: mesh_method {mesh_method!r} is not one of {VALID_MESH_METHODS}."
        )
    if not _SHA256_PATTERN.match(ply_hash):
        raise ValueError(f"{slim_uv_npz_path}: ply_hash {ply_hash!r} is not a sha256 hex digest.")

    surface = Surface(vertices, faces)        # validates shapes, dtypes, finiteness, face indices
    _require_disc_topology(surface, session_id)
    extent = float((vertices.max(axis=0) - vertices.min(axis=0)).max())
    _require_in_range(extent, mesh_extent_range_mm, f"{session_id}: largest mesh extent (mm)")
    _require_in_range(
        float(np.median(surface.edge_length)), mesh_edge_median_range_mm,
        f"{session_id}: median mesh edge length (mm)",
    )

    raw_vertices = np.load(raw_vertices_npy_path, allow_pickle=False)
    if (raw_vertices.dtype != np.float64 or raw_vertices.ndim != 2
            or raw_vertices.shape[1] != 3 or not np.all(np.isfinite(raw_vertices))):
        raise ValueError(
            f"{raw_vertices_npy_path}: expected finite float64 (R, 3), got "
            f"{raw_vertices.dtype} {raw_vertices.shape}."
        )
    if len(raw_vertices) != expected_n_raw_vertices:
        raise ValueError(
            f"{raw_vertices_npy_path}: {len(raw_vertices)} raw scan vertices, but the per-touch "
            f"footprints were computed on {expected_n_raw_vertices}."
        )

    distance, clean_to_raw = cKDTree(raw_vertices).query(vertices)
    if float(distance.max()) > clean_to_raw_max_distance_mm:
        raise ValueError(
            f"{session_id}: a cleaned-mesh vertex is {float(distance.max()):.3f} mm from the "
            f"nearest raw scan vertex (limit {clean_to_raw_max_distance_mm} mm): "
            f"{slim_uv_npz_path.name} and {raw_vertices_npy_path.name} are not the same surface."
        )
    logger.info(
        "[RF drivers] %s: mesh %d vertices / %d faces (%s), %d raw scan vertices, "
        "largest clean-to-raw distance %.3f mm.",
        session_id, len(vertices), len(surface.faces), mesh_method, len(raw_vertices),
        float(distance.max()),
    )
    return SessionMesh(
        session_id=session_id,
        surface=surface,
        uv=uv,
        mesh_method=mesh_method,
        ply_hash=ply_hash,
        raw_vertices=raw_vertices,
        clean_to_raw=clean_to_raw.astype(np.int64),
        clean_to_raw_distance_mm=distance,
    )
