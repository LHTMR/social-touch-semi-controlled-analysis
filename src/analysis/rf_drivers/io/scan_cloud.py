"""Loader of the scan cloud of a session, in the pipeline frame and in the camera frame.

Two PLY files hold the same scan points, row for row:

* ``3_merged/<sid>/<sid>_forearm.ply``: the cloud in the pipeline frame, the
  file the cleaned mesh was built from. Its rows are the raw scan vertices,
  the ``vertex_id`` of the per-touch footprints.
* ``3_merged/<sid>/forearm_deduped/<sid>_forearm.ply``: the same cloud before
  any transform, in the frame of the depth camera (camera at the origin,
  looking along +z).

The rigid motion between the two gives the camera position in the pipeline
frame. The scan is a single view, so every scanned point is visible from the
camera and the outward side of the skin is the camera's side: that position is
the outward reference of the curvature fit, with no anatomical assumption.

Index relationships asserted here (each raises when it does not hold):

1. the pipeline-frame PLY and ``<sid>_forearm_vertices.npy`` are the same array
   in the same row order, so a PLY row is a footprint ``vertex_id``;
2. the SHA-256 of the first 4 kB of the pipeline-frame PLY equals the
   ``ply_hash`` stored with the cleaned mesh (the pipeline's own staleness
   check): the cleaned mesh was built from this very file;
3. the camera-frame PLY has the same number of rows, all in front of the
   camera (z > 0), and maps onto the pipeline-frame PLY row by row under a
   proper rigid motion within the configured residual.

Lengths are millimetres. The file name says "forearm"; the scans are of the hand.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy import ndarray

from analysis.rf_drivers.curvature import rigid_motion

logger = logging.getLogger(__name__)

PLY_FORMAT = "binary_little_endian 1.0"
#: Bytes of the PLY the pipeline hashes (``forearm_slim_uv._ply_hash``).
PLY_HASH_BYTES = 4096
_PLY_SCALAR_TYPES = {
    "char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
    "float": "<f4", "double": "<f8",
    "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2", "int32": "<i4", "uint32": "<u4",
    "float32": "<f4", "float64": "<f8",
}
_MAX_HEADER_BYTES = 65536


def ply_hash(ply_path: Path) -> str:
    """SHA-256 hex digest of the first 4 kB of the file (the pipeline's rule)."""
    with open(ply_path, "rb") as handle:
        return hashlib.sha256(handle.read(PLY_HASH_BYTES)).hexdigest()


def read_ply_points(ply_path: Path) -> ndarray:
    """(N, 3) float64 ``x, y, z`` of a binary little-endian point-cloud PLY.

    The file must declare exactly one element, ``vertex``, with scalar
    properties among which ``x``, ``y``, ``z`` are doubles, and its body must be
    exactly ``N`` records long. Anything else raises: this reads the clouds
    Open3D writes in the merged session folders, not PLY files in general.
    """
    ply_path = Path(ply_path)
    if not ply_path.is_file():
        raise FileNotFoundError(f"Scan cloud not found: {ply_path}")
    with open(ply_path, "rb") as handle:
        head = handle.read(_MAX_HEADER_BYTES)
        end = head.find(b"end_header\n")
        if not head.startswith(b"ply\n") or end < 0:
            raise ValueError(f"{ply_path}: not a PLY file with a header of at most {_MAX_HEADER_BYTES} bytes.")
        header_size = end + len(b"end_header\n")
        lines = head[:end].decode("ascii").split("\n")[1:]
        n_vertices = None
        fields: list[tuple[str, str]] = []
        format_line = None
        for line in lines:
            words = line.split()
            if not words or words[0] == "comment":
                continue
            if words[0] == "format":
                format_line = " ".join(words[1:])
            elif words[0] == "element":
                if n_vertices is not None or len(words) != 3 or words[1] != "vertex":
                    raise ValueError(f"{ply_path}: expected a single 'element vertex N', got {line!r}.")
                n_vertices = int(words[2])
            elif words[0] == "property":
                if n_vertices is None or len(words) != 3 or words[1] not in _PLY_SCALAR_TYPES:
                    raise ValueError(f"{ply_path}: unsupported property line {line!r}.")
                fields.append((words[2], _PLY_SCALAR_TYPES[words[1]]))
            else:
                raise ValueError(f"{ply_path}: unexpected header line {line!r}.")
        if format_line != PLY_FORMAT:
            raise ValueError(f"{ply_path}: format {format_line!r}, expected {PLY_FORMAT!r}.")
        if n_vertices is None or n_vertices <= 0:
            raise ValueError(f"{ply_path}: no vertex element.")
        names = [name for name, _ in fields]
        if len(set(names)) != len(names):
            raise ValueError(f"{ply_path}: duplicate property names {names}.")
        record = np.dtype(fields)
        for axis in ("x", "y", "z"):
            if axis not in names or record[axis] != np.dtype("<f8"):
                raise ValueError(f"{ply_path}: property {axis!r} must be a double.")
        handle.seek(0, 2)
        body_size = handle.tell() - header_size
        if body_size != n_vertices * record.itemsize:
            raise ValueError(
                f"{ply_path}: body holds {body_size} bytes, expected {n_vertices} x {record.itemsize}.")
        handle.seek(header_size)
        table = np.fromfile(handle, dtype=record, count=n_vertices)
    points = np.column_stack([table["x"], table["y"], table["z"]]).astype(np.float64)
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{ply_path}: non-finite coordinates.")
    return points


@dataclass(frozen=True)
class ScanCloud:
    """The scan points of a session in both frames, and the motion between them."""

    session_id: str
    points: ndarray                 # (R, 3) mm, pipeline frame; row = vertex_id of the per-touch footprints
    camera_frame_points: ndarray    # (R, 3) mm, the same rows in the camera frame
    rotation: ndarray               # (3, 3): pipeline = camera_frame @ rotation.T + translation
    translation: ndarray            # (3,)
    rigid_residual_mm: float        # largest row-wise residual of that motion
    ply_hash: str

    @property
    def camera_position_xyz(self) -> ndarray:
        """Position of the depth camera in the pipeline frame (image of the camera-frame origin)."""
        return self.translation.copy()

    @property
    def n_points(self) -> int:
        return len(self.points)


def load_scan_cloud(
    pipeline_ply_path: Path,
    camera_frame_ply_path: Path,
    *,
    session_id: str,
    raw_vertices: ndarray,
    mesh_ply_hash: str,
    max_rigid_residual_mm: float,
) -> ScanCloud:
    """Read both clouds of a session and assert the relationships of the module docstring.

    Parameters
    ----------
    raw_vertices:
        ``SessionMesh.raw_vertices`` (``<sid>_forearm_vertices.npy``).
    mesh_ply_hash:
        ``SessionMesh.ply_hash``, stored with the cleaned mesh.
    max_rigid_residual_mm:
        Largest tolerated row-wise distance between the two clouds after the
        best rigid motion.
    """
    pipeline_ply_path, camera_frame_ply_path = Path(pipeline_ply_path), Path(camera_frame_ply_path)
    points = read_ply_points(pipeline_ply_path)
    raw_vertices = np.asarray(raw_vertices)
    if raw_vertices.shape != points.shape or not np.array_equal(raw_vertices, points):
        differing = (int(np.sum(np.any(raw_vertices != points, axis=1)))
                     if raw_vertices.shape == points.shape else None)
        raise ValueError(
            f"{session_id}: {pipeline_ply_path.name} ({points.shape}) and the raw scan vertices "
            f"({raw_vertices.shape}) are not the same array"
            + (f": {differing} rows differ." if differing is not None else ".")
            + " A PLY row would then not be a footprint vertex id."
        )
    file_hash = ply_hash(pipeline_ply_path)
    if file_hash != mesh_ply_hash:
        raise ValueError(
            f"{session_id}: the cleaned mesh was built from a scan with hash {mesh_ply_hash}, "
            f"but {pipeline_ply_path} has hash {file_hash}."
        )
    camera_points = read_ply_points(camera_frame_ply_path)
    if camera_points.shape != points.shape:
        raise ValueError(
            f"{session_id}: the camera-frame cloud holds {len(camera_points)} points, "
            f"the pipeline-frame cloud {len(points)}; they cannot be matched row by row."
        )
    behind = int(np.sum(camera_points[:, 2] <= 0))
    if behind:
        raise ValueError(
            f"{session_id}: {behind} point(s) of {camera_frame_ply_path.name} have z <= 0; "
            f"a depth camera at the origin sees only points in front of it, so this is not the camera frame."
        )
    rotation, translation, residual = rigid_motion(camera_points, points, max_rigid_residual_mm)
    logger.info(
        "[RF drivers] %s: scan cloud %d points; camera frame -> pipeline frame rigid within %.3f mm; "
        "camera %.0f mm from the cloud centre.",
        session_id, len(points), residual, float(np.linalg.norm(translation - points.mean(axis=0))),
    )
    return ScanCloud(
        session_id=session_id, points=points, camera_frame_points=camera_points, rotation=rotation,
        translation=translation, rigid_residual_mm=residual, ply_hash=file_hash,
    )
