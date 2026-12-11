"""Grid <-> skin mesh: paint a 150 x 150 UV grid onto the mesh vertices and lift grid contours to 3-D lines. No Qt, no drawing calls.

Values are read from the grid cell nearest to each vertex's UV (a vertex outside the grid gets NaN). Contours are found on the grid in UV and mapped to 3-D by
barycentric interpolation inside the mesh triangle that contains the point; points outside every triangle are dropped (the polyline is cut there) and counted.
"""
from __future__ import annotations

from dataclasses import dataclass

import contourpy
import numpy as np
import pyvista as pv
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import MeshData


EXTRAPOLATE_CELLS = 1.5       # a point outside the mesh edge is placed on the extension of the nearest triangle when it is within this many grid cells of its centre


@dataclass(frozen=True)
class Lines3D:
    poly: pv.PolyData | None      # None when the mask has no contour
    n_points: int
    n_dropped: int                # contour points farther than EXTRAPOLATE_CELLS outside the mesh (cut out)
    n_extrapolated: int = 0       # contour points just outside the mesh edge, placed by extending the nearest triangle


class SurfaceMapper:
    def __init__(self, mesh: MeshData, offset_mm: float) -> None:
        self.mesh = mesh
        self.offset_mm = float(offset_mm)
        gu, gv = mesh.grid_u, mesh.grid_v
        self._du, self._dv = float(gu[1] - gu[0]), float(gv[1] - gv[0])
        fi = np.rint((mesh.uv[:, 0] - gu[0]) / self._du).astype(int)
        fj = np.rint((mesh.uv[:, 1] - gv[0]) / self._dv).astype(int)
        self._inside = (fi >= 0) & (fi < len(gu)) & (fj >= 0) & (fj < len(gv))
        self._fi, self._fj = np.clip(fi, 0, len(gu) - 1), np.clip(fj, 0, len(gv) - 1)
        self._tri = Triangulation(mesh.uv[:, 0], mesh.uv[:, 1], mesh.faces)
        self._finder = self._tri.get_trifinder()
        self._centroids = cKDTree(mesh.uv[mesh.faces].mean(axis=1))
        self._reach = EXTRAPOLATE_CELLS * max(abs(self._du), abs(self._dv))
        self.n_extrapolated_last = 0
        self.normals = self._outward_normals()
        self.poly = pv.PolyData(mesh.V, np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel())

    def _outward_normals(self) -> np.ndarray:
        V, F = self.mesh.V, self.mesh.faces
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n = np.zeros_like(V)
        for k in range(3):
            np.add.at(n, F[:, k], fn)
        norm = np.linalg.norm(n, axis=1, keepdims=True)
        if (norm == 0).any():
            raise ValueError("the skin mesh has a vertex with a zero normal")
        n = n / norm
        if float(np.mean(np.sum(n * (V - V.mean(0)), axis=1))) < 0:     # orient away from the middle of the scanned arm
            n = -n
        return n

    # -- values
    def paint(self, grid: np.ndarray) -> np.ndarray:
        """Per-vertex value of a (150, 150) grid; NaN where the vertex is outside the grid or the cell has no value."""
        g = np.asarray(grid, float)
        if g.shape != (len(self.mesh.grid_u), len(self.mesh.grid_v)):
            raise ValueError(f"grid shape {g.shape} differs from the mesh grid")
        out = g[self._fi, self._fj]
        out[~self._inside] = np.nan
        return out

    # -- positions
    def _bary(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tri = np.asarray(self._finder(uv[:, 0], uv[:, 1])).copy()
        outside = tri < 0
        self.n_extrapolated_last = 0
        if outside.any():                                   # just outside the mesh edge: extend the nearest triangle (barycentric weights go slightly negative)
            dist, near = self._centroids.query(uv[outside])
            near = np.where(dist <= self._reach, near, -1)
            tri[outside] = near
            self.n_extrapolated_last = int((near >= 0).sum())
        ok = tri >= 0
        w = np.full((len(uv), 3), np.nan)
        if ok.any():
            F = self.mesh.faces[tri[ok]]
            a, b, c = (self.mesh.uv[F[:, k]] for k in range(3))
            p = uv[ok]
            d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            l1 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / d
            l2 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / d
            w[ok] = np.stack([l1, l2, 1 - l1 - l2], axis=1)
        return tri, ok, w

    def to_3d(self, uv: np.ndarray, lift: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """3-D positions of UV points (NaN rows for points outside the mesh) and the boolean 'inside the mesh' of each point."""
        uv = np.atleast_2d(np.asarray(uv, float))
        tri, ok, w = self._bary(uv)
        pts = np.full((len(uv), 3), np.nan)
        if ok.any():
            F = self.mesh.faces[tri[ok]]
            P = np.einsum("nk,nkd->nd", w[ok], self.mesh.V[F])
            if lift and self.offset_mm > 0:
                N = np.einsum("nk,nkd->nd", w[ok], self.normals[F])
                P = P + self.offset_mm * N / np.linalg.norm(N, axis=1, keepdims=True)
            pts[ok] = P
        return pts, ok

    def cell_uv(self, cell: tuple[int, int]) -> np.ndarray:
        return np.array([self.mesh.grid_u[cell[0]], self.mesh.grid_v[cell[1]]])

    def cell_to_3d(self, cell: tuple[int, int]) -> np.ndarray:
        pts, ok = self.to_3d(self.cell_uv(cell)[None, :])
        if not ok[0]:
            raise ValueError(f"grid cell {cell} lies outside the skin mesh")
        return pts[0]

    # -- contours
    def lines(self, mask: np.ndarray) -> Lines3D:
        """3-D polylines of the boundary of a boolean grid mask."""
        m = np.asarray(mask, bool)
        if m.shape != (len(self.mesh.grid_u), len(self.mesh.grid_v)):
            raise ValueError(f"mask shape {m.shape} differs from the mesh grid")
        if not m.any():
            return Lines3D(None, 0, 0)
        padded = np.zeros((m.shape[0] + 2, m.shape[1] + 2))
        padded[1:-1, 1:-1] = m
        gu = np.concatenate([[self.mesh.grid_u[0] - self._du], self.mesh.grid_u, [self.mesh.grid_u[-1] + self._du]])
        gv = np.concatenate([[self.mesh.grid_v[0] - self._dv], self.mesh.grid_v, [self.mesh.grid_v[-1] + self._dv]])
        raw = contourpy.contour_generator(x=gu, y=gv, z=padded.T).lines(0.5)
        points: list[np.ndarray] = []
        cells: list[int] = []
        n_total = n_dropped = n_extra = 0
        for line in raw:
            pts, ok = self.to_3d(np.asarray(line))
            n_extra += self.n_extrapolated_last
            n_total += len(ok)
            n_dropped += int((~ok).sum())
            start = 0
            while start < len(ok):
                if not ok[start]:
                    start += 1
                    continue
                end = start
                while end < len(ok) and ok[end]:
                    end += 1
                if end - start >= 2:
                    base = sum(len(p) for p in points)
                    points.append(pts[start:end])
                    cells += [end - start, *range(base, base + end - start)]
                start = end
        if not points:
            return Lines3D(None, n_total, n_dropped, n_extra)
        poly = pv.PolyData(np.vstack(points))
        poly.lines = np.asarray(cells, dtype=np.int64)
        return Lines3D(poly, n_total, n_dropped, n_extra)
