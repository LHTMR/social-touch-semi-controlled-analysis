"""Per-gesture vertex-level context for boundary methods that need more than the grid.

Most boundary methods map the interpolated grid ``(grid_u, grid_v, grid_z)`` to a
contour. A method that declares ``requires_vertex_context = True`` additionally
receives a :class:`GestureVertexContext`: the per-vertex fields the grid was built
from (pre-threshold heatmap, unique-touch count), the SLIM mesh, the exposure map
on the grid, the UV -> mm scale and the per-touch response matrices (so the method
can resample touches).

Both dataclasses are frozen and validate their shapes on construction (fail-fast);
they know nothing about where the data came from (the builder lives in
``data/rf_boundary_vertex_context.py``).

Per-touch aggregation (identical to the production heatmap):

    heatmap_pre_threshold[v] = sum_t w_t R[t, v] / sum_t w_t M[t, v]
    unique_count[v]          = sum_t w_t C[t, v]

``R`` holds each touch's response at each contacted vertex, ``M`` the indicator
that the touch has a response there, ``C`` the indicator that the touch contacted
the vertex; ``w`` are non-negative integer touch weights (1 on the gesture's
touches for the published map, bootstrap multiplicities for a resample).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

__all__ = ["TouchResponseMatrices", "GestureVertexContext", "aggregate_touch_fields"]


@dataclass(frozen=True)
class TouchResponseMatrices:
    """Sparse ``(T, n_vertices)`` per-touch matrices on SLIM vertices + gesture weights."""

    response: sparse.csr_matrix
    """R: per-touch response value at each vertex (0 where absent)."""

    response_mask: sparse.csr_matrix
    """M: 1 where the touch has a response value at the vertex."""

    contact: sparse.csr_matrix
    """C: 1 where the touch contacted the vertex (unique (touch, vertex) pairs)."""

    touch_weights: np.ndarray
    """(T,) float: 1 for the gesture's touches, 0 otherwise."""

    def __post_init__(self) -> None:
        for name in ("response", "response_mask", "contact"):
            m = getattr(self, name)
            if not sparse.issparse(m):
                raise TypeError(f"TouchResponseMatrices.{name} must be a scipy sparse matrix")
        shape = self.response.shape
        if self.response_mask.shape != shape or self.contact.shape != shape:
            raise ValueError(
                "TouchResponseMatrices: R/M/C shapes differ: "
                f"{shape}, {self.response_mask.shape}, {self.contact.shape}"
            )
        w = self.touch_weights
        if not isinstance(w, np.ndarray) or w.shape != (shape[0],):
            raise ValueError(
                f"TouchResponseMatrices.touch_weights must have shape ({shape[0]},), "
                f"got {getattr(w, 'shape', type(w).__name__)}"
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0) or not np.all(w == np.rint(w)):
            raise ValueError("TouchResponseMatrices.touch_weights must be non-negative integers")
        if not w.sum() > 0:
            raise ValueError("TouchResponseMatrices.touch_weights select no touch")

    @property
    def n_touches_total(self) -> int:
        return int(self.response.shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.response.shape[1])


def aggregate_touch_fields(
    touches: TouchResponseMatrices, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(pre_threshold, unique_count)`` per vertex for touch weights ``weights``.

    ``pre_threshold`` is NaN where no weighted touch has a response; ``unique_count``
    is the (rounded) weighted contact count, int64.
    """
    num = touches.response.T @ weights
    den = touches.response_mask.T @ weights
    pre = np.full(num.shape, np.nan)
    ok = den > 0
    pre[ok] = num[ok] / den[ok]
    cnt = np.rint(touches.contact.T @ weights).astype(np.int64)
    return pre, cnt


@dataclass(frozen=True)
class GestureVertexContext:
    """Everything a vertex-aware boundary method needs for ONE gesture subset.

    The grid arrays are on the same ``(R, C)`` grid as the gesture's
    ``(grid_u, grid_v, grid_z)``.
    """

    heatmap_pre_threshold: np.ndarray
    """(n_v,) per-vertex mean response before the overlap threshold (NaN = never)."""

    unique_count: np.ndarray
    """(n_v,) number of distinct touches contacting each vertex."""

    forearm_uv: np.ndarray
    """(n_v, 2) aligned (+ flipped) SLIM UV coordinates (same frame as the grid)."""

    slim_faces: np.ndarray
    """(F, 3) SLIM triangle indices."""

    slim_V: np.ndarray
    """(n_v, 3) SLIM vertex positions (mm)."""

    n_touches: int
    """Number of touches in the gesture subset."""

    threshold: int
    """Vertex overlap threshold (touch count) used for the published map."""

    count_map: np.ndarray
    """(R, C) unique-touch count linearly interpolated on the grid (NaN off-mesh)."""

    uv_to_mm: float
    """mm per UV unit."""

    cell_mm: tuple[float, float]
    """Grid cell size (du_mm, dv_mm); cells need not be square."""

    touches: TouchResponseMatrices
    """Per-touch response matrices (the gesture's touches carry weight 1)."""

    def __post_init__(self) -> None:
        n_v = self.forearm_uv.shape[0] if isinstance(self.forearm_uv, np.ndarray) else -1
        if not isinstance(self.forearm_uv, np.ndarray) or self.forearm_uv.shape != (n_v, 2):
            raise ValueError("GestureVertexContext.forearm_uv must be an (n_v, 2) array")
        for name in ("heatmap_pre_threshold", "unique_count"):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.shape != (n_v,):
                raise ValueError(
                    f"GestureVertexContext.{name} must have shape ({n_v},), "
                    f"got {getattr(a, 'shape', type(a).__name__)}"
                )
        if not isinstance(self.slim_V, np.ndarray) or self.slim_V.shape != (n_v, 3):
            raise ValueError(f"GestureVertexContext.slim_V must have shape ({n_v}, 3)")
        f = self.slim_faces
        if not isinstance(f, np.ndarray) or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("GestureVertexContext.slim_faces must be an (F, 3) array")
        if f.size and (f.min() < 0 or f.max() >= n_v):
            raise ValueError("GestureVertexContext.slim_faces index outside the vertex range")
        for name in ("n_touches", "threshold"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 1:
                raise ValueError(f"GestureVertexContext.{name} must be a positive int, got {val!r}")
        if not isinstance(self.count_map, np.ndarray) or self.count_map.ndim != 2:
            raise ValueError("GestureVertexContext.count_map must be a 2-D array")
        if not (np.isfinite(self.uv_to_mm) and self.uv_to_mm > 0):
            raise ValueError(f"GestureVertexContext.uv_to_mm must be > 0, got {self.uv_to_mm}")
        if len(self.cell_mm) != 2 or not all(np.isfinite(c) and c > 0 for c in self.cell_mm):
            raise ValueError(f"GestureVertexContext.cell_mm must be two positive sizes, got {self.cell_mm}")
        if not isinstance(self.touches, TouchResponseMatrices):
            raise TypeError("GestureVertexContext.touches must be a TouchResponseMatrices")
        if self.touches.n_vertices != n_v:
            raise ValueError(
                f"GestureVertexContext: touch matrices cover {self.touches.n_vertices} "
                f"vertices, the mesh has {n_v}"
            )
        if int(round(float(self.touches.touch_weights.sum()))) != int(self.n_touches):
            raise ValueError(
                f"GestureVertexContext: touch weights sum to "
                f"{self.touches.touch_weights.sum()} but n_touches = {self.n_touches}"
            )
