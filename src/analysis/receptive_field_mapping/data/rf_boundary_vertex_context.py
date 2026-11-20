"""Build the per-gesture :class:`GestureVertexContext` for vertex-aware boundary methods.

Inputs are the stage's already-loaded :class:`BoundaryInputs` (population data +
the per-touch RF maps read from ``single_touch_rf_maps_<metric>.npz``, which every
boundary node already declares as an input) and the :class:`PreparedBoundaryData`
(aligned UV frame, grids, per-gesture param-free fields). Nothing is read from
disk here.

Per-touch matrices on SLIM vertices (raw PLY vertex -> SLIM vertex by the same
nearest-neighbour map the production heatmap uses):

    R[t, v] = touch t's response at vertex v      M[t, v] = 1 where R is defined
    C[t, v] = 1 where touch t contacted vertex v (unique (touch, vertex) pairs)

Fail-fast consistency check: for every gesture, aggregating ``R / M / C`` over the
gesture's touches must reproduce the param-free fields the grid was built from
(``per_gesture_slim_raw`` / ``per_gesture_slim_unique_count``, i.e. the shared
response-fields NPZ). A mismatch (e.g. stroke labels relabelled upstream by the
manual stroke axis but not here) raises ``ValueError``.
"""

from __future__ import annotations

import matplotlib.tri as mtri
import numpy as np
from scipy import sparse

from analysis.receptive_field_mapping.boundary.vertex_context import (
    GestureVertexContext,
    TouchResponseMatrices,
    aggregate_touch_fields,
)
from analysis.receptive_field_mapping.data.rf_boundary_preparation import _map_slim_to_raw
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    BoundaryInputs,
    PreparedBoundaryData,
)
from analysis.receptive_field_mapping.data.rf_population_heatmap import (
    build_gesture_touch_indices,
)
from analysis.receptive_field_mapping.rendering.rf_population_map_renderer import (
    compute_uv_to_mm_scale,
)

__all__ = [
    "build_touch_response_matrices",
    "gesture_touch_indices",
    "build_vertex_contexts",
]

# Relative / absolute tolerance of the recomputed pre-threshold heatmap against
# the param-free field (float64 sums of the same terms in a different order).
_FIELD_RTOL = 1e-9
_FIELD_ATOL = 1e-9


def build_touch_response_matrices(inputs: BoundaryInputs):
    """``(R, M, C)`` sparse ``(T, n_slim)`` matrices on SLIM vertices (see module doc)."""
    pop = inputs.pop_data
    rf = inputs.rf_data
    T = len(pop.touch_triple_keys)
    n_raw = len(pop.forearm_vertices)
    if len(rf.rf_vertex_indices) != T or len(rf.rf_values) != T:
        raise ValueError(
            f"{inputs.session_id}: per-touch RF data holds {len(rf.rf_vertex_indices)} touches, "
            f"population data {T}"
        )
    ct = np.asarray(pop.cp_touch_idx, dtype=np.int64)
    cv = np.asarray(pop.cp_vertex_idx, dtype=np.int64)
    pair = np.unique(ct * n_raw + cv)
    C = sparse.csr_matrix(
        (np.ones(pair.size), (pair // n_raw, pair % n_raw)), shape=(T, n_raw)
    )
    lengths = [len(a) for a in rf.rf_vertex_indices]
    rows = np.repeat(np.arange(T), lengths)
    cols = np.concatenate([np.asarray(a, dtype=np.int64) for a in rf.rf_vertex_indices]) \
        if rows.size else np.empty(0, dtype=np.int64)
    vals = np.concatenate([np.asarray(a, dtype=np.float64) for a in rf.rf_values]) \
        if rows.size else np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{inputs.session_id}: non-finite per-touch RF value")
    if cols.size and (cols.min() < 0 or cols.max() >= n_raw):
        raise ValueError(f"{inputs.session_id}: per-touch RF vertex index outside the raw mesh")
    R = sparse.csr_matrix((vals, (rows, cols)), shape=(T, n_raw))
    M = sparse.csr_matrix((np.ones_like(vals), (rows, cols)), shape=(T, n_raw))
    if M.nnz and M.max() > 1:
        raise ValueError(f"{inputs.session_id}: duplicate (touch, vertex) entries in the RF data")
    nn = _map_slim_to_raw(pop, inputs.slim_V, inputs.session_id)
    return tuple(X.tocsc()[:, nn].tocsr() for X in (R, M, C))


def gesture_touch_indices(gesture_types: np.ndarray, gtype: str) -> np.ndarray:
    """Touch indices of one gesture subset, as the param-free fields define them.

    ``'all'`` = every touch; ``'stroke'`` = stroke_proximal + stroke_distal; any
    other subset = the touches labelled ``gtype``.
    """
    if gtype == "all":
        return np.arange(len(gesture_types))
    if gtype == "stroke":
        return np.concatenate([
            build_gesture_touch_indices(gesture_types, "stroke_proximal"),
            build_gesture_touch_indices(gesture_types, "stroke_distal"),
        ])
    return build_gesture_touch_indices(gesture_types, gtype)


def _check_fields(session_id, gtype, pre, cnt, ref_pre, ref_cnt):
    same_nan = np.array_equal(np.isfinite(pre), np.isfinite(ref_pre))
    fin = np.isfinite(pre)
    if not same_nan or not np.allclose(pre[fin], ref_pre[fin], rtol=_FIELD_RTOL, atol=_FIELD_ATOL):
        raise ValueError(
            f"{session_id} '{gtype}': the per-touch data does not reproduce the pre-threshold "
            "heatmap of the response fields (check use_manual_stroke_axis matches the "
            "spatial_build_response_fields node)"
        )
    if not np.array_equal(cnt, np.asarray(ref_cnt, dtype=np.int64)):
        raise ValueError(
            f"{session_id} '{gtype}': the per-touch data does not reproduce unique_count "
            f"(max abs diff {int(np.abs(cnt - ref_cnt).max())}; check use_manual_stroke_axis "
            "matches the spatial_build_response_fields node)"
        )


def build_vertex_contexts(
    inputs: BoundaryInputs,
    prepared: PreparedBoundaryData,
) -> dict[str, GestureVertexContext]:
    """One :class:`GestureVertexContext` per gesture of ``prepared`` (canonical order)."""
    if inputs.session_id != prepared.session_id:
        raise ValueError(
            f"inputs ({inputs.session_id}) and prepared ({prepared.session_id}) differ"
        )
    R, M, C = build_touch_response_matrices(inputs)
    T = R.shape[0]
    gesture_types = np.asarray(inputs.pop_data.gesture_types)
    if gesture_types.shape != (T,):
        raise ValueError(
            f"{inputs.session_id}: {gesture_types.shape} gesture labels for {T} touches"
        )
    uv = np.asarray(prepared.forearm_uv, dtype=np.float64)
    faces = np.asarray(prepared.slim_faces)
    V = np.asarray(prepared.slim_V, dtype=np.float64)
    scale = float(compute_uv_to_mm_scale(uv, V, faces))
    tri = mtri.Triangulation(uv[:, 0], uv[:, 1], triangles=faces)

    contexts: dict[str, GestureVertexContext] = {}
    for gtype, (_slim_heatmap, n_touches, threshold) in prepared.results.items():
        idx = gesture_touch_indices(gesture_types, gtype)
        if len(idx) != n_touches:
            raise ValueError(
                f"{inputs.session_id} '{gtype}': {len(idx)} labelled touches but the response "
                f"fields hold {n_touches} (check use_manual_stroke_axis)"
            )
        w = np.zeros(T)
        w[idx] = 1.0
        touches = TouchResponseMatrices(response=R, response_mask=M, contact=C, touch_weights=w)
        pre, cnt = aggregate_touch_fields(touches, w)
        ref_pre = np.asarray(prepared.per_gesture_slim_raw[gtype], dtype=np.float64)
        ref_cnt = np.asarray(prepared.per_gesture_slim_unique_count[gtype])
        _check_fields(inputs.session_id, gtype, pre, cnt, ref_pre, ref_cnt)
        grid_u, grid_v, _grid_z = prepared.per_gesture_grids[gtype]
        du = float(grid_u[1, 0] - grid_u[0, 0])
        dv = float(grid_v[0, 1] - grid_v[0, 0])
        cm = mtri.LinearTriInterpolator(tri, ref_cnt.astype(float))(grid_u, grid_v)
        count_map = np.where(np.ma.getmaskarray(cm), np.nan, np.ma.getdata(cm))
        contexts[gtype] = GestureVertexContext(
            heatmap_pre_threshold=ref_pre,
            unique_count=ref_cnt,
            forearm_uv=uv,
            slim_faces=faces,
            slim_V=V,
            n_touches=int(n_touches),
            threshold=int(threshold),
            count_map=count_map,
            uv_to_mm=scale,
            cell_mm=(du * scale, dv * scale),
            touches=touches,
        )
    return contexts
