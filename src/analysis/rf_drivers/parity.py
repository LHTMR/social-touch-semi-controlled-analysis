"""Parity gate: the stored ``all`` RF map rebuilt from the per-touch footprints.

The pipeline builds a gesture map in two steps, and the gate repeats both from
the files alone:

1. **Per touch and vertex** (``spatial_map_single_touch``, the settled
   estimator ``SINGLE_TOUCH_RF_ESTIMATOR``):
   ``value = sum_frames(w * IFF) / n_pen``, ``n_pen`` the number of frames in
   which the vertex was pressed in and ``w`` the frame's depth weight. This
   quotient is what the per-touch file stores. It is read, never recomputed:
   the estimator is not this package's to change.
2. **Across touches** (``compute_rf_heatmap``): the plain mean of those values
   over the touches that have one at the vertex, each touch with weight 1, on
   the raw scan vertices; then each cleaned-mesh vertex takes the value of its
   nearest raw vertex.

Step 2 is re-implemented in :func:`mean_over_touches` rather than imported:
``compute_rf_heatmap`` lives under ``analysis.receptive_field_mapping``, whose
package import pulls in the boundary code and the viewers. A unit test holds the
two implementations equal.

Agreement proves that this package's loaders read the per-touch file, the mesh
and the stored map the way the producing code did. It says nothing about what
is upstream of the per-touch file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy import ndarray

from analysis.rf_drivers.config import RFDriverConfig
from analysis.rf_drivers.io.mesh import SessionMesh, load_session_mesh
from analysis.rf_drivers.io.response_fields import StoredResponseFields, load_response_fields
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps, load_single_touch_maps

logger = logging.getLogger(__name__)

PARITY_GESTURE = "all"


@dataclass(frozen=True)
class VertexMap:
    """A map over vertices with its exposure.

    ``values`` is NaN exactly where ``exposure == 0``: no touch has an estimate
    there. NaN is "no estimate", never a measured zero; select with
    :attr:`defined`.
    """

    values: ndarray      # (n_vertices,) float64
    exposure: ndarray    # (n_vertices,) int64, touches with an estimate at the vertex

    @property
    def defined(self) -> ndarray:
        return self.exposure > 0


@dataclass(frozen=True)
class ParityResult:
    """Outcome of the gate for one session."""

    session_id: str
    n_touches: int
    n_vertices: int                      # cleaned mesh
    n_defined_stored: int
    n_defined_rebuilt: int
    n_defined_both: int
    n_defined_only_stored: int
    n_defined_only_rebuilt: int
    definition_mismatch_fraction: float  # (only stored + only rebuilt) / vertices defined in either map
    max_abs_difference_hz: float         # over vertices defined in both
    vertex_of_max_difference: int        # cleaned-mesh vertex id of that difference
    max_clean_to_raw_distance_mm: float
    max_abs_difference_tolerance_hz: float
    definition_mismatch_tolerance: float

    @property
    def passed(self) -> bool:
        return (self.max_abs_difference_hz <= self.max_abs_difference_tolerance_hz
                and self.definition_mismatch_fraction <= self.definition_mismatch_tolerance)


def mean_over_touches(maps: SingleTouchMaps, touch_indices: ndarray) -> VertexMap:
    """Mean of the per-touch values over *touch_indices*, per raw scan vertex.

    Each touch has weight 1 at every vertex where it has an estimate and does
    not exist elsewhere: a vertex's divisor is its exposure, the number of
    selected touches with an estimate there, not the number of selected touches.
    """
    touch_indices = np.asarray(touch_indices)
    if touch_indices.ndim != 1 or len(touch_indices) == 0 or not np.issubdtype(
            touch_indices.dtype, np.integer):
        raise ValueError("touch_indices must be a non-empty 1-D integer array.")
    if touch_indices.min() < 0 or touch_indices.max() >= maps.n_touches:
        raise ValueError(f"touch_indices outside [0, {maps.n_touches}).")
    if len(np.unique(touch_indices)) != len(touch_indices):
        raise ValueError("touch_indices contains a touch twice.")
    selected = np.zeros(maps.n_touches, dtype=bool)
    selected[touch_indices] = True
    entries = selected[maps.touch_index_of_entry]
    vertex_ids = maps.vertex_ids[entries]
    exposure = np.bincount(vertex_ids, minlength=maps.n_vertices).astype(np.int64)
    value_sum = np.bincount(vertex_ids, weights=maps.values[entries], minlength=maps.n_vertices)
    values = np.full(maps.n_vertices, np.nan)
    defined = exposure > 0
    values[defined] = value_sum[defined] / exposure[defined]
    return VertexMap(values=values, exposure=exposure)


def to_clean_mesh(raw_map: VertexMap, mesh: SessionMesh) -> VertexMap:
    """Carry a raw-scan map to the cleaned mesh: nearest raw vertex, as the pipeline does."""
    if len(raw_map.values) != mesh.n_raw_vertices:
        raise ValueError(
            f"{mesh.session_id}: map over {len(raw_map.values)} vertices, raw scan has {mesh.n_raw_vertices}."
        )
    return VertexMap(values=raw_map.values[mesh.clean_to_raw], exposure=raw_map.exposure[mesh.clean_to_raw])


def compare_all_map(
    maps: SingleTouchMaps,
    mesh: SessionMesh,
    stored: StoredResponseFields,
    *,
    max_abs_difference_hz: float,
    max_definition_mismatch_fraction: float,
) -> ParityResult:
    """Rebuild the ``all`` map and measure its distance to the stored one.

    Raises when the three inputs do not describe the same session, mesh or
    touch set: those are not discrepancies to measure but inputs that do not
    belong together. A numerical disagreement is returned, not raised; see
    :func:`require_all_map_parity`.
    """
    session_ids = {maps.session_id, mesh.session_id, stored.session_id}
    if len(session_ids) != 1:
        raise ValueError(f"Inputs belong to different sessions: {sorted(session_ids)}.")
    session_id = maps.session_id
    if maps.iff_metric != "mean":
        raise ValueError(
            f"{session_id}: the stored map is built from the 'mean' per-touch file, got {maps.iff_metric!r}."
        )
    if maps.n_vertices != mesh.n_raw_vertices:
        raise ValueError(
            f"{session_id}: footprints index {maps.n_vertices} raw vertices, the scan holds {mesh.n_raw_vertices}."
        )
    if not (np.array_equal(stored.vertices, mesh.vertices) and np.array_equal(stored.faces, mesh.faces)):
        raise ValueError(f"{session_id}: the stored map is not on the mesh of the SLIM-UV cache.")
    if stored.n_touches[PARITY_GESTURE] != maps.n_touches:
        raise ValueError(
            f"{session_id}: stored 'all' map built from {stored.n_touches[PARITY_GESTURE]} touches, "
            f"the per-touch file holds {maps.n_touches}."
        )

    rebuilt = to_clean_mesh(mean_over_touches(maps, np.arange(maps.n_touches)), mesh)
    stored_values = stored.heatmap_pre_threshold[PARITY_GESTURE]
    stored_defined = stored.has_estimate(PARITY_GESTURE)
    both = stored_defined & rebuilt.defined
    if not both.any():
        raise ValueError(f"{session_id}: the rebuilt and the stored map share no defined vertex.")
    difference = np.abs(rebuilt.values[both] - stored_values[both])
    worst = int(np.argmax(difference))
    only_stored = int(np.sum(stored_defined & ~rebuilt.defined))
    only_rebuilt = int(np.sum(rebuilt.defined & ~stored_defined))
    return ParityResult(
        session_id=session_id,
        n_touches=maps.n_touches,
        n_vertices=mesh.n_vertices,
        n_defined_stored=int(stored_defined.sum()),
        n_defined_rebuilt=int(rebuilt.defined.sum()),
        n_defined_both=int(both.sum()),
        n_defined_only_stored=only_stored,
        n_defined_only_rebuilt=only_rebuilt,
        # Relative to the vertices that hold a map, not to the whole scan: a field is a small part of it.
        definition_mismatch_fraction=(only_stored + only_rebuilt) / max(
            int(np.sum(both)) + only_stored + only_rebuilt, 1),
        max_abs_difference_hz=float(difference[worst]),
        vertex_of_max_difference=int(np.flatnonzero(both)[worst]),
        max_clean_to_raw_distance_mm=float(mesh.clean_to_raw_distance_mm.max()),
        max_abs_difference_tolerance_hz=float(max_abs_difference_hz),
        definition_mismatch_tolerance=float(max_definition_mismatch_fraction),
    )


def require_all_map_parity(result: ParityResult) -> None:
    """Raise, saying where the maps diverge, unless *result* is within tolerance."""
    if result.passed:
        return
    raise ValueError(
        f"{result.session_id}: the 'all' map rebuilt from the per-touch footprints does not match "
        f"the stored one. Largest absolute difference {result.max_abs_difference_hz:.3e} Hz at "
        f"cleaned-mesh vertex {result.vertex_of_max_difference} (tolerance "
        f"{result.max_abs_difference_tolerance_hz:.1e} Hz); defined in the stored map only at "
        f"{result.n_defined_only_stored} vertices, in the rebuilt map only at "
        f"{result.n_defined_only_rebuilt}, i.e. {result.definition_mismatch_fraction:.4%} of "
        f"{result.n_vertices} (tolerance {result.definition_mismatch_tolerance:.2%})."
    )


def run_parity_gate(config: RFDriverConfig, session_id: str) -> ParityResult:
    """Load one session's three inputs from the configured roots and compare.

    Returns the measured discrepancy; call :func:`require_all_map_parity` on it
    to turn a failure into an exception.
    """
    ranges = config.plausible_ranges
    maps = load_single_touch_maps(
        config.single_touch_maps_npz(session_id),
        config.single_touch_summary_json(session_id),
        session_id=session_id,
        iff_metric=config.iff_metric,
        expected_rf_estimator=config.expected_rf_estimator,
        expected_depth_weight_alpha=config.expected_depth_weight_alpha,
        expected_neuron_mode=config.expected_neuron_mode,
        expected_n_touches=config.expected_n_touches(session_id),
        value_range=ranges.iff_hz,
    )
    mesh = load_session_mesh(
        config.slim_uv_npz(session_id),
        config.raw_vertices_npy(session_id),
        session_id=session_id,
        expected_n_raw_vertices=maps.n_vertices,
        clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
        mesh_extent_range_mm=ranges.mesh_extent_mm,
        mesh_edge_median_range_mm=ranges.mesh_edge_median_mm,
    )
    stored = load_response_fields(
        config.response_fields_npz(session_id),
        session_id=session_id,
        expected_n_touches_all=config.expected_n_touches(session_id),
        value_range=ranges.iff_hz,
    )
    result = compare_all_map(
        maps, mesh, stored,
        max_abs_difference_hz=config.parity_max_abs_difference_hz,
        max_definition_mismatch_fraction=config.parity_max_definition_mismatch_fraction,
    )
    logger.info(
        "[RF drivers] %s: parity %s — max |diff| %.3e Hz, definition mismatch %.4f %% "
        "(%d only stored, %d only rebuilt).",
        session_id, "PASS" if result.passed else "FAIL", result.max_abs_difference_hz,
        100.0 * result.definition_mismatch_fraction, result.n_defined_only_stored,
        result.n_defined_only_rebuilt,
    )
    return result
