"""Processing layer for the ``spatial_extract_boundaries`` stage.

Runs the *selected* boundary method over the prepared per-gesture grids and
returns a :class:`BoundaryResults`. Dispatch is registry-driven: the method is
resolved by name through
:func:`~analysis.receptive_field_mapping.boundary.registry.get_method` and its
:meth:`~analysis.receptive_field_mapping.boundary.method_base.BoundaryMethod.compute`
produces a :class:`~analysis.receptive_field_mapping.boundary.contract.BoundaryContour`.
There is **no** ``if method == "..."`` branch here — algorithm identity lives only
in the registry (Strategy + Factory).

Each method resolves its own parameters from its declared ``params_schema``. The
caller supplies a generic ``method_params`` mapping; only the keys the selected
method declares are forwarded (the rest are ignored — e.g. a radial-only knob is
dropped for the gradient method). Per-(session, gesture) tuned overrides (the
radial contour tuner) are applied by *parameter capability* (the schema declares
the key) rather than by branching on the method name.

The full per-method fan-out FLOW — running several methods and rendering per
method — is wired in Phase 4; here the stage runs the one active method and stores
its contours generically under ``BoundaryResults.boundaries[method_name]``.
"""

import logging

import numpy as np

from analysis.receptive_field_mapping.boundary.contract import validate_contour
from analysis.receptive_field_mapping.boundary.registry import get_method
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    BoundaryParams,
    BoundaryResults,
    PreparedBoundaryData,
)
from analysis.receptive_field_mapping.rendering.rf_population_map_renderer import (
    compute_uv_to_mm_scale,
)

logger = logging.getLogger(__name__)


# Maps a radial-tuner ``GestureContourParams`` onto the radial method's schema
# keys via its ``effective_*`` resolvers. Keyed by *parameter name* (capability),
# not by method identity: an override is applied only when the active method's
# schema declares that key, so a non-radial method silently receives none.
_TUNED_OVERRIDE_RESOLVERS = {
    "radial_gauss_sigma": lambda gp: gp.effective_gauss_sigma(),
    "radial_hess_sigma": lambda gp: gp.radial_hess_sigma,
    "radial_envelope_smooth_sigma": lambda gp: gp.effective_envelope_smooth_sigma(),
    "radial_prominence": lambda gp: gp.effective_prominence(),
    "radial_plateau_size": lambda gp: gp.effective_plateau_size(),
}


def _tuned_overrides(gesture_params, schema_keys: set[str]) -> dict:
    """Return the tuned overrides whose key the active method's schema declares."""
    return {
        key: resolver(gesture_params)
        for key, resolver in _TUNED_OVERRIDE_RESOLVERS.items()
        if key in schema_keys
    }


def extract_session_boundaries(
    prepared: PreparedBoundaryData,
    params: BoundaryParams,
    *,
    method_params: dict | None = None,
    vertex_contexts: dict | None = None,
) -> BoundaryResults:
    """Detect RF boundaries for every gesture grid of one session.

    Resolves the active method from ``params.boundary_method`` through the
    registry (fail-fast on an unknown name), forwards the schema-declared subset
    of ``method_params`` (plus any per-gesture tuned overrides), and stores the
    resulting contours under ``results.boundaries[method_name][gtype]``.

    ``vertex_contexts`` (``{gtype: GestureVertexContext}``) is required exactly
    when the method declares ``requires_vertex_context`` (capability, not
    identity): each gesture's context is passed as the ``vertex_context`` keyword.
    Supplying contexts to a grid-only method, or omitting them (or one gesture's)
    for a vertex-aware method, raises ``ValueError``.

    A method declaring ``requires_uv_to_mm`` (capability) receives the session's
    mm-per-UV-unit scale as the ``uv_to_mm`` keyword, computed once from the
    prepared forearm mesh.
    """
    method = get_method(params.boundary_method)
    if method.requires_vertex_context:
        if vertex_contexts is None:
            raise ValueError(
                f"boundary method {method.name!r} requires per-gesture vertex contexts "
                "but none were supplied"
            )
        missing = sorted(set(prepared.per_gesture_grids) - set(vertex_contexts))
        if missing:
            raise ValueError(
                f"boundary method {method.name!r}: no vertex context for gesture(s) {missing}"
            )
    elif vertex_contexts is not None:
        raise ValueError(
            f"boundary method {method.name!r} takes no vertex context, but contexts were supplied"
        )
    uv_to_mm = None
    if method.requires_uv_to_mm:
        # Same scale as the vertex contexts and the figures (median 3-D / UV edge
        # ratio of the prepared, aligned forearm mesh).
        uv_to_mm = float(compute_uv_to_mm_scale(
            prepared.forearm_uv, prepared.slim_V, prepared.slim_faces,
        ))
        if not (np.isfinite(uv_to_mm) and uv_to_mm > 0):
            raise ValueError(
                f"{prepared.session_id}: uv_to_mm must be a positive finite scale, "
                f"got {uv_to_mm}"
            )
    schema_keys = {spec.key for spec in method.params_schema}
    base_params = {
        key: value
        for key, value in (method_params or {}).items()
        if key in schema_keys
    }

    results = BoundaryResults(boundary_method=method.name)
    per_gesture_contours: dict = results.boundaries.setdefault(method.name, {})

    for gtype, (grid_u, grid_v, grid_z) in prepared.per_gesture_grids.items():
        gesture_params = dict(base_params)
        if prepared.per_gesture_params is not None:
            gesture_params.update(
                _tuned_overrides(prepared.per_gesture_params[gtype], schema_keys)
            )
        if method.requires_vertex_context:
            gesture_params["vertex_context"] = vertex_contexts[gtype]
        if method.requires_uv_to_mm:
            gesture_params["uv_to_mm"] = uv_to_mm
        contour = method.compute(grid_u, grid_v, grid_z, **gesture_params)
        if contour is not None:
            validate_contour(contour)  # fail-fast at the fan-in boundary
        per_gesture_contours[gtype] = contour

    return results
