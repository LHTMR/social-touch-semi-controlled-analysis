"""``NestedLevelsMethod`` — core / mid / foot nested RF boundaries as a strategy.

Wraps :func:`~analysis.receptive_field_mapping.metrics.rf_nested_levels_boundary.compute_nested_levels`
into the :class:`BoundaryMethod` contract. It is the one method that needs more
than the grid: it declares ``requires_vertex_context = True`` and receives the
gesture's :class:`GestureVertexContext` (per-vertex fields, exposure map, per-touch
matrices for the touch bootstrap) as the ``vertex_context`` keyword.

Output: a :class:`BoundaryContour` whose ``levels`` holds ``core``, ``mid`` and
``foot`` (inner -> outer) as :class:`LevelContour` and whose 11 top-level fields
mirror the level named by ``nested_primary_level``. Each level's polygon is the
outer boundary of the mask component holding the main peak; further components
(multi-peak hills) are its ``islands_uv``. Per-vertex ``censored_vertices`` flag
the contour segments that run along unobserved skin.

``peak_uv`` is the main hill's peak on the ordering surface (grid-cell
resolution); ``mean_iff_on_contour`` / ``iff_at_centroid`` are sampled on the
published map like the other methods.

Every parameter is declared in the schema below and set in the DAG YAML node
``spatial_extract_boundary__nested_levels``; ``resolve_params`` rejects unknown
keys. When the data cannot support the analysis
(:class:`NestedLevelsUnavailable`), ``compute`` returns ``None`` ("no boundary"),
like the other methods; every other error propagates.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from analysis.receptive_field_mapping.boundary.contract import (
    BoundaryContour,
    LevelContour,
)
from analysis.receptive_field_mapping.boundary.method_base import (
    BoundaryMethod,
    ParamSpec,
)
from analysis.receptive_field_mapping.boundary.methods._common import resolve_params
from analysis.receptive_field_mapping.boundary.vertex_context import GestureVertexContext
from analysis.receptive_field_mapping.boundary.methods._levels import (
    level_contours_from_masks,
    leveled_boundary_contour,
)
from analysis.receptive_field_mapping.metrics.rf_inflection_boundary import (
    contour_pixels_to_uv,
)
from analysis.receptive_field_mapping.metrics.rf_nested_levels_boundary import (
    LEVEL_ORDER,
    NestedLevelsParams,
    NestedLevelsResult,
    NestedLevelsUnavailable,
    compute_nested_levels,
)

__all__ = ["NestedLevelsMethod", "NESTED_LEVELS_SCHEMA", "nested_params_from_schema"]

logger = logging.getLogger(__name__)

_PREFIX = "nested_"

# Declared parameter schema: ParamSpec key = "nested_" + NestedLevelsParams field
# (plus nested_primary_level, which selects the level the top-level fields mirror).
NESTED_LEVELS_SCHEMA: tuple[ParamSpec, ...] = (
    # ordering surface
    ParamSpec("nested_sigma_min_mm", float, 4.0, range=(0.1, 50.0), group="ordering"),
    ParamSpec("nested_sigma_max_mm", float, 10.0, range=(0.1, 50.0), group="ordering"),
    ParamSpec("nested_snr_const", float, 45.0, range=(0.1, 1000.0), group="ordering"),
    ParamSpec("nested_sigma_rerun_ratio", float, 1.05, range=(1.0, 10.0), group="ordering"),
    ParamSpec("nested_shrink_frac", float, 0.10, range=(0.0, 10.0), group="ordering"),
    ParamSpec("nested_shrink_prior_quantile", float, 0.10, range=(0.001, 0.999), group="ordering"),
    # peaks
    ParamSpec("nested_main_sigma_mm", float, 10.0, range=(0.1, 50.0), group="peaks"),
    ParamSpec("nested_prom_frac", float, 0.2, range=(0.0, 1.0), group="peaks"),
    ParamSpec("nested_support_frac", float, 0.10, range=(0.0, 1.0), group="peaks"),
    ParamSpec("nested_multi_peak", bool, False, group="peaks"),
    # domain / values
    ParamSpec("nested_values_source", str, "union", choices=("union", "vertex"), group="domain"),
    ParamSpec("nested_domain_frac", float, 0.02, range=(0.0, 1.0), group="domain"),
    ParamSpec("nested_domain_min_count", int, 3, range=(1, 10000), group="domain"),
    ParamSpec("nested_domain_min_vertices", int, 50, range=(1, 1000000), group="domain"),
    ParamSpec("nested_draw_frac", float, 0.10, range=(0.0, 1.0), group="domain"),
    # profile fit
    ParamSpec("nested_p_min", float, 2.0, range=(1.0, 100.0), group="fit"),
    ParamSpec("nested_p_max", float, 30.0, range=(1.0, 100.0), group="fit"),
    ParamSpec("nested_fit_f_scale_frac", float, 0.1, range=(1e-6, 10.0), group="fit"),
    ParamSpec("nested_fit_min_cells", int, 20, range=(4, 1000000), group="fit"),
    ParamSpec("nested_fit_max_nfev", int, 3000, range=(10, 1000000), group="fit"),
    ParamSpec("nested_sat_frac", float, 0.5, range=(0.0, 1.0), group="fit"),
    ParamSpec("nested_sat_n_probe", int, 60, range=(2, 10000), group="fit"),
    ParamSpec("nested_sat_min_radius_cells", float, 3.0, range=(0.0, 1000.0), group="fit"),
    ParamSpec("nested_p_flat", float, 2.05, range=(1.0, 100.0), group="fit"),
    # core (touch bootstrap)
    ParamSpec("nested_core_rule", str, "union", choices=("noise", "fit", "union"), group="core"),
    ParamSpec("nested_z_core", float, 2.0, range=(0.0, 100.0), group="core"),
    ParamSpec("nested_bootstrap_replicates", int, 30, range=(2, 100000), group="core"),
    ParamSpec("nested_bootstrap_seed", int, 0, range=(0, 2 ** 31 - 1), group="core"),
    # foot / censoring
    ParamSpec("nested_min_foot_mm", float, 2.0, range=(0.0, 100.0), group="censoring"),
    ParamSpec("nested_foot_tol", float, 1.5, range=(0.0, 100.0), group="censoring"),
    ParamSpec("nested_clip_tol", float, 0.05, range=(0.0, 1.0), group="censoring"),
    # output
    ParamSpec("nested_primary_level", str, "foot", choices=LEVEL_ORDER, group="output"),
)

_NON_ALGORITHM_KEYS = {"nested_primary_level"}


def nested_params_from_schema(resolved: dict) -> NestedLevelsParams:
    """Build :class:`NestedLevelsParams` from resolved ``nested_*`` schema values."""
    kwargs = {
        key[len(_PREFIX):]: value
        for key, value in resolved.items()
        if key not in _NON_ALGORITHM_KEYS
    }
    for spec in NESTED_LEVELS_SCHEMA:
        if spec.key in _NON_ALGORITHM_KEYS:
            continue
        value = kwargs[spec.key[len(_PREFIX):]]
        if spec.type is float and isinstance(value, int) and not isinstance(value, bool):
            kwargs[spec.key[len(_PREFIX):]] = float(value)  # YAML 4 -> 4.0 (same number)
        elif not isinstance(value, spec.type) or (spec.type is int and isinstance(value, bool)):
            raise ValueError(
                f"{spec.key} must be {spec.type.__name__}, got {value!r} "
                f"({type(value).__name__})"
            )
    return NestedLevelsParams(**kwargs)


def build_level_contours(
    res: NestedLevelsResult,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    grid_z: np.ndarray,
) -> dict[str, LevelContour]:
    """Masks of a :class:`NestedLevelsResult` -> ordered ``{level: LevelContour}``."""
    return level_contours_from_masks(
        level_order=LEVEL_ORDER,
        masks=res.masks,
        level_values=res.fit.level_values,
        level_censored=res.level_censored,
        main_peak=res.main_peak,
        observed=res.observed,
        plateau_shape=res.plateau_shape,
        grid_u=grid_u,
        grid_v=grid_v,
        grid_z=grid_z,
    )


def _diagnostics(res: NestedLevelsResult, grid_u, grid_v) -> dict[str, np.ndarray]:
    fit = res.fit
    peaks_rc = np.array(res.drawn_peaks, dtype=float).reshape(-1, 2)
    return {
        "nested_fit_b": np.asarray(fit.b, dtype=np.float64),
        "nested_fit_A": np.asarray(fit.A, dtype=np.float64),
        "nested_fit_w_mm": np.asarray(fit.w, dtype=np.float64),
        "nested_fit_p": np.asarray(fit.p, dtype=np.float64),
        "nested_fit_resid_mad": np.asarray(fit.resid_mad, dtype=np.float64),
        "nested_fit_r_levels_mm": np.array([fit.r_levels[k] for k in LEVEL_ORDER], float),
        "nested_r_sat_mm": np.asarray(res.r_sat_mm, dtype=np.float64),
        "nested_sigma_mm_used": np.asarray(res.sigma_mm_used, dtype=np.float64),
        "nested_peaks_uv": contour_pixels_to_uv(peaks_rc, grid_u, grid_v),
        "nested_observed_mask": res.observed.copy(),
    }


class NestedLevelsMethod(BoundaryMethod):
    """Nested core / mid / foot boundaries (touch-bootstrap core, censored foot)."""

    @property
    def name(self) -> str:
        return "nested_levels"

    @property
    def params_schema(self) -> Sequence[ParamSpec]:
        return NESTED_LEVELS_SCHEMA

    @property
    def requires_vertex_context(self) -> bool:
        return True

    def compute(
        self,
        grid_u: np.ndarray,
        grid_v: np.ndarray,
        grid_z: np.ndarray,
        **params: Any,
    ) -> BoundaryContour | None:
        if "vertex_context" not in params:
            raise ValueError(
                "nested_levels requires a 'vertex_context' (GestureVertexContext); "
                "the extraction layer must supply it"
            )
        ctx = params.pop("vertex_context")
        if not isinstance(ctx, GestureVertexContext):
            raise TypeError(
                f"vertex_context must be a GestureVertexContext, got {type(ctx).__name__}"
            )
        p = resolve_params(NESTED_LEVELS_SCHEMA, params)
        prm = nested_params_from_schema(p)
        primary = p["nested_primary_level"]
        if primary not in LEVEL_ORDER:
            raise ValueError(f"nested_primary_level must be one of {LEVEL_ORDER}, got {primary!r}")
        try:
            res = compute_nested_levels(grid_u, grid_v, grid_z, ctx, prm)
        except NestedLevelsUnavailable as exc:
            logger.warning("nested_levels: no boundary — %s", exc)
            return None
        levels = build_level_contours(res, grid_u, grid_v, grid_z)
        return leveled_boundary_contour(
            levels, primary, self.name, _diagnostics(res, grid_u, grid_v),
        )
