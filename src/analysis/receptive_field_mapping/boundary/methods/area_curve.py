"""``AreaCurveMethod`` — core / mid / foot RF boundaries from the superlevel area curve.

Wraps :func:`~analysis.receptive_field_mapping.metrics.rf_area_curve_boundary.compute_area_curve`
into the :class:`BoundaryMethod` contract. The input is the published, gridded map
of the gesture (``grid_z``, NaN = unobserved) — no per-vertex data is needed — plus
the grid's physical scale: the method declares ``requires_uv_to_mm = True`` and
receives the session's mm-per-UV-unit scale as the ``uv_to_mm`` keyword, from which
the cell size in mm per axis (``du * uv_to_mm``, ``dv * uv_to_mm``) is derived.

Output: a :class:`BoundaryContour` whose ``levels`` holds ``core``, ``mid`` and
``foot`` (inner -> outer) as :class:`LevelContour` and whose 11 top-level fields
mirror the level named by ``area_curve_primary_level`` (default ``foot``). Each
level's polygon is the outer boundary of the mask component holding the main peak;
further components (``area_curve_multi_peak``) are its ``islands_uv``. Per-vertex
``censored_vertices`` flag contour segments that run along unobserved skin; the
per-level ``censored`` flag is the model-level censoring (e.g. the foot is not
observed before the data end).

Every parameter is declared in the schema below and set in the DAG YAML node
``spatial_extract_boundary__area_curve``; ``resolve_params`` rejects unknown keys.
When the data cannot support the analysis (:class:`AreaCurveUnavailable`),
``compute`` returns ``None`` ("no boundary"), like the other methods; every other
error propagates.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from analysis.receptive_field_mapping.boundary.contract import BoundaryContour
from analysis.receptive_field_mapping.boundary.method_base import (
    BoundaryMethod,
    ParamSpec,
)
from analysis.receptive_field_mapping.boundary.methods._common import resolve_params
from analysis.receptive_field_mapping.boundary.methods._levels import (
    level_contours_from_masks,
    leveled_boundary_contour,
)
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import (
    AREA_CURVE_LEVEL_METHODS,
    LEVEL_ORDER,
    AreaCurveParams,
    AreaCurveResult,
    AreaCurveUnavailable,
    compute_area_curve,
)
from analysis.receptive_field_mapping.metrics.rf_inflection_boundary import (
    contour_pixels_to_uv,
)

__all__ = ["AreaCurveMethod", "AREA_CURVE_SCHEMA", "area_curve_params_from_schema",
           "grid_cell_mm"]

logger = logging.getLogger(__name__)

_PREFIX = "area_curve_"

# Declared parameter schema: ParamSpec key = "area_curve_" + AreaCurveParams field
# (plus area_curve_primary_level, which selects the level the top-level fields mirror).
AREA_CURVE_SCHEMA: tuple[ParamSpec, ...] = (
    # surface
    ParamSpec("area_curve_sigma_mm", float, 2.0, range=(0.0, 50.0), group="surface"),
    # profile / levels
    ParamSpec("area_curve_level_method", str, "pl3", choices=AREA_CURVE_LEVEL_METHODS,
              group="levels"),
    ParamSpec("area_curve_n_r", int, 150, range=(10, 100000), group="levels"),
    ParamSpec("area_curve_flat_ratio", float, 0.35, range=(0.0, 10.0), group="levels"),
    ParamSpec("area_curve_min_foot_mm", float, 2.0, range=(0.0, 100.0), group="levels"),
    ParamSpec("area_curve_sigma_r_mm", float, 1.0, range=(0.0, 50.0), group="levels"),
    ParamSpec("area_curve_min_seg_mm", float, 1.0, range=(0.01, 100.0), group="levels"),
    # saturation / censoring
    ParamSpec("area_curve_sat_frac", float, 0.5, range=(0.0, 1.0), group="censoring"),
    ParamSpec("area_curve_n_sat_probe", int, 60, range=(2, 10000), group="censoring"),
    ParamSpec("area_curve_cens_frac", float, 0.5, range=(0.0, 1.0), group="censoring"),
    # peaks
    ParamSpec("area_curve_multi_peak", bool, False, group="peaks"),
    ParamSpec("area_curve_prom_frac", float, 0.2, range=(0.0, 1.0), group="peaks"),
    ParamSpec("area_curve_prom_noise_k", float, 3.0, range=(0.0, 100.0), group="peaks"),
    ParamSpec("area_curve_min_peak_area_mm2", float, 20.0, range=(0.0, 1.0e6), group="peaks"),
    # masks / output
    ParamSpec("area_curve_fill_holes", bool, True, group="output"),
    ParamSpec("area_curve_primary_level", str, "foot", choices=LEVEL_ORDER, group="output"),
)

_NON_ALGORITHM_KEYS = {"area_curve_primary_level"}


def area_curve_params_from_schema(resolved: dict) -> AreaCurveParams:
    """Build :class:`AreaCurveParams` from resolved ``area_curve_*`` schema values."""
    kwargs = {}
    for spec in AREA_CURVE_SCHEMA:
        if spec.key in _NON_ALGORITHM_KEYS:
            continue
        if spec.key not in resolved:
            raise ValueError(f"missing area_curve parameter {spec.key!r}")
        value = resolved[spec.key]
        if spec.type is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)  # YAML 2 -> 2.0 (same number)
        elif not isinstance(value, spec.type) or (spec.type is int and isinstance(value, bool)):
            raise ValueError(
                f"{spec.key} must be {spec.type.__name__}, got {value!r} "
                f"({type(value).__name__})"
            )
        kwargs[spec.key[len(_PREFIX):]] = value
    return AreaCurveParams(**kwargs)


def grid_cell_mm(grid_u: np.ndarray, grid_v: np.ndarray, uv_to_mm: float) -> tuple[float, float]:
    """Cell size (mm) along axis 0 (U) and axis 1 (V) of a regular increasing mgrid."""
    if grid_u.shape != grid_v.shape or grid_u.ndim != 2 or min(grid_u.shape) < 2:
        raise ValueError(
            f"grid_u/grid_v must be equal 2-D grids, got {grid_u.shape}, {grid_v.shape}"
        )
    du = float(grid_u[1, 0] - grid_u[0, 0])
    dv = float(grid_v[0, 1] - grid_v[0, 0])
    if not (du > 0 and dv > 0
            and np.allclose(np.diff(grid_u[:, 0]), du) and np.allclose(np.diff(grid_v[0, :]), dv)
            and np.allclose(grid_u, grid_u[:, :1]) and np.allclose(grid_v, grid_v[:1, :])):
        raise ValueError("grid is not a regular increasing mgrid (axis 0 = U, axis 1 = V)")
    if isinstance(uv_to_mm, bool) or not isinstance(uv_to_mm, (int, float, np.floating)):
        raise TypeError(f"uv_to_mm must be a real number, got {type(uv_to_mm).__name__}")
    if not (np.isfinite(uv_to_mm) and uv_to_mm > 0):
        raise ValueError(f"uv_to_mm must be a positive finite scale, got {uv_to_mm}")
    return du * float(uv_to_mm), dv * float(uv_to_mm)


def _diagnostics(res: AreaCurveResult, grid_u, grid_v) -> dict[str, np.ndarray]:
    main = res.per_peak[0]["diag"]
    lf = main["level_fit"]
    r_foot = np.nan if lf["r_foot"] is None else lf["r_foot"]
    peaks_rc = np.array(res.peaks, dtype=float).reshape(-1, 2)
    return {
        "area_curve_curve_r_mm": np.asarray(main["curve_r"], dtype=np.float64),
        "area_curve_curve_t": np.asarray(main["curve_t"], dtype=np.float64),
        "area_curve_r_levels_mm": np.array([lf["r_core"], lf["r_mid"], r_foot], dtype=np.float64),
        "area_curve_level_values": np.array([res.levels[k] for k in LEVEL_ORDER], np.float64),
        "area_curve_r_sat_mm": np.asarray(main["r_sat_mm"], dtype=np.float64),
        "area_curve_saturated": np.asarray(main["saturated"], dtype=bool),
        "area_curve_peaks_uv": contour_pixels_to_uv(peaks_rc, grid_u, grid_v),
        "area_curve_observed_mask": res.observed.copy(),
        "area_curve_surface": res.surface.copy(),
    }


class AreaCurveMethod(BoundaryMethod):
    """Nested core / mid / foot boundaries read off the superlevel area curve."""

    @property
    def name(self) -> str:
        return "area_curve"

    @property
    def params_schema(self) -> Sequence[ParamSpec]:
        return AREA_CURVE_SCHEMA

    @property
    def requires_uv_to_mm(self) -> bool:
        return True

    def compute(
        self,
        grid_u: np.ndarray,
        grid_v: np.ndarray,
        grid_z: np.ndarray,
        **params: Any,
    ) -> BoundaryContour | None:
        if "uv_to_mm" not in params:
            raise ValueError(
                "area_curve requires 'uv_to_mm' (mm per UV unit); "
                "the extraction layer must supply it"
            )
        uv_to_mm = params.pop("uv_to_mm")
        p = resolve_params(AREA_CURVE_SCHEMA, params)
        prm = area_curve_params_from_schema(p)
        primary = p["area_curve_primary_level"]
        if primary not in LEVEL_ORDER:
            raise ValueError(
                f"area_curve_primary_level must be one of {LEVEL_ORDER}, got {primary!r}"
            )
        if grid_z.shape != grid_u.shape:
            raise ValueError(f"grid_z {grid_z.shape} does not match the grid {grid_u.shape}")
        cell_mm = grid_cell_mm(grid_u, grid_v, uv_to_mm)
        try:
            res = compute_area_curve(grid_z, cell_mm, prm)
        except AreaCurveUnavailable as exc:
            logger.warning("area_curve: no boundary — %s", exc)
            return None
        levels = level_contours_from_masks(
            level_order=LEVEL_ORDER,
            masks=res.masks,
            level_values=res.levels,
            level_censored=res.level_censored,
            main_peak=res.peaks[0],
            observed=res.observed,
            plateau_shape=res.plateau_shape,
            grid_u=grid_u,
            grid_v=grid_v,
            grid_z=grid_z,
        )
        return leveled_boundary_contour(
            levels, primary, self.name, _diagnostics(res, grid_u, grid_v),
        )
