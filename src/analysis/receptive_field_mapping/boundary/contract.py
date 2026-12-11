"""Formal boundary contract for pluggable RF boundary extraction.

This module defines the single authoritative data contract that every boundary
extraction algorithm must satisfy: :class:`BoundaryContour`, a frozen dataclass
exposing exactly the 11 uniform geometric fields already produced identically by
the three existing detectors (radial-foot / gradient-ridge / inflection), plus
provenance (``method_name``) and an optional, immutable ``diagnostic_fields``
channel for method-specific figure overlays.

The contract is deliberately *method-blind*: a ``BoundaryContour`` knows nothing
about which algorithm produced it (beyond the free-form ``method_name`` string),
nothing about the NPZ on-disk layout, and nothing about the GUI. Downstream
consumers depend only on this abstract shape (DIP), so any two algorithms behind
the contract are interchangeable (LSP).

Fail-fast (CLAUDE.md): :func:`validate_contour` raises loudly on any missing,
malformed, or wrong-shape field. There are no silent fallbacks, defaults, or
sentinel returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

__all__ = [
    "BoundaryContour",
    "LevelContour",
    "LEVEL_PLATEAU_SHAPES",
    "GEOMETRIC_FIELDS",
    "validate_contour",
]


# An immutable, shared empty mapping used as the default diagnostic channel.
_EMPTY_DIAGNOSTICS: Mapping[str, np.ndarray] = MappingProxyType({})

# An immutable, shared empty mapping used as the default (single-level) levels.
_EMPTY_LEVELS: Mapping[str, "LevelContour"] = MappingProxyType({})

# Real numeric scalar types accepted for the scalar geometric fields.
# ``bool`` is a subclass of ``int`` and is explicitly rejected below.
_REAL_SCALAR_TYPES = (int, float, np.integer, np.floating)

# Allowed values of LevelContour.plateau_shape: the hill's fitted profile has a
# flat top ('flat', exponent above the plateau threshold) or a peaked one ('cone').
LEVEL_PLATEAU_SHAPES = ("flat", "cone")


@dataclass(frozen=True)
class LevelContour:
    """One level of a multi-level boundary (e.g. core / mid / foot).

    Carries the same 11 geometric fields as :class:`BoundaryContour` (for the
    level's main island, i.e. the component holding the main peak) plus the level's
    grid mask (all islands), its iso-value, censoring and the hill's plateau shape.

    ``censored`` is the model-level flag of the method (e.g. the fitted foot lies
    beyond the observed range); ``censored_vertices`` flags, per contour vertex,
    the segments where the contour runs along unobserved skin (drawn dashed).
    Secondary islands (multi-peak) are kept as extra polygons with their own
    per-vertex flags.
    """

    contour_uv: np.ndarray
    area_uv: float
    perimeter_uv: float
    circularity: float
    centroid_uv: tuple[float, float]
    peak_uv: tuple[float, float]
    pca_major_uv: float
    pca_minor_uv: float
    pca_orientation_deg: float
    mean_iff_on_contour: float
    iff_at_centroid: float
    mask: np.ndarray
    """(R, C) bool grid mask of the level (all islands)."""
    level_value: float
    """Iso-value of the level on the fitted profile (response units)."""
    censored: bool
    """Model-level censoring flag of this level."""
    censored_vertices: np.ndarray
    """(N,) bool, one flag per ``contour_uv`` vertex."""
    plateau_shape: str
    """'flat' or 'cone' (shape of the hill the level belongs to)."""
    islands_uv: tuple = ()
    """Secondary islands: tuple of (M_i, 2) polygons."""
    islands_censored_vertices: tuple = ()
    """Per-vertex censoring flags of each secondary island."""


@dataclass(frozen=True)
class BoundaryContour:
    """The uniform geometric contract for an RF boundary contour.

    Instances are immutable. The 11 geometric fields are exactly those already
    emitted identically by every existing detector; ``method_name`` records which
    algorithm produced the contour (provenance only — no consumer branches on it);
    ``diagnostic_fields`` is an optional, immutable ``name -> np.ndarray`` channel
    a method may populate *solely* for its own figure overlays (e.g. the radial
    ``lmax`` field or the gradient magnitude field). No computation stage may read
    ``diagnostic_fields``; consumers access it only by capability check, tolerating
    absence.
    """

    contour_uv: np.ndarray
    """(N, 2) UV coordinates of the closed boundary contour."""

    area_uv: float
    """Polygon area in UV space (shoelace formula)."""

    perimeter_uv: float
    """Polygon perimeter in UV space."""

    circularity: float
    """Shape compactness: 4*pi*area / perimeter^2. 1.0 = perfect circle."""

    centroid_uv: tuple[float, float]
    """Polygon centroid in UV space (u, v)."""

    peak_uv: tuple[float, float]
    """UV coordinates of the global response maximum (grid-cell resolution)."""

    pca_major_uv: float
    """PCA major axis length (2 sigma) in UV space."""

    pca_minor_uv: float
    """PCA minor axis length (2 sigma) in UV space."""

    pca_orientation_deg: float
    """Major axis orientation in degrees."""

    mean_iff_on_contour: float
    """Mean IFF value sampled along the contour path."""

    iff_at_centroid: float
    """IFF value sampled at the polygon centroid via bilinear interpolation."""

    method_name: str
    """Provenance: the registry name of the algorithm that produced this contour."""

    diagnostic_fields: Mapping[str, np.ndarray] = field(default=_EMPTY_DIAGNOSTICS)
    """Optional, immutable ``name -> np.ndarray`` overlay channel (default empty)."""

    levels: Mapping[str, "LevelContour"] = field(default=_EMPTY_LEVELS)
    """Optional nested levels, ordered inner -> outer (default empty).

    A multi-level method (e.g. core / mid / foot) reports every level here; the
    11 top-level geometric fields then mirror the level named by
    :attr:`primary_level` (enforced by :func:`validate_contour`). Single-level
    methods leave it empty."""

    primary_level: str | None = None
    """Name of the level the top-level fields mirror; ``None`` iff ``levels`` is empty."""

    def __post_init__(self) -> None:
        # Normalise the diagnostic channel and the levels to immutable mappings so
        # the frozen contract cannot be mutated through this reference after
        # construction. This is contract enforcement (immutability), not a silent
        # fallback. Level order (inner -> outer) is the insertion order.
        for name in ("diagnostic_fields", "levels"):
            value = getattr(self, name)
            if not isinstance(value, MappingProxyType):
                if not isinstance(value, Mapping):
                    raise TypeError(
                        f"BoundaryContour.{name} must be a Mapping, "
                        f"got {type(value).__name__}"
                    )
                object.__setattr__(self, name, MappingProxyType(dict(value)))

    def has_diagnostic(self, name: str) -> bool:
        """Capability check: does this contour carry diagnostic field *name*?

        Consumers use this to decide whether a method-specific overlay is
        available, tolerating absence rather than branching on method identity.
        """
        return name in self.diagnostic_fields


def _is_real_scalar(value: object) -> bool:
    """True if *value* is a real numeric scalar (not a bool, not an array)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, _REAL_SCALAR_TYPES)


def _validate_pair(name: str, value: object, owner: str = "BoundaryContour") -> None:
    """Validate a 2-component UV coordinate field (centroid_uv / peak_uv)."""
    if isinstance(value, np.ndarray):
        if value.shape != (2,):
            raise ValueError(
                f"{owner}.{name} must have shape (2,), got {value.shape}"
            )
        components = (value[0], value[1])
    elif isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(
                f"{owner}.{name} must have length 2, got {len(value)}"
            )
        components = (value[0], value[1])
    else:
        raise TypeError(
            f"{owner}.{name} must be a length-2 tuple/list/ndarray, "
            f"got {type(value).__name__}"
        )
    for i, comp in enumerate(components):
        if not _is_real_scalar(comp):
            raise TypeError(
                f"{owner}.{name}[{i}] must be a real scalar, "
                f"got {type(comp).__name__}"
            )


def validate_contour(contour: object) -> BoundaryContour:
    """Assert that *contour* satisfies the :class:`BoundaryContour` contract.

    Fail-fast validator called at the fan-in boundary. Raises ``TypeError`` /
    ``ValueError`` on any missing, wrong-type, or wrong-shape field. Returns the
    validated contour unchanged so it can be used inline.

    NaN scalar metrics are permitted (a degenerate polygon may legitimately yield
    ``circularity = NaN``), but ``contour_uv`` must be a finite (N, 2) float array
    with ``N >= 3``: a geometric contour with fewer than three vertices, or with
    non-finite coordinates, is malformed.
    """
    if not isinstance(contour, BoundaryContour):
        raise TypeError(
            f"expected a BoundaryContour instance, got {type(contour).__name__}"
        )

    _validate_geometry(contour, "BoundaryContour")

    # --- provenance --------------------------------------------------------
    if not isinstance(contour.method_name, str):
        raise TypeError(
            f"BoundaryContour.method_name must be a str, "
            f"got {type(contour.method_name).__name__}"
        )
    if not contour.method_name.strip():
        raise ValueError("BoundaryContour.method_name must be a non-empty string")

    # --- diagnostic channel ------------------------------------------------
    diag = contour.diagnostic_fields
    if not isinstance(diag, Mapping):
        raise TypeError(
            f"BoundaryContour.diagnostic_fields must be a Mapping, "
            f"got {type(diag).__name__}"
        )
    for key, value in diag.items():
        if not isinstance(key, str):
            raise TypeError(
                f"BoundaryContour.diagnostic_fields keys must be str, "
                f"got {type(key).__name__}"
            )
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"BoundaryContour.diagnostic_fields['{key}'] must be an "
                f"np.ndarray, got {type(value).__name__}"
            )

    # --- nested levels -----------------------------------------------------
    _validate_levels(contour)

    return contour


# Scalar geometric fields shared by BoundaryContour and LevelContour.
_GEOMETRIC_SCALAR_FIELDS = (
    "area_uv",
    "perimeter_uv",
    "circularity",
    "pca_major_uv",
    "pca_minor_uv",
    "pca_orientation_deg",
    "mean_iff_on_contour",
    "iff_at_centroid",
)

# Every geometric field (the 11 uniform ones).
GEOMETRIC_FIELDS = ("contour_uv", "centroid_uv", "peak_uv") + _GEOMETRIC_SCALAR_FIELDS


def _validate_polygon(owner: str, name: str, cuv: object) -> np.ndarray:
    """Validate a finite (N, 2) float polygon with N >= 3."""
    if not isinstance(cuv, np.ndarray):
        raise TypeError(
            f"{owner}.{name} must be an np.ndarray, got {type(cuv).__name__}"
        )
    if cuv.ndim != 2 or cuv.shape[1] != 2:
        raise ValueError(f"{owner}.{name} must have shape (N, 2), got {cuv.shape}")
    if cuv.shape[0] < 3:
        raise ValueError(
            f"{owner}.{name} must have at least 3 vertices, got {cuv.shape[0]}"
        )
    if not np.issubdtype(cuv.dtype, np.floating):
        raise TypeError(
            f"{owner}.{name} must be a floating-point array, got dtype {cuv.dtype}"
        )
    if not np.all(np.isfinite(cuv)):
        raise ValueError(
            f"{owner}.{name} must contain only finite values (found NaN or inf)"
        )
    return cuv


def _validate_geometry(obj: object, owner: str) -> None:
    """Validate the 11 uniform geometric fields of a contour or a level."""
    _validate_polygon(owner, "contour_uv", obj.contour_uv)
    for name in _GEOMETRIC_SCALAR_FIELDS:
        value = getattr(obj, name)
        if not _is_real_scalar(value):
            raise TypeError(
                f"{owner}.{name} must be a real scalar, got {type(value).__name__}"
            )
    _validate_pair("centroid_uv", obj.centroid_uv, owner)
    _validate_pair("peak_uv", obj.peak_uv, owner)


def _flags(owner: str, name: str, flags: object, n: int) -> None:
    if not isinstance(flags, np.ndarray) or flags.dtype != bool:
        raise TypeError(f"{owner}.{name} must be a bool np.ndarray")
    if flags.shape != (n,):
        raise ValueError(
            f"{owner}.{name} must have shape ({n},) (one flag per contour vertex), "
            f"got {flags.shape}"
        )


def _validate_level(name: str, level: object) -> None:
    owner = f"LevelContour[{name!r}]"
    if not isinstance(level, LevelContour):
        raise TypeError(f"{owner} must be a LevelContour, got {type(level).__name__}")
    _validate_geometry(level, owner)
    mask = level.mask
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2:
        raise TypeError(f"{owner}.mask must be a 2-D bool np.ndarray")
    if not mask.any():
        raise ValueError(f"{owner}.mask is empty")
    if not _is_real_scalar(level.level_value) or not np.isfinite(level.level_value):
        raise ValueError(f"{owner}.level_value must be a finite real scalar")
    if not isinstance(level.censored, bool):
        raise TypeError(f"{owner}.censored must be a bool, got {type(level.censored).__name__}")
    _flags(owner, "censored_vertices", level.censored_vertices, level.contour_uv.shape[0])
    if level.plateau_shape not in LEVEL_PLATEAU_SHAPES:
        raise ValueError(
            f"{owner}.plateau_shape must be one of {LEVEL_PLATEAU_SHAPES}, "
            f"got {level.plateau_shape!r}"
        )
    if not isinstance(level.islands_uv, tuple) or not isinstance(
        level.islands_censored_vertices, tuple
    ):
        raise TypeError(f"{owner}.islands_uv / islands_censored_vertices must be tuples")
    if len(level.islands_uv) != len(level.islands_censored_vertices):
        raise ValueError(
            f"{owner}: {len(level.islands_uv)} islands but "
            f"{len(level.islands_censored_vertices)} island flag arrays"
        )
    for i, (isl, fl) in enumerate(zip(level.islands_uv, level.islands_censored_vertices)):
        _validate_polygon(owner, f"islands_uv[{i}]", isl)
        _flags(owner, f"islands_censored_vertices[{i}]", fl, isl.shape[0])


def _same_scalar(a, b) -> bool:
    a, b = float(a), float(b)
    return a == b or (np.isnan(a) and np.isnan(b))


def _validate_levels(contour: BoundaryContour) -> None:
    """Levels: ordered inner -> outer, nested, and the primary mirrors the top level."""
    levels = contour.levels
    if not isinstance(levels, Mapping):
        raise TypeError(
            f"BoundaryContour.levels must be a Mapping, got {type(levels).__name__}"
        )
    if not levels:
        if contour.primary_level is not None:
            raise ValueError(
                "BoundaryContour.primary_level is set but the contour carries no levels"
            )
        return
    names = list(levels.keys())
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"BoundaryContour.levels keys must be non-empty str, got {name!r}")
        _validate_level(name, levels[name])
    shape = levels[names[0]].mask.shape
    for name in names[1:]:
        if levels[name].mask.shape != shape:
            raise ValueError(
                f"LevelContour[{name!r}].mask shape {levels[name].mask.shape} differs "
                f"from {names[0]!r} {shape}"
            )
    for inner, outer in zip(names[:-1], names[1:]):
        outside = levels[inner].mask & ~levels[outer].mask
        if outside.any():
            raise ValueError(
                f"BoundaryContour.levels nesting violated: {int(outside.sum())} cell(s) "
                f"of {inner!r} lie outside {outer!r}"
            )
    primary = contour.primary_level
    if primary not in levels:
        raise ValueError(
            f"BoundaryContour.primary_level {primary!r} is not one of the levels {names}"
        )
    lv = levels[primary]
    if not np.array_equal(contour.contour_uv, lv.contour_uv):
        raise ValueError(
            f"BoundaryContour.contour_uv differs from the primary level {primary!r}"
        )
    for name in _GEOMETRIC_SCALAR_FIELDS:
        if not _same_scalar(getattr(contour, name), getattr(lv, name)):
            raise ValueError(
                f"BoundaryContour.{name} differs from the primary level {primary!r}"
            )
    for name in ("centroid_uv", "peak_uv"):
        a, b = np.asarray(getattr(contour, name), float), np.asarray(getattr(lv, name), float)
        if not np.array_equal(a, b):
            raise ValueError(
                f"BoundaryContour.{name} differs from the primary level {primary!r}"
            )
