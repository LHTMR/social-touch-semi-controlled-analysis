"""Descriptive maps: a touch subset turned into a smoothed map on the cleaned mesh.

No descriptor is ever read from a stored map. A descriptive map is built from
the per-touch, per-vertex values of a chosen set of touches in four steps:

1. **Mean over touches** on the raw scan vertices: at each vertex the plain
   mean of the per-touch values over the selected touches that have one there;
   the number of those touches is the vertex's *exposure*.
2. **Cleaned mesh**: each cleaned vertex takes the value and the exposure of
   its nearest raw vertex (the pipeline's rule, :mod:`analysis.rf_drivers.io.mesh`).
3. **Support**: the cleaned vertices reached by at least ``max(support_min_touches,
   ceil(support_min_touch_fraction x distinct touches of the subset))`` distinct
   touches (a touch drawn twice by a resampling counts once here) whose raw vertex is no further than
   ``max_clean_to_raw_mm`` (a hole-filling vertex carries a copy of a value from
   further away and is left out).
4. **Smoothing on the support**: a Gaussian of SD ``smoothing_sigma_mm`` in the
   3-D distance between vertices, each vertex weighted by exposure x skin area
   and the result divided by the same weights summed. A vertex outside the
   support contributes nothing and receives no value.

Every map of one touch subset shares the exposure, the support and the weights,
whatever per-touch value it averages. That is what makes two of them
comparable:

* the **neural** map averages the settled per-touch estimate,
  ``sum_frames(w x IFF) / n_pressed_in_frames`` (read from the file, never
  recomputed here);
* the **contact-exposure** map averages ``sum_frames(w) / n_pressed_in_frames``
  (:func:`contact_exposure_values`), which is what the same estimator returns
  for a unit firing at a constant 1 Hz whatever is touched. It holds no spike.

A descriptor of the neural map says something about the neuron only where it
departs from the same descriptor of the contact-exposure map;
:func:`describe_pair` reports the two and their difference.

The 3-D distance stands for the distance along the skin: over the kernel's
reach (``smoothing_truncate x smoothing_sigma_mm``, 6 mm for the primary
setting) a chord of a 8 mm cylinder is 2 % shorter than its arc. Two skin
patches that face each other closer than that reach (adjacent fingers) would
exchange values; nothing here detects it.

Contract: this module reads no file. It knows the per-touch container
(:class:`~analysis.rf_drivers.io.touch_maps.SingleTouchMaps`) and a mesh; which
touches form a subset is the caller's decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy import ndarray
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from analysis.rf_drivers.descriptors import (
    CensorKind, Descriptor, DescriptorSettings, MapDescription, describe_peak_region,
)
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps

#: Descriptors whose neural / contact comparison is a ratio (positive lengths, areas, a shape ratio).
RATIO_DESCRIPTORS: frozenset[str] = frozenset({
    "area_eff", "sigma_major", "sigma_minor", "sigma_along", "sigma_across", "elongation",
})
AXIAL_DESCRIPTORS: frozenset[str] = frozenset({"orientation_deg"})
CENTROID_SEPARATION = "centroid_neural_to_contact_mm"


class MapStatus(str, Enum):
    """Whether a descriptive map exists."""

    OK = "ok"
    EMPTY_SUPPORT = "no_vertex_reaches_the_touch_floor"


class DifferenceKind(str, Enum):
    """What the neural-against-contact comparison of a descriptor is."""

    NONE = "none"                    # both values are the descriptors: the comparison is a value
    LOWER_BOUND = "lower_bound"      # the neural value is a lower bound, the contact one is not
    UPPER_BOUND = "upper_bound"      # the contact value is a lower bound, the neural one is not
    INDETERMINATE = "indeterminate"  # both are bounds, or one can be off either way
    UNDEFINED = "undefined"          # one of the two has no value


@dataclass(frozen=True)
class MapSettings:
    """How a descriptive map is built. No field has a default."""

    support_min_touches: int         # distinct touches a vertex needs to enter the support, at least
    support_min_touch_fraction: float  # ... and at least this fraction of the subset's distinct touches
    smoothing_sigma_mm: float        # SD of the Gaussian, 3-D distance
    smoothing_truncate: float        # the kernel reaches this many SDs
    max_clean_to_raw_mm: float       # cleaned vertices further from their raw vertex are left out

    def __post_init__(self) -> None:
        if isinstance(self.support_min_touches, bool) or not isinstance(self.support_min_touches, (int, np.integer)):
            raise ValueError(f"support_min_touches must be an integer, got {self.support_min_touches!r}.")
        if self.support_min_touches < 1:
            raise ValueError(f"support_min_touches must be >= 1, got {self.support_min_touches}.")
        if not 0.0 <= self.support_min_touch_fraction < 1.0:
            raise ValueError(f"support_min_touch_fraction must be in [0, 1), got {self.support_min_touch_fraction}.")
        for name in ("smoothing_sigma_mm", "smoothing_truncate"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and > 0, got {value}.")
        if not (np.isfinite(self.max_clean_to_raw_mm) and self.max_clean_to_raw_mm >= 0):
            raise ValueError(f"max_clean_to_raw_mm must be finite and >= 0, got {self.max_clean_to_raw_mm}.")


@dataclass(frozen=True)
class MeshGeometry:
    """What the maps and the descriptors need of a cleaned mesh."""

    session_id: str
    points_mm: ndarray               # (N, 3) cleaned vertices
    chart_mm: ndarray                # (N, 2) flattening in mm
    vertex_area_mm2: ndarray         # (N,)
    edges: ndarray                   # (E, 2) undirected, each once
    scan_edge_distance_mm: ndarray   # (N,) distance to the scan edge
    clean_to_raw: ndarray            # (N,) raw vertex whose value each cleaned vertex takes
    clean_to_raw_distance_mm: ndarray
    n_raw_vertices: int

    def __post_init__(self) -> None:
        n = len(self.points_mm)
        shapes = {"points_mm": (n, 3), "chart_mm": (n, 2), "vertex_area_mm2": (n,),
                  "scan_edge_distance_mm": (n,), "clean_to_raw": (n,), "clean_to_raw_distance_mm": (n,)}
        for name, shape in shapes.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(
                    f"{self.session_id}: {name} has shape {np.asarray(getattr(self, name)).shape}, expected {shape}.")
        if n == 0 or self.edges.ndim != 2 or self.edges.shape[1] != 2:
            raise ValueError(f"{self.session_id}: need vertices and (E, 2) edges.")
        if self.clean_to_raw.min() < 0 or self.clean_to_raw.max() >= self.n_raw_vertices:
            raise ValueError(f"{self.session_id}: clean_to_raw indexes outside the {self.n_raw_vertices} raw vertices.")

    @property
    def n_vertices(self) -> int:
        return len(self.points_mm)


@dataclass(frozen=True)
class DescriptiveMap:
    """One smoothed map of a touch subset on the cleaned mesh.

    ``raw`` is NaN exactly where ``exposure == 0`` and ``smoothed`` exactly
    outside ``support``; NaN is "no value", selected with the masks.
    """

    status: MapStatus
    n_touches: int                   # touches selected
    n_touches_with_footprint: int    # of them, touches with at least one vertex value
    exposure: ndarray                # (N,) int64 touches with a value at the vertex (a repeated touch repeats)
    distinct_exposure: ndarray       # (N,) int64 distinct touches with a value at the vertex
    floor_touches: int               # distinct touches a vertex needs: the floor of this map
    support: ndarray                 # (N,) bool
    n_far_vertices_left_out: int     # vertices that reach the touch floor but lie too far from the raw scan
    raw: ndarray                     # (N,) mean over touches, before smoothing
    smoothed: ndarray                # (N,)


@dataclass(frozen=True)
class StrokeAxis:
    """The direction strokes run along, in the chart."""

    axis_chart: ndarray              # (2,) unit vector (its sign carries no meaning)
    coherence: float                 # 0 (strokes in every direction) .. 1 (all parallel)
    n_strokes: int                   # strokes the axis is built from


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def smooth_on_support(
    values: ndarray,
    observed: ndarray,
    weights: ndarray,
    positions_mm: ndarray,
    *,
    sigma_mm: float,
    truncate: float,
) -> ndarray:
    """Weighted Gaussian average over the observed vertices within ``truncate * sigma_mm``.

    ``M_v = sum_u k(|x_u - x_v|) w_u m_u / sum_u k(|x_u - x_v|) w_u`` over observed
    ``u``, with ``k`` a Gaussian of SD ``sigma_mm`` in the distance between the
    positions (2-D chart or 3-D). Unobserved vertices contribute nothing and
    receive NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed)
    weights = np.asarray(weights, dtype=np.float64)
    positions = np.asarray(positions_mm, dtype=np.float64)
    n = len(values)
    if values.ndim != 1 or observed.dtype != np.bool_ or observed.shape != (n,) or weights.shape != (n,):
        raise ValueError("values, observed (bool) and weights must be 1-D arrays of one length.")
    if positions.ndim != 2 or positions.shape[0] != n or positions.shape[1] not in (2, 3) or not np.all(
            np.isfinite(positions)):
        raise ValueError(f"positions_mm must be finite ({n}, 2) or ({n}, 3), got shape {positions.shape}.")
    if not observed.any():
        raise ValueError("The map has no observed vertex (empty support).")
    if not np.all(np.isfinite(values[observed])):
        raise ValueError("Observed vertices hold non-finite values.")
    if not np.all(np.isfinite(weights[observed])) or np.any(weights[observed] <= 0):
        raise ValueError("weights must be finite and > 0 on the observed vertices.")
    if not (np.isfinite(sigma_mm) and sigma_mm > 0 and np.isfinite(truncate) and truncate > 0):
        raise ValueError(f"sigma_mm and truncate must be finite and > 0, got {sigma_mm}, {truncate}.")

    ids = np.flatnonzero(observed)
    smoothed = np.full(n, np.nan)
    smoothed[ids] = smoothing_operator(observed, weights, positions, sigma_mm=sigma_mm, truncate=truncate) @ values[ids]
    return smoothed


def smoothing_operator(observed: ndarray, weights: ndarray, positions_mm: ndarray, *, sigma_mm: float,
                       truncate: float):
    """The smoothing of :func:`smooth_on_support` as a matrix over the observed vertices.

    ``(m, m)`` sparse, rows summing to 1: row ``v`` holds ``k(|x_u - x_v|) w_u /
    sum_u k(|x_u - x_v|) w_u``. Applied to the values of the observed vertices
    (in index order) it returns their smoothed values; one operator serves
    every map that shares the support and the weights. Inputs are validated by
    the caller (:func:`smooth_on_support`) or must come from a map it built.
    """
    ids = np.flatnonzero(observed)
    points = np.asarray(positions_mm, dtype=np.float64)[ids]
    pairs = cKDTree(points).query_pairs(truncate * sigma_mm, output_type="ndarray")
    distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    kernel = np.exp(-0.5 * (distance / sigma_mm) ** 2)
    m = len(ids)
    diagonal = np.arange(m)
    matrix = coo_matrix(
        (np.concatenate([kernel, kernel, np.ones(m)]),
         (np.concatenate([pairs[:, 0], pairs[:, 1], diagonal]), np.concatenate([pairs[:, 1], pairs[:, 0], diagonal]))),
        shape=(m, m),
    ).tocsr()
    w = np.asarray(weights, dtype=np.float64)[ids]
    weighted = matrix.multiply(w[None, :]).tocsr()
    return weighted.multiply(1.0 / (matrix @ w)[:, None]).tocsr()


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------

def contact_exposure_values(maps: SingleTouchMaps) -> ndarray:
    """(nnz,) ``sum_frames(w) / n_pressed_in_frames`` per touch and vertex, in (0, 1].

    The settled estimator applied to a trace that is 1 in every frame: the
    mean depth weight of the vertex over the frames it was pressed in.
    """
    return maps.weight_sum / maps.n_penetrating_frames


def _selected_entries(maps: SingleTouchMaps, touch_indices: ndarray) -> ndarray:
    touch_indices = np.asarray(touch_indices)
    if touch_indices.ndim != 1 or len(touch_indices) == 0 or not np.issubdtype(touch_indices.dtype, np.integer):
        raise ValueError("touch_indices must be a non-empty 1-D integer array.")
    if touch_indices.min() < 0 or touch_indices.max() >= maps.n_touches:
        raise ValueError(f"touch_indices outside [0, {maps.n_touches}).")
    counts = np.bincount(touch_indices, minlength=maps.n_touches)
    # A touch listed k times weighs k times: block resampling draws with replacement.
    return counts[maps.touch_index_of_entry]


def descriptive_map(
    maps: SingleTouchMaps,
    entry_values: ndarray,
    touch_indices: ndarray,
    geometry: MeshGeometry,
    settings: MapSettings,
) -> DescriptiveMap:
    """The smoothed map of ``entry_values`` over the touches ``touch_indices``.

    ``entry_values`` is one value per stored (touch, vertex) entry of *maps*,
    in its order. A touch may be listed several times in ``touch_indices``
    (resampling with replacement); it then counts that many times in the mean
    and in the exposure.
    """
    entry_values = np.asarray(entry_values, dtype=np.float64)
    if entry_values.shape != maps.values.shape:
        raise ValueError(
            f"entry_values has shape {entry_values.shape}, the per-touch file holds {maps.values.shape} entries.")
    if maps.n_vertices != geometry.n_raw_vertices:
        raise ValueError(
            f"{geometry.session_id}: footprints index {maps.n_vertices} raw vertices, the mesh is linked to "
            f"{geometry.n_raw_vertices}.")
    multiplicity = _selected_entries(maps, touch_indices)
    used = multiplicity > 0
    if not np.all(np.isfinite(entry_values[used])):
        raise ValueError(f"{int(np.sum(~np.isfinite(entry_values[used])))} selected entries hold a non-finite value.")
    weight = multiplicity[used].astype(np.float64)
    vertex_ids = maps.vertex_ids[used]
    raw_exposure = np.bincount(vertex_ids, weights=weight, minlength=maps.n_vertices)
    raw_sum = np.bincount(vertex_ids, weights=weight * entry_values[used], minlength=maps.n_vertices)
    exposure = np.round(raw_exposure[geometry.clean_to_raw]).astype(np.int64)
    raw = np.full(geometry.n_vertices, np.nan)
    touched = exposure > 0
    raw[touched] = (raw_sum[geometry.clean_to_raw] / np.where(raw_exposure[geometry.clean_to_raw] > 0,
                                                             raw_exposure[geometry.clean_to_raw], 1.0))[touched]
    distinct_exposure = np.bincount(vertex_ids, minlength=maps.n_vertices)[geometry.clean_to_raw].astype(np.int64)
    n_distinct = int(len(np.unique(touch_indices)))
    floor_touches = max(int(settings.support_min_touches),
                        int(np.ceil(settings.support_min_touch_fraction * n_distinct)))
    enough = distinct_exposure >= floor_touches
    near = geometry.clean_to_raw_distance_mm <= settings.max_clean_to_raw_mm
    support = enough & near
    touch_indices = np.asarray(touch_indices)
    with_footprint = int(np.sum(maps.footprint_sizes[touch_indices] > 0))
    common = dict(n_touches=int(len(touch_indices)), n_touches_with_footprint=with_footprint, exposure=exposure,
                  distinct_exposure=distinct_exposure, floor_touches=floor_touches,
                  support=support, n_far_vertices_left_out=int(np.sum(enough & ~near)), raw=raw)
    if not support.any():
        return DescriptiveMap(status=MapStatus.EMPTY_SUPPORT, smoothed=np.full(geometry.n_vertices, np.nan), **common)
    smoothed = smooth_on_support(
        np.where(support, raw, 0.0), support, exposure * geometry.vertex_area_mm2, geometry.points_mm,
        sigma_mm=settings.smoothing_sigma_mm, truncate=settings.smoothing_truncate)
    return DescriptiveMap(status=MapStatus.OK, smoothed=smoothed, **common)


def stroke_axis(maps: SingleTouchMaps, geometry: MeshGeometry, stroke_touch_indices: ndarray) -> StrokeAxis:
    """The common direction of a set of strokes, from the shape of their footprints.

    The footprint of a stroke (the vertices it pressed in, each weighted by its
    number of pressed-in frames times its skin area) is longer along the path
    than across it; its long axis in the chart is the stroke's direction, up to
    sign. The axes of the strokes are averaged as axes (orientation tensor),
    each weighted by how elongated its footprint is, ``(l1 - l2) / (l1 + l2)``
    of its covariance eigenvalues. ``coherence`` is the same ratio for the
    tensor. Raises when no stroke leaves an elongated footprint on the mesh.
    """
    stroke_touch_indices = np.asarray(stroke_touch_indices)
    if stroke_touch_indices.ndim != 1 or len(stroke_touch_indices) == 0:
        raise ValueError("stroke_touch_indices must be a non-empty 1-D array.")
    if len(np.unique(stroke_touch_indices)) != len(stroke_touch_indices):
        raise ValueError("stroke_touch_indices contains a touch twice.")
    raw_to_clean = np.full(geometry.n_raw_vertices, -1, dtype=np.int64)
    raw_to_clean[geometry.clean_to_raw] = np.arange(geometry.n_vertices)
    selected = np.zeros(maps.n_touches, dtype=bool)
    selected[stroke_touch_indices] = True
    touch = maps.touch_index_of_entry
    clean = raw_to_clean[maps.vertex_ids]
    keep = selected[touch] & (clean >= 0)
    touch, clean = touch[keep], clean[keep]
    w = maps.n_penetrating_frames[keep] * geometry.vertex_area_mm2[clean]
    x = geometry.chart_mm[clean]
    n = maps.n_touches
    total = np.bincount(touch, weights=w, minlength=n)
    n_vertices = np.bincount(touch, minlength=n)
    usable = (n_vertices >= 3) & (total > 0)
    if not usable.any():
        raise ValueError(f"{geometry.session_id}: no stroke leaves 3 or more footprint vertices on the cleaned mesh.")
    safe = np.where(total > 0, total, 1.0)
    mean = np.stack([np.bincount(touch, weights=w * x[:, k], minlength=n) / safe for k in range(2)], axis=1)
    d = x - mean[touch]
    covariance = np.empty((n, 2, 2))
    for a in range(2):
        for b in range(2):
            covariance[:, a, b] = np.bincount(touch, weights=w * d[:, a] * d[:, b], minlength=n) / safe
    eigenvalues, eigenvectors = np.linalg.eigh(covariance[usable])
    l2, l1 = eigenvalues[:, 0], eigenvalues[:, 1]
    anisotropy = np.where(l1 + l2 > 0, (l1 - l2) / np.where(l1 + l2 > 0, l1 + l2, 1.0), 0.0)
    if not anisotropy.sum() > 0:
        raise ValueError(f"{geometry.session_id}: no stroke footprint is elongated; the stroke axis is undefined.")
    major = eigenvectors[:, :, 1]
    tensor = (major * (anisotropy / anisotropy.sum())[:, None]).T @ major
    values, vectors = np.linalg.eigh(tensor)
    return StrokeAxis(axis_chart=vectors[:, 1], coherence=float((values[1] - values[0]) / (values[1] + values[0])),
                      n_strokes=int(usable.sum()))


# ---------------------------------------------------------------------------
# Description of the neural map against the contact-exposure map
# ---------------------------------------------------------------------------

def describe_descriptive_map(
    descriptive: DescriptiveMap,
    geometry: MeshGeometry,
    axis_chart: Optional[ndarray],
    settings: DescriptorSettings,
) -> MapDescription:
    """Descriptors of the part of a descriptive map that holds its peak."""
    if descriptive.status is not MapStatus.OK:
        raise ValueError(f"{geometry.session_id}: the map has no support ({descriptive.status.value}).")
    return describe_peak_region(
        descriptive.smoothed, descriptive.support, geometry.vertex_area_mm2, geometry.chart_mm, geometry.edges,
        geometry.scan_edge_distance_mm, axis_chart, settings)


def difference_kind(neural: Descriptor, contact: Descriptor) -> DifferenceKind:
    """What a neural-minus-contact comparison of two records is (see :class:`DifferenceKind`)."""
    if not (neural.is_defined and contact.is_defined):
        return DifferenceKind.UNDEFINED
    kinds = (neural.censor_kind, contact.censor_kind)
    if kinds == (CensorKind.NONE, CensorKind.NONE):
        return DifferenceKind.NONE
    if kinds == (CensorKind.RIGHT, CensorKind.NONE):
        return DifferenceKind.LOWER_BOUND
    if kinds == (CensorKind.NONE, CensorKind.RIGHT):
        return DifferenceKind.UPPER_BOUND
    return DifferenceKind.INDETERMINATE


def _axial_difference_deg(a: float, b: float) -> float:
    """``a - b`` for two axial angles (period 180), in (-90, 90]."""
    d = (a - b) % 180.0
    return d - 180.0 if d > 90.0 else d


def pair_rows(neural: MapDescription, contact: MapDescription) -> list[dict]:
    """One row per descriptor: the neural value, the contact-exposure value and their comparison.

    ``difference`` is neural minus contact (for an orientation, the axial
    difference in (-90, 90] degrees); ``log_ratio`` is ``ln(neural / contact)``
    for the areas and the descriptors of :data:`RATIO_DESCRIPTORS` when both
    are positive. Either is ``None`` when it does not exist;
    ``difference_kind`` says why or how far it can be trusted. A last row,
    :data:`CENTROID_SEPARATION`, is the chart distance between the two centroids.
    """
    if neural.names != contact.names:
        raise ValueError("The two descriptions do not hold the same descriptors.")
    rows = []
    for a, b in zip(neural.records, contact.records):
        kind = difference_kind(a, b)
        difference = log_ratio = None
        if kind is not DifferenceKind.UNDEFINED:
            if a.name in AXIAL_DESCRIPTORS:
                difference = _axial_difference_deg(a.value, b.value)
            elif a.unit == b.unit and a.unit != "Hz" and a.unit != "Hz mm2":
                # A firing rate and a depth weight share no unit: no difference for them.
                difference = a.value - b.value
            if (a.name in RATIO_DESCRIPTORS or a.name.startswith("area_")) and a.value > 0 and b.value > 0:
                log_ratio = float(np.log(a.value / b.value))
        rows.append(_pair_row(a.name, a.unit, a, b, difference, log_ratio, kind))
    names = ("centroid_x_mm", "centroid_y_mm")
    ax, ay, bx, by = (m.get(name) for m in (neural, contact) for name in names)
    separation = None
    kind = DifferenceKind.UNDEFINED
    if all(r.is_defined for r in (ax, ay, bx, by)):
        separation = float(np.hypot(ax.value - bx.value, ay.value - by.value))
        kind = (DifferenceKind.NONE if all(r.censor_kind is CensorKind.NONE for r in (ax, bx))
                else DifferenceKind.INDETERMINATE)
    rows.append({
        "descriptor": CENTROID_SEPARATION, "unit": "mm",
        **{f"{side}_{field}": None for side in ("neural", "contact")
           for field in ("value", "censor_kind", "reason", "edge_share", "edge_share_scan")},
        "difference": separation, "log_ratio": None, "difference_kind": kind.value,
    })
    return rows


def _pair_row(name, unit, neural: Descriptor, contact: Descriptor, difference, log_ratio, kind) -> dict:
    row = {"descriptor": name, "unit": unit}
    for side, record in (("neural", neural), ("contact", contact)):
        row.update({
            f"{side}_value": record.value, f"{side}_censor_kind": record.censor_kind.value,
            f"{side}_reason": record.reason.value, f"{side}_edge_share": record.edge_share,
            f"{side}_edge_share_scan": record.edge_share_scan,
        })
    # The contact-exposure map is unit-free; its "Hz" records are depth weights.
    row.update({"difference": difference, "log_ratio": log_ratio, "difference_kind": kind.value})
    return row
