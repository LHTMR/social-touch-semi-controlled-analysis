"""Descriptors of a receptive-field map given on the vertices of a skin mesh.

A map is a value per vertex (Hz) with an *observed* mask. Everything below is a
sum over observed vertices weighted by the vertex area (mm^2), so the result
does not depend on how densely the scan samples the skin. **An unobserved
vertex never enters a sum, a maximum, a quantile or a neighbourhood test**; the
value stored at it is never read.

Definitions (``07_analysis_design.md`` 2.2 - 2.4), with ``a_v`` the vertex area,
``m_v`` the map value, ``S`` the observed set and ``x_v`` the 2-D chart position:

* peak ``p = max_S m`` at vertex ``v_peak`` (robustness to a single extreme vertex is
  the caller's business: a touch floor on the support and smoothing). The
  area-weighted ``peak_quantile`` of ``m`` over ``S`` is reported beside it by
  :func:`describe_peak_region` as ``peak_quantile_hz``, a sensitivity value that
  enters nothing else; background ``b``: a supplied value
  or the area-weighted quantile of ``m`` over ``S``; contrast ``c = p - b``.
* level at fraction ``f``: ``t_f = b + f c``; ``area_<f>`` = sum of ``a_v`` over
  ``{v in S : m_v >= t_f}`` (all islands), mm^2.
* excess above the floor fraction ``f0``: ``e_v = max(m_v - t_f0, 0)``.
* ``integrated_hz_mm2`` = sum ``a_v e_v``; ``area_eff`` (participation ratio)
  = (sum ``a_v e_v``)^2 / sum ``a_v e_v^2``, mm^2.
* centroid ``mu`` = sum ``q_v x_v``, ``q_v = a_v e_v`` / sum ``a_v e_v``;
  covariance ``C`` = sum ``q_v (x_v - mu)(x_v - mu)^T`` with eigenvalues
  ``l1 >= l2``: ``sigma_major = sqrt(l1)``, ``sigma_minor = sqrt(l2)``,
  ``elongation = sqrt(l1 / l2)``, ``orientation_deg`` = axial angle of the first
  eigenvector from the chart's first axis, in [0, 180).
* ``sigma_along = sqrt(u^T C u)``, ``sigma_across = sqrt(w^T C w)`` for a
  supplied unit axis ``u`` and its perpendicular ``w``.
* ``n_hotspots``: local maxima of ``m`` on the mesh graph restricted to ``S``
  whose persistence is at least ``hotspot_persistence_fraction * c`` and whose
  basin (the connected part of ``{m >= maximum - that persistence}`` holding
  the maximum) covers at least ``hotspot_min_basin_area_mm2``.
* ``centroid_hotspot_mm = |mu - x_{v_peak}|``; ``centroid_hotspot_rel`` is the
  same divided by ``sqrt(area_eff / pi)``.

For a Gaussian of SDs ``sx, sy`` on a fully observed plane with ``b = 0``:
``area_<f> = 2 pi sx sy ln(1 / f)``; at ``f0 = 0``, ``area_eff = 4 pi sx sy``
and the widths are ``sx, sy``; at ``f0 = 0.25`` they are ``5.669 sx sy`` and
``0.636 sx, 0.636 sy``.

Censoring
---------
The edge of the support, ``dS``, is the set of observed vertices with an
unobserved mesh neighbour or lying at the scan edge. The rim of a region ``L``
is defined the same way with ``L`` in place of ``S``. ``edge_share`` of a
descriptor is the share of its region's rim vertices that are in ``dS``:
0 when the region is surrounded by observed skin, 1 when it is cut all round.
``edge_share_scan`` is the part of it at the scan edge. The region of
``area_<f>`` is its level set; the region of every intensity-weighted
descriptor is the set of vertices with ``e_v > 0``.

Every descriptor is returned as a :class:`Descriptor` record. When the highest vertex of the
region lies on the edge of the support, the peak itself is a lower bound and
every descriptor relative to the contrast (areas, effective area, widths,
shapes) is ``indeterminate``: with the contrast underestimated the levels are
drawn too low, and a region cut at them can be larger than the true one. A value that is
biased by where sampling stopped keeps its number and carries a censoring kind
(``right``: a lower bound; ``indeterminate``: can be off either way). A value
that cannot be computed is ``None`` with kind ``undefined``. Each carries one
reason code of the closed set :class:`Reason`. Invalid input raises.

Regions in several parts
------------------------
:func:`describe_map` sums over every island above a level. :func:`describe_peak_region`
keeps, at each level, only the connected part (on the mesh graph restricted to
the support) that holds the peak vertex, so the regions of increasing levels
are nested by construction (``area_0.75 <= area_0.5 <= area_0.25``). When another
part above the floor carries a larger area-weighted excess than the one holding
the peak, ``larger_mass_component_elsewhere`` is 1: the map then has a broad
structure that outweighs the field around its maximum: ``area_<f>`` is the area of that part,
the intensity-weighted descriptors use the excess inside the part above the
floor, and what lies above the floor elsewhere is reported apart as
``n_satellites`` / ``satellite_area_mm2`` and never enters a centroid or a
width. ``n_hotspots`` then counts the persistent maxima inside the part. The
centroid of a connected part can still fall beside it (a crescent); the mesh
vertex of the part nearest to the centroid in the chart is returned as
``centroid_vertex``, with ``centroid_snap_mm`` the chart distance between them.

Contract: this module knows about values, areas, positions and a vertex graph.
It reads no file and knows nothing about touches, gestures or sessions. Which
vertices count as observed, whether the map was smoothed, and every threshold
are the caller's decisions, passed in :class:`DescriptorSettings`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional

import numpy as np
from numpy import ndarray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BACKGROUND_RULES: tuple[str, ...] = ("fixed", "area_weighted_quantile")

# An eigenvalue ratio l2 / l1 below this is a region without width (collinear vertices).
_ZERO_WIDTH_RATIO = 1e-12


class CensorKind(str, Enum):
    """How the edge of what was sampled affects a descriptor."""

    NONE = "none"                    # the value is the descriptor
    RIGHT = "right"                  # the value is a lower bound of the descriptor
    INDETERMINATE = "indeterminate"  # the value can be off in either direction
    UNDEFINED = "undefined"          # there is no value


class Reason(str, Enum):
    """Closed set of reason codes; every :class:`Descriptor` carries exactly one."""

    VALID = "valid"
    # censored: the value is kept
    REGION_ON_SUPPORT_EDGE = "region_on_support_edge"
    PEAK_ON_SUPPORT_EDGE = "peak_on_support_edge"
    SCAN_TRUNCATED = "scan_truncated"
    NO_BACKGROUND_IN_SUPPORT = "no_background_in_support"
    # undefined: there is no value
    NO_CONTRAST = "no_contrast"
    AXIS_NOT_SUPPLIED = "axis_not_supplied"
    ELONGATION_BELOW_ORIENTATION_MINIMUM = "elongation_below_orientation_minimum"
    ZERO_WIDTH = "zero_width"


_REASONS_BY_KIND: Mapping[CensorKind, frozenset] = {
    CensorKind.NONE: frozenset({Reason.VALID}),
    CensorKind.RIGHT: frozenset({
        Reason.REGION_ON_SUPPORT_EDGE, Reason.PEAK_ON_SUPPORT_EDGE, Reason.SCAN_TRUNCATED}),
    CensorKind.INDETERMINATE: frozenset({
        Reason.REGION_ON_SUPPORT_EDGE, Reason.SCAN_TRUNCATED, Reason.NO_BACKGROUND_IN_SUPPORT,
        Reason.PEAK_ON_SUPPORT_EDGE}),
    CensorKind.UNDEFINED: frozenset({
        Reason.NO_CONTRAST, Reason.AXIS_NOT_SUPPLIED,
        Reason.ELONGATION_BELOW_ORIENTATION_MINIMUM, Reason.ZERO_WIDTH}),
}


@dataclass(frozen=True)
class Descriptor:
    """One descriptor of one map: value, unit, censoring kind, reason, edge shares.

    ``value`` is ``None`` exactly when ``censor_kind`` is ``undefined``.
    ``edge_share`` / ``edge_share_scan`` are ``None`` for a descriptor that has
    no region (background, support area) and for an undefined one.
    """

    name: str
    value: Optional[float]
    unit: str
    censor_kind: CensorKind
    reason: Reason
    edge_share: Optional[float]
    edge_share_scan: Optional[float]

    def __post_init__(self) -> None:
        if not isinstance(self.censor_kind, CensorKind) or not isinstance(self.reason, Reason):
            raise ValueError(f"{self.name}: censor_kind and reason must be enum members.")
        if self.reason not in _REASONS_BY_KIND[self.censor_kind]:
            raise ValueError(
                f"{self.name}: reason {self.reason.value!r} is not valid for kind {self.censor_kind.value!r}.")
        if self.censor_kind is CensorKind.UNDEFINED:
            if self.value is not None or self.edge_share is not None or self.edge_share_scan is not None:
                raise ValueError(f"{self.name}: an undefined descriptor carries no value and no edge share.")
            return
        if self.value is None or not np.isfinite(self.value):
            raise ValueError(f"{self.name}: a defined descriptor needs a finite value, got {self.value!r}.")
        if (self.edge_share is None) != (self.edge_share_scan is None):
            raise ValueError(f"{self.name}: edge_share and edge_share_scan are given together or not at all.")
        if self.edge_share is not None and not 0.0 <= self.edge_share_scan <= self.edge_share <= 1.0:
            raise ValueError(
                f"{self.name}: need 0 <= edge_share_scan <= edge_share <= 1, got "
                f"{self.edge_share_scan}, {self.edge_share}.")

    @property
    def is_defined(self) -> bool:
        return self.censor_kind is not CensorKind.UNDEFINED

    @property
    def is_censored(self) -> bool:
        return self.censor_kind in (CensorKind.RIGHT, CensorKind.INDETERMINATE)


@dataclass(frozen=True)
class DescriptorSettings:
    """Every choice the descriptors depend on. No field has a default."""

    level_fractions: tuple[float, ...]         # fractions f of the contrast for ``area_<f>``
    floor_fraction: float                      # f0 of the intensity-weighted descriptors, in [0, 1)
    peak_quantile: float                       # area-weighted quantile reported as ``peak_quantile_hz``, in (0, 1]
    peak_edge_margin_mm: float                 # a region peak this close to the support edge (chart) is "on" it
    background_rule: str                       # 'fixed' or 'area_weighted_quantile'
    background_value_hz: Optional[float]       # rule 'fixed' only
    background_quantile: Optional[float]       # rule 'area_weighted_quantile' only, in [0, 1)
    censor_edge_share: float                   # a region with at least this edge share is censored
    scan_edge_contact_mm: float                # a vertex this close to the scan edge is at the scan edge
    scan_edge_band_mm: float                   # band along the scan edge for the truncation flag
    scan_truncated_area_fraction: float        # above-floor area share in the band that flags truncation
    max_floor_area_fraction: float             # above-floor area / support area beyond which no background is left
    orientation_min_elongation: float          # below it the orientation is undefined
    hotspot_persistence_fraction: float        # of the contrast
    hotspot_min_basin_area_mm2: float

    def __post_init__(self) -> None:
        fractions = tuple(float(f) for f in self.level_fractions)
        if len(fractions) == 0 or len(set(fractions)) != len(fractions):
            raise ValueError(f"level_fractions must be non-empty without duplicates, got {self.level_fractions}.")
        if any(not 0.0 < f < 1.0 for f in fractions):
            raise ValueError(f"level_fractions must lie in (0, 1), got {fractions}.")
        if not 0.0 <= self.floor_fraction < 1.0:
            raise ValueError(f"floor_fraction must be in [0, 1), got {self.floor_fraction}.")
        if not 0.0 < self.peak_quantile <= 1.0:
            raise ValueError(f"peak_quantile must be in (0, 1], got {self.peak_quantile}.")
        if not (np.isfinite(self.peak_edge_margin_mm) and self.peak_edge_margin_mm >= 0.0):
            raise ValueError(f"peak_edge_margin_mm must be finite and >= 0, got {self.peak_edge_margin_mm}.")
        if self.background_rule not in BACKGROUND_RULES:
            raise ValueError(f"background_rule must be one of {BACKGROUND_RULES}, got {self.background_rule!r}.")
        if self.background_rule == "fixed":
            if (self.background_value_hz is None or not np.isfinite(self.background_value_hz)
                    or self.background_quantile is not None):
                raise ValueError("background_rule 'fixed' needs a finite background_value_hz and no background_quantile.")
        else:
            if (self.background_quantile is None or not 0.0 <= self.background_quantile < 1.0
                    or self.background_value_hz is not None):
                raise ValueError(
                    "background_rule 'area_weighted_quantile' needs background_quantile in [0, 1) "
                    "and no background_value_hz.")
        if not 0.0 < self.censor_edge_share <= 1.0:
            raise ValueError(f"censor_edge_share must be in (0, 1], got {self.censor_edge_share}.")
        if not (np.isfinite(self.scan_edge_contact_mm) and self.scan_edge_contact_mm >= 0.0):
            raise ValueError(f"scan_edge_contact_mm must be finite and >= 0, got {self.scan_edge_contact_mm}.")
        if not (np.isfinite(self.scan_edge_band_mm) and self.scan_edge_band_mm > 0.0):
            raise ValueError(f"scan_edge_band_mm must be finite and > 0, got {self.scan_edge_band_mm}.")
        if not 0.0 < self.scan_truncated_area_fraction <= 1.0:
            raise ValueError(
                f"scan_truncated_area_fraction must be in (0, 1], got {self.scan_truncated_area_fraction}.")
        if not 0.0 < self.max_floor_area_fraction <= 1.0:
            raise ValueError(f"max_floor_area_fraction must be in (0, 1], got {self.max_floor_area_fraction}.")
        if not (np.isfinite(self.orientation_min_elongation) and self.orientation_min_elongation >= 1.0):
            raise ValueError(
                f"orientation_min_elongation must be finite and >= 1, got {self.orientation_min_elongation}.")
        if not 0.0 < self.hotspot_persistence_fraction <= 1.0:
            raise ValueError(
                f"hotspot_persistence_fraction must be in (0, 1], got {self.hotspot_persistence_fraction}.")
        if not (np.isfinite(self.hotspot_min_basin_area_mm2) and self.hotspot_min_basin_area_mm2 >= 0.0):
            raise ValueError(
                f"hotspot_min_basin_area_mm2 must be finite and >= 0, got {self.hotspot_min_basin_area_mm2}.")
        object.__setattr__(self, "level_fractions", fractions)


@dataclass(frozen=True)
class MapDescription:
    """Descriptors of one map plus the regions they were computed on."""

    records: tuple[Descriptor, ...]
    peak_vertex: int
    peak_hz: float
    background_hz: float
    level_hz: Mapping[float, float]           # level fraction -> level (Hz); empty without contrast
    level_masks: Mapping[float, ndarray]      # level fraction -> (N,) bool; empty without contrast
    above_floor_mask: Optional[ndarray]       # (N,) bool, e_v > 0; None without contrast
    scan_truncated: Optional[bool]            # None without contrast
    satellite_mask: Optional[ndarray]         # (N,) bool, above the floor outside the part holding the
    #                                           peak; None without contrast and for ``describe_map``
    centroid_vertex: Optional[int]            # vertex of the region nearest to the centroid in the
    #                                           chart; None without contrast and for ``describe_map``

    def get(self, name: str) -> Descriptor:
        matches = [r for r in self.records if r.name == name]
        if len(matches) != 1:
            raise ValueError(f"No descriptor named {name!r} (have {[r.name for r in self.records]}).")
        return matches[0]

    def value(self, name: str) -> float:
        """Value of a defined descriptor; raises when it is undefined."""
        record = self.get(name)
        if not record.is_defined:
            raise ValueError(f"Descriptor {name!r} is undefined ({record.reason.value}).")
        return float(record.value)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.records)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def area_name(fraction: float) -> str:
    """Name of the area above ``fraction`` of the contrast (``area_0.5``)."""
    return f"area_{fraction:g}"


def area_weighted_quantile(values: ndarray, weights: ndarray, quantile: float) -> float:
    """Smallest value whose cumulative weight share reaches ``quantile``."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.shape != weights.shape or len(values) == 0:
        raise ValueError(f"values {values.shape} and weights {weights.shape} must be equal-length, non-empty 1-D.")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(weights))):
        raise ValueError("values and weights must be finite.")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}.")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order]) / weights.sum()
    index = min(int(np.searchsorted(cumulative, quantile, side="left")), len(values) - 1)
    return float(values[order][index])


def region_rim(region: ndarray, edges: ndarray, at_scan_edge: ndarray) -> ndarray:
    """(N,) bool: vertices of ``region`` with a mesh neighbour outside it, or at the scan edge."""
    has_outside = np.zeros(len(region), dtype=bool)
    i, j = edges[:, 0], edges[:, 1]
    has_outside[i[region[i] & ~region[j]]] = True
    has_outside[j[region[j] & ~region[i]]] = True
    return region & (has_outside | at_scan_edge)


def edge_shares(region: ndarray, support_edge: ndarray, edges: ndarray, at_scan_edge: ndarray) -> tuple[float, float]:
    """(edge share, part of it at the scan edge) of a non-empty region of the support."""
    rim = region_rim(region, edges, at_scan_edge)
    n_rim = int(rim.sum())
    if n_rim == 0:
        raise ValueError(
            "The region has no rim vertex: it is empty or covers a closed surface entirely; "
            "its edge share is not defined.")
    on_edge = rim & support_edge
    return float(on_edge.sum() / n_rim), float((on_edge & at_scan_edge).sum() / n_rim)


def component_holding(mask: ndarray, vertex: int, edges: ndarray) -> ndarray:
    """(N,) bool: the connected part of ``mask`` on the mesh graph that holds ``vertex``."""
    if not mask[vertex]:
        raise ValueError(f"Vertex {vertex} is not in the mask whose part is asked for.")
    n = len(mask)
    inside = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    _, label = connected_components(
        coo_matrix((np.ones(len(inside), dtype=np.int8), (inside[:, 0], inside[:, 1])), shape=(n, n)),
        directed=False)
    return mask & (label == label[vertex])


def heaviest_component(mask: ndarray, weight: ndarray, edges: ndarray) -> ndarray:
    """(N,) bool: the connected part of ``mask`` on the mesh graph with the largest summed ``weight``.

    Ties go to the part holding the lowest vertex index. Raises on an empty mask.
    """
    if not mask.any():
        raise ValueError("The mask whose heaviest part is asked for is empty.")
    n = len(mask)
    inside = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    _, label = connected_components(
        coo_matrix((np.ones(len(inside), dtype=np.int8), (inside[:, 0], inside[:, 1])), shape=(n, n)),
        directed=False)
    totals = np.bincount(label[mask], weights=weight[mask], minlength=int(label.max()) + 1)
    present = np.zeros(len(totals), dtype=bool)
    present[label[mask]] = True
    best = int(np.argmax(np.where(present, totals, -np.inf)))
    return mask & (label == best)


def count_parts(mask: ndarray, edges: ndarray) -> int:
    """Number of connected parts of ``mask`` on the mesh graph (0 for an empty mask)."""
    if not mask.any():
        return 0
    n = len(mask)
    inside = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    _, label = connected_components(
        coo_matrix((np.ones(len(inside), dtype=np.int8), (inside[:, 0], inside[:, 1])), shape=(n, n)),
        directed=False)
    return int(len(np.unique(label[mask])))


def count_hotspots(
    values: ndarray,
    observed: ndarray,
    vertex_area_mm2: ndarray,
    edges: ndarray,
    *,
    background_hz: float,
    min_persistence_hz: float,
    min_basin_area_mm2: float,
) -> tuple[int, ndarray]:
    """Number of persistent local maxima of the map, and their vertex ids.

    The observed vertices are swept from the highest value down. A component of
    the growing superlevel set is born at a local maximum and dies when it
    merges with a component born higher; its persistence is its birth value
    minus the value at which it dies. The highest maximum of a connected part
    of the support never dies; its persistence is its height above
    ``background_hz``. A maximum counts when its persistence is at least
    ``min_persistence_hz`` and its basin, the connected part of
    ``{value >= maximum - min_persistence_hz}`` that holds it, covers at least
    ``min_basin_area_mm2``.
    """
    if not (np.isfinite(min_persistence_hz) and min_persistence_hz > 0):
        raise ValueError(f"min_persistence_hz must be finite and > 0, got {min_persistence_hz}.")
    n = len(values)
    inside = observed[edges[:, 0]] & observed[edges[:, 1]]
    kept = edges[inside]
    graph = coo_matrix(
        (np.ones(2 * len(kept), dtype=np.int8),
         (np.concatenate([kept[:, 0], kept[:, 1]]), np.concatenate([kept[:, 1], kept[:, 0]]))),
        shape=(n, n),
    ).tocsr()
    # Plain lists: the sweep below is a scalar loop, and list indexing is several times faster.
    indptr, indices = graph.indptr.tolist(), graph.indices.tolist()
    level_of = values.tolist()

    observed_ids = np.flatnonzero(observed)
    order = observed_ids[np.argsort(-values[observed_ids], kind="stable")].tolist()
    parent = [-1] * n                             # -1: not yet swept
    top = list(range(n))                          # root -> vertex of the component's maximum
    persistence: dict[int, float] = {}

    def find(v: int) -> int:
        root = v
        while parent[root] != root:
            root = parent[root]
        while parent[v] != root:
            parent[v], v = root, parent[v]
        return root

    for v in order:
        parent[v] = v
        level = level_of[v]
        for u in indices[indptr[v]:indptr[v + 1]]:
            if parent[u] < 0:
                continue
            root_u, root_v = find(u), find(v)
            if root_u == root_v:
                continue
            # The component born lower dies; ties go to the one swept first.
            if level_of[top[root_u]] >= level_of[top[root_v]]:
                older, younger = root_u, root_v
            else:
                older, younger = root_v, root_u
            died = level_of[top[younger]] - level
            if died > 0:
                persistence[top[younger]] = died
            parent[younger] = older
    for v in observed_ids.tolist():
        if parent[v] == v:
            persistence[top[v]] = level_of[top[v]] - background_hz

    hotspots = []
    for vertex, life in persistence.items():
        if life < min_persistence_hz:
            continue
        member = observed & (np.where(observed, values, -np.inf) >= values[vertex] - min_persistence_hz)
        sub = member[kept[:, 0]] & member[kept[:, 1]]
        sub_edges = kept[sub]
        _, label = connected_components(
            coo_matrix((np.ones(len(sub_edges), dtype=np.int8), (sub_edges[:, 0], sub_edges[:, 1])), shape=(n, n)),
            directed=False)
        basin = member & (label == label[vertex])
        if float(vertex_area_mm2[basin].sum()) >= min_basin_area_mm2:
            hotspots.append(vertex)
    return len(hotspots), np.asarray(sorted(hotspots), dtype=np.int64)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validated_inputs(values, observed, vertex_area_mm2, positions_mm, edges, scan_edge_distance_mm):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"values must be a non-empty 1-D array, got shape {values.shape}.")
    n = len(values)
    observed = np.asarray(observed)
    if observed.dtype != np.bool_ or observed.shape != (n,):
        raise ValueError(f"observed must be bool ({n},), got {observed.dtype} {observed.shape}.")
    if not observed.any():
        raise ValueError("The map has no observed vertex (empty support).")
    if not np.all(np.isfinite(values[observed])):
        raise ValueError(
            f"{int(np.sum(~np.isfinite(values[observed])))} observed vertex/vertices hold a non-finite value.")
    area = np.asarray(vertex_area_mm2, dtype=np.float64)
    if area.shape != (n,) or not np.all(np.isfinite(area)):
        raise ValueError(f"vertex_area_mm2 must be finite ({n},), got shape {area.shape}.")
    if np.any(area < 0):
        raise ValueError(f"{int(np.sum(area < 0))} vertex area(s) are negative.")
    if not area[observed].sum() > 0:
        raise ValueError("The observed vertices have zero total area.")
    positions = np.asarray(positions_mm, dtype=np.float64)
    if positions.shape != (n, 2) or not np.all(np.isfinite(positions)):
        raise ValueError(f"positions_mm must be finite ({n}, 2) chart coordinates, got shape {positions.shape}.")
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(f"edges must be integer (E, 2), got {edges.dtype} {edges.shape}.")
    if len(edges) and (edges.min() < 0 or edges.max() >= n):
        raise ValueError(f"edges index outside the {n} vertices.")
    if np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("edges contain a self-loop.")
    edge_distance = np.asarray(scan_edge_distance_mm, dtype=np.float64)
    if edge_distance.shape != (n,) or not np.all(np.isfinite(edge_distance)) or np.any(edge_distance < 0):
        raise ValueError(f"scan_edge_distance_mm must be finite, non-negative ({n},).")
    return values, observed, area, positions, edges.astype(np.int64), edge_distance


def _unit_axis(axis_direction) -> ndarray:
    axis = np.asarray(axis_direction, dtype=np.float64)
    if axis.shape != (2,) or not np.all(np.isfinite(axis)):
        raise ValueError(f"axis_direction must be 2 finite chart components, got {axis_direction!r}.")
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise ValueError("axis_direction has zero length.")
    return axis / norm


# ---------------------------------------------------------------------------
# The descriptors
# ---------------------------------------------------------------------------

def describe_map(
    values: ndarray,
    observed: ndarray,
    vertex_area_mm2: ndarray,
    positions_mm: ndarray,
    edges: ndarray,
    scan_edge_distance_mm: ndarray,
    axis_direction: Optional[ndarray],
    settings: DescriptorSettings,
) -> MapDescription:
    """All descriptors of one map, every island above a level counted (module docstring)."""
    return _describe(values, observed, vertex_area_mm2, positions_mm, edges, scan_edge_distance_mm,
                     axis_direction, settings, peak_component=False)


def describe_peak_region(
    values: ndarray,
    observed: ndarray,
    vertex_area_mm2: ndarray,
    positions_mm: ndarray,
    edges: ndarray,
    scan_edge_distance_mm: ndarray,
    axis_direction: Optional[ndarray],
    settings: DescriptorSettings,
) -> MapDescription:
    """Descriptors of the connected part of the map that holds its peak.

    Same arguments as :func:`describe_map`. Three records are added:
    ``n_satellites`` and ``satellite_area_mm2`` (the other parts above the
    floor) and ``centroid_snap_mm``; see "Regions in several parts" in the
    module docstring.
    """
    return _describe(values, observed, vertex_area_mm2, positions_mm, edges, scan_edge_distance_mm,
                     axis_direction, settings, peak_component=True)


def _describe(
    values: ndarray,
    observed: ndarray,
    vertex_area_mm2: ndarray,
    positions_mm: ndarray,
    edges: ndarray,
    scan_edge_distance_mm: ndarray,
    axis_direction: Optional[ndarray],
    settings: DescriptorSettings,
    *,
    peak_component: bool,
) -> MapDescription:
    """The descriptors of one map (module docstring for the formulas).

    Parameters
    ----------
    values : (N,) map value per vertex, Hz. Read at observed vertices only.
    observed : (N,) bool, the support.
    vertex_area_mm2 : (N,) skin area carried by each vertex.
    positions_mm : (N, 2) chart coordinates in mm (an isometric or near-isometric
        flattening). Used by the centroid and the second moments only.
    edges : (E, 2) undirected mesh edges, each once.
    scan_edge_distance_mm : (N,) distance of each vertex to the scan edge.
    axis_direction : 2 chart components of the axis ``sigma_along`` refers to,
        or ``None`` (the two along/across widths are then undefined).
    """
    values, observed, area, positions, edges, edge_distance = _validated_inputs(
        values, observed, vertex_area_mm2, positions_mm, edges, scan_edge_distance_mm)
    axis = None if axis_direction is None else _unit_axis(axis_direction)
    s = settings

    at_scan_edge = edge_distance <= s.scan_edge_contact_mm
    support_edge = region_rim(observed, edges, at_scan_edge)
    masked = np.where(observed, values, -np.inf)
    peak_vertex = int(np.argmax(masked))
    peak = float(values[peak_vertex])
    peak_quantile_value = area_weighted_quantile(values[observed], area[observed], s.peak_quantile)
    if s.background_rule == "fixed":
        background = float(s.background_value_hz)
    else:
        background = area_weighted_quantile(values[observed], area[observed], s.background_quantile)
    contrast = peak - background
    support_area = float(area[observed].sum())

    records: list[Descriptor] = []

    def defined(name, value, unit, kind, reason, share=None, share_scan=None):
        records.append(Descriptor(name, float(value), unit, kind, reason, share, share_scan))

    def undefined(name, unit, reason):
        records.append(Descriptor(name, None, unit, CensorKind.UNDEFINED, reason, None, None))

    peak_on_edge = bool(support_edge[peak_vertex])
    defined("peak_hz", peak, "Hz",
            CensorKind.RIGHT if peak_on_edge else CensorKind.NONE,
            Reason.PEAK_ON_SUPPORT_EDGE if peak_on_edge else Reason.VALID,
            1.0 if peak_on_edge else 0.0,
            1.0 if peak_on_edge and at_scan_edge[peak_vertex] else 0.0)
    defined("background_hz", background, "Hz", CensorKind.NONE, Reason.VALID)
    defined("support_area_mm2", support_area, "mm2", CensorKind.NONE, Reason.VALID)

    level_names = [area_name(f) for f in s.level_fractions]
    weighted = (
        ("area_eff", "mm2"), ("integrated_hz_mm2", "Hz mm2"), ("centroid_x_mm", "mm"), ("centroid_y_mm", "mm"),
        ("sigma_major", "mm"), ("sigma_minor", "mm"), ("elongation", "-"), ("orientation_deg", "deg"),
        ("sigma_along", "mm"), ("sigma_across", "mm"), ("n_hotspots", "count"),
        ("centroid_hotspot_mm", "mm"), ("centroid_hotspot_rel", "-"),
        ("floor_area_fraction", "-"), ("frac_area_in_scan_edge_band", "-"),
    )
    if peak_component:
        weighted += (("n_satellites", "count"), ("satellite_area_mm2", "mm2"), ("centroid_snap_mm", "mm"),
                     ("larger_mass_component_elsewhere", "count"), ("peak_quantile_hz", "Hz"))
    if not contrast > 0:
        # A flat map (or a background at or above the peak) has no level and no excess.
        for name in level_names:
            undefined(name, "mm2", Reason.NO_CONTRAST)
        for name, unit in weighted:
            undefined(name, unit, Reason.NO_CONTRAST)
        return MapDescription(tuple(records), peak_vertex, peak, background, {}, {}, None, None, None, None)

    floor_level = background + s.floor_fraction * contrast
    excess = np.where(observed, np.maximum(masked - floor_level, 0.0), 0.0)
    above_floor = excess > 0                      # holds the vertex of the maximum, at or above the peak
    every_island = above_floor
    larger_mass_elsewhere = False
    if peak_component:
        above_floor = component_holding(every_island, peak_vertex, edges)
        heaviest = heaviest_component(every_island, area * excess, edges)
        larger_mass_elsewhere = not bool(heaviest[peak_vertex])
        excess = np.where(above_floor, excess, 0.0)
    satellites = every_island & ~above_floor
    weight = area * excess
    total = float(weight.sum())
    if not total > 0:
        raise ValueError("The vertices above the floor carry zero area; the map cannot be described.")
    floor_area = float(area[above_floor].sum())
    # Whether a background is left in the support is a property of the whole map, satellites included.
    floor_area_fraction = float(area[every_island].sum()) / support_area
    floor_share, floor_share_scan = edge_shares(above_floor, support_edge, edges, at_scan_edge)
    in_band_fraction = float(area[above_floor & (edge_distance < s.scan_edge_band_mm)].sum() / floor_area)
    scan_truncated = bool(
        in_band_fraction > s.scan_truncated_area_fraction or floor_share_scan >= s.censor_edge_share)
    no_background = bool(floor_area_fraction > s.max_floor_area_fraction)
    # The peak counts as on the edge of the support when it lies within ``peak_edge_margin_mm`` of an
    # edge vertex (chart distance): a smoothed maximum sits up to about one kernel SD inside the edge
    # of a field whose true top is beyond it.
    region_peak_on_edge = bool(support_edge[peak_vertex])
    if not region_peak_on_edge and s.peak_edge_margin_mm > 0 and support_edge.any():
        to_edge = np.linalg.norm(positions[support_edge] - positions[peak_vertex], axis=1)
        region_peak_on_edge = bool(to_edge.min() <= s.peak_edge_margin_mm)

    def censoring(share: float, *, size: bool, width: bool = False) -> tuple[CensorKind, Reason]:
        """Kind and reason of a descriptor whose region has edge share ``share``.

        ``size``: the descriptor grows with the region (truncation gives a lower
        bound). ``width``: a second-moment width, a size under a coverage edge
        but a shape under scan truncation (the scan edge of a digit runs along
        the digit).
        """
        if region_peak_on_edge:
            # The true peak may lie beyond the edge: the contrast is then underestimated and every
            # level drawn too low, so an area or a width read at a fraction of it can be too LARGE
            # as well as too small. Nothing relative to the contrast is a bound.
            return CensorKind.INDETERMINATE, Reason.PEAK_ON_SUPPORT_EDGE
        if no_background:
            return CensorKind.INDETERMINATE, Reason.NO_BACKGROUND_IN_SUPPORT
        if scan_truncated:
            return (CensorKind.RIGHT if size and not width else CensorKind.INDETERMINATE), Reason.SCAN_TRUNCATED
        if share >= s.censor_edge_share:
            return (CensorKind.RIGHT if size else CensorKind.INDETERMINATE), Reason.REGION_ON_SUPPORT_EDGE
        return CensorKind.NONE, Reason.VALID

    level_hz: dict[float, float] = {}
    level_masks: dict[float, ndarray] = {}
    for fraction, name in zip(s.level_fractions, level_names):
        level = background + fraction * contrast
        region = observed & (masked >= level)
        if peak_component:
            region = component_holding(region, peak_vertex, edges)
        share, share_scan = edge_shares(region, support_edge, edges, at_scan_edge)
        kind, reason = censoring(share, size=True)
        defined(name, area[region].sum(), "mm2", kind, reason, share, share_scan)
        level_hz[fraction], level_masks[fraction] = level, region

    size_kind, size_reason = censoring(floor_share, size=True)
    width_kind, width_reason = censoring(floor_share, size=True, width=True)
    shape_kind, shape_reason = censoring(floor_share, size=False)
    shares = (floor_share, floor_share_scan)

    area_eff = total ** 2 / float((area * excess ** 2).sum())
    defined("area_eff", area_eff, "mm2", size_kind, size_reason, *shares)
    defined("integrated_hz_mm2", total, "Hz mm2", size_kind, size_reason, *shares)

    q = weight / total
    centroid = q @ positions
    centred = positions - centroid
    covariance = (centred * q[:, None]).T @ centred
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)        # ascending
    l2, l1 = max(float(eigenvalues[0]), 0.0), max(float(eigenvalues[1]), 0.0)
    defined("centroid_x_mm", centroid[0], "mm", shape_kind, shape_reason, *shares)
    defined("centroid_y_mm", centroid[1], "mm", shape_kind, shape_reason, *shares)
    defined("sigma_major", np.sqrt(l1), "mm", width_kind, width_reason, *shares)
    defined("sigma_minor", np.sqrt(l2), "mm", width_kind, width_reason, *shares)
    if not l2 > _ZERO_WIDTH_RATIO * l1:
        # One vertex or collinear vertices above the floor: no second axis to compare with.
        undefined("elongation", "-", Reason.ZERO_WIDTH)
        undefined("orientation_deg", "deg", Reason.ZERO_WIDTH)
    else:
        elongation = float(np.sqrt(l1 / l2))
        defined("elongation", elongation, "-", shape_kind, shape_reason, *shares)
        if elongation < s.orientation_min_elongation:
            undefined("orientation_deg", "deg", Reason.ELONGATION_BELOW_ORIENTATION_MINIMUM)
        else:
            major = eigenvectors[:, 1]
            angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)
            defined("orientation_deg", 0.0 if angle >= 180.0 else angle, "deg", shape_kind, shape_reason, *shares)
    if axis is None:
        undefined("sigma_along", "mm", Reason.AXIS_NOT_SUPPLIED)
        undefined("sigma_across", "mm", Reason.AXIS_NOT_SUPPLIED)
    else:
        across = np.array([-axis[1], axis[0]])
        defined("sigma_along", np.sqrt(max(float(axis @ covariance @ axis), 0.0)), "mm",
                width_kind, width_reason, *shares)
        defined("sigma_across", np.sqrt(max(float(across @ covariance @ across), 0.0)), "mm",
                width_kind, width_reason, *shares)

    n_hotspots, hotspot_vertices = count_hotspots(
        values, observed, area, edges, background_hz=background,
        min_persistence_hz=s.hotspot_persistence_fraction * contrast,
        min_basin_area_mm2=s.hotspot_min_basin_area_mm2)
    if peak_component:
        n_hotspots = int(above_floor[hotspot_vertices].sum())
    defined("n_hotspots", n_hotspots, "count", shape_kind, shape_reason, *shares)
    offset = float(np.linalg.norm(centroid - positions[peak_vertex]))
    defined("centroid_hotspot_mm", offset, "mm", shape_kind, shape_reason, *shares)
    defined("centroid_hotspot_rel", offset / np.sqrt(area_eff / np.pi), "-", shape_kind, shape_reason, *shares)
    defined("floor_area_fraction", floor_area_fraction, "-", CensorKind.NONE, Reason.VALID)
    defined("frac_area_in_scan_edge_band", in_band_fraction, "-", CensorKind.NONE, Reason.VALID)

    if not peak_component:
        return MapDescription(
            tuple(records), peak_vertex, peak, background, level_hz, level_masks, above_floor, scan_truncated,
            None, None)
    defined("n_satellites", count_parts(satellites, edges), "count", CensorKind.NONE, Reason.VALID)
    defined("satellite_area_mm2", area[satellites].sum(), "mm2", CensorKind.NONE, Reason.VALID)
    region_ids = np.flatnonzero(above_floor)
    snap = np.linalg.norm(positions[region_ids] - centroid, axis=1)
    nearest = int(np.argmin(snap))
    defined("centroid_snap_mm", snap[nearest], "mm", shape_kind, shape_reason, *shares)
    # Same order as the undefined records of a map without contrast: two descriptions must pair up.
    defined("larger_mass_component_elsewhere", float(larger_mass_elsewhere), "count", CensorKind.NONE, Reason.VALID)
    defined("peak_quantile_hz", peak_quantile_value, "Hz", CensorKind.NONE, Reason.VALID)
    return MapDescription(
        tuple(records), peak_vertex, peak, background, level_hz, level_masks, above_floor, scan_truncated,
        satellites, int(region_ids[nearest]))
