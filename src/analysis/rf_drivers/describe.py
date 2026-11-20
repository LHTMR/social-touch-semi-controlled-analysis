"""The descriptive layer: cells of touches, their maps, and the descriptor table.

A **cell** is the set of touches of one session delivered with one contactor
and belonging to one touch subset. Contactors are never pooled: a map made
with the whole hand is larger than one made with a fingertip for mechanical
reasons. Subsets, by family:

=================  =============================================================
``gesture``        ``all`` (taps and strokes), ``tap``, ``stroke``
``direction``      ``stroke_proximal``, ``stroke_distal``
``speed``          ``stroke_speed_<v>``: strokes of one instructed speed (cm/s)
``direction_speed````stroke_<direction>_speed_<v>``
=================  =============================================================

Direction is the upstream label of the touch table (``gesture_type``); strokes
labelled ``stroke_unknown`` are in ``stroke`` and ``all`` only. "Speed" is the
instructed level, which inside a block is also the time since the block
started (speeds ascend within every block): a difference between two speed
cells is an association with the level, never an effect of speed.

A cell is described when it holds at least ``cell_min_touches`` touches from
``cell_min_trials`` trials; otherwise it is listed with its counts and a
status, and nothing is computed for it. For a described cell, the neural map
and the contact-exposure map of the same touches are built with the same
support and smoothing (:mod:`analysis.rf_drivers.maps`) and every descriptor is
reported for both, with their difference (:func:`~analysis.rf_drivers.maps.pair_rows`).

Uncertainty comes from resampling whole blocks, because touches and trials of
one block are not exchangeable (speed ascends within blocks, the contactor is
fixed per block). With at least ``bootstrap_min_blocks`` blocks: a percentile
interval over ``n_bootstrap`` resamples of the cell's blocks with replacement;
with at least ``leave_one_out_min_blocks``: the range over the maps that leave
one block out, which is not a confidence interval; with fewer: nothing. The
support is rebuilt inside every replicate (its area is one of the descriptors,
so it gets its own interval). The touch floor of a replicate counts distinct
touches: a block drawn twice does not help a vertex reach it. A replicate in
which a descriptor does not exist is counted in ``interval_n_undefined``; one
in which it is censored is counted in ``interval_share_censored``; neither
enters the interval.

This is description. No p-value, no permutation and no pooled statistic is
produced here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.pipeline.shared_constants import TOUCH_ID_COLS
from analysis.rf_drivers.config import DescriptiveMapConfig
from analysis.rf_drivers.curvature import boundary_distance_mm
from analysis.rf_drivers.descriptors import DescriptorSettings, MapDescription
from analysis.rf_drivers.io.mesh import SessionMesh
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps
from analysis.rf_drivers.io.touch_table import INSTRUCTED_SPEEDS_CM_S
from analysis.rf_drivers.maps import (
    DescriptiveMap, MapSettings, MapStatus, MeshGeometry, StrokeAxis, contact_exposure_values,
    describe_descriptive_map, descriptive_map, pair_rows, stroke_axis,
)

logger = logging.getLogger(__name__)

GESTURE_SUBSETS: tuple[str, ...] = ("all", "tap", "stroke")
DIRECTIONS: tuple[str, ...] = ("proximal", "distal")
PRIMARY_VARIANT = "primary"
#: The statistic of the settled estimator, ``sum(w x IFF) / pressed-in frames``.
SETTLED_STATISTIC = "W"

INTERVAL_BOOTSTRAP = "block_bootstrap_percentile"
INTERVAL_LEAVE_ONE_OUT = "leave_one_block_out_range"
INTERVAL_NONE = "none_too_few_blocks"
INTERVAL_NOT_REQUESTED = "not_computed_for_this_family"
INTERVAL_STATUS_OK = "ok_conditional_on_uncensored_replicates"
INTERVAL_TOO_FEW_DEFINED = "too_few_uncensored_replicates"
_INTERVAL_FIELDS: tuple[str, ...] = ("neural_value", "contact_value", "difference", "log_ratio")


class CellStatus(str, Enum):
    """Whether a cell is described."""

    OK = "ok"
    TOO_FEW_TOUCHES = "too_few_touches"
    TOO_FEW_TRIALS = "too_few_trials"
    EMPTY_SUPPORT = "no_vertex_reaches_the_touch_floor"


@dataclass(frozen=True)
class Cell:
    """The touches of one contactor and one subset, as rows of the per-touch file."""

    contactor: str
    subset: str
    family: str
    touch_rows: ndarray              # (n,) rows of ``SingleTouchMaps``
    block_of_touch: ndarray          # (n,) block_order_id
    n_trials: int

    @property
    def n_touches(self) -> int:
        return len(self.touch_rows)

    @property
    def blocks(self) -> ndarray:
        return np.unique(self.block_of_touch)


@dataclass(frozen=True)
class Variant:
    """One way of building the maps: the primary settings or one sensitivity change."""

    name: str
    settings: MapSettings


@dataclass(frozen=True)
class CellMaps:
    """The two maps of a cell under one variant, and their descriptions (``None`` without a support)."""

    neural: DescriptiveMap
    contact: DescriptiveMap
    neural_description: Optional[MapDescription]
    contact_description: Optional[MapDescription]


def speed_label(speed_cm_s: float) -> str:
    return f"{speed_cm_s:g}"


def mesh_geometry(mesh: SessionMesh) -> MeshGeometry:
    """The geometry the maps need, from a loaded session mesh."""
    surface = mesh.surface
    return MeshGeometry(
        session_id=mesh.session_id, points_mm=surface.points, chart_mm=mesh.chart().positions_mm,
        vertex_area_mm2=surface.vertex_area, edges=surface.edges,
        scan_edge_distance_mm=boundary_distance_mm(surface, surface.points), clean_to_raw=mesh.clean_to_raw,
        clean_to_raw_distance_mm=mesh.clean_to_raw_distance_mm, n_raw_vertices=mesh.n_raw_vertices)


def variants(config: DescriptiveMapConfig) -> tuple[Variant, ...]:
    """The primary variant first, then one variant per sensitivity value."""
    def settings(fraction: float, sigma: float) -> MapSettings:
        return MapSettings(support_min_touches=config.support_min_touches, support_min_touch_fraction=fraction,
                           smoothing_sigma_mm=sigma, smoothing_truncate=config.smoothing_truncate,
                           max_clean_to_raw_mm=config.max_clean_to_raw_mm)

    out = [Variant(PRIMARY_VARIANT, settings(config.support_min_touch_fraction, config.smoothing_sigma_mm))]
    out += [Variant(f"smoothing_{sigma:g}mm", settings(config.support_min_touch_fraction, sigma))
            for sigma in config.smoothing_sigma_sensitivity_mm]
    out += [Variant(floor_variant_name(config.support_min_touches, fraction),
                    settings(fraction, config.smoothing_sigma_mm))
            for fraction in config.support_min_touch_fraction_sensitivity]
    return tuple(out)


def floor_variant_name(min_touches: int, fraction: float) -> str:
    """``floor_fixed_5`` for the fixed number alone, ``floor_10pct`` for a fraction of the touches."""
    return f"floor_fixed_{min_touches}" if fraction == 0 else f"floor_{100 * fraction:g}pct"


def region_exposure_columns(result: "CellMaps", margin_touches: int) -> dict:
    """How well the two RF regions are sampled: median distinct touches per vertex against the floor.

    ``<side>_region_near_floor`` is true when that median is within
    ``margin_touches`` of the floor: the region then sits on the least-sampled
    skin of the map, where a single touch moves the values. ``None`` for a map
    without a region (no contrast).
    """
    columns = {"floor_touches": result.neural.floor_touches}
    for side, description in (("neural", result.neural_description), ("contact", result.contact_description)):
        median = near = None
        if description is not None and description.above_floor_mask is not None:
            median = float(np.median(result.neural.distinct_exposure[description.above_floor_mask]))
            near = bool(median <= result.neural.floor_touches + margin_touches)
        columns[f"{side}_region_median_touches"] = median
        columns[f"{side}_region_near_floor"] = near
    return columns


def touch_rows_of_table(touch_table: pd.DataFrame, maps: SingleTouchMaps) -> ndarray:
    """Row of the per-touch file for every row of the touch table; raises unless the keys match one to one."""
    keys = list(TOUCH_ID_COLS)
    row_of_key = {tuple(key): row for row, key in enumerate(maps.touch_keys.tolist())}
    table_keys = [tuple(key) for key in touch_table[keys].to_numpy().tolist()]
    if len(set(table_keys)) != len(table_keys):
        raise ValueError(f"{maps.session_id}: the touch table lists a touch twice.")
    if set(table_keys) != set(row_of_key):
        raise ValueError(
            f"{maps.session_id}: the touch table and the per-touch file do not hold the same touches "
            f"({len(set(table_keys) - set(row_of_key))} only in the table, "
            f"{len(set(row_of_key) - set(table_keys))} only in the file).")
    return np.array([row_of_key[key] for key in table_keys], dtype=np.int64)


def build_cells(touch_table: pd.DataFrame, maps: SingleTouchMaps, families: tuple[str, ...]) -> list[Cell]:
    """Every cell of a session for the given families, in a fixed order, empty cells left out."""
    rows = touch_rows_of_table(touch_table, maps)
    table = touch_table.reset_index(drop=True)
    gesture = table["gesture"].to_numpy()
    kind = table["gesture_type"].to_numpy()
    speed = table["speed_instructed_cm_s"].to_numpy()
    contactor = table["contactor_instructed"].to_numpy()
    block = table["block_order_id"].to_numpy()
    trial = table["trial_id"].to_numpy()

    selections: list[tuple[str, str, ndarray]] = []
    if "gesture" in families:
        selections.append(("gesture", "all", np.ones(len(table), dtype=bool)))
        selections += [("gesture", name, gesture == name) for name in ("tap", "stroke")]
    if "direction" in families:
        selections += [("direction", f"stroke_{d}", kind == f"stroke_{d}") for d in DIRECTIONS]
    if "speed" in families:
        selections += [("speed", f"stroke_speed_{speed_label(v)}", (gesture == "stroke") & (speed == v))
                       for v in INSTRUCTED_SPEEDS_CM_S]
    if "direction_speed" in families:
        selections += [("direction_speed", f"stroke_{d}_speed_{speed_label(v)}",
                        (kind == f"stroke_{d}") & (speed == v))
                       for d in DIRECTIONS for v in INSTRUCTED_SPEEDS_CM_S]

    cells = []
    for name in sorted(set(contactor.tolist())):
        for family, subset, mask in selections:
            mask = mask & (contactor == name)
            if not mask.any():
                continue
            n_trials = len({(b, t) for b, t in zip(block[mask].tolist(), trial[mask].tolist())})
            cells.append(Cell(contactor=name, subset=subset, family=family, touch_rows=rows[mask],
                              block_of_touch=block[mask], n_trials=n_trials))
    return cells


def cell_status(cell: Cell, config: DescriptiveMapConfig) -> CellStatus:
    """Status from the counts alone (the support is only known once the map is built)."""
    if cell.n_touches < config.cell_min_touches:
        return CellStatus.TOO_FEW_TOUCHES
    if cell.n_trials < config.cell_min_trials:
        return CellStatus.TOO_FEW_TRIALS
    return CellStatus.OK


def session_stroke_axis(touch_table: pd.DataFrame, maps: SingleTouchMaps, geometry: MeshGeometry) -> StrokeAxis:
    """One stroke axis per session, from every stroke that left a footprint.

    One axis for all contactors and subsets, so that ``sigma_along`` and
    ``sigma_across`` of a tap map and of a stroke map refer to the same
    directions on the skin.
    """
    rows = touch_rows_of_table(touch_table, maps)
    strokes = rows[(touch_table["gesture"] == "stroke").to_numpy()]
    strokes = strokes[maps.footprint_sizes[strokes] > 0]
    if len(strokes) == 0:
        raise ValueError(f"{maps.session_id}: no stroke with a footprint; the stroke axis is undefined.")
    return stroke_axis(maps, geometry, strokes)


def cell_maps(
    maps: SingleTouchMaps,
    neural_values: ndarray,
    contact_values: ndarray,
    touch_rows: ndarray,
    geometry: MeshGeometry,
    axis_chart: Optional[ndarray],
    map_settings: MapSettings,
    descriptor_settings: DescriptorSettings,
) -> CellMaps:
    """The neural and the contact-exposure map of a set of touches, described."""
    neural = descriptive_map(maps, neural_values, touch_rows, geometry, map_settings)
    contact = descriptive_map(maps, contact_values, touch_rows, geometry, map_settings)
    if not np.array_equal(neural.support, contact.support):
        raise AssertionError("The neural and the contact-exposure map do not share their support.")
    if neural.status is not MapStatus.OK:
        return CellMaps(neural, contact, None, None)
    return CellMaps(
        neural, contact,
        describe_descriptive_map(neural, geometry, axis_chart, descriptor_settings),
        describe_descriptive_map(contact, geometry, axis_chart, descriptor_settings))


#: Which censoring kind of a pair row decides whether a replicate's field is a plain value.
_KIND_OF_FIELD: dict[str, str] = {
    "neural_value": "neural_censor_kind", "contact_value": "contact_censor_kind",
    "difference": "difference_kind", "log_ratio": "difference_kind",
}


def _pair_rows_by_descriptor(result: CellMaps) -> dict[str, dict]:
    return {row["descriptor"]: row for row in pair_rows(result.neural_description, result.contact_description)}


def block_interval(
    maps: SingleTouchMaps,
    neural_values: ndarray,
    contact_values: ndarray,
    cell: Cell,
    geometry: MeshGeometry,
    axis_chart: Optional[ndarray],
    map_settings: MapSettings,
    descriptor_settings: DescriptorSettings,
    config: DescriptiveMapConfig,
    rng: np.random.Generator,
) -> tuple[str, int, dict[str, dict[str, Optional[float]]]]:
    """Block-resampling spread of every descriptor of a cell.

    Returns ``(interval kind, number of replicates, {descriptor: columns})``
    where the columns are ``<field>_low``, ``<field>_high`` and
    ``<field>_n_defined`` for the four fields ``neural_value``,
    ``contact_value``, ``difference`` and ``log_ratio``, plus
    ``interval_n_undefined`` (replicates without the neural value) and
    ``interval_share_censored`` (share of the valued replicates whose neural
    value is censored). Only replicates in which the field is a plain value
    (censor kind ``none``) enter the bounds, and ``<field>_n_defined`` counts
    them. A bootstrap interval needs ``interval_min_defined_replicates`` of
    them and a leave-one-out range every replicate and the estimate from all
    blocks; otherwise the bounds are ``None`` and ``<field>_interval_status``
    says so. An interval that exists is conditional on the replicates whose
    value is uncensored.
    """
    blocks = cell.blocks
    n_blocks = len(blocks)
    rows_of_block = {int(b): cell.touch_rows[cell.block_of_touch == b] for b in blocks}
    if n_blocks >= config.bootstrap_min_blocks:
        kind = INTERVAL_BOOTSTRAP
        draws = [rng.choice(blocks, size=n_blocks, replace=True) for _ in range(config.n_bootstrap)]
    elif n_blocks >= config.leave_one_out_min_blocks:
        kind = INTERVAL_LEAVE_ONE_OUT
        draws = [np.delete(blocks, k) for k in range(n_blocks)]
    else:
        return INTERVAL_NONE, 0, {}

    def replicate(touch_rows: ndarray) -> Optional[dict[str, dict]]:
        result = cell_maps(maps, neural_values, contact_values, touch_rows, geometry, axis_chart,
                           map_settings, descriptor_settings)
        return None if result.neural_description is None else _pair_rows_by_descriptor(result)

    replicates = [replicate(np.concatenate([rows_of_block[int(b)] for b in draw])) for draw in draws]
    names = list(next(rows for rows in replicates if rows is not None)) if any(
        rows is not None for rows in replicates) else []
    # A leave-one-out range is a range around the estimate: the estimate from every block belongs to it.
    point = replicate(cell.touch_rows) if kind == INTERVAL_LEAVE_ONE_OUT else None
    tail = 0.5 * (1.0 - config.interval_level)
    out: dict[str, dict[str, Optional[float]]] = {}
    for name in names:
        columns: dict[str, Optional[float]] = {}
        n_undefined = n_censored = n_valued = 0
        for rows in replicates:
            value = None if rows is None else rows[name]["neural_value"]
            if value is None:
                n_undefined += 1
            else:
                n_valued += 1
                n_censored += int(rows[name]["neural_censor_kind"] != "none")
        columns["interval_n_undefined"] = n_undefined
        columns["interval_share_censored"] = (n_censored / n_valued) if n_valued else None
        for field in _INTERVAL_FIELDS:
            # Only plain values enter a percentile: a censored replicate is a bound or an unknown, not a draw.
            sources = replicates + ([point] if point is not None else [])
            values = [float(rows[name][field]) for rows in sources
                      if rows is not None and rows[name][field] is not None
                      and rows[name][_KIND_OF_FIELD[field]] == "none"]
            columns[f"{field}_n_defined"] = len(values)
            needed = config.interval_min_defined_replicates if kind == INTERVAL_BOOTSTRAP else len(sources)
            low = high = None
            if len(values) < max(needed, 2):
                # Too few plain replicates: what is left is a selected subset, not a spread of the estimate.
                columns[f"{field}_interval_status"] = INTERVAL_TOO_FEW_DEFINED
            else:
                columns[f"{field}_interval_status"] = INTERVAL_STATUS_OK
                if kind == INTERVAL_BOOTSTRAP:
                    low, high = (float(q) for q in np.quantile(values, [tail, 1.0 - tail]))
                else:
                    low, high = float(min(values)), float(max(values))
            columns[f"{field}_low"], columns[f"{field}_high"] = low, high
        out[name] = columns
    return kind, len(draws), out


def _empty_interval_columns() -> dict[str, None]:
    return {"interval_n_undefined": None, "interval_share_censored": None,
            **{f"{field}_{suffix}": None for field in _INTERVAL_FIELDS
               for suffix in ("low", "high", "n_defined", "interval_status")}}


def describe_session(
    session_id: str,
    maps: SingleTouchMaps,
    touch_table: pd.DataFrame,
    geometry: MeshGeometry,
    config: DescriptiveMapConfig,
    descriptor_settings: DescriptorSettings,
    *,
    statistics: dict[str, ndarray],
    with_intervals: bool,
) -> tuple[list[dict], list[dict], dict[str, ndarray]]:
    """Cells, descriptor rows and primary maps of one session.

    ``statistics`` maps a statistic code to its per-entry values (aligned with
    the entries of *maps*); every statistic is mapped on the same touches with
    the same support and smoothing and described beside the one
    contact-exposure map. Returns ``(cell rows, descriptor rows, arrays)``;
    the arrays hold, for each described cell under the primary variant, the
    smoothed maps, the support, the exposure and the region masks, keyed
    ``<contactor>|<subset>|<name>``.
    """
    if maps.session_id != session_id or geometry.session_id != session_id:
        raise ValueError(f"Inputs of {session_id} belong to {maps.session_id} / {geometry.session_id}.")
    if len(statistics) == 0:
        raise ValueError("At least one statistic is needed.")
    for code, values in statistics.items():
        if np.asarray(values).shape != maps.values.shape:
            raise ValueError(f"{session_id}: statistic {code!r} is not aligned with the per-touch entries.")
    contact_values = contact_exposure_values(maps)
    axis = session_stroke_axis(touch_table, maps, geometry)
    all_variants = variants(config)
    rng = np.random.default_rng(config.seed)

    cell_rows, descriptor_rows = [], []
    arrays: dict[str, ndarray] = {}
    for cell in build_cells(touch_table, maps, config.cell_families):
        status = cell_status(cell, config)
        key = {"session_id": session_id, "contactor": cell.contactor, "subset": cell.subset, "family": cell.family}
        counts = {"n_touches": cell.n_touches, "n_trials": cell.n_trials, "n_blocks": len(cell.blocks)}
        cell_row = {**key, **counts, "cell_status": status.value,
                    "stroke_axis_x": float(axis.axis_chart[0]), "stroke_axis_y": float(axis.axis_chart[1]),
                    "stroke_axis_coherence": axis.coherence, "stroke_axis_n_strokes": axis.n_strokes,
                    "n_touches_with_footprint": None, "floor_touches": None, "support_n_vertices": None,
                    "support_area_mm2": None,
                    "support_median_touches": None, "n_far_vertices_left_out": None,
                    "interval_kind": None, "interval_n_replicates": None}
        if status is not CellStatus.OK:
            cell_rows.append(cell_row)
            continue
        cell_variants = all_variants if cell.family in config.sensitivity_families else all_variants[:1]
        for variant in cell_variants:
            for code, neural_values in statistics.items():
                result = cell_maps(maps, neural_values, contact_values, cell.touch_rows, geometry,
                                   axis.axis_chart, variant.settings, descriptor_settings)
                primary = variant.name == PRIMARY_VARIANT and code == next(iter(statistics))
                if primary:
                    support = result.neural.support
                    cell_row.update({
                        "n_touches_with_footprint": result.neural.n_touches_with_footprint,
                        "support_n_vertices": int(support.sum()),
                        "support_area_mm2": float(geometry.vertex_area_mm2[support].sum()),
                        "support_median_touches": (
                            float(np.median(result.neural.distinct_exposure[support])) if support.any()
                            else None),
                        "floor_touches": result.neural.floor_touches,
                        "n_far_vertices_left_out": result.neural.n_far_vertices_left_out,
                    })
                if result.neural_description is None:
                    if primary:
                        cell_row["cell_status"] = CellStatus.EMPTY_SUPPORT.value
                    continue
                if variant.name == PRIMARY_VARIANT and not primary:
                    # The other statistics on the same support: map and region, for the comparison figures.
                    arrays[f"{cell.contactor}|{cell.subset}|neural_{code}"] = result.neural.smoothed
                    if result.neural_description.above_floor_mask is not None:
                        arrays[f"{cell.contactor}|{cell.subset}|neural_{code}_region"] = (
                            result.neural_description.above_floor_mask)
                interval_kind, n_replicates, intervals = INTERVAL_NOT_REQUESTED, 0, {}
                if primary and with_intervals and cell.family in config.interval_families:
                    interval_kind, n_replicates, intervals = block_interval(
                        maps, neural_values, contact_values, cell, geometry, axis.axis_chart, variant.settings,
                        descriptor_settings, config, rng)
                if primary:
                    cell_row.update({"interval_kind": interval_kind, "interval_n_replicates": n_replicates})
                    prefix = f"{cell.contactor}|{cell.subset}|"
                    arrays.update({
                        prefix + "neural": result.neural.smoothed, prefix + "contact": result.contact.smoothed,
                        prefix + "support": result.neural.support, prefix + "exposure": result.neural.exposure,
                    })
                    # A map without contrast has a peak but no region; its arrays are then absent.
                    for side, description in (("neural", result.neural_description),
                                              ("contact", result.contact_description)):
                        arrays[prefix + f"{side}_peak_vertex"] = np.int64(description.peak_vertex)
                        if description.above_floor_mask is not None:
                            arrays[prefix + f"{side}_region"] = description.above_floor_mask
                            arrays[prefix + f"{side}_satellites"] = description.satellite_mask
                            arrays[prefix + f"{side}_centroid_vertex"] = np.int64(description.centroid_vertex)
                exposure_columns = region_exposure_columns(result, config.near_floor_margin_touches)

                def interval_columns(name: str, _kind=interval_kind, _intervals=intervals,
                                     _n=n_replicates) -> dict:
                    if _kind not in (INTERVAL_BOOTSTRAP, INTERVAL_LEAVE_ONE_OUT):
                        return _empty_interval_columns()
                    if name not in _intervals:
                        # No replicate held a map: every replicate is undefined, and that is said.
                        if _intervals:
                            raise AssertionError(f"Descriptor {name!r} is absent from the replicates of a cell.")
                        return {**_empty_interval_columns(), "interval_n_undefined": _n}
                    return _intervals[name]

                for row in pair_rows(result.neural_description, result.contact_description):
                    descriptor_rows.append({
                        **key, **counts, "variant": variant.name, "statistic": code,
                        "support_min_touches": variant.settings.support_min_touches,
                        "support_min_touch_fraction": variant.settings.support_min_touch_fraction,
                        **exposure_columns,
                        "smoothing_sigma_mm": variant.settings.smoothing_sigma_mm, **row,
                        "interval_kind": interval_kind, "interval_n_replicates": n_replicates,
                        **interval_columns(row["descriptor"]),
                    })
        cell_rows.append(cell_row)
        logger.info("[RF drivers] %s: cell %s / %s described (%d touches, %d blocks).",
                    session_id, cell.contactor, cell.subset, cell.n_touches, len(cell.blocks))
    return cell_rows, descriptor_rows, arrays
