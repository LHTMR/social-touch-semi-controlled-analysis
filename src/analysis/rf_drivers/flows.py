"""Runs over the configured sessions that write tables to the output folder.

* :func:`run_location_predictors`: the location / curvature predictor table,
  one row per session and RF-region fraction, and the per-radius fits.
* :func:`run_map_descriptors`: one tidy table of the map descriptors of the
  stored ``all``, ``tap`` and ``stroke`` maps of every session.
* :func:`run_iff_statistics`: the settled estimator, the maximum, the plain mean
  and the spike-count rate recomputed from the frames, gated on parity with the
  stored values, then mapped and described on one support.
* :func:`run_descriptor_sensitivity`: how much noise and the number of touches
  move each descriptor, on synthetic sessions (no experimental data is read).
* :func:`run_stationarity_null`: the neural-against-contact comparison of every
  cell placed in the distribution it has when the firing is rotated in time.
* :func:`run_figures`: the figures of the three stages above, PNG and PDF.
* :func:`run_descriptive_maps`: the descriptive layer, the smoothed neural and
  contact-exposure maps of every cell (contactor x touch subset) and their
  descriptors (:mod:`analysis.rf_drivers.describe`).

All read the pipeline's outputs and write only under
``config.output_analysed_dir`` (``<data_root>/4_analysed - rf_drivers``), which
the config refuses to place inside an input folder. An existing output file is
never replaced unless ``overwrite`` is true.

The first two describe the stored maps: no smoothing, no exposure matching. The
support of a map is either every vertex that holds a value (``stored``) or the
vertices the pipeline keeps when it thresholds the map (``min_overlap``); the
descriptor table carries both, labelled.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from analysis.rf_drivers.config import RFDriverConfig
from analysis.rf_drivers.curvature import boundary_distance_mm
from analysis.rf_drivers.describe import (
    PRIMARY_VARIANT, SETTLED_STATISTIC, CellStatus, build_cells, cell_status, describe_session, mesh_geometry,
    session_stroke_axis, variants,
)
from analysis.rf_drivers.descriptor_sensitivity import additive_noise_table, sensitivity_spec, touch_count_table
from analysis.rf_drivers.descriptors import describe_map
from analysis.rf_drivers.io.frames import TouchFrames, load_touch_frames, load_touch_frames_from_depth_field
from analysis.rf_drivers.io.mesh import SessionMesh, load_session_mesh
from analysis.rf_drivers.io.response_fields import SUPPORT_RULES, StoredResponseFields, load_response_fields
from analysis.rf_drivers.io.scan_cloud import ScanCloud, load_scan_cloud
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps, load_single_touch_maps
from analysis.rf_drivers.io.touch_table import SAMPLING_RATE_HZ, load_touch_table
from analysis.rf_drivers.io.neuron_table import load_neuron_table
from analysis.rf_drivers.simulate import simulate_session
from analysis.rf_drivers.parity import require_all_map_parity, run_parity_gate
from analysis.rf_drivers.location_predictors import (
    faces_facing_fraction, location_predictor_rows, require_same_mesh,
)
from analysis.rf_drivers.maps import contact_exposure_values
from analysis.rf_drivers.summary import load_descriptive_maps, neuron_row
from analysis.rf_drivers.null_calibration import (
    DEPTH_FOLLOWING_CONDITIONS, calibration_table, depth_following_validation,
)
from analysis.rf_drivers.stationarity_null import (
    CALIBRATION_NULL, EXCHANGE_DOMAIN, NULL_VALIDITY, SurrogateStatus, add_surrogates, cell_null_rows, entry_operator,
    exchanged_traces, observe_cell, shifted_traces, stratum_path_spread,
)
from analysis.rf_drivers.touch_vertex_stats import (
    STATISTICS, compare_with_stored, compute_touch_vertex_stats, spike_iff_consistency,
    statistics_on_stored_entries,
)

logger = logging.getLogger(__name__)

LOCATION_DIRNAME = "10_location_predictors"
LOCATION_TABLE = "rf_location_predictors.csv"
CURVATURE_BY_RADIUS_TABLE = "rf_curvature_by_radius.csv"
DESCRIPTOR_DIRNAME = "20_map_descriptors"
DESCRIPTOR_TABLE = "rf_map_descriptors.csv"

DESCRIPTIVE_DIRNAME = "30_descriptive_maps"
DESCRIPTIVE_CELLS_TABLE = "descriptive_cells.csv"
DESCRIPTIVE_TABLE = "descriptive_map_descriptors.csv"
DESCRIPTIVE_MAPS_DIRNAME = "maps"
MANIFEST_FILENAME = "run_manifest.json"
NEURON_DIRNAME = "40_neuron_table"
IFF_DIRNAME = "50_iff_statistics"
IFF_PARITY_TABLE = "frame_parity_gate.csv"
IFF_DESCRIPTOR_TABLE = "iff_statistic_descriptors.csv"
IFF_AGREEMENT_TABLE = "iff_statistic_agreement.csv"
IFF_MAP_CORRELATION_TABLE = "iff_statistic_map_correlation.csv"
FIGURE_DIRNAME = "60_figures"
SURROGATE_DIRNAME = "80_stationarity_null"
SURROGATE_TABLE = "stationarity_null.csv"
SURROGATE_CELLS_TABLE = "stationarity_cells.csv"
SURROGATE_CALIBRATION_TABLE = "null_calibration.csv"
SURROGATE_FIGURES_DIRNAME = "figures"
SENSITIVITY_DIRNAME = "70_descriptor_sensitivity"
SENSITIVITY_NOISE_TABLE = "sensitivity_additive_noise.csv"
SENSITIVITY_TOUCH_TABLE = "sensitivity_touch_count.csv"
#: Descriptors shown in the IFF-statistic figure.
IFF_FIGURE_DESCRIPTORS: tuple[str, ...] = ("peak_hz", "area_0.5", "area_eff", "sigma_along", "sigma_across",
                                           "elongation")
IFF_SPIKE_GATE_PASSED = "passed"
IFF_SPIKE_GATE_FAILED = "failed_no_spike_rate_map"
IFF_AGREEMENT_NOT_PRODUCED = "statistic_not_produced_for_any_neuron"
IFF_AGREEMENT_MIN_PAIRS = 4
IFF_AGREEMENT_OK = "ok"
IFF_AGREEMENT_TOO_FEW = "fewer_than_4_uncensored_pairs"
IFF_AGREEMENT_CONSTANT = "a_statistic_is_constant_over_the_pairs"
IFF_STATUS_OK = "ok"
IFF_STATUS_PARITY_FAILED = "parity_failed"
#: Descriptors whose dependence on the statistic is summarised across neurons.
IFF_AGREEMENT_DESCRIPTORS: tuple[str, ...] = (
    "peak_hz", "area_0.5", "area_0.75", "area_eff", "sigma_major", "sigma_minor", "sigma_along", "sigma_across",
    "elongation", "n_hotspots", "n_satellites",
)
NEURON_TABLE = "rf_neuron_table.csv"

#: Gesture subsets whose stored maps are described.
DESCRIPTOR_GESTURES: tuple[str, ...] = ("all", "tap", "stroke")
#: The map the location predictors are read from.
LOCATION_GESTURE = "all"


@dataclass(frozen=True)
class SessionInputs:
    mesh: SessionMesh
    stored: StoredResponseFields
    scan: ScanCloud


def _raw_vertex_count(config: RFDriverConfig, session_id: str) -> int:
    """``n_vertices`` recorded by ``spatial_map_single_touch``: the scan the footprints index."""
    path = config.single_touch_summary_json(session_id)
    if not path.is_file():
        raise FileNotFoundError(f"{session_id}: per-touch summary not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict) or "n_vertices" not in summary or "session_id" not in summary:
        raise ValueError(f"{path}: expected a JSON object with 'session_id' and 'n_vertices'.")
    if summary["session_id"] != session_id:
        raise ValueError(f"{path}: holds session {summary['session_id']!r}, expected {session_id!r}.")
    n_vertices = summary["n_vertices"]
    if isinstance(n_vertices, bool) or not isinstance(n_vertices, int) or n_vertices <= 0:
        raise ValueError(f"{path}: n_vertices must be a positive integer, got {n_vertices!r}.")
    return n_vertices


def load_session_inputs(config: RFDriverConfig, session_id: str) -> SessionInputs:
    """Cleaned mesh, stored maps and scan cloud of one session, checked against each other."""
    ranges = config.plausible_ranges
    mesh = load_session_mesh(
        config.slim_uv_npz(session_id), config.raw_vertices_npy(session_id), session_id=session_id,
        expected_n_raw_vertices=_raw_vertex_count(config, session_id),
        clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
        mesh_extent_range_mm=ranges.mesh_extent_mm, mesh_edge_median_range_mm=ranges.mesh_edge_median_mm)
    stored = load_response_fields(
        config.response_fields_npz(session_id), session_id=session_id,
        expected_n_touches_all=config.expected_n_touches(session_id), value_range=ranges.iff_hz)
    require_same_mesh(mesh, stored)
    scan = load_scan_cloud(
        config.scan_ply(session_id), config.scan_camera_frame_ply(session_id), session_id=session_id,
        raw_vertices=mesh.raw_vertices, mesh_ply_hash=mesh.ply_hash,
        max_rigid_residual_mm=config.location.scan_rigid_max_residual_mm)
    return SessionInputs(mesh=mesh, stored=stored, scan=scan)


def _output_paths(config: RFDriverConfig, dirname: str, filenames: tuple[str, ...], overwrite: bool) -> list[Path]:
    """Create the output sub-folder and return the file paths; refuse to replace a file unless told to."""
    if not config.data_root.is_dir():
        raise FileNotFoundError(f"data_root does not exist: {config.data_root}")
    folder = config.output_dir(dirname)
    paths = [folder / name for name in filenames]
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output file(s) already exist and overwrite is False: {existing}")
    folder.mkdir(parents=True, exist_ok=True)
    return paths


def run_location_predictors(config: RFDriverConfig, *, overwrite: bool) -> tuple[Path, Path]:
    """Write the location / curvature predictor tables of every configured session.

    Returns ``(rf_location_predictors.csv, rf_curvature_by_radius.csv)``. The map
    is the stored ``all`` map under ``config.location.region_support``.
    """
    wide_path, radius_path, _ = _output_paths(
        config, LOCATION_DIRNAME, (LOCATION_TABLE, CURVATURE_BY_RADIUS_TABLE, MANIFEST_FILENAME), overwrite)
    wide, by_radius = [], []
    for session_id in config.session_ids:
        inputs = load_session_inputs(config, session_id)
        support = inputs.stored.support(
            LOCATION_GESTURE, config.location.region_support,
            min_overlap_pct=config.descriptors.support_min_overlap_pct)
        rows, radius_rows = location_predictor_rows(
            inputs.mesh, inputs.scan, inputs.stored.heatmap_pre_threshold[LOCATION_GESTURE], support,
            descriptor_config=config.descriptors, curvature=config.curvature, location=config.location)
        key = {"session_id": session_id, "gesture": LOCATION_GESTURE, "support": config.location.region_support,
               "n_touches": inputs.stored.n_touches[LOCATION_GESTURE], "support_n_vertices": int(support.sum())}
        wide.extend({**key, **row} for row in rows)
        by_radius.extend({**key, **row} for row in radius_rows)
        logger.info("[RF drivers] %s: location predictors for %d region fraction(s).", session_id, len(rows))
    pd.DataFrame(wide).to_csv(wide_path, index=False)
    pd.DataFrame(by_radius).to_csv(radius_path, index=False)
    write_manifest(wide_path.parent, config,
                   {sid: stored_map_inputs(config, sid) for sid in config.session_ids}, {"stage": LOCATION_DIRNAME})
    return wide_path, radius_path


def map_descriptor_rows(config: RFDriverConfig, session_id: str) -> list[dict]:
    """Tidy descriptor rows of one session: gesture x support x descriptor.

    No stroke axis is supplied, so ``sigma_along`` / ``sigma_across`` are
    returned as undefined records with reason ``axis_not_supplied``.
    """
    inputs = load_session_inputs(config, session_id)
    mesh, stored = inputs.mesh, inputs.stored
    missing = [g for g in DESCRIPTOR_GESTURES if g not in stored.gestures]
    if missing:
        raise ValueError(f"{session_id}: no stored map for gesture subset(s) {missing} (stored: {stored.gestures}).")
    surface = mesh.surface
    chart = mesh.chart()
    edge_distance = boundary_distance_mm(surface, surface.points)
    settings = config.descriptors.settings()
    rows = []
    for gesture in DESCRIPTOR_GESTURES:
        for rule in SUPPORT_RULES:
            support = stored.support(gesture, rule, min_overlap_pct=config.descriptors.support_min_overlap_pct)
            if not support.any():
                raise ValueError(f"{session_id}: the {rule!r} support of the {gesture!r} map is empty.")
            description = describe_map(
                stored.heatmap_pre_threshold[gesture], support, surface.vertex_area, chart.positions_mm,
                surface.edges, edge_distance, None, settings)
            peak_touches = int(stored.unique_count[gesture][description.peak_vertex])
            for record in description.records:
                rows.append({
                    "session_id": session_id, "gesture": gesture, "support": rule,
                    "descriptor": record.name, "value": record.value, "unit": record.unit,
                    "censor_kind": record.censor_kind.value, "edge_share": record.edge_share,
                    "edge_share_scan": record.edge_share_scan, "reason": record.reason.value,
                    "n_touches": stored.n_touches[gesture], "support_n_vertices": int(support.sum()),
                    "peak_vertex_n_touches": peak_touches,
                })
    return rows


def run_map_descriptors(config: RFDriverConfig, *, overwrite: bool) -> Path:
    """Write the tidy descriptor table of the stored ``all`` / ``tap`` / ``stroke`` maps."""
    path, _ = _output_paths(config, DESCRIPTOR_DIRNAME, (DESCRIPTOR_TABLE, MANIFEST_FILENAME), overwrite)
    rows = []
    for session_id in config.session_ids:
        rows.extend(map_descriptor_rows(config, session_id))
        logger.info("[RF drivers] %s: map descriptors written (%d rows so far).", session_id, len(rows))
    pd.DataFrame(rows).to_csv(path, index=False)
    write_manifest(path.parent, config,
                   {sid: stored_map_inputs(config, sid) for sid in config.session_ids}, {"stage": DESCRIPTOR_DIRNAME})
    return path


# ---------------------------------------------------------------------------
# Descriptive layer
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_commit() -> dict:
    """Commit of this checkout and whether the working tree differs from it (untracked files included)."""
    folder = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=folder, capture_output=True, text=True, check=True)
    changed = [line for line in status.stdout.splitlines() if line.strip()]
    return {"commit": commit.stdout.strip(), "working_tree_modified": bool(changed), "changed_paths": changed}


def require_clean_checkout() -> str:
    """The commit of this checkout; raises when a tracked file is modified or a file is untracked.

    Called by the entry points that write results (the script and the DAG
    flow), so that every table can be traced to one commit.
    """
    state = code_commit()
    if state["working_tree_modified"]:
        raise ValueError(
            f"The checkout differs from commit {state['commit'][:10]} ({len(state['changed_paths'])} path(s), first: "
            f"{state['changed_paths'][0]!r}); results are only written from a committed tree.")
    return state["commit"]


_HASHES: dict[tuple[str, int, int], str] = {}


def _input_entry(path: Path) -> dict:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = file_sha256(path)
    return {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": _HASHES[key]}


def write_manifest(folder: Path, config: RFDriverConfig, inputs: dict[str, list[Path]], extra: dict) -> Path:
    """``run_manifest.json``: the code, the config and the inputs a folder's files were made from.

    Every input is identified by size, modification time and sha256.
    """
    described = {group: [_input_entry(Path(path)) for path in paths] for group, paths in inputs.items()}
    manifest = {"code": code_commit(), "config_sha256": hashlib.sha256(repr(config).encode("utf-8")).hexdigest(),
                "config": repr(config), "inputs": described, **extra}
    path = folder / MANIFEST_FILENAME
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
    return path


def _map_sessions(function, jobs: list, n_workers: int):
    """Results of ``function`` over ``jobs`` in order; the worker pool is closed however the loop ends."""
    if n_workers == 1:
        yield from map(function, jobs)
        return
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        yield from executor.map(function, jobs)


def stored_map_inputs(config: RFDriverConfig, session_id: str) -> list[Path]:
    return [config.slim_uv_npz(session_id), config.raw_vertices_npy(session_id),
            config.response_fields_npz(session_id), config.single_touch_summary_json(session_id),
            config.scan_ply(session_id), config.scan_camera_frame_ply(session_id)]


def load_touch_inputs(config: RFDriverConfig, session_id: str) -> tuple[SingleTouchMaps, SessionMesh, pd.DataFrame]:
    """Per-touch maps, cleaned mesh and touch table of one session."""
    ranges = config.plausible_ranges
    maps = load_single_touch_maps(
        config.single_touch_maps_npz(session_id), config.single_touch_summary_json(session_id),
        session_id=session_id, iff_metric=config.iff_metric, expected_rf_estimator=config.expected_rf_estimator,
        expected_depth_weight_alpha=config.expected_depth_weight_alpha,
        expected_neuron_mode=config.expected_neuron_mode,
        expected_n_touches=config.expected_n_touches(session_id), value_range=ranges.iff_hz)
    mesh = load_session_mesh(
        config.slim_uv_npz(session_id), config.raw_vertices_npy(session_id), session_id=session_id,
        expected_n_raw_vertices=maps.n_vertices,
        clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
        mesh_extent_range_mm=ranges.mesh_extent_mm, mesh_edge_median_range_mm=ranges.mesh_edge_median_mm)
    touch_table = load_touch_table(
        config.series_csv(session_id), session_id=session_id,
        expected_n_touches=config.expected_n_touches(session_id),
        contact_depth_range_mm=ranges.contact_depth_mm, contact_area_range_mm2=ranges.contact_area_mm2,
        hand_speed_range_mm_s=ranges.hand_speed_mm_s, iff_range_hz=ranges.iff_hz,
        touch_duration_range_s=ranges.touch_duration_s)
    return maps, mesh, touch_table


def descriptive_inputs(config: RFDriverConfig, session_id: str) -> list[Path]:
    return [config.single_touch_maps_npz(session_id), config.single_touch_summary_json(session_id),
            config.slim_uv_npz(session_id), config.raw_vertices_npy(session_id), config.series_csv(session_id)]


def descriptive_settings(config: RFDriverConfig):
    """Descriptor settings of the descriptive layer: the configured ones with its own floor."""
    # A region peak within one smoothing SD of the support edge is treated as on it.
    return config.descriptors.settings(floor_fraction=config.descriptive_maps.floor_fraction,
                                       peak_quantile=config.descriptive_maps.peak_quantile,
                                       peak_edge_margin_mm=config.descriptive_maps.smoothing_sigma_mm)


def _descriptive_session(arguments: tuple[RFDriverConfig, str, bool]) -> tuple[str, list[dict], list[dict], dict]:
    config, session_id, with_intervals = arguments
    # Gate: the stored 'all' map must be the mean of the per-touch values read here, or nothing is described.
    require_all_map_parity(run_parity_gate(config, session_id))
    maps, mesh, touch_table = load_touch_inputs(config, session_id)
    cells, rows, arrays = describe_session(
        session_id, maps, touch_table, mesh_geometry(mesh), config.descriptive_maps, descriptive_settings(config),
        statistics={SETTLED_STATISTIC: maps.values}, with_intervals=with_intervals)
    return session_id, cells, rows, arrays


def run_descriptive_maps(
    config: RFDriverConfig, *, overwrite: bool, with_intervals: bool, n_workers: int,
) -> tuple[Path, Path, Path]:
    """Write the cell table, the descriptor table and the primary maps of every session.

    Returns ``(descriptive_cells.csv, descriptive_map_descriptors.csv, maps
    folder)``. Sessions are processed in ``n_workers`` processes.
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")
    cells_path, table_path, _ = _output_paths(
        config, DESCRIPTIVE_DIRNAME, (DESCRIPTIVE_CELLS_TABLE, DESCRIPTIVE_TABLE, MANIFEST_FILENAME), overwrite)
    maps_dir = cells_path.parent / DESCRIPTIVE_MAPS_DIRNAME
    map_paths = {sid: maps_dir / f"{sid}_descriptive_maps.npz" for sid in config.session_ids}
    existing = [str(path) for path in map_paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output file(s) already exist and overwrite is False: {existing}")
    maps_dir.mkdir(exist_ok=True)
    jobs = [(config, session_id, with_intervals) for session_id in config.session_ids]
    cells, rows = [], []
    results = _map_sessions(_descriptive_session, jobs, n_workers)
    for session_id, session_cells, session_rows, arrays in results:
        cells.extend(session_cells)
        rows.extend(session_rows)
        np.savez_compressed(map_paths[session_id], **arrays)
        logger.info("[RF drivers] %s: %d cells, %d descriptor rows.", session_id, len(session_cells),
                    len(session_rows))
    pd.DataFrame(cells).to_csv(cells_path, index=False)
    pd.DataFrame(rows).to_csv(table_path, index=False)
    write_manifest(cells_path.parent, config,
                   {sid: descriptive_inputs(config, sid) for sid in config.session_ids},
                   {"stage": DESCRIPTIVE_DIRNAME, "with_intervals": with_intervals})
    return cells_path, table_path, maps_dir


# ---------------------------------------------------------------------------
# Across-neuron table
# ---------------------------------------------------------------------------

def run_neuron_table(config: RFDriverConfig, *, overwrite: bool) -> Path:
    """Write ``rf_neuron_table.csv``: one row per neuron (:mod:`analysis.rf_drivers.summary`).

    Reads the cell table, the descriptor table and the maps the stage
    ``descriptive`` wrote; raises when they are absent or do not cover the
    configured sessions.
    """
    (path, _) = _output_paths(config, NEURON_DIRNAME, (NEURON_TABLE, MANIFEST_FILENAME), overwrite)
    source = config.output_dir(DESCRIPTIVE_DIRNAME)
    cells_path, table_path = source / DESCRIPTIVE_CELLS_TABLE, source / DESCRIPTIVE_TABLE
    for required in (cells_path, table_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found: run the stage 'descriptive' first.")
    cell_table, descriptor_table = pd.read_csv(cells_path), pd.read_csv(table_path)
    absent = sorted(set(config.session_ids) - set(cell_table["session_id"]))
    if absent:
        raise ValueError(f"The descriptive tables do not cover session(s) {absent}.")
    neurons = load_neuron_table(config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx,
                                config.session_ids).set_index("session_id", drop=False)
    layer = config.descriptive_maps
    rows = []
    inputs = {}
    for session_id in config.session_ids:
        maps, mesh, touch_table = load_touch_inputs(config, session_id)
        scan = load_scan_cloud(
            config.scan_ply(session_id), config.scan_camera_frame_ply(session_id), session_id=session_id,
            raw_vertices=mesh.raw_vertices, mesh_ply_hash=mesh.ply_hash,
            max_rigid_residual_mm=config.location.scan_rigid_max_residual_mm)
        camera = scan.camera_position_xyz
        facing = faces_facing_fraction(mesh.surface, camera)
        if facing < config.location.min_faces_facing_camera:
            raise ValueError(
                f"{session_id}: only {facing:.3f} of the mesh faces face the recovered camera position "
                f"(minimum {config.location.min_faces_facing_camera}); it cannot serve as the outward reference.")
        maps_path = source / DESCRIPTIVE_MAPS_DIRNAME / f"{session_id}_descriptive_maps.npz"
        rows.append(neuron_row(
            neurons.loc[session_id], touch_table, cell_table, descriptor_table, load_descriptive_maps(maps_path),
            mesh.surface, camera, config.curvature, contactor=layer.table_contactor, subset=layer.table_subset))
        inputs[session_id] = [maps_path, config.scan_ply(session_id), config.scan_camera_frame_ply(session_id)]
        logger.info("[RF drivers] %s: neuron row written.", session_id)
    pd.DataFrame(rows).to_csv(path, index=False)
    inputs["descriptive_tables"] = [cells_path, table_path]
    write_manifest(path.parent, config, inputs, {"stage": NEURON_DIRNAME})
    return path


# ---------------------------------------------------------------------------
# IFF-statistic axis
# ---------------------------------------------------------------------------

FRAME_SOURCE_CACHE = "playback_cache"
FRAME_SOURCE_DEPTH_FIELD = "depth_field_and_prepared_series"


def frame_source(config: RFDriverConfig, session_id: str) -> str:
    """Which files a session's frames are read from, as the config declares; raises when the disk disagrees."""
    cache = config.frame_table_npz(session_id)
    listed = session_id in config.iff_statistics.sessions_read_from_depth_field
    if listed != (not cache.is_file()):
        raise ValueError(
            f"{session_id}: frame table {'exists' if cache.is_file() else 'is absent'} ({cache}) but the session "
            f"is {'' if listed else 'not '}listed in iff_statistics.sessions_read_from_depth_field.")
    return FRAME_SOURCE_DEPTH_FIELD if listed else FRAME_SOURCE_CACHE


def frame_inputs(config: RFDriverConfig, session_id: str) -> list[Path]:
    if frame_source(config, session_id) == FRAME_SOURCE_CACHE:
        return [config.frame_table_npz(session_id)]
    return [config.prepared_csv(session_id)] + sorted(config.depth_blocks_dir(session_id).glob("*.parquet"))


def session_touch_frames(config: RFDriverConfig, session_id: str, n_vertices: int) -> TouchFrames:
    """The frame table of a session from the source its config entry names."""
    expected = config.expected_n_touches(session_id)
    if frame_source(config, session_id) == FRAME_SOURCE_CACHE:
        return load_touch_frames(config.frame_table_npz(session_id), session_id=session_id, n_vertices=n_vertices,
                                 expected_n_touches=expected)
    return load_touch_frames_from_depth_field(
        config.prepared_csv(session_id), config.depth_blocks_dir(session_id), session_id=session_id,
        n_vertices=n_vertices, expected_n_touches=expected)


def _iff_session(arguments: tuple[RFDriverConfig, str]) -> tuple[str, dict, list[dict], list[dict], dict]:
    """Gate row, descriptor rows, map-correlation rows and maps of one session."""
    config, session_id = arguments
    settings = config.iff_statistics
    maps, mesh, touch_table = load_touch_inputs(config, session_id)
    stored_max = load_single_touch_maps(
        config.single_touch_maps_npz_of(session_id, "max"), config.single_touch_summary_json(session_id),
        session_id=session_id, iff_metric="max", expected_rf_estimator=config.expected_rf_estimator,
        expected_depth_weight_alpha=config.expected_depth_weight_alpha,
        expected_neuron_mode=config.expected_neuron_mode,
        expected_n_touches=config.expected_n_touches(session_id), value_range=config.plausible_ranges.iff_hz)
    if maps.iff_metric != "mean":
        raise ValueError(f"The IFF-statistic axis needs iff_metric 'mean' as the settled statistic, got {maps.iff_metric!r}.")
    frames = session_touch_frames(config, session_id, maps.n_vertices)
    stats = compute_touch_vertex_stats(frames, config.expected_depth_weight_alpha,
                                       max_entries_per_chunk=settings.max_entries_per_chunk)
    parity = compare_with_stored(stats, maps, stored_max, tolerance_hz=settings.parity_tolerance_hz)
    gate = {"session_id": session_id, "status": IFF_STATUS_OK if parity.passed else IFF_STATUS_PARITY_FAILED,
            "frame_source": frame_source(config, session_id),
            "n_frames": frames.n_frames, "n_contact_entries": int(len(frames.entry_vertex)),
            "n_no_estimate_nan": stats.n_no_estimate_nan,
            **{name: getattr(parity, name) for name in parity.__dataclass_fields__ if name != "session_id"},
            "passed": parity.passed}
    if not parity.passed:
        logger.error("[RF drivers] %s: frame-level parity FAILED; no alternative statistic is produced.", session_id)
        return session_id, gate, [], [], {}

    values = statistics_on_stored_entries(stats, maps)
    # The settled statistic is the stored one; its recomputation has just been shown equal to it.
    statistics = {SETTLED_STATISTIC: maps.values, **{code: values[code] for code in STATISTICS if code != "W"}}
    # The spike train is checked against the frequency trace the parity gate has just validated. The
    # sampling rate is the one the touch-table loader holds the session's series to (it raises otherwise).
    check = spike_iff_consistency(frames, SAMPLING_RATE_HZ)
    spikes_agree = (
        check["share_changes_after_spike"] is not None and check["share_intervals_consistent"] is not None
        and check["share_changes_after_spike"] >= settings.min_share_changes_after_spike
        and check["share_intervals_consistent"] >= settings.min_share_intervals_consistent)
    gate.update({**check, "sampling_rate_hz": SAMPLING_RATE_HZ,
                 "spike_rate_gate": IFF_SPIKE_GATE_PASSED if spikes_agree else IFF_SPIKE_GATE_FAILED})
    if not spikes_agree:
        logger.error("[RF drivers] %s: spikes and frequency trace disagree (%s); no spike-rate map.",
                     session_id, check)
        del statistics["S"]
    layer = dataclasses.replace(config.descriptive_maps, cell_families=("gesture",), sensitivity_families=(),
                                interval_families=())
    geometry = mesh_geometry(mesh)
    cells, rows, arrays = describe_session(
        session_id, maps, touch_table, geometry, layer, descriptive_settings(config), statistics=statistics,
        with_intervals=False)
    correlations = []
    for cell in cells:
        prefix = f"{cell['contactor']}|{cell['subset']}|"
        if prefix + "support" not in arrays:
            continue
        support = arrays[prefix + "support"]
        area = geometry.vertex_area_mm2[support]
        reference = arrays[prefix + "neural"][support]
        for code in [name for name in STATISTICS[1:] if name in statistics]:
            other = arrays[prefix + f"neural_{code}"][support]
            correlations.append({
                "session_id": session_id, "contactor": cell["contactor"], "subset": cell["subset"],
                "statistic": code, "support_n_vertices": int(support.sum()),
                "pearson_area_weighted": _weighted_correlation(reference, other, area),
                "spearman": float(pd.Series(reference).corr(pd.Series(other), method="spearman")),
                "peak_ratio_to_W": float(other.max() / reference.max()),
            })
    return session_id, gate, rows, correlations, arrays


def _weighted_correlation(a, b, weights) -> float:
    w = weights / weights.sum()
    da, db = a - np.sum(w * a), b - np.sum(w * b)
    denominator = np.sqrt(np.sum(w * da * da) * np.sum(w * db * db))
    if not denominator > 0:
        raise ValueError("A map is constant over its support; its correlation with another is undefined.")
    return float(np.sum(w * da * db) / denominator)


def iff_agreement_table(rows: pd.DataFrame, *, contactor: str, subset: str) -> pd.DataFrame:
    """How much each descriptor changes with the statistic, across the neurons of one cell.

    One row per descriptor and statistic other than the settled one. Only the
    neurons in which the descriptor is a plain value under **both** statistics
    (censor kind ``none``) are compared: a lower bound or an indeterminate
    value has no rank. ``n_pairs_defined`` counts the neurons where both values
    exist, ``n_pairs_used`` those where both are uncensored. With fewer than
    ``IFF_AGREEMENT_MIN_PAIRS`` used pairs, or when one side is constant,
    ``status`` says so and no coefficient or change is written. Otherwise:
    the Spearman rank correlation across those neurons and the median, minimum
    and maximum of ``ln(value under the statistic / value under W)``
    (difference for the two counts). Raises when a (neuron, descriptor,
    statistic) is listed twice or a ratio descriptor used is not positive.
    Description: no p-value.
    """
    cell = rows[(rows["contactor"] == contactor) & (rows["subset"] == subset) & (rows["variant"] == PRIMARY_VARIANT)]
    if len(cell) == 0:
        raise ValueError(f"No descriptor row for the cell {contactor!r} / {subset!r}.")
    index = ["session_id", "descriptor", "statistic"]
    if cell.duplicated(index).any():
        raise ValueError(
            f"{int(cell.duplicated(index).sum())} (neuron, descriptor, statistic) row(s) of the cell "
            f"{contactor!r} / {subset!r} are listed twice.")
    keyed = cell.set_index(index)
    values, kinds = keyed["neural_value"].unstack("statistic"), keyed["neural_censor_kind"].unstack("statistic")
    out = []
    for name in IFF_AGREEMENT_DESCRIPTORS:
        if name not in values.index.get_level_values("descriptor"):
            raise ValueError(f"Descriptor {name!r} is missing from the IFF-statistic rows.")
        table, kind = values.xs(name, level="descriptor"), kinds.xs(name, level="descriptor")
        for code in STATISTICS[1:]:
            if code not in table.columns:
                out.append({"contactor": contactor, "subset": subset, "descriptor": name, "statistic": code,
                            "n_pairs_defined": 0, "n_pairs_used": 0, "status": IFF_AGREEMENT_NOT_PRODUCED,
                            "spearman_across_neurons": None,
                            "change": "difference" if name in ("n_hotspots", "n_satellites") else "log_ratio",
                            "change_median": None, "change_min": None, "change_max": None})
                continue
            defined = table[[SETTLED_STATISTIC, code]].dropna()
            plain = (kind.loc[defined.index, SETTLED_STATISTIC] == "none") & (kind.loc[defined.index, code] == "none")
            used = defined[plain]
            counts = name in ("n_hotspots", "n_satellites")
            row = {"contactor": contactor, "subset": subset, "descriptor": name, "statistic": code,
                   "n_pairs_defined": int(len(defined)), "n_pairs_used": int(len(used)),
                   "status": IFF_AGREEMENT_OK, "spearman_across_neurons": None,
                   "change": "difference" if counts else "log_ratio", "change_median": None,
                   "change_min": None, "change_max": None}
            if len(used) < IFF_AGREEMENT_MIN_PAIRS:
                row["status"] = IFF_AGREEMENT_TOO_FEW
            elif used[SETTLED_STATISTIC].nunique() == 1 or used[code].nunique() == 1:
                row["status"] = IFF_AGREEMENT_CONSTANT
            else:
                if not counts and not (used > 0).all().all():
                    raise ValueError(
                        f"{name!r} under {SETTLED_STATISTIC} / {code}: a value used for a ratio is not positive.")
                change = (used[code] - used[SETTLED_STATISTIC]) if counts else np.log(
                    used[code] / used[SETTLED_STATISTIC])
                row.update({
                    "spearman_across_neurons": float(used[SETTLED_STATISTIC].corr(used[code], method="spearman")),
                    "change_median": float(change.median()), "change_min": float(change.min()),
                    "change_max": float(change.max())})
            out.append(row)
    return pd.DataFrame(out)


def run_iff_statistics(config: RFDriverConfig, *, overwrite: bool, n_workers: int) -> tuple[Path, Path, Path, Path]:
    """Write the parity gate, the per-statistic descriptor table, the agreement table and the maps.

    Returns ``(frame_parity_gate.csv, iff_statistic_descriptors.csv,
    iff_statistic_agreement.csv, maps folder)``. A session whose recomputation
    does not reproduce the stored values is listed as failed in the gate table
    and contributes nothing else.
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")
    gate_path, table_path, agreement_path, correlation_path, _ = _output_paths(
        config, IFF_DIRNAME,
        (IFF_PARITY_TABLE, IFF_DESCRIPTOR_TABLE, IFF_AGREEMENT_TABLE, IFF_MAP_CORRELATION_TABLE, MANIFEST_FILENAME),
        overwrite)
    maps_dir = gate_path.parent / DESCRIPTIVE_MAPS_DIRNAME
    map_paths = {sid: maps_dir / f"{sid}_iff_statistic_maps.npz" for sid in config.session_ids}
    existing = [str(path) for path in map_paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output file(s) already exist and overwrite is False: {existing}")
    maps_dir.mkdir(exist_ok=True)
    jobs = [(config, session_id) for session_id in config.session_ids]
    gates, rows, correlations = [], [], []
    results = _map_sessions(_iff_session, jobs, n_workers)
    for session_id, gate, session_rows, session_correlations, arrays in results:
        gates.append(gate)
        rows.extend(session_rows)
        correlations.extend(session_correlations)
        if gate["status"] == IFF_STATUS_OK:
            np.savez_compressed(map_paths[session_id], **arrays)
        logger.info("[RF drivers] %s: IFF-statistic axis %s (%d descriptor rows).", session_id, gate["status"],
                    len(session_rows))
    pd.DataFrame(gates).to_csv(gate_path, index=False)
    table = pd.DataFrame(rows)
    table.to_csv(table_path, index=False)
    pd.DataFrame(correlations).to_csv(correlation_path, index=False)
    if len(table) == 0:
        raise ValueError("No session passed the frame-level parity gate; there is no IFF-statistic table to write.")
    layer = config.descriptive_maps
    agreement = pd.concat([iff_agreement_table(table, contactor=layer.table_contactor, subset=name)
                           for name in ("all", "tap", "stroke")], ignore_index=True)
    agreement.to_csv(agreement_path, index=False)
    write_manifest(gate_path.parent, config,
                   {sid: descriptive_inputs(config, sid) + frame_inputs(config, sid)
                    + [config.single_touch_maps_npz_of(sid, "max")] for sid in config.session_ids},
                   {"stage": IFF_DIRNAME})
    return gate_path, table_path, agreement_path, maps_dir


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _required_table(path: Path, stage: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run the stage {stage!r} first.")
    return pd.read_csv(path)


def _file_stem(text: str) -> str:
    return text.replace(" ", "-")


def run_figures(config: RFDriverConfig, *, overwrite: bool) -> list[Path]:
    """Write every figure of the descriptive layer under ``60_figures`` and return the files.

    Per session and contactor: the gesture maps (all / tap / stroke) and, where
    cells exist, the direction and instructed-speed maps, each as neural map,
    contact-exposure map and difference. Across neurons: each descriptor
    against type, site and the RF-interior curvature, per gesture subset. The
    IFF-statistic comparison per gesture subset. Needs the outputs of the
    stages ``descriptive``, ``neurons`` and ``iff_statistics``.
    """
    # Imported here: drawing is not needed by the table stages, and pyplot is slow to import.
    from analysis.rf_drivers.figures import (
        across_neuron_figure, iff_statistic_figure, neuron_map_figure, save_figure,
    )

    if not config.data_root.is_dir():
        raise FileNotFoundError(f"data_root does not exist: {config.data_root}")
    source = config.output_dir(DESCRIPTIVE_DIRNAME)
    cells = _required_table(source / DESCRIPTIVE_CELLS_TABLE, "descriptive")
    descriptors = _required_table(source / DESCRIPTIVE_TABLE, "descriptive")
    neurons = _required_table(config.output_dir(NEURON_DIRNAME) / NEURON_TABLE, "neurons")
    iff_rows = _required_table(config.output_dir(IFF_DIRNAME) / IFF_DESCRIPTOR_TABLE, "iff_statistics")
    absent = sorted(set(config.session_ids) - set(neurons["session_id"]))
    if absent:
        raise ValueError(f"The neuron table does not cover session(s) {absent}.")
    folder = config.output_dir(FIGURE_DIRNAME)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / MANIFEST_FILENAME).exists() and not overwrite:
        raise FileExistsError(f"Output file already exists and overwrite is False: {folder / MANIFEST_FILENAME}")
    layer = config.descriptive_maps
    radius_tag = f"r{config.curvature.primary_radius_mm:g}"
    written: list[Path] = []
    described = cells[cells["cell_status"] == "ok"]
    for session_id in config.session_ids:
        mesh = load_session_mesh(
            config.slim_uv_npz(session_id), config.raw_vertices_npy(session_id), session_id=session_id,
            expected_n_raw_vertices=_raw_vertex_count(config, session_id),
            clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
            mesh_extent_range_mm=config.plausible_ranges.mesh_extent_mm,
            mesh_edge_median_range_mm=config.plausible_ranges.mesh_edge_median_mm)
        chart = mesh.chart().positions_mm
        maps = load_descriptive_maps(source / DESCRIPTIVE_MAPS_DIRNAME / f"{session_id}_descriptive_maps.npz")
        neuron = neurons[neurons["session_id"] == session_id].iloc[0]
        mine = described[described["session_id"] == session_id]
        for contactor, group in mine.groupby("contactor"):
            label = f"{neuron['unit_name']} ({neuron['unit_type']}, {neuron['site']}), contactor: {contactor}"
            panels = (("gesture", ("gesture",), "all / tap / stroke"),
                      ("direction_speed", ("direction", "speed"),
                       "stroke direction and instructed speed level (cm/s; ascending within every block)"))
            for stem, families, what in panels:
                subsets = group.loc[group["family"].isin(families), "subset"].tolist()
                if not subsets:
                    continue
                figure = neuron_map_figure(
                    chart, mesh.faces, maps, descriptors, session_id=session_id, contactor=contactor,
                    subsets=subsets, title=f"{label}: {what}")
                written += save_figure(figure, folder, f"{session_id}_maps_{_file_stem(contactor)}_{stem}",
                                       overwrite=overwrite)
        logger.info("[RF drivers] %s: map figures written.", session_id)
    for subset in ("all", "tap", "stroke"):
        figure = across_neuron_figure(neurons, subset=subset, curvature_column=f"rf_k1_median_{radius_tag}")
        written += save_figure(figure, folder, f"across_neurons_{subset}", overwrite=overwrite)
        figure = iff_statistic_figure(iff_rows, neurons, contactor=layer.table_contactor, subset=subset,
                                      descriptors=IFF_FIGURE_DESCRIPTORS)
        written += save_figure(figure, folder, f"iff_statistics_{subset}", overwrite=overwrite)
    tables = [source / DESCRIPTIVE_CELLS_TABLE, source / DESCRIPTIVE_TABLE,
              config.output_dir(NEURON_DIRNAME) / NEURON_TABLE, config.output_dir(IFF_DIRNAME) / IFF_DESCRIPTOR_TABLE]
    maps_used = [source / DESCRIPTIVE_MAPS_DIRNAME / f"{sid}_descriptive_maps.npz" for sid in config.session_ids]
    written.append(write_manifest(folder, config, {"tables": tables, "maps": maps_used},
                                  {"stage": FIGURE_DIRNAME}))
    return written


# ---------------------------------------------------------------------------
# Synthetic sensitivity of the descriptors
# ---------------------------------------------------------------------------

def run_descriptor_sensitivity(config: RFDriverConfig, *, overwrite: bool) -> tuple[Path, Path]:
    """Write the additive-noise and the touch-count sensitivity tables of the descriptors.

    Synthetic sessions only (:mod:`analysis.rf_drivers.descriptor_sensitivity`),
    described with the descriptive layer's descriptor settings, with and
    without its smoothing, on the whole support and on the pipeline's
    minimum-overlap support. Returns ``(sensitivity_additive_noise.csv,
    sensitivity_touch_count.csv)``.
    """
    noise_path, touch_path, _ = _output_paths(
        config, SENSITIVITY_DIRNAME, (SENSITIVITY_NOISE_TABLE, SENSITIVITY_TOUCH_TABLE, MANIFEST_FILENAME), overwrite)
    settings, layer = config.descriptor_sensitivity, config.descriptive_maps
    descriptor_settings = descriptive_settings(config)
    smoothing = (None, layer.smoothing_sigma_mm)
    half = settings.noise_reference_touches // 2
    reference = simulate_session(sensitivity_spec(half, half, iff_mode="rate", seed=settings.seed))
    additive_noise_table(
        reference, descriptor_settings, noise_sd_hz=settings.noise_sd_hz,
        n_replicates=settings.n_noise_replicates, smoothing_sigma_mm=smoothing,
        smoothing_truncate=layer.smoothing_truncate, seed=settings.seed).to_csv(noise_path, index=False)
    logger.info("[RF drivers] additive-noise sensitivity written.")
    touch_count_table(
        descriptor_settings, n_touches=settings.n_touches, n_replicates=settings.n_touch_replicates,
        n_reference_touches=settings.n_reference_touches, reference_iff_mode="spikes",
        smoothing_sigma_mm=smoothing, smoothing_truncate=layer.smoothing_truncate,
        support_min_overlap_pct=(None, config.descriptors.support_min_overlap_pct),
        seed=settings.seed).to_csv(touch_path, index=False)
    logger.info("[RF drivers] touch-count sensitivity written.")
    write_manifest(noise_path.parent, config, {}, {"stage": SENSITIVITY_DIRNAME, "data": "synthetic only"})
    return noise_path, touch_path


# ---------------------------------------------------------------------------
# Surrogate null
# ---------------------------------------------------------------------------

def touch_strata(frames: TouchFrames, touch_table: pd.DataFrame) -> ndarray:
    """One integer per touch of the frame table: its block, trial and direction label (the exchange stratum)."""
    label = {(int(r.block_order_id), int(r.trial_id), int(r.single_touch_id)): (
        int(r.block_order_id), int(r.trial_id), str(r.gesture_type)) for r in touch_table.itertuples()}
    keys = [tuple(key) for key in frames.touch_keys.tolist()]
    absent = [key for key in keys if key not in label]
    if absent:
        raise ValueError(f"{frames.session_id}: {len(absent)} touch(es) of the frame table are not in the touch table.")
    codes: dict = {}
    return np.array([codes.setdefault(label[key], len(codes)) for key in keys], dtype=np.int64)


def _surrogate_session(arguments: tuple[RFDriverConfig, str]) -> tuple[str, list[dict], list[dict]]:
    """Cell rows (status, counts) and quantity rows of one session, for every configured domain."""
    config, session_id = arguments
    settings, layer = config.stationarity_null, config.descriptive_maps
    source = frame_source(config, session_id)
    maps, mesh, touch_table = load_touch_inputs(config, session_id)
    geometry = mesh_geometry(mesh)
    cells = build_cells(touch_table, maps, settings.families)
    frames = session_touch_frames(config, session_id, maps.n_vertices)
    domains = (settings.shift_domain, *settings.shift_domains_also)
    strata = touch_strata(frames, touch_table)
    frame_touch = {tuple(key): k for k, key in enumerate(frames.touch_keys.tolist())}
    spread = stratum_path_spread(frames, strata, mesh.raw_vertices)

    def base(position: int, domain: str) -> dict:
        return {"session_id": session_id, "frame_source": source, "shift_domain": domain,
                "null_validity": NULL_VALIDITY[domain], "is_primary_domain": position == 0,
                "min_shift_ms": settings.min_shift_ms, "n_surrogates": settings.n_surrogates}

    def cell_row(position, domain, cell, status: str, **more) -> dict:
        touches = np.array([frame_touch[tuple(key)] for key in maps.touch_keys[cell.touch_rows].tolist()])
        with_spread = spread[touches][np.isfinite(spread[touches])]
        return {**base(position, domain), "contactor": cell.contactor, "subset": cell.subset, "family": cell.family,
                "n_touches": cell.n_touches, "n_blocks": len(cell.blocks), "surrogate_status": status,
                "depth_following_validation": depth_following_validation(CALIBRATION_NULL[domain], cell.subset).value,
                "shortest_block_domain_ms": None, "n_touches_left_unchanged": None, "share_touches_unchanged": None,
                "stratum_path_spread_median_mm": float(np.median(with_spread)) if len(with_spread) else None,
                **more}

    if not np.all(np.isfinite(frames.frame_iff_hz)):
        return session_id, [cell_row(p, d, cell, SurrogateStatus.MISSING_FREQUENCY.value)
                            for p, d in enumerate(domains) for cell in cells], []
    operator = entry_operator(frames, maps, config.expected_depth_weight_alpha,
                              max_entries_per_chunk=config.iff_statistics.max_entries_per_chunk,
                              zero_shift_tolerance_hz=settings.zero_shift_tolerance_hz)
    contact_values = contact_exposure_values(maps)
    axis = session_stroke_axis(touch_table, maps, geometry).axis_chart
    tail = (geometry, axis, variants(layer)[0].settings, descriptive_settings(config))
    observed = {index: (observe_cell(maps, contact_values, cell, *tail)
                        if cell_status(cell, layer) is CellStatus.OK else None)
                for index, cell in enumerate(cells)}
    states: dict = {}
    cell_rows: dict = {}
    for start in range(0, settings.n_surrogates, settings.batch_size):
        n = min(settings.batch_size, settings.n_surrogates - start)
        for position, domain in enumerate(domains):
            rng = np.random.default_rng([settings.seed, config.session_ids.index(session_id), position, start])
            if domain == EXCHANGE_DOMAIN:
                traces = exchanged_traces(frames, strata, min_stratum_touches=settings.exchange_min_stratum_touches,
                                          n_surrogates=n, rng=rng)
            else:
                traces = shifted_traces(frames, domain=domain, min_shift_frames=settings.min_shift_ms,
                                        n_surrogates=n, rng=rng)
            values = operator.apply(traces.iff_hz)
            for index, cell in enumerate(cells):
                key = (position, index)
                if start == 0:
                    touches = np.array([frame_touch[tuple(k)] for k in maps.touch_keys[cell.touch_rows].tolist()])
                    unchanged = int(traces.touches_left_unchanged[touches].sum())
                    more = {"shortest_block_domain_ms": min(traces.domain_frames[int(b)] for b in cell.blocks),
                            "n_touches_left_unchanged": unchanged,
                            "share_touches_unchanged": unchanged / len(touches)}
                    if observed[index] is None:
                        status = SurrogateStatus.CELL_NOT_DESCRIBED
                    elif np.isin(cell.blocks, np.asarray(traces.short_blocks, dtype=np.int64)).any():
                        status = SurrogateStatus.BLOCK_TOO_SHORT
                    elif domain == EXCHANGE_DOMAIN and (
                            more["share_touches_unchanged"] > settings.exchange_max_unchanged_share):
                        status = SurrogateStatus.STRATUM_TOO_SMALL
                    else:
                        status = SurrogateStatus.OK
                        states[key] = dataclasses.replace(
                            observed[index], collected={q: [] for q in observed[index].collected}, n_surrogates=0)
                    cell_rows[key] = cell_row(position, domain, cell, status.value, **more)
                if key in states:
                    add_surrogates(states[key], maps, values, *tail)
            del traces, values
        logger.info("[RF drivers] %s: %d of %d surrogates.", session_id, start + n, settings.n_surrogates)
    rows = []
    for (position, index), state in states.items():
        cell = cells[index]
        validation = depth_following_validation(CALIBRATION_NULL[domains[position]], cell.subset).value
        rows.extend({**base(position, domains[position]), "contactor": cell.contactor, "subset": cell.subset,
                     "n_touches": cell.n_touches, "n_blocks": len(cell.blocks),
                     "depth_following_validation": validation, **row}
                    for row in cell_null_rows(state, level=settings.band_level))
    return session_id, [cell_rows[key] for key in sorted(cell_rows)], rows


def run_stationarity_null(config: RFDriverConfig, *, overwrite: bool, n_workers: int
                          ) -> tuple[Path, Path, Path, Path]:
    """Write the surrogate table, the cell status table, the calibration table and one figure per neuron.

    Returns ``(stationarity_null.csv, stationarity_cells.csv, null_calibration.csv,
    figures folder)``. The frames come from the source the config names for the
    session; with no shift they must reproduce the stored per-touch values, or
    the run stops. ``null_calibration.csv`` holds the measured share of
    synthetic sessions flagged by each null (false-positive rate without
    spatial tuning, power with it); every result row carries
    ``depth_following_validation``, the status that table gives its null and
    gesture subset.
    """
    from analysis.rf_drivers.figures import save_figure, surrogate_figure

    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")
    table_path, cells_path, calibration_path, _ = _output_paths(
        config, SURROGATE_DIRNAME,
        (SURROGATE_TABLE, SURROGATE_CELLS_TABLE, SURROGATE_CALIBRATION_TABLE, MANIFEST_FILENAME), overwrite)
    figure_dir = table_path.parent / SURROGATE_FIGURES_DIRNAME
    figure_dir.mkdir(exist_ok=True)
    jobs = [(config, session_id) for session_id in config.session_ids]
    results = _map_sessions(_surrogate_session, jobs, n_workers)
    cell_rows, rows = [], []
    for session_id, session_cells, session_rows in results:
        cell_rows.extend(session_cells)
        rows.extend(session_rows)
        logger.info("[RF drivers] %s: surrogate nulls written for %d cell(s).", session_id,
                    sum(1 for cell in session_cells if cell["surrogate_status"] == SurrogateStatus.OK.value))
    pd.DataFrame(cell_rows).to_csv(cells_path, index=False)
    table = pd.DataFrame(rows)
    table.to_csv(table_path, index=False)
    calibration = calibration_table()
    calibration.to_csv(calibration_path, index=False)
    untuned = calibration[calibration["condition"].isin(DEPTH_FOLLOWING_CONDITIONS)]
    caveats = {
        "what": "share of synthetic sessions WITHOUT spatial tuning, firing following the depth of the press, "
                "in which the null flags the descriptor at rank p <= 0.05; with the 99 surrogates of the calibration "
                "that rule fires in 0.04 of sessions under a true null (not 0.05); 200 sessions, "
                "99 surrogates; +- is the Monte-Carlo standard error",
        "rule": "a null is not_validated_under_depth_following for a subset when one such share minus two "
                "standard errors exceeds that attainable level; otherwise no excess was measured (an excess below "
                "about 0.04 above it "
                "would not be seen with 200 sessions)",
        "attainable_level": sorted(set(float(level) for level in untuned["attainable_level"])),
        "status": {f"{null} / {subset}": depth_following_validation(null, subset).value
                   for null in sorted(set(untuned["null"])) for subset in sorted(set(untuned["subset"]))},
        "measured": [f"{r.null} / {r.subset} / {r.descriptor} / {r.condition}: "
                     f"{r.share_p_le_05:.3f} +- {r.monte_carlo_se:.3f}" for r in untuned.itertuples()],
    }
    for session_id in config.session_ids:
        for domain in (config.stationarity_null.shift_domain, *config.stationarity_null.shift_domains_also):
            mine = table[(table["session_id"] == session_id) & (table["shift_domain"] == domain)] if len(
                table) else table
            if len(mine) == 0:
                continue
            figure = surrogate_figure(mine, title=f"{session_id}: observed against the {NULL_VALIDITY[domain]} "
                                                  f"null ({config.stationarity_null.n_surrogates} surrogates)")
            save_figure(figure, figure_dir, f"{session_id}_stationarity_null_{domain}", overwrite=overwrite)
    write_manifest(table_path.parent, config,
                   {sid: descriptive_inputs(config, sid) + frame_inputs(config, sid) for sid in config.session_ids},
                   {"stage": SURROGATE_DIRNAME, "null_calibration_under_depth_following": caveats})
    return table_path, cells_path, calibration_path, figure_dir
