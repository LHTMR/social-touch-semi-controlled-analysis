"""Runs over the configured sessions that write tables to the output folder.

* :func:`run_location_predictors`: the location / curvature predictor table,
  one row per session and RF-region fraction, and the per-radius fits.
* :func:`run_map_descriptors`: one tidy table of the map descriptors of the
  stored ``all``, ``tap`` and ``stroke`` maps of every session.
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
from analysis.rf_drivers.describe import SETTLED_STATISTIC, describe_session, mesh_geometry
from analysis.rf_drivers.descriptors import describe_map
from analysis.rf_drivers.io.mesh import SessionMesh, load_session_mesh
from analysis.rf_drivers.io.response_fields import SUPPORT_RULES, StoredResponseFields, load_response_fields
from analysis.rf_drivers.io.scan_cloud import ScanCloud, load_scan_cloud
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps, load_single_touch_maps
from analysis.rf_drivers.io.touch_table import load_touch_table
from analysis.rf_drivers.io.neuron_table import load_neuron_table
from analysis.rf_drivers.location_predictors import (
    faces_facing_fraction, location_predictor_rows, require_same_mesh,
)
from analysis.rf_drivers.summary import load_descriptive_maps, neuron_row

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
    wide_path, radius_path = _output_paths(
        config, LOCATION_DIRNAME, (LOCATION_TABLE, CURVATURE_BY_RADIUS_TABLE), overwrite)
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
    (path,) = _output_paths(config, DESCRIPTOR_DIRNAME, (DESCRIPTOR_TABLE,), overwrite)
    rows = []
    for session_id in config.session_ids:
        rows.extend(map_descriptor_rows(config, session_id))
        logger.info("[RF drivers] %s: map descriptors written (%d rows so far).", session_id, len(rows))
    pd.DataFrame(rows).to_csv(path, index=False)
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
    """Commit of this checkout and whether the working tree differs from it."""
    folder = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=folder,
                            capture_output=True, text=True, check=True)
    return {"commit": commit.stdout.strip(), "working_tree_modified": bool(status.stdout.strip())}


def write_manifest(folder: Path, config: RFDriverConfig, inputs: dict[str, list[Path]], extra: dict) -> Path:
    """``run_manifest.json``: the code, the config and the inputs a folder's tables were made from.

    Inputs are identified by size and modification time, and by sha256 when
    smaller than 64 MB (the 1 kHz series and the frame-level files are not hashed).
    """
    described = {}
    for session_id, paths in inputs.items():
        entries = []
        for path in paths:
            stat = path.stat()
            entry = {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if stat.st_size < (1 << 26):
                entry["sha256"] = file_sha256(path)
            entries.append(entry)
        described[session_id] = entries
    manifest = {"code": code_commit(), "config_sha256": hashlib.sha256(repr(config).encode("utf-8")).hexdigest(),
                "config": repr(config), "inputs": described, **extra}
    path = folder / MANIFEST_FILENAME
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
    return path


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
    return config.descriptors.settings(floor_fraction=config.descriptive_maps.floor_fraction)


def _descriptive_session(arguments: tuple[RFDriverConfig, str, bool]) -> tuple[str, list[dict], list[dict], dict]:
    config, session_id, with_intervals = arguments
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
    if n_workers == 1:
        results = map(_descriptive_session, jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=n_workers)
        results = executor.map(_descriptive_session, jobs)
    for session_id, session_cells, session_rows, arrays in results:
        cells.extend(session_cells)
        rows.extend(session_rows)
        np.savez_compressed(map_paths[session_id], **arrays)
        logger.info("[RF drivers] %s: %d cells, %d descriptor rows.", session_id, len(session_cells),
                    len(session_rows))
    if n_workers > 1:
        executor.shutdown()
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
