"""Runs over the configured sessions that write tables to the output folder.

* :func:`run_location_predictors`: the location / curvature predictor table,
  one row per session and RF-region fraction, and the per-radius fits.
* :func:`run_map_descriptors`: one tidy table of the map descriptors of the
  stored ``all``, ``tap`` and ``stroke`` maps of every session.

Both read the pipeline's outputs and write only under
``config.output_analysed_dir`` (``<data_root>/4_analysed - rf_drivers``), which
the config refuses to place inside an input folder. An existing output file is
never replaced unless ``overwrite`` is true.

The maps described are the stored ones: no smoothing, no exposure matching. The
support of a map is either every vertex that holds a value (``stored``) or the
vertices the pipeline keeps when it thresholds the map (``min_overlap``); the
descriptor table carries both, labelled.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analysis.rf_drivers.config import RFDriverConfig
from analysis.rf_drivers.curvature import boundary_distance_mm
from analysis.rf_drivers.descriptors import describe_map
from analysis.rf_drivers.io.mesh import SessionMesh, load_session_mesh
from analysis.rf_drivers.io.response_fields import SUPPORT_RULES, StoredResponseFields, load_response_fields
from analysis.rf_drivers.io.scan_cloud import ScanCloud, load_scan_cloud
from analysis.rf_drivers.location_predictors import location_predictor_rows, require_same_mesh

logger = logging.getLogger(__name__)

LOCATION_DIRNAME = "10_location_predictors"
LOCATION_TABLE = "rf_location_predictors.csv"
CURVATURE_BY_RADIUS_TABLE = "rf_curvature_by_radius.csv"
DESCRIPTOR_DIRNAME = "20_map_descriptors"
DESCRIPTOR_TABLE = "rf_map_descriptors.csv"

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
