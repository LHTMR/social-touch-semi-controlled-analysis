# analysis_workflow_processing.py
# Self-contained processing entry script. Holds only the 20 processing-slice
# flows, their imports, and dispatch logic.  Does not import from
# analysis_workflow_viewers.py.
import argparse
import logging
import sys
from multiprocessing import Queue, freeze_support
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from prefect import flow

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from _vendor import path_tools
from _vendor import DagConfigHandler, PipelineMonitor, TaskExecutor
from _vendor.session_config_resolver import resolve_session_configs
from _vendor.kinect_config import KinectConfigFileHandler, KinectConfig

from analysis.receptive_field_mapping.data.interpolated_contacts import depth_blocks_dir_for
from analysis.receptive_field_mapping.pipelines.rf_boundary_verification import (
    validate_boundary_iff_metrics,
)
from analysis.touch_analytics import generate_ap_efficacy_matrix, generate_session_summary
from analysis.touch_analytics.preparation_pipeline import run_preparation
from analysis.touch_analytics.series_pipeline import run_series_transforms
from analysis.touch_analytics.extraction_pipeline import run_feature_extraction
from analysis.touch_analytics.clustering_pipeline import run_clustering
from analysis.touch_analytics.comparing_pipeline import run_comparing
from analysis.receptive_field_mapping import (
    run_cluster_rf_extraction,
    run_cluster_rf_metrics_computation,
    run_cluster_rf_mapping,
    run_cluster_rf_visualization,
    run_simple_rf_mapping,
    run_single_touch_rf_mapping,
    run_population_rf_grid,
    PopulationRFGridConfig,
    run_population_rf_grid_metrics,
    PopulationRFGridMetricsConfig,
    run_population_rf_grid_metrics_visualization,
    run_session_comparison_visualization,
    run_population_response_field_extraction,
    run_response_field_generation,
    run_session_rf_boundary_comparison,
    run_proximal_distal_comparison,
    run_tap_stroke_comparison,
    run_touch_feature_radar,
    run_stimulus_session_comparison,
    run_response_tuning,
    run_response_instruction_tuning,
    run_spatial_tuning,
    run_rf_profile_extraction,
    launch_rf_camera_settings_viewer,
    launch_slim_uv_config_viewer,
    launch_rf_contour_tuning_viewer,
    launch_stroke_axis_viewer,
)
from analysis.receptive_field_mapping.pipelines.rf_response_tuning_pipeline import (
    _resolve_response_metric,
)
from analysis.receptive_field_mapping.boundary import registry as boundary_registry
from analysis.receptive_field_mapping.data.rf_boundary_io import (
    boundary_method_output_dir,
    boundary_sentinel_path,
    boundary_session_output_dir,
)
from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply
from analysis.receptive_field_mapping.data.rf_extraction_io import load_rf_camera_settings
from analysis.receptive_field_mapping.surface.slim_uv_config_io import (
    config_path_for_session,
    load_slim_uv_config,
    make_default_config,
    config_hash as compute_config_hash,
)
from analysis.touch_analytics.pipeline_shared import session_id_from_path
from analysis.touch_response_curves.curve_config import read_curves_config_file
from analysis.touch_response_curves.curves_workflow import run_touch_response_curves_stage
from analysis.pipeline.output_dirs import (
    CROSS_CLUSTER_RF,
    CROSS_EXTRACT_GRID_METRICS,
    CROSS_MAP_FEATURE_GRID,
    CROSS_RENDER_GRID_METRICS,
    CROSS_RENDER_SESSIONS,
    CROSS_TOUCH_RESPONSE_CURVES,
    SPATIAL_COMPARE_BOUNDARIES,
    SPATIAL_COMPARE_PROXIMAL_DISTAL,
    SPATIAL_COMPARE_TAP_STROKE,
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_EXTRACT_BOUNDARIES,
    SPATIAL_EXTRACT_RF_PROFILES,
    SPATIAL_TUNING_RF_METRICS,
    SPATIAL_MAP_BASELINE,
    SPATIAL_MAP_SINGLE_TOUCH,
    SPATIAL_CONFIGURE_SLIM_UV,
    SPATIAL_CONFIGURE_STROKE_AXIS,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    SPATIAL_SET_CAMERA,
    SPATIAL_TUNE_RF_CONTOURS,
    STIMULUS_ANALYSE_EFFICACY,
    STIMULUS_CLUSTER_TOUCHES,
    STIMULUS_COMPARE_CLUSTERS,
    STIMULUS_EXTRACT_FEATURES,
    STIMULUS_RENDER_RADAR,
    STIMULUS_COMPARE_SESSIONS,
    STIMULUS_RESPONSE_TUNING,
    STIMULUS_RESPONSE_INSTRUCTION_TUNING,
    TOUCH_COMPUTE_SERIES,
    TOUCH_PREPARE_SESSIONS,
    TOUCH_SUMMARIZE_BLOCKS,
    analysed_dir,
)

from analysis.pipeline import (
    collect_unique_session_dirs,
    discover_input_items,
    format_run_summary,
    run_pipeline_stages,
)
from analysis.pipeline.shared_constants import single_touch_npz_filename

# --- Module-level helpers ---

def _prepare_sessions_dirs(input_items: List[Tuple[Path, Path]]) -> Dict[Path, Path]:
    """Map each input item's ``database_path`` to its resolved ``touch_prepare_sessions`` folder."""
    return {
        Path(database_path): analysed_dir(database_path, TOUCH_PREPARE_SESSIONS)
        for _, database_path in input_items
    }


def _collect_unified_files(input_items: List[Tuple[Path, Path]]) -> List[Path]:
    """
    Reconstruct expected paths of touch-summary CSVs written by stimulus_extract_features.
    Scans all extraction profile subdirectories under ``analysed_dir(db, STIMULUS_EXTRACT_FEATURES)``.
    Returns deduplicated list of existing paths.
    """
    seen: set = set()
    unified_files = []
    for input_file, database_path in input_items:
        unified_root = analysed_dir(database_path, STIMULUS_EXTRACT_FEATURES)
        filename = input_file.name

        if "_semicontrolled_" in filename:
            prefix = filename.split("_semicontrolled_")[0]
            new_filename = f"{prefix}_semicontrolled_touch_summary.csv"
        else:
            new_filename = f"{input_file.stem}_touch_summary.csv"

        for profile_dir in sorted(unified_root.glob("*")):
            if not profile_dir.is_dir():
                continue
            candidate = profile_dir / new_filename
            if candidate.exists() and candidate not in seen:
                seen.add(candidate)
                unified_files.append(candidate)

    return unified_files


# --- Processing Flows ---

@flow(name="touch_summarize_blocks")
def touch_summarize_blocks_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
) -> List[Path]:
    """
    STEP 1: Session Block Summary.
    Reads all aggregated session CSVs and writes a single combined CSV
    (``4_analysed/0_foundation/10_summarize_blocks/session_block_summary.csv``) with one row per block,
    describing block IDs, trial counts, and trial ID lists.
    """
    print(f"[Batch Analysis] Generating session block summary for {len(input_items)} item(s)...")

    if not input_items:
        logging.warning("No input items provided for session block summary.")
        return []

    input_paths = [item[0] for item in input_items]
    anchor_db_path = input_items[0][1]

    output_dir = analysed_dir(anchor_db_path, TOUCH_SUMMARIZE_BLOCKS)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "session_block_summary.csv"

    try:
        result_path = generate_session_summary(
            input_paths=input_paths,
            output_path=output_path,
            force=force_processing,
        )
        return [result_path]
    except Exception as exc:
        logging.error(f"Failed to generate session block summary: {exc}")
        return []


@flow(name="spatial_map_baseline")
def spatial_map_baseline_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    show_interactive: bool = False,
    projection_method: str = None,
    save_diagnostics: bool = False,
    contact_depth_field: Optional[dict] = None,
) -> List[Path]:
    """
    Simple RF mapping: raw spike-position CSV + forearm heatmap per session.
    Runs before feature extraction — no dependency on clustering or extraction.
    Output: ``4_analysed/2_spatial/30_map_baseline/<session_id>/``
    """
    print(f"[Batch Analysis] Running simple RF mapping for {len(input_items)} item(s)...")
    if not input_items:
        return []
    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, SPATIAL_MAP_BASELINE)
    return run_simple_rf_mapping(
        input_items=input_items,
        output_dir=output_dir,
        force=force_processing,
        show_interactive=show_interactive,
        projection_method=projection_method,
        save_diagnostics=save_diagnostics,
        camera_settings_dir=analysed_dir(database_path, SPATIAL_SET_CAMERA),
        slim_uv_cache_dir=analysed_dir(database_path, SPATIAL_PRECOMPUTE_SLIM_UV),
        contact_depth_field=contact_depth_field,
    )


@flow(name="spatial_configure_slim_uv")
def spatial_configure_slim_uv_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    interactive: bool = True,
    mesh_method: str = "bpa",
    max_edge_mm: float = 0.0,
    n_iter: int = 40,
    save_diagnostics: bool = True,
    clean_steps: dict | None = None,
) -> None:
    """Launch the per-session SLIM UV config GUI for sessions missing a config.

    For each session, checks whether
    ``analysed_dir(db, SPATIAL_CONFIGURE_SLIM_UV)/<session_id>/slim_uv_config.yaml``
    already exists. Sessions that already have a config
    are skipped (unless ``force_processing`` is True, which forces the GUI for
    every session). The GUI saves per-session YAML configs consumed by
    ``precompute_forearm_slim_uv_flow``.

    When ``interactive`` is False the flow is a no-op: sessions without a
    config will simply fall back to DAG defaults in the precompute step.
    """
    if not input_items:
        return

    if not interactive:
        print(
            "[SLIM UV Config] interactive=false — skipping GUI; sessions "
            "without a per-session YAML will use DAG defaults."
        )
        return

    if force_processing:
        missing_items = list(input_items)
        print(
            f"[SLIM UV Config] force_processing=true — launching viewer for "
            f"all {len(missing_items)} session(s)."
        )
    else:
        missing_items = []
        for csv_path, db_path in input_items:
            session_id = session_id_from_path(csv_path)
            cfg_path = config_path_for_session(
                analysed_dir(db_path, SPATIAL_CONFIGURE_SLIM_UV),
                session_id,
            )
            if not cfg_path.exists():
                missing_items.append((csv_path, db_path))

        if not missing_items:
            print(
                f"[SLIM UV Config] All {len(input_items)} session(s) already "
                "have slim_uv_config.yaml — skipping. "
                "Set force_processing=true to re-open."
            )
            return

        print(
            f"[SLIM UV Config] {len(missing_items)}/{len(input_items)} "
            "session(s) missing per-session config — launching viewer."
        )

    dag_defaults = {
        "mesh_method": mesh_method,
        "max_edge_mm": float(max_edge_mm),
        "n_iter": int(n_iter),
        "save_diagnostics": bool(save_diagnostics),
        "clean_steps": clean_steps or {},
    }

    launch_slim_uv_config_viewer(missing_items, dag_defaults)


@flow(name="spatial_precompute_slim_uv")
def spatial_precompute_slim_uv_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    n_iter: int = 40,
    save_diagnostics: bool = False,
    interactive: bool = False,
    clean_steps: dict | None = None,
    mesh_method: str = "bpa",
    max_edge_mm: float | None = None,
    *,
    max_degenerate_faces_removed: int,
) -> List[Path]:
    """Precompute and cache SLIM UV maps for all sessions.

    For each session, loads the forearm PLY (via load_or_build_forearm_mesh)
    and the single-touch RF maps NPZ (from spatial_map_single_touch output), runs
    SLIM, and caches the UV map as
    ``analysed_dir(db, SPATIAL_PRECOMPUTE_SLIM_UV)/<session_id>/<session_id>_slim_uv.npz``.

    The UV origin (center_vid) is placed at the single contacted vertex with
    the highest TOTAL IFF — each vertex's per-touch mean IFF summed over all
    single touches — snapped to the nearest cleaned-mesh vertex. A tie for the
    maximum raises rather than picking one arbitrarily.

    Per-session ``slim_uv_config.yaml`` files written by
    ``spatial_configure_slim_uv_flow`` override the DAG-level params on a
    session-by-session basis.  Missing per-session YAML legitimately falls
    back to DAG defaults (designed behaviour per the plan).
    """
    from analysis.receptive_field_mapping.surface.forearm_slim_uv import (
        precompute_forearm_slim_uv as _precompute,
    )
    from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply
    from analysis.touch_analytics.pipeline_shared import session_id_from_path
    from _vendor.should_process_task import should_process_task

    print(f"[SLIM UV] Precomputing SLIM UV maps for {len(input_items)} item(s)...")
    if not input_items:
        return []

    results: List[Path] = []

    for csv_path, db_path in input_items:
        session_id = session_id_from_path(csv_path)

        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise ValueError(
                f"[SLIM UV] {session_id}: forearm PLY not found in {csv_path.parent} — "
                "run forearm extraction first."
            )

        # SLIM UV always anchors on the peak total-IFF vertex built from the
        # per-touch mean-IFF maps — use the mean NPZ.
        rf_maps_npz = (
            analysed_dir(db_path, SPATIAL_MAP_SINGLE_TOUCH)
            / session_id / single_touch_npz_filename("mean")
        )

        output_dir = analysed_dir(db_path, SPATIAL_PRECOMPUTE_SLIM_UV) / session_id
        output_dir.mkdir(parents=True, exist_ok=True)
        cache_path = output_dir / f"{session_id}_slim_uv.npz"

        cfg_path = config_path_for_session(
            analysed_dir(db_path, SPATIAL_CONFIGURE_SLIM_UV), session_id,
        )
        if cfg_path.exists():
            cfg = load_slim_uv_config(cfg_path)
            logging.info(
                f"[SLIM UV] {session_id}: using per-session config from {cfg_path}"
            )
            session_mesh_method = cfg.mesh_method
            session_max_edge_mm = None if cfg.max_edge_mm == 0.0 else cfg.max_edge_mm
            session_clean_steps = cfg.clean_steps.to_dict()
            session_n_iter = cfg.n_iter
            session_save_diagnostics = cfg.save_diagnostics
        else:
            logging.info(
                f"[SLIM UV] {session_id}: no per-session config; using DAG defaults"
            )
            session_mesh_method = mesh_method
            session_max_edge_mm = (
                None if (max_edge_mm is None or max_edge_mm == 0.0) else max_edge_mm
            )
            session_clean_steps = clean_steps or None
            session_n_iter = n_iter
            session_save_diagnostics = save_diagnostics

        # Build the expected config hash for staleness comparison against the NPZ.
        make_default_kwargs: dict = {
            "mesh_method": session_mesh_method,
            "max_edge_mm": (
                0.0 if session_max_edge_mm is None else float(session_max_edge_mm)
            ),
            "n_iter": int(session_n_iter),
            "save_diagnostics": bool(session_save_diagnostics),
        }
        if session_clean_steps:
            make_default_kwargs["clean_steps"] = session_clean_steps
        expected_cfg = make_default_config(session_id, **make_default_kwargs)
        expected_hash = compute_config_hash(expected_cfg)

        if not should_process_task(
            input_paths=[forearm_ply_path, rf_maps_npz],
            output_paths=[cache_path],
            force=force_processing,
        ):
            _force_for_config_change = False
            if cache_path.exists():
                try:
                    import numpy as _np
                    _cached_data = _np.load(cache_path, allow_pickle=False)
                    _cached_hash = (
                        str(_cached_data['config_hash'])
                        if 'config_hash' in _cached_data.files else ""
                    )
                    if _cached_hash != expected_hash:
                        print(
                            f"[SLIM UV] {session_id}: config_hash changed "
                            f"({_cached_hash!r} → {expected_hash!r}) — forcing recompute."
                        )
                        _force_for_config_change = True
                except Exception as _exc:
                    print(
                        f"[SLIM UV] {session_id}: could not read cached config_hash "
                        f"({_exc}) — forcing recompute."
                    )
                    _force_for_config_change = True
            if not _force_for_config_change:
                print(f"[SLIM UV] {session_id}: up-to-date, skipping.")
                results.append(cache_path)
                continue

        camera_settings_dir = analysed_dir(db_path, SPATIAL_SET_CAMERA)
        print(
            f"[SLIM UV] {session_id}: computing SLIM UV map "
            f"(n_iter={session_n_iter}, mesh_method={session_mesh_method!r})..."
        )
        try:
            result = _precompute(
                forearm_ply_path=forearm_ply_path,
                rf_maps_npz=rf_maps_npz,
                cache_path=cache_path,
                n_iter=session_n_iter,
                save_diagnostics=session_save_diagnostics,
                camera_settings_dir=camera_settings_dir if session_save_diagnostics else None,
                interactive=interactive,
                clean_steps=session_clean_steps,
                mesh_method=session_mesh_method,
                max_edge_mm=session_max_edge_mm,
                session_id=session_id,
                max_degenerate_faces_removed=max_degenerate_faces_removed,
            )
        except Exception as exc:
            # Re-raise with the session id: the core's messages are session-agnostic.
            raise RuntimeError(
                f"[SLIM UV] {session_id}: SLIM UV precompute failed — "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        print(f"[SLIM UV] {session_id}: cached → {result.name}")
        results.append(result)

    return results


@flow(name="spatial_map_single_touch")
def spatial_map_single_touch_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    neuron_mode: str = "iff",
    preparation_dir: Optional[Path] = None,
    contact_depth_field: Optional[dict] = None,
    *,
    depth_weight_alpha: float,
) -> List[Path]:
    """Per-touch RF mapping: accumulate per-vertex neuron values for every single touch.

    Reads the prepared CSV produced by ``touch_prepare_sessions`` via
    ``load_playback_data()``, accumulates IFF or spike values per forearm vertex
    for each touch event, and saves results as a sparse ``.npz`` file.
    Output: ``4_analysed/2_spatial/10_map_single_touch/<session_id>/``

    ``depth_weight_alpha`` is **keyword-only and required**: it is the exponent of
    the per-contact-point depth weighting and there is no default at any level of
    the call chain, so a missing value is a ``TypeError`` here rather than a
    silently-assumed ``1.0`` inside the estimator.
    """
    print(f"[Batch Analysis] Running single-touch RF mapping for {len(input_items)} item(s)...")
    if not input_items:
        return []
    output_dir = analysed_dir(input_items[0][1], SPATIAL_MAP_SINGLE_TOUCH)
    return run_single_touch_rf_mapping(
        input_items=input_items,
        output_dir=output_dir,
        force=force_processing,
        neuron_mode=neuron_mode,
        preparation_dir=preparation_dir,
        contact_depth_field=contact_depth_field,
        depth_weight_alpha=depth_weight_alpha,
    )


@flow(name="spatial_configure_stroke_axis")
def spatial_configure_stroke_axis_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    interactive: bool = True,
) -> None:
    """Launch the per-session manual stroke-axis GUI.

    For each session, opens a 2D-UV viewer that shows the single-touch stroke
    motion arrows coloured by their current proximal/distal label with an
    editable, auto-initialised stroke axis, lets the researcher swap labels /
    redraw the axis, and persists one
    ``analysed_dir(db, SPATIAL_CONFIGURE_STROKE_AXIS)/<session>/<session>_stroke_axis.json``
    on "Validate". Consumed by ``spatial_build_response_fields`` when its
    ``use_manual_stroke_axis`` toggle is enabled, so the corrected labels
    propagate to contour tuning, boundary extraction, and the proximal/distal
    comparison.

    The node is a **manual GUI**: when ``interactive`` is False the flow is a
    no-op (per plan — there is no batch axis inference). When ``force_processing``
    is False, sessions that already have a saved stroke-axis JSON are skipped and
    the GUI only opens for sessions still missing one; set ``force_processing``
    True to re-open the GUI for every session.
    """
    if not input_items:
        return

    if not interactive:
        print(
            "[Stroke Axis] interactive=false — skipping GUI; "
            "spatial_build_response_fields keeps its current (3D) labels unless "
            "use_manual_stroke_axis is enabled with existing JSONs."
        )
        return

    from analysis.receptive_field_mapping.data.rf_stroke_axis_io import (
        stroke_axis_path,
    )

    if force_processing:
        missing_items = list(input_items)
        print(
            f"[Stroke Axis] force_processing=true — launching viewer for all "
            f"{len(missing_items)} session(s)."
        )
    else:
        missing_items = []
        for csv_path, db_path in input_items:
            session_id = session_id_from_path(csv_path)
            json_path = stroke_axis_path(
                analysed_dir(db_path, SPATIAL_CONFIGURE_STROKE_AXIS), session_id,
            )
            if not json_path.exists():
                missing_items.append((csv_path, db_path))

        if not missing_items:
            print(
                f"[Stroke Axis] All {len(input_items)} session(s) already have a "
                "stroke-axis JSON — skipping. Set force_processing=true to re-open."
            )
            return

        print(
            f"[Stroke Axis] {len(missing_items)}/{len(input_items)} session(s) "
            "missing a stroke-axis JSON — launching viewer."
        )

    launch_stroke_axis_viewer(missing_items, dag_defaults={})


@flow(name="spatial_build_response_fields")
def spatial_build_response_fields_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    iff_metric: str = "mean",
    use_manual_stroke_axis: bool = False,
    contact_depth_field: Optional[dict] = None,
) -> None:
    """Materialise the param-free per-(session, gesture) response fields.

    For each session, computes the parameter-independent raw heatmaps, unique
    touch counts, touch counts, and the raw SLIM mesh purely from the upstream
    single-touch RF NPZ + SLIM UV cache + merged CSV/PLY, and saves them to
    ``4_analysed/2_spatial/40_build_response_fields/<session>/<session>_response_fields.npz``.
    Idempotent via an mtime gate on the NPZ. Both ``spatial_tune_rf_contours``
    and ``spatial_extract_boundaries`` consume these shared fields.

    When ``use_manual_stroke_axis`` is True, each session's proximal/distal labels
    are overwritten from the manually drawn UV stroke axis
    (``spatial_configure_stroke_axis``) before the fields are built, so the
    correction propagates into the NPZ heatmaps (raises ``FileNotFoundError`` if a
    session's stroke-axis JSON is absent — no silent fallback).
    """
    print(f"[Batch Analysis] Building population response fields for {len(input_items)} item(s)...")
    if not input_items:
        return

    if iff_metric == "both":
        raise ValueError(
            "spatial_build_response_fields_flow: iff_metric='both' is not supported "
            "— the response-fields NPZ path carries no metric suffix. Set iff_metric "
            "to 'mean' or 'max'."
        )

    output_dir = analysed_dir(input_items[0][1], SPATIAL_BUILD_RESPONSE_FIELDS)
    run_response_field_generation(
        input_items=input_items,
        force_processing=force_processing,
        output_dir=output_dir,
        iff_metric=iff_metric,
        use_manual_stroke_axis=use_manual_stroke_axis,
        contact_depth_field=contact_depth_field,
    )


@flow(name="spatial_extract_boundary")
def spatial_extract_boundary_flow(
    input_items: List[Tuple[Path, Path]],
    method: str,
    method_params: dict,
    force_processing: bool = False,
    neuron_mode: str = "iff",
    iff_metric: str = "mean",
    min_overlap_pct: float = 25.0,
    median_filter_size: int | None = None,
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    flip_u: bool = False,
    contour_color: str = "red",
    circular_crop_margin: float = 0.0,
    use_tuned_params: bool = False,
    contact_depth_field: Optional[dict] = None,
    use_manual_stroke_axis: Optional[bool] = None,
) -> None:
    """Run ONE registry boundary method (``method``) across all sessions.

    Generic, method-blind fan-out flow: one DAG node per registered method points
    here with a distinct ``method`` + ``method_params`` (that method's declared
    schema values, read generically from its node's options). Dispatch is through
    the registry inside :func:`run_population_response_field_extraction` — this flow
    never branches on the method string.

    Each method writes/renders its own per-method folder
    ``4_analysed/2_spatial/50_extract_boundaries/iff_<metric>/<session_id>/<method>/`` so
    running several methods produces non-overlapping trees.

    When ``use_tuned_params`` is True, each session/gesture regenerates its contour
    from the per-combination JSON written by ``spatial_tune_rf_contours`` (the tuned
    overrides are applied only where the active method's schema declares the key).
    """
    print(
        f"[Batch Analysis] Extracting '{method}' population response field "
        f"boundaries for {len(input_items)} item(s)..."
    )
    if not input_items:
        return

    from analysis.receptive_field_mapping.data.rf_contour_params_io import (
        contour_params_root,
    )

    metrics = ["mean", "max"] if iff_metric == "both" else [iff_metric]
    for metric in metrics:
        output_dir = analysed_dir(input_items[0][1], SPATIAL_EXTRACT_BOUNDARIES) / f"iff_{metric}"
        contour_params_dir = (
            contour_params_root(
                analysed_dir(input_items[0][1], SPATIAL_TUNE_RF_CONTOURS), metric,
            )
            if use_tuned_params else None
        )
        run_population_response_field_extraction(
            session_configs=input_items,
            neuron_mode=neuron_mode,
            output_dir=output_dir,
            boundary_method=method,
            method_params=method_params,
            contact_depth_field=contact_depth_field,
            min_overlap_pct=min_overlap_pct,
            force_processing=force_processing,
            median_filter_size=median_filter_size,
            heatmap_space=heatmap_space,
            cmap=cmap,
            iff_metric=metric,
            flip_u=flip_u,
            contour_color=contour_color,
            circular_crop_margin=circular_crop_margin,
            contour_params_dir=contour_params_dir,
            use_manual_stroke_axis=use_manual_stroke_axis,
        )


@flow(name="spatial_extract_boundaries")
def spatial_extract_boundaries_flow(
    input_items: List[Tuple[Path, Path]],
    enabled_methods: List[str],
    force_processing: bool = False,
    iff_metric: str = "mean",
) -> None:
    """Fan-in BARRIER for the per-method boundary nodes — performs NO extraction.

    Its sole role is to be the join point downstream consumers depend on: it runs
    only after every enabled ``spatial_extract_boundary__<method>`` node has
    completed (the DAG ``depends_on`` gate). As a light integrity check it verifies
    that each enabled method produced its per-session run sentinel, failing loudly
    (fail-fast) if a depended-on method left nothing behind. It is method-blind:
    ``enabled_methods`` is supplied by the wiring (the set of enabled method nodes),
    and the check only tests for a path built from the method-name string — it never
    inspects algorithm internals.
    """
    if not input_items:
        return
    if not enabled_methods:
        raise ValueError(
            "spatial_extract_boundaries (barrier): no enabled boundary method nodes "
            "were supplied — at least one 'spatial_extract_boundary__<method>' node "
            "must be enabled for downstream consumers to run."
        )
    if iff_metric == "both":
        raise ValueError(
            "spatial_extract_boundaries (barrier): iff_metric='both' is not "
            "supported — set it to 'mean' or 'max' (matching the method nodes)."
        )

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, SPATIAL_EXTRACT_BOUNDARIES) / f"iff_{iff_metric}"

    missing: List[str] = []
    for csv_path, _db in input_items:
        session_id = session_id_from_path(Path(csv_path))
        session_root_dir = boundary_session_output_dir(output_dir, session_id)
        for method in enabled_methods:
            method_dir = boundary_method_output_dir(session_root_dir, method)
            sentinel = boundary_sentinel_path(method_dir, session_id)
            if not sentinel.exists():
                missing.append(str(sentinel))

    if missing:
        raise FileNotFoundError(
            "spatial_extract_boundaries (barrier): the following enabled boundary "
            "method(s) produced no output sentinel — the join cannot resolve:\n  "
            + "\n  ".join(missing)
        )
    print(
        f"[Boundary Barrier] all {len(enabled_methods)} enabled method(s) produced "
        f"output for {len(input_items)} session(s) — downstream may run."
    )


@flow(name="spatial_tune_rf_contours")
def spatial_tune_rf_contours_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    interactive: bool = True,
    iff_metric: str = "mean",
    min_overlap_pct: float = 25.0,
    median_filter_size: int = 1,
    radial_gauss_sigma: float = 8.0,
    radial_hess_sigma: float = 5.0,
    radial_envelope_smooth_sigma: float = 1.5,
) -> None:
    """Launch the per-(session, gesture) RF-contour tuning GUI for missing combos.

    For each session, resolves the shared param-free response-fields NPZ produced
    by ``spatial_build_response_fields`` under
    ``spatial_build_response_fields/<session>/`` (no iff-metric subfolder) and,
    for every gesture subset in the NPZ ``gesture_types``, checks whether a
    per-combination ``<session>_<gesture>_contour_params.json`` already exists
    under ``spatial_tune_rf_contours/iff_<metric>/``. Sessions that already have a
    JSON for every gesture are skipped (unless ``force_processing`` is True,
    which re-opens the GUI for every session). The GUI saves one JSON per
    (session, gesture) on "Validate"; those JSONs are consumed by
    ``spatial_extract_boundaries`` when ``use_tuned_params`` is enabled.

    When ``interactive`` is False the flow is a no-op: ``spatial_extract_boundaries``
    simply falls back to its global DAG parameters.
    """
    if not input_items:
        return

    if not interactive:
        print(
            "[RF Contour Tuning] interactive=false — skipping GUI; "
            "spatial_extract_boundaries will use its global DAG parameters."
        )
        return

    if iff_metric == "both":
        raise ValueError(
            "spatial_tune_rf_contours_flow: iff_metric='both' is not supported — "
            "the tuner operates on a single metric NPZ. Set iff_metric to 'mean' "
            "or 'max'."
        )

    import numpy as _np
    from analysis.receptive_field_mapping.data.rf_contour_params_io import (
        contour_params_root,
        contour_params_path,
    )

    def _response_fields_npz(db_path: Path, session_id: str) -> Path:
        return (
            analysed_dir(db_path, SPATIAL_BUILD_RESPONSE_FIELDS)
            / session_id / f"{session_id}_response_fields.npz"
        )

    if force_processing:
        missing_items = list(input_items)
        print(
            f"[RF Contour Tuning] force_processing=true — launching viewer for "
            f"all {len(missing_items)} session(s)."
        )
    else:
        missing_items = []
        for csv_path, db_path in input_items:
            session_id = session_id_from_path(csv_path)
            npz_path = _response_fields_npz(db_path, session_id)
            if not npz_path.exists():
                raise ValueError(
                    f"spatial_tune_rf_contours_flow: response-fields NPZ not found "
                    f"for session '{session_id}': {npz_path}. "
                    "Run spatial_build_response_fields first."
                )
            with _np.load(npz_path, allow_pickle=True) as d:
                gesture_keys = [str(g) for g in d["gesture_types"]]
            root = contour_params_root(
                analysed_dir(db_path, SPATIAL_TUNE_RF_CONTOURS), iff_metric,
            )
            all_present = all(
                contour_params_path(root, session_id, gtype).exists()
                for gtype in gesture_keys
            )
            if not all_present:
                missing_items.append((csv_path, db_path))

        if not missing_items:
            print(
                f"[RF Contour Tuning] All {len(input_items)} session(s) already have "
                "tuned contour params for every gesture — skipping. "
                "Set force_processing=true to re-open."
            )
            return

        print(
            f"[RF Contour Tuning] {len(missing_items)}/{len(input_items)} session(s) "
            "missing at least one (session, gesture) contour params JSON — "
            "launching viewer."
        )

    dag_defaults = {
        "iff_metric": iff_metric,
        "min_overlap_pct": float(min_overlap_pct),
        "median_filter_size": int(median_filter_size),
        "radial_gauss_sigma": float(radial_gauss_sigma),
        "radial_hess_sigma": float(radial_hess_sigma),
        "radial_envelope_smooth_sigma": float(radial_envelope_smooth_sigma),
    }

    launch_rf_contour_tuning_viewer(missing_items, dag_defaults)


@flow(name="spatial_compare_boundaries")
def spatial_compare_boundaries_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    iff_metric: str = "mean",
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    contour_color: str = "red",
    neuron_summary_xlsx: Optional[str] = None,
    circular_crop_margin: float = 0.0,
) -> None:
    """Aggregate RF boundary metrics across sessions and render comparison visuals.

    Reads per-session NPZ files produced by spatial_extract_boundaries,
    builds a summary CSV, and renders UV contour overlays, per-gesture metric panels,
    and session-x-gesture heatmaps (per method), plus one per-session overlay of every
    method's 'all' RF outline (all_methods/circular_crops/<sid>/).
    Output: 4_analysed/2_spatial/60_compare_boundaries/iff_<iff_metric>/
    """
    print(f"[Batch Analysis] Comparing session RF boundaries for {len(input_items)} item(s)...")
    if not input_items:
        return

    xlsx_path = Path(neuron_summary_xlsx) if neuron_summary_xlsx is not None else None
    metrics = ["mean", "max"] if iff_metric == "both" else [iff_metric]
    for metric in metrics:
        output_dir = analysed_dir(input_items[0][1], SPATIAL_COMPARE_BOUNDARIES) / f"iff_{metric}"
        run_session_rf_boundary_comparison(
            session_configs=input_items,
            output_dir=output_dir,
            force_processing=force_processing,
            iff_metric=metric,
            heatmap_space=heatmap_space,
            cmap=cmap,
            contour_color=contour_color,
            neuron_summary_xlsx=xlsx_path,
            circular_crop_margin=circular_crop_margin,
        )


@flow(name="spatial_compare_proximal_distal")
def spatial_compare_proximal_distal_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    iff_metric: str = "mean",
    contour_color: str = "red",
    neuron_summary_xlsx: Optional[str] = None,
    circular_crop_margin: float = 0.0,
) -> None:
    """Compare RF properties between proximal and distal strokes across sessions.

    Reads per-session NPZ files produced by spatial_extract_boundaries,
    renders per-session center-marked heatmap PNGs, and produces a cross-session
    aggregate scatter plot and summary CSV.
    Output: 4_analysed/2_spatial/60_compare_proximal_distal/iff_<iff_metric>/
    """
    print(f"[Batch Analysis] Comparing proximal-distal RF properties for {len(input_items)} item(s)...")
    if not input_items:
        return

    xlsx_path = Path(neuron_summary_xlsx) if neuron_summary_xlsx is not None else None
    metrics = ["mean", "max"] if iff_metric == "both" else [iff_metric]
    for metric in metrics:
        output_dir = analysed_dir(input_items[0][1], SPATIAL_COMPARE_PROXIMAL_DISTAL) / f"iff_{metric}"
        run_proximal_distal_comparison(
            session_configs=input_items,
            output_dir=output_dir,
            force_processing=force_processing,
            heatmap_space=heatmap_space,
            cmap=cmap,
            iff_metric=metric,
            contour_color=contour_color,
            neuron_summary_xlsx=xlsx_path,
            circular_crop_margin=circular_crop_margin,
        )


@flow(name="spatial_compare_tap_stroke")
def spatial_compare_tap_stroke_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    iff_metric: str = "mean",
    contour_color: str = "red",
    neuron_summary_xlsx: Optional[str] = None,
    circular_crop_margin: float = 0.0,
) -> None:
    """Compare RF properties between tap and stroke gestures across sessions.

    Reads per-session NPZ files produced by spatial_extract_boundaries,
    renders per-session center-marked heatmap PNGs, and produces cross-session
    aggregate figures and summary CSV.
    Output: 4_analysed/2_spatial/60_compare_tap_stroke/iff_<iff_metric>/
    """
    print(f"[Batch Analysis] Comparing tap-stroke RF properties for {len(input_items)} item(s)...")
    if not input_items:
        return

    xlsx_path = Path(neuron_summary_xlsx) if neuron_summary_xlsx is not None else None
    metrics = ["mean", "max"] if iff_metric == "both" else [iff_metric]
    for metric in metrics:
        output_dir = analysed_dir(input_items[0][1], SPATIAL_COMPARE_TAP_STROKE) / f"iff_{metric}"
        run_tap_stroke_comparison(
            session_configs=input_items,
            output_dir=output_dir,
            force_processing=force_processing,
            heatmap_space=heatmap_space,
            cmap=cmap,
            iff_metric=metric,
            contour_color=contour_color,
            neuron_summary_xlsx=xlsx_path,
            circular_crop_margin=circular_crop_margin,
        )


@flow(name="spatial_extract_rf_profiles")
def spatial_extract_rf_profiles_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    iff_metric: str = "mean",
) -> None:
    """Extract 1D RF profiles and boundary crossings from population heatmap grids."""
    print(f"[Batch Analysis] Extracting RF profiles for {len(input_items)} item(s)...")
    if not input_items:
        return

    metrics = ["mean", "max"] if iff_metric == "both" else [iff_metric]
    for metric in metrics:
        output_dir = analysed_dir(input_items[0][1], SPATIAL_EXTRACT_RF_PROFILES)
        run_rf_profile_extraction(
            session_configs=input_items,
            output_dir=output_dir,
            force_processing=force_processing,
            iff_metric=metric,
        )


@flow(name="cross_map_feature_grid")
def cross_map_feature_grid_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    neuron_mode: str = "iff",
    per_gesture_type: bool = True,
    vertex_threshold_ratio: float = 0.25,
    features: Optional[dict] = None,
    compute_baseline: bool = True,
    grid_groups: Optional[dict] = None,
    iff_metric: str = "mean",
    contact_depth_field: Optional[dict] = None,
) -> List[Path]:
    """Systematic RF population mapping via feature-space grid sweep.

    For each session, builds an N-dimensional grid over configured touch features,
    filters touches per cell, averages their single-touch RF maps, and saves
    one NPZ per cell grid (or per gesture type if configured).
    Output: ``4_analysed/4_cross/10_map_feature_grid/<session_id>/`` (flat, backward compat)
    or ``4_analysed/4_cross/10_map_feature_grid/<group_name>/<session_id>/`` (when grid_groups).
    """
    print(f"[Batch Analysis] Running population RF grid for {len(input_items)} item(s)...")
    if not input_items:
        return []

    # Resolve enabled groups or fall back to flat params for backward compat.
    if grid_groups:
        enabled_groups = {
            name: cfg
            for name, cfg in grid_groups.items()
            if cfg.get("enabled", True)
        }
        if not enabled_groups:
            logging.info("cross_map_feature_grid_flow: all grid groups are disabled — skipping.")
            return []
    else:
        # Backward compat: wrap flat params into a single anonymous group.
        if features is None:
            raise ValueError(
                "cross_map_feature_grid_flow: 'features' config is required — "
                "define at least one feature in the DAG config."
            )
        enabled_groups = {None: {
            "features": features,
            "neuron_mode": neuron_mode,
            "per_gesture_type": per_gesture_type,
            "vertex_threshold_ratio": vertex_threshold_ratio,
            "compute_baseline": compute_baseline,
        }}

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, CROSS_MAP_FEATURE_GRID)
    touch_features_dir = analysed_dir(database_path, STIMULUS_EXTRACT_FEATURES)
    if not touch_features_dir.is_dir():
        raise FileNotFoundError(
            "cross_map_feature_grid_flow: touch-feature folder not found — the grid features "
            "come from 'stimulus_extract_features' output; run it first: "
            f"{touch_features_dir}"
        )

    resolved_items = []
    for csv_path, db_path in input_items:
        session_id = session_id_from_path(csv_path)
        series_csv_path = (
            analysed_dir(db_path, TOUCH_COMPUTE_SERIES)
            / f'{session_id}_series_augmented.csv'
        )
        if not series_csv_path.exists():
            raise ValueError(
                f"cross_map_feature_grid_flow: series-augmented CSV not found for "
                f"session '{session_id}': {series_csv_path}"
            )
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise ValueError(
                f"cross_map_feature_grid_flow: forearm PLY not found for "
                f"session '{session_id}' in {csv_path.parent}"
            )
        npz_path = (
            analysed_dir(db_path, SPATIAL_MAP_SINGLE_TOUCH)
            / session_id / single_touch_npz_filename(iff_metric)
        )
        if not npz_path.exists():
            raise ValueError(
                f"cross_map_feature_grid_flow: {npz_path.name} not found for "
                f"session '{session_id}': {npz_path}. Run spatial_map_single_touch first."
            )
        resolved_items.append({
            "series_csv_path": series_csv_path,
            "npz_path": npz_path,
            "forearm_ply_path": forearm_ply_path,
            "session_id": session_id,
            "touch_features_dir": touch_features_dir,
            "depth_blocks_dir": depth_blocks_dir_for(
                csv_path.parent, contact_depth_field, "cross_map_feature_grid_flow"
            ),
        })

    all_results = []
    for group_name, group_cfg in enabled_groups.items():
        config = PopulationRFGridConfig(
            features=group_cfg["features"],
            neuron_mode=group_cfg.get("neuron_mode", neuron_mode),
            vertex_threshold_ratio=group_cfg.get("vertex_threshold_ratio", vertex_threshold_ratio),
            per_gesture_type=group_cfg.get("per_gesture_type", per_gesture_type),
            compute_baseline=group_cfg.get("compute_baseline", compute_baseline),
        )
        results = run_population_rf_grid(
            input_items=resolved_items,
            output_dir=output_dir,
            config=config,
            force=force_processing,
            group_name=group_name,
        )
        all_results.extend(results)
    return all_results


@flow(name="cross_extract_grid_metrics")
def cross_extract_grid_metrics_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    projection_method: str = "tangent_plane",
    grid_group_defs: dict = None,
) -> List[Path]:
    """Reduce per-gesture-type population RF grid NPZ files to scalar metric CSVs.

    Reads NPZ files produced by ``cross_map_feature_grid`` and computes per-cell
    scalar descriptors (IFF intensity, topographic, distributional, shape metrics).
    Output: ``4_analysed/4_cross/20_extract_grid_metrics/<session_id>/`` (flat, backward compat)
    or ``4_analysed/4_cross/20_extract_grid_metrics/<group_name>/<session_id>/`` (when grid_group_defs).
    """
    print(f"[Batch Analysis] Running population RF grid metrics for {len(input_items)} item(s)...")
    if not input_items:
        return []

    # Resolve enabled group names or fall back to [None] for backward compat.
    if grid_group_defs:
        enabled_group_names = [
            name for name, cfg in grid_group_defs.items()
            if cfg.get("enabled", True)
        ]
    else:
        enabled_group_names = [None]

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, CROSS_EXTRACT_GRID_METRICS)
    camera_settings_dir = analysed_dir(database_path, SPATIAL_SET_CAMERA)
    slim_uv_cache_dir = (
        analysed_dir(database_path, SPATIAL_PRECOMPUTE_SLIM_UV)
        if projection_method == 'slim' else None
    )

    config = PopulationRFGridMetricsConfig(projection_method=projection_method)

    all_results = []
    for group_name in enabled_group_names:
        resolved_items = []
        for csv_path, db_path in input_items:
            session_id = session_id_from_path(csv_path)
            forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
            if forearm_ply_path is None:
                raise ValueError(
                    f"cross_extract_grid_metrics_flow: forearm PLY not found for "
                    f"session '{session_id}' in {csv_path.parent}"
                )
            if group_name is not None:
                grid_dir = analysed_dir(db_path, CROSS_MAP_FEATURE_GRID) / group_name / session_id
            else:
                grid_dir = analysed_dir(db_path, CROSS_MAP_FEATURE_GRID) / session_id
            if not grid_dir.exists():
                raise ValueError(
                    f"cross_extract_grid_metrics_flow: population_rf_grid directory not found "
                    f"for session '{session_id}': {grid_dir}. Run cross_map_feature_grid first."
                )
            npz_files = list(grid_dir.glob("population_rf_grid_*.npz"))
            if not npz_files:
                raise ValueError(
                    f"cross_extract_grid_metrics_flow: no NPZ files found for session "
                    f"'{session_id}' in {grid_dir}. Run cross_map_feature_grid first."
                )
            resolved_items.append({
                "forearm_ply_path": forearm_ply_path,
                "grid_dir": grid_dir,
                "session_id": session_id,
            })
        results = run_population_rf_grid_metrics(
            input_items=resolved_items,
            output_dir=output_dir,
            config=config,
            force=force_processing,
            group_name=group_name,
            slim_uv_cache_dir=slim_uv_cache_dir,
            camera_settings_dir=camera_settings_dir,
        )
        all_results.extend(results)
    return all_results


@flow(name="cross_render_grid_metrics")
def cross_render_grid_metrics_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    extracted_features: list = None,
    grid_group_defs: dict = None,
) -> None:
    """Render per-metric heatmap PNGs from population RF grid metrics CSVs.

    Reads CSVs produced by ``cross_extract_grid_metrics`` and renders one PNG
    per IFF metric per session+gesture type into a metric-organized folder.
    Output: ``4_analysed/4_cross/30_render_grid_metrics/<metric>/`` (flat, backward compat)
    or ``4_analysed/4_cross/30_render_grid_metrics/<group_name>/<metric>/`` (when grid_group_defs).
    """
    print(f"[Batch Analysis] Visualizing population RF grid metrics for {len(input_items)} item(s)...")
    if not input_items:
        return

    # Resolve enabled group names or fall back to [None] for backward compat.
    if grid_group_defs:
        enabled_group_names = [
            name for name, cfg in grid_group_defs.items()
            if cfg.get("enabled", True)
        ]
    else:
        enabled_group_names = [None]

    database_path = input_items[0][1]

    resolved_items = []
    for csv_path, db_path in input_items:
        session_id = session_id_from_path(csv_path)
        resolved_items.append({"session_id": session_id})

    for group_name in enabled_group_names:
        if group_name is not None:
            output_dir = analysed_dir(database_path, CROSS_RENDER_GRID_METRICS) / group_name
            metrics_base_dir = analysed_dir(database_path, CROSS_EXTRACT_GRID_METRICS) / group_name
        else:
            output_dir = analysed_dir(database_path, CROSS_RENDER_GRID_METRICS)
            metrics_base_dir = analysed_dir(database_path, CROSS_EXTRACT_GRID_METRICS)
        run_population_rf_grid_metrics_visualization(
            input_items=resolved_items,
            output_dir=output_dir,
            force=force_processing,
            extracted_features=extracted_features,
            metrics_base_dir=metrics_base_dir,
        )


@flow(name="cross_render_sessions")
def cross_render_sessions_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    features: dict = None,
    neuron_mode: str = "iff",
    vertex_threshold_ratio: float = 0.25,
    metric_name: str = "mean_iff",
    projection_method: str = "tangent_plane",
    iff_metric: str = "mean",
    contact_depth_field: Optional[dict] = None,
) -> None:
    """Render cross-session comparison heatmaps from 1D population RF grids.

    Builds a 1D feature-space grid, computes RF metrics, and renders one PNG
    per gesture type with sessions on Y-axis and feature bins on X-axis.
    Output: ``analysed_dir(db, CROSS_RENDER_SESSIONS)/{grid,grid_metrics,session_comparison_heatmaps/<metric>}/``
    """
    print(f"[Batch Analysis] Visualizing session comparison for {len(input_items)} item(s)...")
    if not input_items:
        return

    if features is None:
        raise ValueError(
            "cross_render_sessions_flow: 'features' config is required — "
            "define exactly one feature in the DAG config."
        )

    database_path = input_items[0][1]
    touch_features_dir = analysed_dir(database_path, STIMULUS_EXTRACT_FEATURES)
    if not touch_features_dir.is_dir():
        raise FileNotFoundError(
            "cross_render_sessions_flow: touch-feature folder not found — the grid features "
            "come from 'stimulus_extract_features' output; run it first: "
            f"{touch_features_dir}"
        )

    resolved_items = []
    for csv_path, db_path in input_items:
        session_id = session_id_from_path(csv_path)
        series_csv_path = (
            analysed_dir(db_path, TOUCH_COMPUTE_SERIES)
            / f'{session_id}_series_augmented.csv'
        )
        if not series_csv_path.exists():
            raise ValueError(
                f"cross_render_sessions_flow: series-augmented CSV not found for "
                f"session '{session_id}': {series_csv_path}"
            )
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise ValueError(
                f"cross_render_sessions_flow: forearm PLY not found for "
                f"session '{session_id}' in {csv_path.parent}"
            )
        npz_path = (
            analysed_dir(db_path, SPATIAL_MAP_SINGLE_TOUCH)
            / session_id / single_touch_npz_filename(iff_metric)
        )
        if not npz_path.exists():
            raise ValueError(
                f"cross_render_sessions_flow: {npz_path.name} not found for "
                f"session '{session_id}': {npz_path}. Run spatial_map_single_touch first."
            )
        resolved_items.append({
            "depth_blocks_dir": depth_blocks_dir_for(
                csv_path.parent, contact_depth_field, "cross_render_sessions_flow"
            ),
            "series_csv_path": series_csv_path,
            "npz_path": npz_path,
            "forearm_ply_path": forearm_ply_path,
            "session_id": session_id,
            "touch_features_dir": touch_features_dir,
        })

    output_dir = analysed_dir(database_path, CROSS_RENDER_SESSIONS)
    run_session_comparison_visualization(
        input_items=resolved_items,
        output_dir=output_dir,
        features=features,
        metric_name=metric_name,
        neuron_mode=neuron_mode,
        vertex_threshold_ratio=vertex_threshold_ratio,
        projection_method=projection_method,
        force=force_processing,
        camera_settings_dir=analysed_dir(database_path, SPATIAL_SET_CAMERA),
    )


@flow(name="touch_prepare_sessions")
def touch_prepare_sessions_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    preparation: dict = None,
) -> List[Path]:
    """
    Stage 1: Per-session data preparation (block-ID synthesis + NaN-gap interpolation).
    Writes ``4_analysed/0_foundation/10_prepare_sessions/<session_id>_prepared.csv``.
    """
    print(f"[Batch Analysis] Running touch preparation for {len(input_items)} item(s)...")
    if not input_items:
        return []
    output_dir = analysed_dir(input_items[0][1], TOUCH_PREPARE_SESSIONS)
    return run_preparation(
        input_items=input_items,
        preparation_cfg=preparation or {},
        output_dir=output_dir,
        force=force_processing,
    )


@flow(name="touch_compute_series")
def touch_compute_series_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    transforms: dict = None,
    preparation_dir: Optional[Path] = None,
) -> List[Path]:
    """
    Stage 2a: Per-session series-level transforms (kinematics, pressure, MoS).
    Writes ``4_analysed/0_foundation/20_compute_series/<session>_series_augmented.csv``.
    """
    print(f"[Batch Analysis] Running touch series transforms for {len(input_items)} item(s)...")
    if not input_items:
        return []
    output_dir = analysed_dir(input_items[0][1], TOUCH_COMPUTE_SERIES)
    return run_series_transforms(
        input_items=input_items,
        transforms=transforms or {},
        output_dir=output_dir,
        force=force_processing,
        preparation_dir=preparation_dir,
    )


@flow(name="stimulus_extract_features")
def stimulus_extract_features_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    features: dict = None,
    series_dir: Optional[Path] = None,
    preparation_dir: Optional[Path] = None,
) -> List[Path]:
    """
    Stage 2b: Per-session feature extraction.
    Writes one CSV per (session, feature) to
    ``4_analysed/3_stimulus/10_extract_features/<feature>/<session>_touch_summary.csv``.
    """
    print(f"[Batch Analysis] Running touch feature extraction for {len(input_items)} item(s)...")
    if not input_items:
        return []
    feature_dict = features or {'max': {'enabled': True}}
    output_dir = analysed_dir(input_items[0][1], STIMULUS_EXTRACT_FEATURES)
    per_feature = run_feature_extraction(
        input_items=input_items,
        features=feature_dict,
        output_dir=output_dir,
        force=force_processing,
        series_dir=series_dir,
        preparation_dir=preparation_dir,
    )
    return [path for paths in per_feature.values() for path in paths]


@flow(name="stimulus_render_radar")
def stimulus_render_radar_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    radar_groups: dict = None,
) -> None:
    """
    Stage 2c: Per-session radar plots of touch feature distributions.
    Writes one PNG per gesture type + composite to
    ``4_analysed/3_stimulus/20_render_radar/<group_name>/<session_id>/``.
    """
    print(f"[Batch Analysis] Rendering touch feature radar plots for {len(input_items)} item(s)...")
    if not input_items:
        return
    output_dir = analysed_dir(input_items[0][1], STIMULUS_RENDER_RADAR)
    run_touch_feature_radar(
        session_configs=input_items,
        radar_groups=radar_groups,
        output_dir=output_dir,
        force_processing=force_processing,
    )


@flow(name="stimulus_compare_sessions")
def stimulus_compare_sessions_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    comparison_groups: Optional[dict] = None,
    plot_type: str = 'box_strip',
    neuron_summary_xlsx: Optional[str] = None,
) -> None:
    """Cross-session touch feature comparison plots.

    Pools per-session feature CSVs and renders box/violin/bar plots with all
    sessions on one figure, one PNG per feature per gesture type.
    Output: 4_analysed/3_stimulus/20_compare_sessions/{group_name}/
    """
    print(f"[Batch Analysis] Running stimulus session comparison for {len(input_items)} item(s)...")
    if not input_items:
        return
    output_dir = analysed_dir(input_items[0][1], STIMULUS_COMPARE_SESSIONS)
    run_stimulus_session_comparison(
        session_configs=input_items,
        comparison_groups=comparison_groups,
        output_dir=output_dir,
        plot_type=plot_type,
        force_processing=force_processing,
        neuron_summary_xlsx=Path(neuron_summary_xlsx) if neuron_summary_xlsx is not None else None,
    )


@flow(name="stimulus_response_tuning")
def stimulus_response_tuning_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    tuning_features: Optional[list] = None,
    n_bins: int = 20,
    clip_percentile: float = 1.0,
    response_metric: str = "iff_mean",
    smoothing_sigma: float = 0.0,
    overlap_ratio: float = 0.0,
    binning_strategy: str = "sliding_window",
    fit_degree: int = 1,
    dot_alpha: float = 0.35,
    show_fit_ci: bool = False,
    metadata_filename: str = "{session_id}_prepared.csv",
    count_category_by: Optional[dict] = None,
    secondary_color_by: Optional[dict] = None,
    normalize_per_neuron: bool = False,
    neuron_summary_xlsx: Optional[str] = None,
) -> None:
    """Per-feature response tuning curve plots across all sessions.

    Bins each selected touch feature into equal-width ranges, computes the
    requested response metric per bin, and renders dual Y-axis per-session PNGs
    plus cross-session overlay PNGs, faceted by gesture subset.
    Output: 4_analysed/3_stimulus/20_response_tuning/<subdir>/
    """
    print(f"[Batch Analysis] Rendering response tuning curves for {len(input_items)} item(s)...")
    if not input_items:
        return
    output_dir = analysed_dir(input_items[0][1], STIMULUS_RESPONSE_TUNING)
    run_response_tuning(
        session_config_paths=input_items,
        options={
            "tuning_features": tuning_features or [],
            "n_bins": n_bins,
            "clip_percentile": clip_percentile,
            "force_processing": force_processing,
            "response_metric": response_metric,
            "smoothing_sigma": smoothing_sigma,
            "overlap_ratio": overlap_ratio,
            "binning_strategy": binning_strategy,
            "fit_degree": fit_degree,
            "dot_alpha": dot_alpha,
            "show_fit_ci": show_fit_ci,
            "metadata_filename": metadata_filename,
            "count_category_by": count_category_by or {},
            "secondary_color_by": secondary_color_by or {},
            "normalize_per_neuron": normalize_per_neuron,
            "neuron_summary_xlsx": neuron_summary_xlsx,
        },
        output_base_dir=output_dir,
        metadata_dirs=_prepare_sessions_dirs(input_items),
    )


@flow(name="spatial_tuning_rf_metrics")
def spatial_tuning_rf_metrics_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    tuning_features: Optional[list] = None,
    gesture_subsets: Optional[list] = None,
    n_bins: int = 8,
    min_touches_per_bin: int = 5,
    fit_degrees: Optional[list] = None,
    vertex_threshold: float = 0.05,
    inflection_sigma: float = 4.0,
    clip_percentile: float = 1.0,
    dot_alpha: float = 0.7,
    iff_metric: str = "mean",
    neuron_summary_xlsx: Optional[str] = None,
    boundary_method: Optional[str] = None,
    contact_depth_field: Optional[dict] = None,
) -> None:
    """RF spatial tuning curves: RF boundary metrics vs binned stimulus parameters.

    ``boundary_method`` is required (``tasks.spatial_tuning_rf_metrics.options``;
    this stage computes its own per-bin boundary with ``gradient`` or
    ``inflection``) — ``None`` raises in :func:`run_spatial_tuning`.

    For each session × gesture subset × tuning feature, bins touches by the
    stimulus feature, computes a population RF heatmap per bin, extracts the
    inflection boundary, and renders 4-subplot scatter + fit figures
    (area_mm2, circularity, pca_aspect_ratio, pca_orientation_deg).
    Also renders cross-session overlay figures coloured by neuron type.
    Output: 4_analysed/4_cross/10_tuning_rf_metrics/{feature}/{gesture_subset}/
    """
    print(f"[Batch Analysis] Rendering RF spatial tuning curves for {len(input_items)} item(s)...")
    if not input_items:
        return
    output_dir = analysed_dir(input_items[0][1], SPATIAL_TUNING_RF_METRICS)
    run_spatial_tuning(
        session_config_paths=input_items,
        options={
            "tuning_features": tuning_features or [],
            "gesture_subsets": gesture_subsets or ["all", "tap", "stroke_proximal", "stroke_distal"],
            "n_bins": n_bins,
            "min_touches_per_bin": min_touches_per_bin,
            "fit_degrees": fit_degrees or [1, 2],
            "vertex_threshold": vertex_threshold,
            "inflection_sigma": inflection_sigma,
            "clip_percentile": clip_percentile,
            "force_processing": force_processing,
            "dot_alpha": dot_alpha,
            "iff_metric": iff_metric,
            "neuron_summary_xlsx": neuron_summary_xlsx,
            "boundary_method": boundary_method,
            "contact_depth_field": contact_depth_field,
        },
        output_base_dir=output_dir,
    )


@flow(name="stimulus_response_instruction_tuning")
def stimulus_response_instruction_tuning_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    tuning_categories: Optional[list] = None,
    iff_metric: str = "mean",
    clip_percentile: float = 1.0,
    metadata_filename: str = "{session_id}_prepared.csv",
    neuron_summary_xlsx: Optional[str] = None,
) -> None:
    """Per-instruction-level response bar charts across all sessions.

    Groups touches by designed metadata instruction levels, computes mean IFF
    per category, and renders per-session bar charts plus cross-session overlay
    dot-plots, faceted by gesture subset.
    Output: 4_analysed/3_stimulus/20_response_instruction_tuning/iff_{metric}/
    """
    print(f"[Batch Analysis] Rendering response instruction tuning for {len(input_items)} item(s)...")
    if not input_items:
        return
    output_dir = analysed_dir(input_items[0][1], STIMULUS_RESPONSE_INSTRUCTION_TUNING)
    run_response_instruction_tuning(
        session_config_paths=input_items,
        options={
            "tuning_categories": tuning_categories or [],
            "iff_metric": iff_metric,
            "clip_percentile": clip_percentile,
            "force_processing": force_processing,
            "metadata_filename": metadata_filename,
            "neuron_summary_xlsx": neuron_summary_xlsx,
        },
        output_base_dir=output_dir,
        metadata_dirs=_prepare_sessions_dirs(input_items),
    )


@flow(name="stimulus_cluster_touches")
def stimulus_cluster_touches_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    cluster_groups: Optional[dict] = None,
    feature_combinations: Optional[dict] = None,
    clustering_profiles: Optional[dict] = None,
    reduction: Optional[dict] = None,
    evaluation: Optional[dict] = None,
) -> List[Path]:
    """
    Stage 2: Global clustering on pooled feature CSVs.
    Discovers CSVs written by stimulus_extract_features, merges per group,
    and writes
    ``4_analysed/3_stimulus/20_cluster_touches/<group>/<clusterer>/pooled_touch_summary_clustered.csv``.
    """
    print(f"[Batch Analysis] Running touch clustering for {len(input_items)} item(s)...")
    if not input_items:
        return []
    extraction_dir = analysed_dir(input_items[0][1], STIMULUS_EXTRACT_FEATURES)
    output_dir = analysed_dir(input_items[0][1], STIMULUS_CLUSTER_TOUCHES)
    per_key = run_clustering(
        output_dir=output_dir,
        cluster_groups=cluster_groups,
        feature_combinations=feature_combinations,
        clustering_profiles=clustering_profiles,
        force=force_processing,
        extraction_dir=extraction_dir,
        reduction=reduction,
        evaluation=evaluation,
    )
    return [path for paths in per_key.values() for path in paths]


@flow(name="stimulus_compare_clusters")
def stimulus_compare_clusters_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    cluster_groups: list = None,
    cluster_group_defs: dict = None,
    feature_combinations: dict = None,
    clustering_profiles: dict = None,
    comparing_profiles: dict = None,
    min_instances_per_sensor: int = 5,
    min_sensor_types: int = 2,
) -> List[Path]:
    """
    Stage 3: Statistical comparison of sensor measurements across strata.
    Discovers clustered CSVs written by stimulus_cluster_touches and writes
    per-strategy result JSONs and a dispersion-weighted synthesis report.
    """
    print(f"[Batch Analysis] Running touch comparing for {len(input_items)} item(s)...")
    if not input_items:
        return []
    clustering_dir = analysed_dir(input_items[0][1], STIMULUS_CLUSTER_TOUCHES)
    output_dir = analysed_dir(input_items[0][1], STIMULUS_COMPARE_CLUSTERS)
    return run_comparing(
        output_dir=output_dir,
        cluster_groups=cluster_groups,
        cluster_group_defs=cluster_group_defs,
        feature_combinations=feature_combinations,
        clustering_profiles=clustering_profiles,
        comparing_profiles=comparing_profiles,
        min_instances_per_sensor=min_instances_per_sensor,
        min_sensor_types=min_sensor_types,
        force=force_processing,
        clustering_dir=clustering_dir,
    )


@flow(name="stimulus_analyse_efficacy")
def stimulus_analyse_efficacy_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False
) -> List[Path]:
    """
    STEP 3: Matrix Generation (Efficacy).
    Generates a matrix of AP efficacy into '4_analysed/3_stimulus/20_analyse_efficacy'.
    """
    print(f"[Batch Analysis - AP Efficacy] Generating Efficacy Matrix...")

    unified_files = _collect_unified_files(input_items)

    if unified_files:
        try:
            anchor_db_path = input_items[0][1]

            output_dir = analysed_dir(anchor_db_path, STIMULUS_ANALYSE_EFFICACY)
            output_dir.mkdir(parents=True, exist_ok=True)

            matrix_output_path = output_dir / "batch_ap_efficacy_matrix.csv"

            logging.info(f"Calling batch AP efficacy matrix generation. Output: {matrix_output_path}")
            # Delegate processing (and checks) to the function
            generate_ap_efficacy_matrix(
                unified_files,
                matrix_output_path,
                show=True,
                force=force_processing
            )
            return [matrix_output_path]
        except Exception as e:
            logging.error(f"Failed to generate AP matrix: {e}")
            return []
    else:
        logging.warning("No unified summary files found. Run 'unified_touch_analysis' first.")
        return []

@flow(name="cross_extract_cluster_rf")
def cross_extract_cluster_rf_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    cluster_groups: list = None,
    cluster_group_defs: dict = None,
    feature_combinations: dict = None,
    clustering_profiles: dict = None,
) -> List[Path]:
    """
    Extraction-only step: load aggregated CSVs, count spikes per contact point,
    and write intermediate artifacts to disk.
    Output: ``4_analysed/4_cross/10_cluster_rf/<group>/<clusterer>/``
    """
    print(f"[Batch Analysis] Running RF extraction for {len(input_items)} item(s)...")
    if not input_items:
        return []

    database_path = input_items[0][1]
    clustering_dir = analysed_dir(database_path, STIMULUS_CLUSTER_TOUCHES)
    output_dir = analysed_dir(database_path, CROSS_CLUSTER_RF)

    return run_cluster_rf_extraction(
        clustering_dir=clustering_dir,
        input_items=input_items,
        output_dir=output_dir,
        cluster_groups=cluster_groups,
        cluster_group_defs=cluster_group_defs,
        feature_combinations=feature_combinations,
        clustering_profiles=clustering_profiles,
        force=force_processing,
    )


@flow(name="cross_compute_cluster_metrics")
def cross_compute_cluster_metrics_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    cluster_groups: list = None,
    cluster_group_defs: dict = None,
    feature_combinations: dict = None,
    clustering_profiles: dict = None,
    projection_method: str = None,
    slim_uv_cache_dir: Optional[Path] = None,
) -> None:
    """
    Metrics-only step: load extraction artifacts and compute RF metrics
    (centroid, hull area, Gaussian fit) per cluster, writing rf_metrics.json
    and rf_metrics_summary.csv.
    Output: ``4_analysed/4_cross/10_cluster_rf/<group>/<clusterer>/``
    """
    print(f"[Batch Analysis] Running RF metrics computation for {len(input_items)} item(s)...")
    if not input_items:
        return

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, CROSS_CLUSTER_RF)
    slim_uv_cache_dir = (
        analysed_dir(database_path, SPATIAL_PRECOMPUTE_SLIM_UV)
        if projection_method == 'slim' else None
    )

    run_cluster_rf_metrics_computation(
        output_dir=output_dir,
        cluster_groups=cluster_groups,
        cluster_group_defs=cluster_group_defs,
        feature_combinations=feature_combinations,
        clustering_profiles=clustering_profiles,
        projection_method=projection_method,
        force=force_processing,
        slim_uv_cache_dir=slim_uv_cache_dir,
        camera_settings_dir=analysed_dir(database_path, SPATIAL_SET_CAMERA),
    )


@flow(name="cross_render_cluster_rf")
def cross_render_cluster_rf_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    cluster_groups: list = None,
    cluster_group_defs: dict = None,
    feature_combinations: dict = None,
    clustering_profiles: dict = None,
    projection_method: str = None,
    disjoint_mask_distance_mm: float = 8.0,
    gallery_viewer: bool = False,
) -> List[Path]:
    """
    Visualization-only step: load extraction artifacts, compute RF metrics,
    and render per-session heatmap PNGs.
    Output: ``4_analysed/4_cross/10_cluster_rf/<group>/<clusterer>/``
    """
    print(f"[Batch Analysis] Running RF visualization for {len(input_items)} item(s)...")
    if not input_items:
        return []

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, CROSS_CLUSTER_RF)
    slim_uv_cache_dir = (
        analysed_dir(database_path, SPATIAL_PRECOMPUTE_SLIM_UV)
        if projection_method == 'slim' else None
    )

    result = run_cluster_rf_visualization(
        output_dir=output_dir,
        cluster_groups=cluster_groups,
        cluster_group_defs=cluster_group_defs,
        feature_combinations=feature_combinations,
        clustering_profiles=clustering_profiles,
        projection_method=projection_method,
        disjoint_mask_distance_mm=disjoint_mask_distance_mm,
        force=force_processing,
        gallery_viewer=gallery_viewer,
        input_items=input_items,
        slim_uv_cache_dir=slim_uv_cache_dir,
        camera_settings_dir=analysed_dir(database_path, SPATIAL_SET_CAMERA),
    )

    return result


@flow(name="cross_touch_response_curves")
def cross_touch_response_curves_flow(
    input_items: List[Tuple[Path, Path]],
    config_path: str,
    force_processing: bool = False,
) -> List[Path]:
    """Fit the touch response curves into '4_analysed/4_cross/10_touch_response_curves'.

    The input is the frozen table named in the config. ``input_items`` only gives the
    database root that holds the output folder.
    """
    output_dir = analysed_dir(input_items[0][1], CROSS_TOUCH_RESPONSE_CURVES)
    return run_touch_response_curves_stage(
        read_curves_config_file(Path(config_path)), output_dir, force_processing
    )


# --- Groups-of-5 feature-outcome chain (analysis.feature_outcomes) ---

#: DAG node -> (module, function) of the chain. Every node reads the run config named in its `config_path` option and its `workers` option (both required).
FEATURE_OUTCOME_NODES: Dict[str, Tuple[str, str]] = {
    "touch_build_touch_table": ("analysis.feature_outcomes.stages", "run_table"),
    "spatial_build_global_rf": ("analysis.feature_outcomes.stages", "run_global_rf"),
    "cross_feature_outcomes_inputs": ("analysis.feature_outcomes.stages", "run_inputs"),
    "cross_search_groups": ("analysis.feature_outcomes.stages", "run_search"),
    "cross_build_group_maps": ("analysis.feature_outcomes.stages", "run_maps"),
    "cross_build_group_outcomes": ("analysis.feature_outcomes.stages", "run_outcomes"),
    "cross_fit_equations": ("analysis.feature_outcomes.fits", "run_fits"),
    "cross_test_chance": ("analysis.feature_outcomes.fits", "run_chance"),
    "cross_collect_feature_outcomes": ("analysis.feature_outcomes.collect", "run_collect"),
    "cross_verify_feature_outcomes": ("analysis.feature_outcomes.verify", "run_verify"),
    "cross_report_feature_outcomes": ("analysis.feature_outcomes.report_page", "run_report"),
}


def _run_feature_outcome_node(node: str, input_items: List[Tuple[Path, Path]], config_path: Optional[str], workers: Optional[int],
                              force_processing: bool) -> List[Path]:
    """Run one node of the chain. No default for config_path and workers: an option missing in the DAG config raises. The output folder is under the
    database root of the first input item; the node reads nothing from the other items."""
    import importlib

    if not input_items:
        raise ValueError(f"{node}: no input item; the task was scheduled with nothing upstream.")
    if config_path is None or workers is None:
        raise ValueError(f"{node}: options 'config_path' and 'workers' are required in the DAG config.")
    resolved = Path(config_path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[1] / resolved
    module, function = FEATURE_OUTCOME_NODES[node]
    runner = getattr(importlib.import_module(module), function)
    return [Path(runner(resolved, Path(input_items[0][1]), workers, force_processing))]


@flow(name="touch_build_touch_table")
def touch_build_touch_table_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                 force_processing: bool = False) -> List[Path]:
    """Single-touch table into '4_analysed/0_foundation/30_build_touch_table'."""
    return _run_feature_outcome_node("touch_build_touch_table", input_items, config_path, workers, force_processing)


@flow(name="spatial_build_global_rf")
def spatial_build_global_rf_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                 force_processing: bool = False) -> List[Path]:
    """Small / large contact outlines into '4_analysed/2_spatial/70_build_global_rf'."""
    return _run_feature_outcome_node("spatial_build_global_rf", input_items, config_path, workers, force_processing)


@flow(name="cross_feature_outcomes_inputs")
def cross_feature_outcomes_inputs_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                       force_processing: bool = False) -> List[Path]:
    """inputs_manifest.json into '4_analysed/4_cross/40_feature_outcomes_inputs'."""
    return _run_feature_outcome_node("cross_feature_outcomes_inputs", input_items, config_path, workers, force_processing)


@flow(name="cross_search_groups")
def cross_search_groups_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                             force_processing: bool = False) -> List[Path]:
    """Groups of 5 single touches into '4_analysed/4_cross/50_search_groups'."""
    return _run_feature_outcome_node("cross_search_groups", input_items, config_path, workers, force_processing)


@flow(name="cross_build_group_maps")
def cross_build_group_maps_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                force_processing: bool = False) -> List[Path]:
    """Group maps into '4_analysed/4_cross/60_build_group_maps'."""
    return _run_feature_outcome_node("cross_build_group_maps", input_items, config_path, workers, force_processing)


@flow(name="cross_build_group_outcomes")
def cross_build_group_outcomes_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                    force_processing: bool = False) -> List[Path]:
    """Group outlines and outcomes into '4_analysed/4_cross/70_build_group_outcomes'."""
    return _run_feature_outcome_node("cross_build_group_outcomes", input_items, config_path, workers, force_processing)


@flow(name="cross_fit_equations")
def cross_fit_equations_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                             force_processing: bool = False) -> List[Path]:
    """Equation fits into '4_analysed/4_cross/80_fit_equations'."""
    return _run_feature_outcome_node("cross_fit_equations", input_items, config_path, workers, force_processing)


@flow(name="cross_test_chance")
def cross_test_chance_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                           force_processing: bool = False) -> List[Path]:
    """Chance test into '4_analysed/4_cross/90_test_chance'."""
    return _run_feature_outcome_node("cross_test_chance", input_items, config_path, workers, force_processing)


@flow(name="cross_collect_feature_outcomes")
def cross_collect_feature_outcomes_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                        force_processing: bool = False) -> List[Path]:
    """Combined tables into '4_analysed/4_cross/95_collect_feature_outcomes'."""
    return _run_feature_outcome_node("cross_collect_feature_outcomes", input_items, config_path, workers, force_processing)


@flow(name="cross_verify_feature_outcomes")
def cross_verify_feature_outcomes_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                       force_processing: bool = False) -> List[Path]:
    """verify.json into '4_analysed/4_cross/96_verify_feature_outcomes'."""
    return _run_feature_outcome_node("cross_verify_feature_outcomes", input_items, config_path, workers, force_processing)


@flow(name="cross_report_feature_outcomes")
def cross_report_feature_outcomes_flow(input_items: List[Tuple[Path, Path]], config_path: Optional[str] = None, workers: Optional[int] = None,
                                       force_processing: bool = False) -> List[Path]:
    """Offline results page into '4_analysed/4_cross/97_report_feature_outcomes'."""
    return _run_feature_outcome_node("cross_report_feature_outcomes", input_items, config_path, workers, force_processing)


FEATURE_OUTCOME_FLOWS = {
    "touch_build_touch_table": touch_build_touch_table_flow,
    "spatial_build_global_rf": spatial_build_global_rf_flow,
    "cross_feature_outcomes_inputs": cross_feature_outcomes_inputs_flow,
    "cross_search_groups": cross_search_groups_flow,
    "cross_build_group_maps": cross_build_group_maps_flow,
    "cross_build_group_outcomes": cross_build_group_outcomes_flow,
    "cross_fit_equations": cross_fit_equations_flow,
    "cross_test_chance": cross_test_chance_flow,
    "cross_collect_feature_outcomes": cross_collect_feature_outcomes_flow,
    "cross_verify_feature_outcomes": cross_verify_feature_outcomes_flow,
    "cross_report_feature_outcomes": cross_report_feature_outcomes_flow,
}
if set(FEATURE_OUTCOME_FLOWS) != set(FEATURE_OUTCOME_NODES):
    raise RuntimeError("FEATURE_OUTCOME_FLOWS and FEATURE_OUTCOME_NODES name different nodes")



#: Stages of the RF driver analysis, in the order they depend on each other.
RF_DRIVER_STAGES: Tuple[str, ...] = (
    "location", "descriptors", "descriptive", "neurons", "iff_statistics", "stationarity", "figures", "sensitivity",
    "predictor_outcome")


@flow(name="cross_rf_drivers")
def cross_rf_drivers_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
    config_path: Optional[str] = None,
    stages: Optional[list] = None,
    block_intervals: Optional[bool] = None,
    workers: Optional[int] = None,
    interactive: Optional[bool] = None,
    predictor_outcome_config_path: Optional[str] = None,
) -> List[Path]:
    """
    Descriptive layer of the RF driver analysis (``analysis.rf_drivers``).

    The sessions, every input path and the output folder come from
    ``config_path`` (``configs/rf_driver_analysis.yaml``); ``input_items`` only
    says that there is something to run. Every option is required: a missing one
    raises instead of being guessed, and so does a checkout that differs from
    its commit or an empty ``input_items``. ``force_processing`` replaces existing
    outputs; without it a stage whose outputs exist raises ``FileExistsError``.
    Output: ``<data_root>/4_analysed - rf_drivers/``.
    """
    from analysis.rf_drivers.config import load_config
    from analysis.rf_drivers import flows as rf_driver_flows

    if not input_items:
        raise ValueError("cross_rf_drivers: no input item; the task was scheduled with nothing upstream.")
    rf_driver_flows.require_clean_checkout()
    missing = [name for name, value in (("config_path", config_path), ("stages", stages),
                                        ("block_intervals", block_intervals), ("workers", workers),
                                        ("interactive", interactive),
                                        ("predictor_outcome_config_path", predictor_outcome_config_path))
               if value is None]
    if missing:
        raise ValueError(f"cross_rf_drivers: option(s) {missing} are required in the DAG config.")
    if interactive:
        raise ValueError("cross_rf_drivers: the stage opens no window; 'interactive' must be false.")
    unknown = [stage for stage in stages if stage not in RF_DRIVER_STAGES]
    if unknown or len(set(stages)) != len(stages) or len(stages) == 0:
        raise ValueError(f"cross_rf_drivers: stages must be distinct names from {RF_DRIVER_STAGES}, got {stages}.")
    resolved = Path(config_path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[1] / resolved
    config = load_config(resolved)
    written: List[Path] = []
    for stage in [name for name in RF_DRIVER_STAGES if name in stages]:
        print(f"[RF drivers] stage {stage}...", flush=True)
        if stage == "location":
            written += list(rf_driver_flows.run_location_predictors(config, overwrite=force_processing))
        elif stage == "descriptors":
            written.append(rf_driver_flows.run_map_descriptors(config, overwrite=force_processing))
        elif stage == "descriptive":
            written += list(rf_driver_flows.run_descriptive_maps(
                config, overwrite=force_processing, with_intervals=bool(block_intervals), n_workers=int(workers)))
        elif stage == "neurons":
            written.append(rf_driver_flows.run_neuron_table(config, overwrite=force_processing))
        elif stage == "iff_statistics":
            written += list(rf_driver_flows.run_iff_statistics(
                config, overwrite=force_processing, n_workers=int(workers)))
        elif stage == "stationarity":
            written += list(rf_driver_flows.run_stationarity_null(
                config, overwrite=force_processing, n_workers=int(workers)))
        elif stage == "figures":
            written += rf_driver_flows.run_figures(config, overwrite=force_processing)
        elif stage == "predictor_outcome":
            from analysis.rf_drivers.predictor_outcome_flow import run_predictor_outcome

            settings_path = Path(predictor_outcome_config_path)
            if not settings_path.is_absolute():
                settings_path = Path(__file__).resolve().parents[1] / settings_path
            written += run_predictor_outcome(config, settings_path, overwrite=force_processing)
        else:
            written += list(rf_driver_flows.run_descriptor_sensitivity(config, overwrite=force_processing))
    return written


@flow(name="spatial_set_camera")
def spatial_set_camera_flow(
    input_items: List[Tuple[Path, Path]],
    force_processing: bool = False,
) -> None:
    """
    Launch the RF Camera Settings GUI for the given sessions.
    Reads series-augmented CSVs produced by ``touch_compute_series``.
    Allows the researcher to interactively set the camera orientation per
    session and save it. Settings are consumed by all downstream RF rendering
    and projection tasks.

    Skipped when all sessions already have saved camera settings and
    ``force_processing`` is False.
    """
    if not input_items:
        return

    database_path = input_items[0][1]
    camera_settings_dir = analysed_dir(database_path, SPATIAL_SET_CAMERA)
    session_ids = [session_id_from_path(csv_path) for csv_path, _ in input_items]

    if not force_processing:
        existing = load_rf_camera_settings(camera_settings_dir)
        missing = [sid for sid in session_ids if sid not in existing]
        if not missing:
            print(
                f"[RF Camera Settings] All {len(session_ids)} session(s) already have "
                "saved camera settings — skipping. Set force_processing=true to re-open."
            )
            return
        print(
            f"[RF Camera Settings] {len(missing)}/{len(session_ids)} session(s) missing "
            "camera settings — launching viewer."
        )
    else:
        print(f"[RF Camera Settings] Launching viewer for {len(session_ids)} session(s) (force).")

    launch_rf_camera_settings_viewer(input_items)


# --- Dispatch ---

def main() -> int:
    """Run the processing DAG and return the process exit code.

    ``0`` means no task failed; ``1`` means at least one did.  A task skipped
    for a declared reason — disabled, unmet dependency, input guard, bypass —
    is not a failure.  The caller is ``sys.exit(main())``, so a run that
    swallowed a failure can no longer report success.
    """
    freeze_support()
    parser = argparse.ArgumentParser(
        description=(
            "Analysis workflow — processing tasks only. "
            "Runs tasks defined in the given DAG config. "
            "Interactive GUI / viewer tasks are excluded; use "
            "analysis_workflow_viewers.py for those."
        )
    )
    parser.add_argument(
        "--dag-config",
        type=Path,
        default=Path("configs/analyse_workflow_processing_dag.yaml"),
        help="Path to the DAG config YAML (default: configs/analyse_workflow_processing_dag.yaml)",
    )
    args = parser.parse_args()

    dag_config_path: Path = args.dag_config
    project_data_root = path_tools.get_project_data_root()
    configs_dir = Path("configs")
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_file_path = reports_dir / "analysis_processing_status.xlsx"

    if not dag_config_path.exists():
        raise FileNotFoundError(
            f"DAG config not found at {dag_config_path}"
        )

    dag_handler = DagConfigHandler(dag_config_path)
    validate_boundary_iff_metrics(dag_handler.tasks)
    entries = dag_handler.get_parameter('kinect_configs')
    block_files = resolve_session_configs(entries, configs_dir / "kinect_configs")

    session_map = collect_unique_session_dirs(block_files, project_data_root)

    if not session_map:
        logging.warning("No valid session directories found. Exiting.")
        return 0

    items_to_process = discover_input_items(session_map)

    if not items_to_process:
        logging.warning("No input files found. Exiting.")
        return 0

    pipeline_stages = _build_pipeline_stages(dag_handler, items_to_process)
    task_names = [s["name"] for s in pipeline_stages]
    monitor = PipelineMonitor(report_path=report_file_path, stages=task_names, data_queue=Queue())

    logging.info(f"Starting analysis for {len(items_to_process)} collected items.")
    outcome = run_pipeline_stages(
        pipeline_stages, dag_handler, monitor, items_to_process, "batch_run_processing"
    )
    print(format_run_summary(outcome), flush=True)
    logging.info("Batch analysis finished.")
    return outcome.exit_code


def _contact_depth_field_parameter(dag_handler: DagConfigHandler) -> dict:
    """Return ``parameters.contact_depth_field`` of the DAG config, or raise.

    One block per DAG config names the blocks stage holding the interpolated
    contact depth fields; every task that reads contact vertices takes it from
    here, so the stages cannot disagree. There is no default: a guessed stage
    would silently decide which vertex every contact point is credited to.
    """
    value = dag_handler.get_parameter("contact_depth_field")
    if not isinstance(value, dict):
        raise ValueError(
            "DAG config: parameters.contact_depth_field is required (a block with "
            f"'blocks_stage_dir'), got {value!r}."
        )
    return dict(value)


def boundary_method_node_name(method_name: str) -> str:
    """DAG task name of the per-method boundary node for *method_name*."""
    return f"spatial_extract_boundary__{method_name}"


def _make_boundary_method_params(dag_handler: DagConfigHandler, node_name: str, method):
    """Return a zero-arg lambda producing the kwargs for one method node.

    Reads shared visualization/neuron options + the method's declared schema keys
    generically from *node_name*'s options — no literal per-method key lists. The
    method's ``params_schema`` is the single source of truth for which algorithm
    knobs to pass; unset schema keys fall back to their :class:`ParamSpec` default
    inside the method's own ``resolve_params``.
    """
    def build() -> Dict[str, Any]:
        opts = dag_handler.get_task_options(node_name)
        params: Dict[str, Any] = {
            "method": method.name,
            "neuron_mode": opts.get("neuron_mode", "iff"),
            "iff_metric": opts.get("iff_metric", "mean"),
            "min_overlap_pct": float(opts.get("min_overlap_pct", 25.0)),
            "heatmap_space": opts.get("heatmap_space", "linear"),
            "cmap": opts.get("cmap", "inferno"),
            "flip_u": bool(opts.get("flip_u", False)),
            "contour_color": opts.get("contour_color", "red"),
            "circular_crop_margin": float(opts.get("circular_crop_margin", 0.0)),
            "use_tuned_params": bool(opts.get("use_tuned_params", False)),
            "contact_depth_field": _contact_depth_field_parameter(dag_handler),
        }
        if opts.get("median_filter_size") is not None:
            params["median_filter_size"] = int(opts["median_filter_size"])
        # A vertex-context method (capability, not identity) re-derives the
        # per-touch gesture labels, so it must say whether the manual stroke axis
        # relabelled them upstream. Required: no default.
        if method.requires_vertex_context:
            if "use_manual_stroke_axis" not in opts:
                raise ValueError(
                    f"Config is missing required option "
                    f"'tasks.{node_name}.options.use_manual_stroke_axis' (must match "
                    "spatial_build_response_fields)."
                )
            if not isinstance(opts["use_manual_stroke_axis"], bool):
                raise ValueError(
                    f"tasks.{node_name}.options.use_manual_stroke_axis must be true/false, "
                    f"got {opts['use_manual_stroke_axis']!r}"
                )
            params["use_manual_stroke_axis"] = opts["use_manual_stroke_axis"]
        # Method schema params, read generically by declared key (value as-is;
        # None is a legitimate value, e.g. radial_prominence = no gate).
        method_params: Dict[str, Any] = {}
        for spec in method.params_schema:
            if spec.key in opts:
                method_params[spec.key] = opts[spec.key]
        params["method_params"] = method_params
        return params

    return build


def _build_boundary_stage_descriptors(dag_handler: DagConfigHandler) -> list:
    """Iterate the boundary registry → one descriptor per method node + the barrier.

    This is the sole dynamic point of the stage list: for every registered method
    it appends a ``spatial_extract_boundary__<method>`` descriptor pointing at the
    generic fan-out flow, then appends the fan-in barrier descriptor
    (``spatial_extract_boundaries``). The barrier is told which method nodes are
    enabled so it can verify each produced output.
    """
    descriptors: list = []
    enabled_methods: List[str] = []
    for method in boundary_registry.all_methods():
        node_name = boundary_method_node_name(method.name)
        descriptors.append({
            "name": node_name,
            "func": spatial_extract_boundary_flow,
            "params": _make_boundary_method_params(dag_handler, node_name, method),
        })
        if node_name in dag_handler.tasks and dag_handler.tasks[node_name].get("enabled", True):
            enabled_methods.append(method.name)

    barrier_node = "spatial_extract_boundaries"
    descriptors.append({
        "name": barrier_node,
        "func": spatial_extract_boundaries_flow,
        "params": lambda: {
            "iff_metric": dag_handler.get_task_options(barrier_node).get("iff_metric", "mean"),
            "enabled_methods": list(enabled_methods),
        },
    })
    return descriptors


def _required_int_option(options: dict, key: str, task: str) -> int:
    """Return ``options[key]`` as an int; raise if absent or not an int (no default)."""
    if key not in options:
        raise ValueError(f"DAG task '{task}': required option '{key}' is missing.")
    value = options[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"DAG task '{task}': option '{key}' must be an int, got {value!r}.")
    return value


def _build_pipeline_stages(dag_handler: DagConfigHandler, items_to_process) -> list:
    """Build the ordered pipeline_stages list for the processing slice."""

    def _task_enabled(name: str) -> bool:
        return bool(
            name in dag_handler.tasks
            and dag_handler.tasks[name].get("enabled", True)
        )

    def _required_option(task_name: str, key: str):
        """Return ``tasks.<task_name>.options.<key>`` or raise naming both.

        ``get_task_options`` returns ``{}`` for an unknown task and ``.get(...)``
        would turn a missing key into ``None``, which a required parameter must
        never become: the estimator has no default for it, so the run would fail
        much later with a ``TypeError`` that does not name the config key.
        """
        options = dag_handler.get_task_options(task_name)
        if key not in options:
            raise ValueError(
                f"Config is missing required option 'tasks.{task_name}.options.{key}'. "
                f"Present options: {sorted(options)}. There is no default for this "
                f"value at any level of the call chain."
            )
        return options[key]

    database_path = items_to_process[0][1] if items_to_process else None

    def _preparation_dir() -> Optional[Path]:
        if database_path is not None and _task_enabled("touch_prepare_sessions"):
            return analysed_dir(database_path, TOUCH_PREPARE_SESSIONS)
        return None

    def _series_dir() -> Optional[Path]:
        if database_path is not None and _task_enabled("touch_compute_series"):
            return analysed_dir(database_path, TOUCH_COMPUTE_SERIES)
        return None

    return [
        {
            "name": "touch_summarize_blocks",
            "func": touch_summarize_blocks_flow,
            "params": lambda: {},
        },
        {
            "name": "touch_prepare_sessions",
            "func": touch_prepare_sessions_flow,
            "params": lambda: {
                "preparation": dag_handler.get_task_options("touch_prepare_sessions").get("preparation"),
            },
        },
        {
            "name": "spatial_map_single_touch",
            "func": spatial_map_single_touch_flow,
            "params": lambda: {
                "neuron_mode": dag_handler.get_task_options("spatial_map_single_touch").get("neuron_mode", "iff"),
                # Required, no default: alpha decides how credit is distributed
                # inside every contact patch, so a missing key must stop the run
                # rather than pick a value on the researcher's behalf.
                "depth_weight_alpha": float(
                    _required_option("spatial_map_single_touch", "depth_weight_alpha")
                ),
                "preparation_dir": _preparation_dir(),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
            },
        },
        {
            "name": "touch_compute_series",
            "func": touch_compute_series_flow,
            "params": lambda: {
                "transforms": dag_handler.get_task_options("touch_compute_series").get("transforms"),
                "preparation_dir": _preparation_dir(),
            },
        },
        {
            "name": "spatial_set_camera",
            "func": spatial_set_camera_flow,
            "params": lambda: {},
        },
        {
            "name": "spatial_map_baseline",
            "func": spatial_map_baseline_flow,
            "params": lambda: {
                "show_interactive": dag_handler.get_task_options("spatial_map_baseline").get("show_interactive", False),
                "projection_method": dag_handler.get_task_options("spatial_map_baseline").get("projection_method"),
                "save_diagnostics": bool(dag_handler.get_task_options("spatial_map_baseline").get("save_diagnostics", False)),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
            },
        },
        {
            "name": "spatial_configure_slim_uv",
            "func": spatial_configure_slim_uv_flow,
            "params": lambda: {
                "interactive": bool(dag_handler.get_task_options("spatial_configure_slim_uv").get("interactive", True)),
                "mesh_method": str(dag_handler.get_task_options("spatial_configure_slim_uv").get("mesh_method", "bpa")),
                "max_edge_mm": float(dag_handler.get_task_options("spatial_configure_slim_uv").get("max_edge_mm", 0.0)),
                "n_iter": int(dag_handler.get_task_options("spatial_configure_slim_uv").get("n_iter", 40)),
                "save_diagnostics": bool(dag_handler.get_task_options("spatial_configure_slim_uv").get("save_diagnostics", True)),
                "clean_steps": dag_handler.get_task_options("spatial_configure_slim_uv").get("clean_steps"),
            },
        },
        {
            "name": "spatial_precompute_slim_uv",
            "func": spatial_precompute_slim_uv_flow,
            "params": lambda: {
                "n_iter": int(dag_handler.get_task_options("spatial_precompute_slim_uv").get("n_iter", 40)),
                "save_diagnostics": bool(dag_handler.get_task_options("spatial_precompute_slim_uv").get("save_diagnostics", False)),
                "interactive": bool(dag_handler.get_task_options("spatial_precompute_slim_uv").get("interactive", False)),
                "clean_steps": dag_handler.get_task_options("spatial_precompute_slim_uv").get("clean_steps"),
                "mesh_method": str(dag_handler.get_task_options("spatial_precompute_slim_uv").get("mesh_method", "bpa")),
                "max_degenerate_faces_removed": _required_int_option(
                    dag_handler.get_task_options("spatial_precompute_slim_uv"),
                    "max_degenerate_faces_removed", "spatial_precompute_slim_uv",
                ),
                **(
                    {"max_edge_mm": float(dag_handler.get_task_options("spatial_precompute_slim_uv")["max_edge_mm"])}
                    if dag_handler.get_task_options("spatial_precompute_slim_uv").get("max_edge_mm") is not None
                    else {}
                ),
            },
        },
        {
            "name": "spatial_configure_stroke_axis",
            "func": spatial_configure_stroke_axis_flow,
            "params": lambda: {
                "interactive": bool(dag_handler.get_task_options("spatial_configure_stroke_axis").get("interactive", True)),
            },
        },
        {
            "name": "spatial_build_response_fields",
            "func": spatial_build_response_fields_flow,
            "params": lambda: {
                "iff_metric": dag_handler.get_task_options("spatial_build_response_fields").get("iff_metric", "mean"),
                "use_manual_stroke_axis": bool(dag_handler.get_task_options("spatial_build_response_fields").get("use_manual_stroke_axis", False)),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
            },
        },
        # Boundary extraction fans out to one node per registered method
        # (spatial_extract_boundary__<method>) plus the fan-in barrier
        # (spatial_extract_boundaries). This is the single registry-driven point;
        # everything else in this list stays explicit.
        *_build_boundary_stage_descriptors(dag_handler),
        {
            "name": "spatial_tune_rf_contours",
            "func": spatial_tune_rf_contours_flow,
            "params": lambda: {
                "interactive": bool(dag_handler.get_task_options("spatial_tune_rf_contours").get("interactive", True)),
                "iff_metric": dag_handler.get_task_options("spatial_tune_rf_contours").get("iff_metric", "mean"),
                "min_overlap_pct": float(dag_handler.get_task_options("spatial_tune_rf_contours").get("min_overlap_pct", 25.0)),
                "median_filter_size": int(dag_handler.get_task_options("spatial_tune_rf_contours").get("median_filter_size", 1)),
                "radial_gauss_sigma": float(dag_handler.get_task_options("spatial_tune_rf_contours").get("radial_gauss_sigma", 8.0)),
                "radial_hess_sigma": float(dag_handler.get_task_options("spatial_tune_rf_contours").get("radial_hess_sigma", 5.0)),
                "radial_envelope_smooth_sigma": float(dag_handler.get_task_options("spatial_tune_rf_contours").get("radial_envelope_smooth_sigma", 1.5)),
            },
        },
        {
            "name": "spatial_compare_boundaries",
            "func": spatial_compare_boundaries_flow,
            "params": lambda: {
                "iff_metric": dag_handler.get_task_options("spatial_compare_boundaries").get("iff_metric", "mean"),
                "heatmap_space": dag_handler.get_task_options("spatial_compare_boundaries").get("heatmap_space", "linear"),
                "cmap": dag_handler.get_task_options("spatial_compare_boundaries").get("cmap", "inferno"),
                "contour_color": dag_handler.get_task_options("spatial_compare_boundaries").get("contour_color", "red"),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
            },
        },
        {
            "name": "spatial_compare_proximal_distal",
            "func": spatial_compare_proximal_distal_flow,
            "params": lambda: {
                "heatmap_space": dag_handler.get_task_options("spatial_compare_proximal_distal").get("heatmap_space", "linear"),
                "cmap": dag_handler.get_task_options("spatial_compare_proximal_distal").get("cmap", "inferno"),
                "iff_metric": dag_handler.get_task_options("spatial_compare_proximal_distal").get("iff_metric", "mean"),
                "contour_color": dag_handler.get_task_options("spatial_compare_proximal_distal").get("contour_color", "red"),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
            },
        },
        {
            "name": "spatial_compare_tap_stroke",
            "func": spatial_compare_tap_stroke_flow,
            "params": lambda: {
                "heatmap_space": dag_handler.get_task_options("spatial_compare_tap_stroke").get("heatmap_space", "linear"),
                "cmap": dag_handler.get_task_options("spatial_compare_tap_stroke").get("cmap", "inferno"),
                "iff_metric": dag_handler.get_task_options("spatial_compare_tap_stroke").get("iff_metric", "mean"),
                "contour_color": dag_handler.get_task_options("spatial_compare_tap_stroke").get("contour_color", "red"),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
            },
        },
        {
            "name": "spatial_extract_rf_profiles",
            "func": spatial_extract_rf_profiles_flow,
            "params": lambda: {
                "iff_metric": dag_handler.get_task_options("spatial_extract_rf_profiles").get("iff_metric", "mean"),
            },
        },
        {
            "name": "stimulus_extract_features",
            "func": stimulus_extract_features_flow,
            "params": lambda: {
                "features": dag_handler.get_task_options("stimulus_extract_features").get("features"),
                "series_dir": _series_dir(),
                "preparation_dir": _preparation_dir(),
            },
        },
        {
            "name": "stimulus_render_radar",
            "func": stimulus_render_radar_flow,
            "params": lambda: {
                "radar_groups": dag_handler.get_task_options("stimulus_render_radar").get("radar_groups"),
            },
        },
        {
            "name": "stimulus_compare_sessions",
            "func": stimulus_compare_sessions_flow,
            "params": lambda: {
                "comparison_groups": dag_handler.get_task_options("stimulus_compare_sessions").get("comparison_groups"),
                "plot_type": str(dag_handler.get_task_options("stimulus_compare_sessions").get("plot_type", "box_strip")),
            },
        },
        {
            "name": "stimulus_response_tuning",
            "func": stimulus_response_tuning_flow,
            "params": lambda: {
                "tuning_features": list(dag_handler.get_task_options("stimulus_response_tuning").get("tuning_features") or []),
                "n_bins": int(dag_handler.get_task_options("stimulus_response_tuning").get("n_bins", 20)),
                "clip_percentile": float(dag_handler.get_task_options("stimulus_response_tuning").get("clip_percentile", 1.0)),
                "response_metric": dag_handler.get_task_options("stimulus_response_tuning").get("response_metric", "iff_mean"),
                "smoothing_sigma": float(dag_handler.get_task_options("stimulus_response_tuning").get("smoothing_sigma", 0.0)),
                "overlap_ratio": float(dag_handler.get_task_options("stimulus_response_tuning").get("overlap_ratio", 0.0)),
                "binning_strategy": str(dag_handler.get_task_options("stimulus_response_tuning").get("binning_strategy", "sliding_window")),
                "fit_degree": int(dag_handler.get_task_options("stimulus_response_tuning").get("fit_degree", 1)),
                "dot_alpha": float(dag_handler.get_task_options("stimulus_response_tuning").get("dot_alpha", 0.35)),
                "show_fit_ci": bool(dag_handler.get_task_options("stimulus_response_tuning").get("show_fit_ci", False)),
                "metadata_filename": str(dag_handler.get_task_options("stimulus_response_tuning").get("metadata_filename", "{session_id}_prepared.csv")),
                "count_category_by": dag_handler.get_task_options("stimulus_response_tuning").get("count_category_by") or {},
                "secondary_color_by": dag_handler.get_task_options("stimulus_response_tuning").get("secondary_color_by") or {},
                "normalize_per_neuron": bool(dag_handler.get_task_options("stimulus_response_tuning").get("normalize_per_neuron", False)),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
            },
        },
        {
            "name": "stimulus_response_instruction_tuning",
            "func": stimulus_response_instruction_tuning_flow,
            "params": lambda: {
                "tuning_categories": list(dag_handler.get_task_options("stimulus_response_instruction_tuning").get("tuning_categories") or []),
                "iff_metric": str(dag_handler.get_task_options("stimulus_response_instruction_tuning").get("iff_metric", "mean")),
                "clip_percentile": float(dag_handler.get_task_options("stimulus_response_instruction_tuning").get("clip_percentile", 1.0)),
                "metadata_filename": str(dag_handler.get_task_options("stimulus_response_instruction_tuning").get("metadata_filename", "{session_id}_prepared.csv")),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
            },
        },
        {
            "name": "spatial_tuning_rf_metrics",
            "func": spatial_tuning_rf_metrics_flow,
            "params": lambda: {
                "tuning_features": list(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("tuning_features") or []),
                "gesture_subsets": list(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("gesture_subsets") or []),
                "n_bins": int(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("n_bins", 8)),
                "min_touches_per_bin": int(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("min_touches_per_bin", 5)),
                "fit_degrees": list(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("fit_degrees") or [1, 2]),
                "vertex_threshold": float(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("vertex_threshold", 0.05)),
                "inflection_sigma": float(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("inflection_sigma", 4.0)),
                "clip_percentile": float(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("clip_percentile", 1.0)),
                "dot_alpha": float(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("dot_alpha", 0.7)),
                "iff_metric": str(dag_handler.get_task_options("spatial_tuning_rf_metrics").get("iff_metric", "mean")),
                "neuron_summary_xlsx": dag_handler.get_parameter("neuron_summary_xlsx") or None,
                "boundary_method": str(_required_option("spatial_tuning_rf_metrics", "boundary_method")),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
            },
        },
        {
            "name": "cross_map_feature_grid",
            "func": cross_map_feature_grid_flow,
            "params": lambda: {
                "grid_groups": dag_handler.get_task_options("cross_map_feature_grid").get("grid_groups"),
                "neuron_mode": dag_handler.get_task_options("cross_map_feature_grid").get("neuron_mode", "iff"),
                "iff_metric": dag_handler.get_task_options("cross_map_feature_grid").get("iff_metric", "mean"),
                "per_gesture_type": bool(dag_handler.get_task_options("cross_map_feature_grid").get("per_gesture_type", True)),
                "vertex_threshold_ratio": float(dag_handler.get_task_options("cross_map_feature_grid").get("vertex_threshold_ratio", 0.25)),
                "compute_baseline": bool(dag_handler.get_task_options("cross_map_feature_grid").get("compute_baseline", True)),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
                **(
                    {"features": dag_handler.get_task_options("cross_map_feature_grid")["features"]}
                    if "features" in dag_handler.get_task_options("cross_map_feature_grid")
                    else {}
                ),
            },
        },
        {
            "name": "cross_extract_grid_metrics",
            "func": cross_extract_grid_metrics_flow,
            "params": lambda: {
                "projection_method": dag_handler.get_task_options("cross_extract_grid_metrics").get("projection_method", "tangent_plane"),
                "grid_group_defs": dag_handler.get_task_options("cross_map_feature_grid").get("grid_groups") or None,
            },
        },
        {
            "name": "cross_render_grid_metrics",
            "func": cross_render_grid_metrics_flow,
            "params": lambda: {
                "extracted_features": list(dag_handler.get_task_options("cross_render_grid_metrics")["extracted_features"])
                    if "extracted_features" in dag_handler.get_task_options("cross_render_grid_metrics")
                    else None,
                "grid_group_defs": dag_handler.get_task_options("cross_map_feature_grid").get("grid_groups") or None,
            },
        },
        {
            "name": "cross_render_sessions",
            "func": cross_render_sessions_flow,
            "params": lambda: {
                "features": dag_handler.get_task_options("cross_render_sessions").get("features"),
                "neuron_mode": dag_handler.get_task_options("cross_render_sessions").get("neuron_mode", "iff"),
                "iff_metric": dag_handler.get_task_options("cross_render_sessions").get("iff_metric", "mean"),
                "vertex_threshold_ratio": float(dag_handler.get_task_options("cross_render_sessions").get("vertex_threshold_ratio", 0.25)),
                "metric_name": dag_handler.get_task_options("cross_render_sessions").get("metric_name", "mean_iff"),
                "projection_method": dag_handler.get_task_options("cross_render_sessions").get("projection_method", "tangent_plane"),
                "contact_depth_field": _contact_depth_field_parameter(dag_handler),
            },
        },
        {
            "name": "stimulus_cluster_touches",
            "func": stimulus_cluster_touches_flow,
            "params": lambda: {
                "cluster_groups": dag_handler.get_task_options("stimulus_cluster_touches").get("cluster_groups"),
                "feature_combinations": dag_handler.get_task_options("stimulus_cluster_touches").get("feature_combinations"),
                "clustering_profiles": dag_handler.get_task_options("stimulus_cluster_touches").get("clustering_profiles"),
                "reduction": dag_handler.get_task_options("stimulus_cluster_touches").get("reduction"),
                "evaluation": dag_handler.get_task_options("stimulus_cluster_touches").get("evaluation"),
            },
        },
        {
            "name": "stimulus_compare_clusters",
            "func": stimulus_compare_clusters_flow,
            "params": lambda: {
                "cluster_groups": dag_handler.get_task_options("stimulus_compare_clusters").get("cluster_groups"),
                "cluster_group_defs": dag_handler.get_task_options("stimulus_cluster_touches").get("cluster_groups") or None,
                "feature_combinations": dag_handler.get_task_options("stimulus_compare_clusters").get("feature_combinations"),
                "clustering_profiles": dag_handler.get_task_options("stimulus_compare_clusters").get("clustering_profiles"),
                "comparing_profiles": dag_handler.get_task_options("stimulus_compare_clusters").get("comparing_profiles"),
                "min_instances_per_sensor": dag_handler.get_task_options("stimulus_compare_clusters").get("min_instances_per_sensor", 5),
                "min_sensor_types": dag_handler.get_task_options("stimulus_compare_clusters").get("min_sensor_types", 2),
            },
        },
        {
            "name": "stimulus_analyse_efficacy",
            "func": stimulus_analyse_efficacy_flow,
            "params": lambda: {},
        },
        {
            "name": "cross_extract_cluster_rf",
            "func": cross_extract_cluster_rf_flow,
            "params": lambda: {
                "cluster_groups": dag_handler.get_task_options("cross_extract_cluster_rf").get("cluster_groups"),
                "cluster_group_defs": dag_handler.get_task_options("stimulus_cluster_touches").get("cluster_groups") or None,
                "feature_combinations": dag_handler.get_task_options("cross_extract_cluster_rf").get("feature_combinations"),
                "clustering_profiles": dag_handler.get_task_options("cross_extract_cluster_rf").get("clustering_profiles"),
            },
        },
        {
            "name": "cross_compute_cluster_metrics",
            "func": cross_compute_cluster_metrics_flow,
            "params": lambda: {
                "cluster_groups": dag_handler.get_task_options("cross_compute_cluster_metrics").get("cluster_groups"),
                "cluster_group_defs": dag_handler.get_task_options("stimulus_cluster_touches").get("cluster_groups") or None,
                "feature_combinations": dag_handler.get_task_options("cross_compute_cluster_metrics").get("feature_combinations"),
                "clustering_profiles": dag_handler.get_task_options("cross_compute_cluster_metrics").get("clustering_profiles"),
                "projection_method": dag_handler.get_task_options("cross_compute_cluster_metrics").get("projection_method"),
            },
        },
        {
            "name": "cross_render_cluster_rf",
            "func": cross_render_cluster_rf_flow,
            "params": lambda: {
                "cluster_groups": dag_handler.get_task_options("cross_render_cluster_rf").get("cluster_groups"),
                "cluster_group_defs": dag_handler.get_task_options("stimulus_cluster_touches").get("cluster_groups") or None,
                "feature_combinations": dag_handler.get_task_options("cross_render_cluster_rf").get("feature_combinations"),
                "clustering_profiles": dag_handler.get_task_options("cross_render_cluster_rf").get("clustering_profiles"),
                "projection_method": dag_handler.get_task_options("cross_render_cluster_rf").get("projection_method"),
                "disjoint_mask_distance_mm": float(dag_handler.get_task_options("cross_render_cluster_rf").get("disjoint_mask_distance_mm", 8.0)),
                "gallery_viewer": bool(dag_handler.get_task_options("cross_render_cluster_rf").get("gallery_viewer", False)),
            },
        },
        {
            "name": "cross_touch_response_curves",
            "func": cross_touch_response_curves_flow,
            "params": lambda: {
                "config_path": _required_option("cross_touch_response_curves", "config_path"),
            },
        },
        # No fallback values: an option absent from the DAG config reaches the flow as None and raises there.
        *(
            {
                "name": node,
                "func": FEATURE_OUTCOME_FLOWS[node],
                "params": (lambda node=node: {key: dag_handler.get_task_options(node).get(key) for key in ("config_path", "workers")}),
            }
            for node in FEATURE_OUTCOME_FLOWS
        ),
        {
            "name": "cross_rf_drivers",
            "func": cross_rf_drivers_flow,
            # No fallback values: an option absent from the DAG config reaches the flow as None and raises there.
            "params": lambda: {
                key: dag_handler.get_task_options("cross_rf_drivers").get(key)
                for key in ("config_path", "stages", "block_intervals", "workers", "interactive",
                            "predictor_outcome_config_path")
            },
        },
    ]


if __name__ == "__main__":
    sys.exit(main())
