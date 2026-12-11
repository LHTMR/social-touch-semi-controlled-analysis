"""RF cluster GUI launcher functions.

Pre-compute explorer caches and launch interactive PyQt5 viewer windows
for the RF Feature-Space, Touch Playback, Single-Touch RF, Touch Population,
RF Gallery, and RF Camera Settings explorers.
"""

import sys
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

from analysis.pipeline.output_dirs import (
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_CONFIGURE_SLIM_UV,
    SPATIAL_CONFIGURE_STROKE_AXIS,
    SPATIAL_MAP_SINGLE_TOUCH,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    SPATIAL_SET_CAMERA,
    SPATIAL_TUNE_RF_CONTOURS,
    STIMULUS_EXTRACT_FEATURES,
    TOUCH_PREPARE_SESSIONS,
    VIEWER_EXPLORE_PRECOMPUTE_CACHES,
    VIEWER_RF_EXPLORER_SETTINGS,
    analysed_dir,
)
from analysis.pipeline.shared_constants import (
    resolve_single_touch_npz,
    single_touch_npz_filename,
)
from analysis.receptive_field_mapping.data.rf_boundary_io import (
    boundary_response_fields_npz_path,
    boundary_session_extract_dir,
)
from analysis.receptive_field_mapping.boundary.registry import params_schema_of
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    DEFAULT_BOUNDARY_METHOD,
    BoundaryParams,
)
from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply
from analysis.touch_analytics.pipeline_shared import session_id_from_path

from .rf_cluster_pipeline import _resolve_explorer_session_paths

logger = logging.getLogger(__name__)


def _resolve_explorer_load_specs(
    input_items: List[Tuple[Path, Path]],
) -> List[Tuple[str, Path, Path, Path, Path]]:
    """Return ``(session_id, series_csv, forearm_ply, camera_settings_dir, cache_dir)``.

    Extends :func:`_resolve_explorer_session_paths` (one spec per input item, in
    order) with each session's resolved camera-settings folder and explorer
    cache folder, so ``load_explorer_data`` receives every path explicitly.
    """
    session_specs = _resolve_explorer_session_paths(input_items)
    return [
        (
            session_id, series_csv, forearm_ply,
            analysed_dir(database_path, SPATIAL_SET_CAMERA),
            analysed_dir(database_path, VIEWER_EXPLORE_PRECOMPUTE_CACHES),
        )
        for (session_id, series_csv, forearm_ply), (_, database_path)
        in zip(session_specs, input_items, strict=True)
    ]


def _depth_blocks_dirs(
    input_items: List[Tuple[Path, Path]], contact_depth_field: Optional[dict], caller: str,
) -> dict:
    """``session_id -> <session merged root>/<blocks_stage_dir>`` for every item."""
    from analysis.receptive_field_mapping.data.interpolated_contacts import (
        depth_blocks_dir_for,
    )

    return {
        session_id_from_path(csv_path): depth_blocks_dir_for(
            csv_path.parent, contact_depth_field, caller
        )
        for csv_path, _ in input_items
    }


def precompute_explorer_caches(
    input_items: List[Tuple[Path, Path]],
    contact_depth_field: Optional[dict],
    max_workers: int = 4,
) -> None:
    """Pre-compute .npz sidecar caches for the RF Feature-Space Explorer.

    Resolves the series-augmented CSV and forearm PLY for each session, then
    calls ``load_explorer_data()`` in a thread pool so the KDTree computation
    and CSV reads run concurrently.  ``load_explorer_data`` is internally
    idempotent: sessions with a fresh ``.npz`` cache are skipped
    automatically (cache hit, ~200 ms each).  Each session's cache lives in
    ``analysed_dir(database_path, VIEWER_EXPLORE_PRECOMPUTE_CACHES)`` and its
    camera settings are read from ``analysed_dir(database_path, SPATIAL_SET_CAMERA)``.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples, one per session.
    max_workers:
        Number of parallel worker threads.  Defaults to 4; keep ≤ 4 to avoid
        excessive peak memory (each session may allocate ~1–2 GB during CSV
        read and contact-point array construction).
    """
    from analysis.receptive_field_mapping.data.rf_explorer_data import load_explorer_data

    session_specs = _resolve_explorer_load_specs(input_items)
    n = len(session_specs)
    if n == 0:
        return
    depth_blocks_dirs = _depth_blocks_dirs(
        input_items, contact_depth_field, "precompute_explorer_caches"
    )

    print(
        f"[RF Explorer] Pre-computing caches for {n} session(s)"
        f" (max_workers={min(max_workers, n)})..."
    )

    def _compute_one(spec: Tuple[str, Path, Path, Path, Path]) -> None:
        session_id, series_csv, forearm_ply, camera_settings_dir, cache_dir = spec
        print(f"[RF Explorer] → {session_id} ...", flush=True)
        load_explorer_data(
            series_csv, forearm_ply, camera_settings_dir, cache_dir,
            depth_blocks_dir=depth_blocks_dirs[session_id],
        )
        print(f"[RF Explorer] ✓ {session_id}", flush=True)

    with ThreadPoolExecutor(max_workers=min(max_workers, n)) as executor:
        list(executor.map(_compute_one, session_specs))

    print(f"[RF Explorer] Cache pre-computation complete ({n} session(s)).")


def launch_feature_space_explorer(
    input_items: List[Tuple[Path, Path]],
    contact_depth_field: Optional[dict],
) -> None:
    """Launch the RF Feature-Space Explorer GUI for all sessions in input_items.

    Resolves the series-augmented CSV and forearm PLY for each session, loads
    ``ExplorerData`` via ``load_explorer_data()`` in a thread pool, then opens
    the ``RFFeatureSpaceExplorer`` window.  When caches are warm the load is
    near-instant; on a cache miss the KDTree computation runs in parallel
    across sessions.  Blocks until the user closes the window.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples, one per
        session — the same format used throughout the analysis pipeline.
    """
    from analysis.receptive_field_mapping.data.rf_explorer_data import load_explorer_data
    from analysis.receptive_field_mapping.gui import RFFeatureSpaceExplorer
    from PyQt5.QtWidgets import QApplication

    session_specs = _resolve_explorer_load_specs(input_items)
    n = len(session_specs)
    if n == 0:
        raise ValueError("launch_feature_space_explorer: no sessions to display.")
    depth_blocks_dirs = _depth_blocks_dirs(
        input_items, contact_depth_field, "launch_feature_space_explorer"
    )

    print(f"[RF Explorer] Loading {n} session(s)...")

    def _load_one(spec: Tuple[str, Path, Path, Path, Path]) -> Tuple[str, object]:
        session_id, series_csv, forearm_ply, camera_settings_dir, cache_dir = spec
        return session_id, load_explorer_data(
            series_csv, forearm_ply, camera_settings_dir, cache_dir,
            depth_blocks_dir=depth_blocks_dirs[session_id],
        )

    with ThreadPoolExecutor(max_workers=min(4, n)) as executor:
        sessions: List[Tuple[str, object]] = list(executor.map(_load_one, session_specs))

    first_label, first_data = sessions[0]
    first_database_path = input_items[0][1]
    settings_path = analysed_dir(first_database_path, VIEWER_RF_EXPLORER_SETTINGS)

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFFeatureSpaceExplorer(
        explorer_data=first_data,
        sessions=sessions,
        settings_path=settings_path,
    )
    viewer.show()
    app.exec_()


def launch_touch_playback_explorer(
    input_items: List[Tuple[Path, Path]],
    contact_depth_field: Optional[dict] = None,
    *,
    depth_weight_alpha: float,
    feature_outcomes_config: Path,
    neuron_labels_config: Path,
) -> None:
    """Launch the Touch Playback Explorer GUI for all sessions in input_items.

    Resolves the series-augmented CSV and forearm PLY for each session, loads
    ``PlaybackData`` via ``load_playback_data()`` in a thread pool, then opens
    the ``TouchPlaybackExplorer`` window.  When caches are warm the load is
    near-instant; on a cache miss the computation runs in parallel across
    sessions.  Blocks until the user closes the window.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples, one per
        session — the same format used throughout the analysis pipeline.
    contact_depth_field:
        Options block naming the blocks stage subdirectory holding the
        interpolated contact depth fields.
        Required: each contact point's vertex identity is read off those parquets,
        so the viewer draws the same assignment the pipeline writes to disk.
    depth_weight_alpha:
        Depth-weighting exponent for the window's heatmap, **keyword-only and
        required**.  The viewer applies the same per-contact-point weighting the
        ``spatial_map_single_touch`` stage applies, so that the map on screen and
        the map in ``single_touch_rf_maps_mean.npz`` are the same quantity.  There
        is no default at any level: an un-threaded alpha is a ``TypeError`` here,
        not a window quietly drawing the unweighted map.
    feature_outcomes_config:
        **Required.** The feature-outcomes run config (``configs/feature_outcomes_*.yaml``)
        whose single-touch table (``touch_table_all.csv`` of its table stage, scope suffix
        included) supplies the measured values and validity of the info panel.
    neuron_labels_config:
        **Required.** ``configs/neuron_labels.yaml`` (key ``neuron_labels``): each session's N1-N11 label.
    """
    from analysis.feature_outcomes.common import folders_for
    from analysis.feature_outcomes.config import load_config as load_feature_outcomes_config
    from analysis.receptive_field_mapping.data.touch_playback_data import load_playback_data
    from analysis.receptive_field_mapping.data.touch_playback_info import (
        excluded_keys_of_session,
        load_neuron_labels,
        load_touch_infos,
    )
    from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import (
        _require_depth_field_config,
    )
    from analysis.receptive_field_mapping.gui import TouchPlaybackExplorer
    from PyQt5.QtWidgets import QApplication

    _require_depth_field_config(contact_depth_field)

    session_specs = _resolve_explorer_session_paths(input_items)
    n = len(session_specs)
    if n == 0:
        raise ValueError("launch_touch_playback_explorer: no sessions to display.")

    # ``csv_path.parent`` is the session's merged output root; the stage subdirectory
    # under it comes from config. No path fragment is composed from repo knowledge.
    depth_blocks_dir_by_session = _depth_blocks_dirs(
        input_items, contact_depth_field, "launch_touch_playback_explorer"
    )

    print(f"[Touch Playback] Loading {n} session(s)...")

    def _load_one(spec: Tuple[str, Path, Path]) -> Tuple[str, object]:
        session_id, series_csv, forearm_ply = spec
        return session_id, load_playback_data(
            series_csv,
            forearm_ply,
            depth_blocks_dir=depth_blocks_dir_by_session[session_id],
            session_id=session_id,
        )

    with ThreadPoolExecutor(max_workers=min(4, n)) as executor:
        sessions: List[Tuple[str, object]] = list(executor.map(_load_one, session_specs))

    first_label, first_data = sessions[0]

    # Labels and measured values of every single touch: the single-touch table of the
    # final feature-outcomes run (measured) + the series CSV (protocol labels).
    fo_cfg = load_feature_outcomes_config(feature_outcomes_config)
    neuron_label_of = load_neuron_labels(neuron_labels_config)
    # Gesture types the single-touch table keeps (its builder's scope); other types in the playback data are shown flagged "not in the analysis".
    from analysis.touch_analytics.single_touch.config import load_config as load_table_config

    table_cfg = load_table_config(fo_cfg.sub_config_paths["single_touch_table"])
    table_gesture_types = tuple(table_cfg.tap_gesture_types) + tuple(table_cfg.stroke_gesture_types)
    touch_infos = {}
    for (session_id, series_csv, _), (_, database_path) in zip(session_specs, input_items, strict=True):
        table_csv = folders_for(fo_cfg, database_path).table / "touch_table_all.csv"
        touch_infos[session_id] = load_touch_infos(
            session_id, series_csv, table_csv, neuron_label_of[session_id.split("_", 1)[1]], table_gesture_types,
            excluded=excluded_keys_of_session(table_cfg, session_id, series_csv),
        )
        n_excluded = sum(1 for i in touch_infos[session_id].values() if i.excluded_reason is not None)
        n_flagged = sum(1 for i in touch_infos[session_id].values() if not i.in_table) - n_excluded
        print(f"[Touch Playback] {session_id}: {n_flagged} single touch(es) of a gesture type outside the analysis table "
              f"{table_gesture_types} and {n_excluded} excluded by configuration are shown flagged 'not in the analysis'", flush=True)

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = TouchPlaybackExplorer(
        playback_data=first_data,
        sessions=[(f"{touch_infos[sid][next(iter(touch_infos[sid]))].neuron_label} ({sid})", data) for sid, data in sessions],
        touch_infos={
            f"{infos[next(iter(infos))].neuron_label} ({sid})": infos for sid, infos in touch_infos.items()
        },
        depth_weight_alpha=depth_weight_alpha,
        title=f"Touch Playback Explorer - {', '.join(i[next(iter(i))].neuron_label for i in touch_infos.values())}",
    )
    viewer.show()
    app.exec_()


def launch_single_touch_rf_explorer(
    input_items: List[Tuple[Path, Path]],
    neuron_mode: str = "iff",
    iff_metric: str = "mean",
) -> None:
    """Launch the Single-Touch RF Explorer GUI for all sessions in input_items.

    Resolves the per-session ``.npz`` file and forearm PLY, loads
    ``SingleTouchRFViewerData`` via ``load_single_touch_rf_data()`` in a thread
    pool, then opens the ``SingleTouchRFExplorer`` window.  Blocks until the
    user closes the window.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples, one per
        session — the same format used throughout the analysis pipeline.
    neuron_mode:
        ``"iff"`` or ``"spike"`` — must match the mode used when
        ``run_single_touch_rf_mapping`` was run.  Only used to validate the
        loaded data; the actual mode is stored in the ``.npz`` file.
    iff_metric:
        Which IFF aggregation NPZ to load — ``"mean"`` (default) or ``"max"``.
        Falls back to the legacy ``"single_touch_rf_maps.npz"`` for
        ``"mean"`` when the new split file does not yet exist.
    """
    from analysis.receptive_field_mapping.gui.single_touch_rf_explorer import (
        SingleTouchRFExplorer,
        load_single_touch_rf_data,
    )
    from PyQt5.QtWidgets import QApplication

    n = len(input_items)
    if n == 0:
        raise ValueError("launch_single_touch_rf_explorer: no sessions to display.")

    def _resolve_and_load(item: Tuple[Path, Path]) -> Tuple[str, object]:
        csv_path, database_path = item
        session_id = session_id_from_path(csv_path)
        session_dir = analysed_dir(database_path, SPATIAL_MAP_SINGLE_TOUCH) / session_id
        npz_path = resolve_single_touch_npz(session_dir, iff_metric)
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise ValueError(
                f"launch_single_touch_rf_explorer: forearm PLY not found for "
                f"session '{session_id}' in {csv_path.parent}"
            )
        return session_id, load_single_touch_rf_data(npz_path, forearm_ply_path, session_id)

    print(f"[Single-Touch RF Explorer] Loading {n} session(s)...")

    with ThreadPoolExecutor(max_workers=min(4, n)) as executor:
        sessions: List[Tuple[str, object]] = list(
            executor.map(_resolve_and_load, input_items)
        )

    first_label, first_data = sessions[0]

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = SingleTouchRFExplorer(
        data=first_data,
        sessions=sessions,
    )
    viewer.show()
    app.exec_()


def launch_touch_population_explorer(
    input_items: List[Tuple[Path, Path]],
    contact_depth_field: Optional[dict],
    neuron_mode: str = "iff",
    iff_metric: str = "mean",
) -> None:
    """Launch the Touch Population Explorer GUI for all sessions in input_items.

    Resolves the series-augmented CSV and forearm PLY for each session, loads
    ``PopulationData`` via ``load_population_data()`` in a thread pool, then opens
    the ``TouchPopulationExplorer`` window.  When caches are warm the load is
    near-instant; on a cache miss the computation runs in parallel across
    sessions.  Blocks until the user closes the window.

    For each session, also attempts to load a ``PopulationRFData`` from the
    pre-computed single-touch RF maps NPZ (produced by
    ``run_single_touch_rf_mapping``).  If the ``.npz`` is absent for a session,
    ``None`` is stored in ``rf_sessions`` for that position — the viewer
    gracefully disables RF heatmap mode for that session.  If the file exists
    but is corrupt or misaligned, the ``ValueError`` from
    ``load_population_rf_data`` propagates immediately (fail-fast).

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples, one per
        session — the same format used throughout the analysis pipeline.
    neuron_mode:
        ``"iff"`` or ``"spike"`` — must match the mode used when
        ``run_single_touch_rf_mapping`` was run.  Passed to the viewer so it
        can label the RF heatmap axis correctly.
    iff_metric:
        Which IFF aggregation NPZ to load — ``"mean"`` (default) or ``"max"``.
        Falls back to the legacy ``"single_touch_rf_maps.npz"`` for
        ``"mean"`` when the new split file does not yet exist.
    """
    from analysis.receptive_field_mapping.data.touch_population_data import (
        load_population_data,
        load_population_rf_data,
        PopulationRFData,
    )
    from analysis.receptive_field_mapping.gui import TouchPopulationExplorer
    from PyQt5.QtWidgets import QApplication

    session_specs = _resolve_explorer_session_paths(input_items)
    n = len(session_specs)
    if n == 0:
        raise ValueError("launch_touch_population_explorer: no sessions to display.")
    depth_blocks_dirs = _depth_blocks_dirs(
        input_items, contact_depth_field, "launch_touch_population_explorer"
    )

    print(f"[Touch Population] Loading {n} session(s)...")

    # _resolve_explorer_session_paths returns one spec per input item, in order.
    load_args = [
        (spec, analysed_dir(database_path, STIMULUS_EXTRACT_FEATURES))
        for spec, (_, database_path) in zip(session_specs, input_items, strict=True)
    ]

    def _load_one(arg: Tuple[Tuple[str, Path, Path], Path]) -> Tuple[str, object]:
        (session_id, series_csv, forearm_ply), touch_features_dir = arg
        return session_id, load_population_data(
            series_csv, forearm_ply, touch_features_dir=touch_features_dir,
            depth_blocks_dir=depth_blocks_dirs[session_id],
        )

    with ThreadPoolExecutor(max_workers=min(4, n)) as executor:
        sessions: List[Tuple[str, object]] = list(executor.map(_load_one, load_args))

    # Resolve RF data per session — None if .npz absent, ValueError propagates if corrupt.
    rf_sessions: List[Optional[PopulationRFData]] = []
    for (csv_path, database_path), (session_id, pop_data) in zip(input_items, sessions):
        session_dir = analysed_dir(database_path, SPATIAL_MAP_SINGLE_TOUCH) / session_id
        try:
            npz_path = resolve_single_touch_npz(session_dir, iff_metric)
        except FileNotFoundError:
            print(
                f"[Touch Population] {session_id}: RF .npz not found — "
                f"RF heatmap mode disabled for this session."
            )
            rf_sessions.append(None)
        else:
            n_vertices = len(pop_data.forearm_vertices)
            rf_sessions.append(
                load_population_rf_data(npz_path, pop_data.touch_triple_keys, n_vertices)
            )

    first_label, first_data = sessions[0]

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = TouchPopulationExplorer(
        population_data=first_data,
        sessions=sessions,
        rf_sessions=rf_sessions,
    )
    viewer.show()
    app.exec_()


def launch_gallery_viewer(
    output_dir: Path,
    combo_name: str,
    clusterer_name: str,
    gesture_type: str | None = None,
    *,
    camera_settings_dir: Path,
) -> None:
    """Launch the RF cluster gallery viewer for the given combo/clusterer pair.

    Opens a PyQt5 window with a thumbnail sidebar and interactive 3D PyVista
    view.  Blocks until the user closes the window.

    Parameters
    ----------
    output_dir:
        Root of the RF cluster artifact directory (same as extraction output_dir).
    combo_name:
        Feature combination / cluster group name (e.g. ``"pressure_velocity_mean"``).
    clusterer_name:
        Clusterer profile name (e.g. ``"binning"``).
    gesture_type:
        When the cluster group used ``per_type_clustering``, pass the gesture type
        (``"tap"``, ``"stroke_proximal"``, ``"stroke_distal"``) to load the correct
        per-type artifact tree.  ``None`` loads the flat artifact tree.
    camera_settings_dir:
        Resolved ``spatial_set_camera`` folder holding ``rf_camera_settings.json``
        (keyword-only, required).
    """
    from analysis.receptive_field_mapping.data.rf_gallery_data import load_gallery_data
    from analysis.receptive_field_mapping.gui import RFClusterGalleryViewer
    from PyQt5.QtWidgets import QApplication

    gallery_data = load_gallery_data(
        output_dir, combo_name, clusterer_name, gesture_type,
        camera_settings_dir=camera_settings_dir,
    )
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFClusterGalleryViewer(gallery_data)
    viewer.show()
    app.exec_()


def surface_viewer_npz_path(database_path: Path, iff_metric: str, session_id: str) -> Path:
    """Grid NPZ the RF Surface Viewer reads: the DEFAULT boundary method's copy.

    Since the per-method fan-out, ``population_response_fields.npz`` is written
    inside each ``<method>/`` folder (the grids are method-independent). The viewer
    reads the copy of :data:`DEFAULT_BOUNDARY_METHOD` (``area_curve``).
    """
    return boundary_response_fields_npz_path(
        boundary_session_extract_dir(Path(database_path), iff_metric, session_id),
        DEFAULT_BOUNDARY_METHOD,
        session_id,
    )


def launch_rf_surface_viewer(
    input_items: List[Tuple[Path, Path]],
    neuron_mode: str = "iff",
    iff_metric: str = "mean",
) -> None:
    """Launch the RF Surface Viewer for all sessions in input_items.

    Resolves the per-session ``_population_response_fields.npz`` produced by
    ``run_population_response_field_extraction`` (the default boundary method's
    copy, see :func:`surface_viewer_npz_path`) and opens the ``RFSurfaceViewer`` window.
    Raises ``ValueError`` if the NPZ is absent for any session (fail-fast).
    Blocks until the user closes the window.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples.
    neuron_mode:
        Accepted for interface consistency; the NPZ is mode-agnostic.
    iff_metric:
        Which IFF aggregation variant to load (``"mean"`` or ``"max"``).
    """
    from analysis.receptive_field_mapping.gui.rf_surface_viewer import RFSurfaceViewer
    from PyQt5.QtWidgets import QApplication

    n = len(input_items)
    if n == 0:
        raise ValueError("launch_rf_surface_viewer: no sessions to display.")

    sessions: List[Tuple[str, Path]] = []
    for csv_path, database_path in input_items:
        session_id = session_id_from_path(csv_path)
        npz_path = surface_viewer_npz_path(database_path, iff_metric, session_id)
        if not npz_path.exists():
            raise ValueError(
                f"launch_rf_surface_viewer: vertex NPZ not found for session "
                f"'{session_id}': {npz_path}"
            )
        sessions.append((session_id, npz_path))

    print(f"[RF Surface Viewer] Launching viewer for {n} session(s)...")

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFSurfaceViewer(sessions=sessions)
    viewer.show()
    app.exec_()


def launch_rf_camera_settings_viewer(
    input_items: List[Tuple[Path, Path]],
) -> None:
    """Launch the RF Camera Settings GUI for all sessions in input_items.

    Passes session paths to the viewer which loads data on-demand per session.
    Blocks until the user closes the window.
    Camera settings are saved to
    ``analysed_dir(database_path, SPATIAL_SET_CAMERA)/rf_camera_settings.json``.
    """
    from analysis.receptive_field_mapping.gui.rf_camera_settings_viewer import RFCameraSettingsViewer
    from PyQt5.QtWidgets import QApplication

    session_specs = _resolve_explorer_session_paths(input_items)
    n = len(session_specs)
    if n == 0:
        raise ValueError("launch_rf_camera_settings_viewer: no sessions to display.")

    print(f"[RF Camera Settings] Launching viewer for {n} session(s)...")

    database_path = input_items[0][1]
    output_dir = analysed_dir(database_path, SPATIAL_SET_CAMERA)

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFCameraSettingsViewer(
        sessions=session_specs,
        output_dir=output_dir,
    )
    viewer.show()
    app.exec_()


def launch_slim_uv_config_viewer(
    input_items: List[Tuple[Path, Path]],
    dag_defaults: dict,
) -> None:
    """Launch the SLIM UV per-session config GUI for all sessions in input_items.

    For each session, resolves the forearm PLY path, the single-touch RF maps
    NPZ path, and the ``spatial_configure_slim_uv`` folder; then opens the
    ``SlimUvConfigViewer`` window.  Blocks until the user closes the window.
    Per-session ``slim_uv_config.yaml`` files are written to
    ``analysed_dir(database_path, SPATIAL_CONFIGURE_SLIM_UV)/<session_id>/``
    on "Accept".

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples — the same
        shape used throughout the analysis pipeline.
    dag_defaults:
        DAG-level defaults forwarded to ``make_default_config`` when a session
        has no existing per-session config.  Expected keys: ``mesh_method``,
        ``max_edge_mm``, ``clean_steps``, ``n_iter``, ``save_diagnostics``.

    Notes
    -----
    Missing ``rf_maps_npz`` is **not** raised here — the path is still passed
    to the GUI so the user can configure the session.  The error surfaces at
    "Process" time inside the worker thread with a clear message.  Missing
    ``forearm_ply_path`` **is** raised eagerly: without the raw point cloud
    the GUI has nothing to display.
    """
    from analysis.receptive_field_mapping.gui.slim_uv_config_viewer import SlimUvConfigViewer
    from PyQt5.QtWidgets import QApplication

    n = len(input_items)
    if n == 0:
        raise ValueError("launch_slim_uv_config_viewer: no sessions to display.")

    sessions: list[dict] = []
    for csv_path, database_path in input_items:
        session_id = session_id_from_path(csv_path)
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise FileNotFoundError(
                f"launch_slim_uv_config_viewer: forearm PLY not found "
                f"for session '{session_id}' in {csv_path.parent} — "
                "run forearm extraction first."
            )
        # The SLIM UV config viewer always uses the mean-IFF NPZ — it is a
        # diagnostic display tool and mean is the canonical reference.
        rf_maps_npz = (
            analysed_dir(database_path, SPATIAL_MAP_SINGLE_TOUCH)
            / session_id / single_touch_npz_filename("mean")
        )
        output_dir = analysed_dir(database_path, SPATIAL_CONFIGURE_SLIM_UV)
        sessions.append({
            "session_id": session_id,
            "forearm_ply_path": forearm_ply_path,
            "rf_maps_npz": rf_maps_npz,
            "output_dir": output_dir,
        })

    print(f"[SLIM UV Config] Launching viewer for {n} session(s)...")

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = SlimUvConfigViewer(
        sessions=sessions,
        dag_defaults=dag_defaults,
    )
    viewer.show()
    app.exec_()


#: Radial seed keys the ``spatial_tune_rf_contours`` node passes in
#: ``dag_defaults``. The tuner GUI seeds an un-tuned (session, gesture) from the
#: ``radial`` method's declared schema defaults
#: (:func:`~analysis.receptive_field_mapping.data.rf_contour_params_io.defaults_from_boundary_params`),
#: not from these values.
CONTOUR_TUNING_RADIAL_SEED_KEYS = (
    "radial_gauss_sigma",
    "radial_hess_sigma",
    "radial_envelope_smooth_sigma",
)


def contour_tuning_boundary_params(dag_defaults: dict) -> BoundaryParams:
    """Build the stage-level :class:`BoundaryParams` that seed the contour tuner.

    ``BoundaryParams`` no longer carries the radial-detector scalars (they moved
    onto the ``radial`` method's ``params_schema``) and the tuner seeds them from
    that schema. The DAG node still lists radial seeds, so each must equal the
    schema default the GUI actually uses: a differing value would be silently
    ignored, so it raises instead. ``neuron_mode`` is never read by the tuner; it
    is a required ``BoundaryParams`` field, not a data fallback.
    """
    required = (
        "iff_metric", "median_filter_size",
        *CONTOUR_TUNING_RADIAL_SEED_KEYS,
    )
    missing = [k for k in required if k not in dag_defaults]
    if missing:
        raise KeyError(f"contour tuning: dag_defaults is missing key(s) {missing}")
    schema_defaults = {spec.key: spec.default for spec in params_schema_of("radial")}
    differing = {
        k: (dag_defaults[k], schema_defaults[k])
        for k in CONTOUR_TUNING_RADIAL_SEED_KEYS
        if float(dag_defaults[k]) != float(schema_defaults[k])
    }
    if differing:
        raise ValueError(
            "contour tuning: the tuner seeds the radial scalars from the 'radial' "
            "method's schema defaults, but spatial_tune_rf_contours sets other "
            f"values {{key: (dag, schema)}} = {differing}. Make them equal, or "
            "change the radial method's ParamSpec defaults."
        )
    return BoundaryParams(
        neuron_mode="iff",
        median_filter_size=dag_defaults["median_filter_size"],
        iff_metric=dag_defaults["iff_metric"],
    )


def launch_rf_contour_tuning_viewer(
    missing_items: List[Tuple[Path, Path]],
    dag_defaults: dict,
) -> None:
    """Launch the per-(session, gesture) RF-contour parameter tuning GUI.

    For each session, resolves the shared param-free response-fields NPZ produced
    by ``spatial_build_response_fields`` under
    ``spatial_build_response_fields/<session>/`` (no iff-metric subfolder — the
    param-free arrays the tuner reads are metric-independent) and opens the
    ``RFContourTuningViewer`` window.  Blocks until the user closes the window.
    Per-(session, gesture) ``<session>_<gesture>_contour_params.json`` files are
    written under ``spatial_tune_rf_contours/iff_<metric>/`` on "Validate" (the
    JSON-output convention still keys on ``iff_metric``).

    Parameters
    ----------
    missing_items:
        List of ``(aggregated_csv_path, database_path)`` tuples — the same shape
        used throughout the analysis pipeline.  Typically the subset of sessions
        that still have at least one un-tuned (session, gesture) combination.
    dag_defaults:
        DAG-level defaults.  Required keys: ``iff_metric`` (str) and the five
        global contour parameters (``median_filter_size``,
        ``radial_gauss_sigma``, ``radial_hess_sigma``,
        ``radial_envelope_smooth_sigma``). The radial three must equal the
        ``radial`` schema defaults the GUI seeds from (see
        :func:`contour_tuning_boundary_params`; raises otherwise).

    Raises
    ------
    ValueError
        If ``missing_items`` is empty or a session's response-fields NPZ is
        absent (fail-fast — the tuner cannot preview a session without it).
    """
    from analysis.receptive_field_mapping.data.rf_contour_params_io import (
        contour_params_root,
    )
    from analysis.receptive_field_mapping.gui.rf_contour_tuning_viewer import (
        RFContourTuningViewer,
    )
    from PyQt5.QtWidgets import QApplication

    n = len(missing_items)
    if n == 0:
        raise ValueError("launch_rf_contour_tuning_viewer: no sessions to display.")

    iff_metric = dag_defaults["iff_metric"]
    boundary_params = contour_tuning_boundary_params(dag_defaults)

    sessions: list[dict] = []
    for csv_path, database_path in missing_items:
        session_id = session_id_from_path(csv_path)
        npz_path = (
            analysed_dir(database_path, SPATIAL_BUILD_RESPONSE_FIELDS)
            / session_id / f"{session_id}_response_fields.npz"
        )
        if not npz_path.exists():
            raise ValueError(
                f"launch_rf_contour_tuning_viewer: response-fields NPZ not found "
                f"for session '{session_id}': {npz_path}. Run "
                "spatial_build_response_fields first."
            )
        # Forearm PLY (RF-centered space, sibling of the aggregated CSV) is the
        # colour source for the 2D forearm background — the same always-present
        # source the stroke-axis viewer reads (independent of NPZ regeneration).
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply_path is None:
            raise FileNotFoundError(
                f"launch_rf_contour_tuning_viewer: forearm PLY not found for "
                f"session '{session_id}': expected "
                f"{csv_path.parent / f'{session_id}_forearm.ply'}."
            )
        sessions.append({
            "session_id": session_id,
            "npz_path": npz_path,
            "forearm_ply_path": forearm_ply_path,
        })

    root = contour_params_root(
        analysed_dir(missing_items[0][1], SPATIAL_TUNE_RF_CONTOURS), iff_metric,
    )

    print(f"[RF Contour Tuning] Launching viewer for {n} session(s)...")

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFContourTuningViewer(
        sessions=sessions,
        boundary_params=boundary_params,
        contour_params_root=root,
    )
    viewer.show()
    app.exec_()


def launch_stroke_axis_viewer(
    missing_items: List[Tuple[Path, Path]],
    dag_defaults: dict,
) -> None:
    """Launch the per-session manual stroke-axis GUI.

    For each session, resolves the per-frame ``_prepared.csv`` (written by
    ``touch_prepare_sessions``, carrying ``contact_location_{x,y,z}`` +
    ``gesture_type``) and the SLIM-UV ``.npz`` cache (written by
    ``spatial_precompute_slim_uv``), then opens the ``RFStrokeAxisViewer`` window.
    Blocks until the user closes the window. Per-session
    ``<session>_stroke_axis.json`` files are written under
    ``analysed_dir(database_path, SPATIAL_CONFIGURE_STROKE_AXIS)/<session>/``
    on "Validate".

    Parameters
    ----------
    missing_items:
        List of ``(aggregated_csv_path, database_path)`` tuples — the same shape
        used throughout the analysis pipeline. Typically the subset of sessions
        that still have no saved stroke-axis JSON.
    dag_defaults:
        DAG-level defaults, accepted for interface consistency with the other
        ``viewer_required`` launchers (the stroke-axis GUI seeds its axis from the
        data, so no scalar defaults are consumed).

    Raises
    ------
    ValueError
        If ``missing_items`` is empty.
    FileNotFoundError
        If a session's prepared CSV or SLIM-UV cache is absent (fail-fast — the
        GUI cannot derive the UV motion without them).
    """
    from analysis.receptive_field_mapping.gui.rf_stroke_axis_viewer import (
        RFStrokeAxisViewer,
    )
    from PyQt5.QtWidgets import QApplication

    n = len(missing_items)
    if n == 0:
        raise ValueError("launch_stroke_axis_viewer: no sessions to display.")

    sessions: list[dict] = []
    for csv_path, database_path in missing_items:
        session_id = session_id_from_path(csv_path)
        prepared_csv = (
            analysed_dir(database_path, TOUCH_PREPARE_SESSIONS)
            / f"{session_id}_prepared.csv"
        )
        if not prepared_csv.exists():
            raise FileNotFoundError(
                f"launch_stroke_axis_viewer: prepared CSV not found for session "
                f"'{session_id}': {prepared_csv}. Run 'touch_prepare_sessions' first."
            )
        slim_cache_path = (
            analysed_dir(database_path, SPATIAL_PRECOMPUTE_SLIM_UV)
            / session_id / f"{session_id}_slim_uv.npz"
        )
        if not slim_cache_path.exists():
            raise FileNotFoundError(
                f"launch_stroke_axis_viewer: SLIM UV cache not found for session "
                f"'{session_id}': {slim_cache_path}. Run "
                "'spatial_precompute_slim_uv' first."
            )
        # Forearm PLY (RF-centered space, sibling of the aggregated CSV) provides
        # the per-triangle skin colour used to fill the forearm mesh background.
        forearm_ply_path = resolve_forearm_ply(csv_path.parent, session_id)
        sessions.append({
            "session_id": session_id,
            "prepared_csv": prepared_csv,
            "slim_cache_path": slim_cache_path,
            "forearm_ply_path": forearm_ply_path,
        })

    root = analysed_dir(missing_items[0][1], SPATIAL_CONFIGURE_STROKE_AXIS)

    print(f"[Stroke Axis] Launching viewer for {n} session(s)...")

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = RFStrokeAxisViewer(
        sessions=sessions,
        stroke_axis_root=root,
    )
    viewer.show()
    app.exec_()
