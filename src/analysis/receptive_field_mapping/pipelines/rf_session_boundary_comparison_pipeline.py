import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.pipeline.shared_constants import IFF_METRICS, session_id_from_path
from analysis.receptive_field_mapping.data.rf_boundary_io import (
    boundary_contour_npz_path,
    boundary_session_extract_dir,
    discover_boundary_methods,
    load_boundary_npz_view,
)
from analysis.receptive_field_mapping.data.rf_boundary_preparation import (
    compute_session_colour_limits,
)
from analysis.receptive_field_mapping.rendering.neuron_type_colors import (
    SessionColorScheme,
    build_session_color_scheme,
)
from analysis.receptive_field_mapping.rendering.rf_boundary_comparison_renderer import (
    render_boundary_contour_overlay,
    render_boundary_contour_overlay_circular,
    render_boundary_metric_panels,
    render_session_gesture_heatmap,
)
from analysis.receptive_field_mapping.rendering.rf_nested_levels_renderer import (
    boundary_overlay_kwargs,
)
from analysis.receptive_field_mapping.rendering.rf_population_map_renderer import (
    CircularCropOutline,
    compute_highest_contour_center,
    compute_uv_to_mm_scale,
    render_population_rf_circular_crop,
    render_population_rf_circular_crop_outlines,
)

logger = logging.getLogger(__name__)

PANEL_METRICS = [
    'area_mm2',
    'perimeter_mm',
    'circularity',
    'pca_major_mm',
    'pca_minor_mm',
    'pca_aspect_ratio',
    'pca_orientation_deg',
    'mean_iff_on_contour',
    'iff_at_centroid',
    'centroid_shift_tap_vs_stroke_mm',
    'centroid_shift_proximal_vs_distal_mm',
]

# Cross-method overlay of the 'all' RF outlines: one figure per session under
# ``output_dir/ALL_METHODS_DIRNAME``. Every outline is drawn as red dashes with
# black gaps; methods differ by dash length. Only the gradient centroid is marked.
# A discovered method missing from the dash table raises (no default style).
ALL_METHODS_DIRNAME = 'all_methods'
_OVERLAY_OUTLINE_DASHES = {
    'gradient': (0, (6, 6)),
    'inflection': (0, (2.5, 2.5)),
    'radial': (0, (0.8, 0.8)),
}
_OVERLAY_OUTLINE_COLOR = '#E00000'
_OVERLAY_OUTLINE_GAPCOLOR = 'black'
_OVERLAY_OUTLINE_LINEWIDTH = 1.5
_OVERLAY_CENTROID_METHOD = 'gradient'
# Same crop radius / iso-contour count as the boundary stage's circular crops.
_OVERLAY_RADIUS_MM = 50.0
_OVERLAY_CONTOUR_LEVELS = 6
# Boundary-method-independent arrays: every method folder holds its own copy of the
# session's response-fields NPZ, and the overlay draws one of them, so all copies
# must agree.
_OVERLAY_SHARED_KEYS = (
    'forearm_uv', 'forearm_V', 'forearm_faces', 'grid_u_all', 'grid_v_all', 'grid_z_all',
)


def run_session_rf_boundary_comparison(
    session_configs: list[tuple[Path, Path]],
    output_dir: Path,
    force_processing: bool = False,
    iff_metric: str = "mean",
    neuron_summary_xlsx: Path | None = None,
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    contour_color: str = "red",
    circular_crop_margin: float = 0.0,
) -> None:
    """Discover every boundary method and emit one comparison sub-output per method.

    Each discovered ``<method>/`` produces its own comparison tree under
    ``output_dir/<method>/`` via identical per-method logic (:func:`_run_for_method`),
    so methods never overwrite each other. Boundary geometry is read from the
    method-blind :class:`BoundaryContour` records, never from method-named NPZ keys.

    Then renders one cross-method figure per session under
    ``output_dir/all_methods/`` (:func:`_run_all_methods_overlay`): the 'all'
    outlines of every discovered method on one circular-crop heat map.
    """
    if iff_metric not in IFF_METRICS:
        raise ValueError(
            f"[Session RF Boundary Comparison] Invalid iff_metric {iff_metric!r}. "
            f"Expected one of {IFF_METRICS}."
        )
    if not session_configs:
        raise ValueError("[Session RF Boundary Comparison] session_configs is empty.")

    records_by_session, methods = discover_boundary_methods(session_configs, iff_metric)
    for method_name in methods:
        _run_for_method(
            session_configs=session_configs,
            output_dir=output_dir / method_name,
            method_name=method_name,
            records_by_session=records_by_session,
            force_processing=force_processing,
            iff_metric=iff_metric,
            neuron_summary_xlsx=neuron_summary_xlsx,
            heatmap_space=heatmap_space,
            cmap=cmap,
            contour_color=contour_color,
            circular_crop_margin=circular_crop_margin,
        )
    _run_all_methods_overlay(
        session_configs=session_configs,
        output_dir=output_dir / ALL_METHODS_DIRNAME,
        methods=methods,
        records_by_session=records_by_session,
        force_processing=force_processing,
        iff_metric=iff_metric,
        heatmap_space=heatmap_space,
        cmap=cmap,
        circular_crop_margin=circular_crop_margin,
    )


def _run_for_method(
    session_configs: list[tuple[Path, Path]],
    output_dir: Path,
    method_name: str,
    records_by_session: dict[str, dict],
    force_processing: bool = False,
    iff_metric: str = "mean",
    neuron_summary_xlsx: Path | None = None,
    heatmap_space: str = "linear",
    cmap: str = "inferno",
    contour_color: str = "red",
    circular_crop_margin: float = 0.0,
) -> None:
    sentinel_path = output_dir / 'session_rf_boundary_comparison_done.json'

    if sentinel_path.exists() and not force_processing:
        logger.info("[Session RF Boundary Comparison] up-to-date, skipping.")
        return

    contour_overlays_dir = output_dir / 'contour_overlays'
    metric_panels_dir = output_dir / 'metric_panels'
    heatmap_dir = output_dir / 'session_gesture_heatmaps'

    for d in (output_dir, contour_overlays_dir, metric_panels_dir, heatmap_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info(
        "[Session RF Boundary Comparison] method %s: building summary DataFrame from %d sessions...",
        method_name, len(session_configs),
    )
    df, contour_data, centroid_data = _build_summary_dataframe(
        session_configs, method_name, records_by_session, iff_metric=iff_metric,
    )

    csv_path = output_dir / 'session_rf_boundary_summary.csv'
    df.to_csv(csv_path, index=False)
    logger.info("[Session RF Boundary Comparison] wrote %s", csv_path.name)

    # Build per-session color scheme when neuron_summary_xlsx is provided.
    # When None, session_colors and neuron_type_legend remain None and the
    # renderer falls back to uniform steelblue (explicitly required by plan).
    session_colors: dict[str, str] | None = None
    neuron_type_legend: dict[str, str] | None = None
    if neuron_summary_xlsx is not None:
        session_ids = df['session_id'].unique().tolist()
        scheme: SessionColorScheme = build_session_color_scheme(session_ids, neuron_summary_xlsx)
        session_colors = scheme.session_color
        neuron_type_legend = scheme.type_color

    metric_limits = _global_metric_limits(df, PANEL_METRICS)
    uv_limits = _global_uv_limits(contour_data)

    for gtype, contours in contour_data.items():
        if not contours:
            continue
        centroids = centroid_data.get(gtype, {})
        render_boundary_contour_overlay(
            contours=contours,
            centroids=centroids,
            gesture_type=gtype,
            output_path=contour_overlays_dir / f'contour_overlay_{gtype}.png',
            uv_limits=uv_limits,
        )
        all_contour_pts = np.vstack(list(contours.values()))
        radius_uv_overlay = float(np.linalg.norm(all_contour_pts.max(axis=0) - all_contour_pts.min(axis=0))) / 2
        render_boundary_contour_overlay_circular(
            contours=contours,
            centroids=centroids,
            gesture_type=gtype,
            output_path=contour_overlays_dir / f'contour_overlay_circular_{gtype}.png',
            radius_uv=radius_uv_overlay,
            circular_crop_margin=circular_crop_margin,
        )

    for gtype in df['gesture_type'].unique():
        gdf = df[df['gesture_type'] == gtype]
        render_boundary_metric_panels(
            df=gdf,
            gesture_type=gtype,
            metrics=PANEL_METRICS,
            output_path=metric_panels_dir / f'metric_panels_{gtype}.png',
            metric_limits=metric_limits,
            session_colors=session_colors,
            neuron_type_legend=neuron_type_legend,
        )

    for metric in PANEL_METRICS:
        render_session_gesture_heatmap(
            df=df,
            metric_name=metric,
            output_path=heatmap_dir / f'heatmap_{metric}.png',
            cluster_sessions=(df['session_id'].nunique() >= 3),
        )

    # --- Circular crops per session × gesture type ---
    circular_crops_root = output_dir / 'circular_crops'

    # Collect all grid_z values across sessions and gtypes to compute global vmin/vmax
    all_grid_z_values: list[np.ndarray] = []
    render_data_per_session: list[tuple[str, dict]] = []

    for sc_csv_path, sc_db_path in session_configs:
        sc_csv_path = Path(sc_csv_path)
        sc_db_path = Path(sc_db_path)
        session_id = session_id_from_path(sc_csv_path)
        session_records = records_by_session[session_id]
        if method_name not in session_records:
            continue
        session_dir = boundary_session_extract_dir(sc_db_path, iff_metric, session_id)
        npz = load_boundary_npz_view(
            session_dir, method_name, session_id, session_records[method_name],
        )
        render_data = _load_heatmap_rendering_data_from_npz(npz)
        render_data_per_session.append((session_id, render_data))
        for gdata in render_data['per_gtype'].values():
            if gdata['centroid_uv'] is None:
                continue
            finite_z = gdata['grid_z'][np.isfinite(gdata['grid_z']) & (gdata['grid_z'] > 0)]
            if finite_z.size > 0:
                all_grid_z_values.append(finite_z)

    if all_grid_z_values:
        all_z_concat = np.concatenate(all_grid_z_values)
        global_vmax = float(all_z_concat.max())
        vmin_candidates = all_z_concat[all_z_concat > 0]
        global_vmin = float(vmin_candidates.min()) if vmin_candidates.size > 0 else global_vmax * 1e-3

        for session_id, render_data in render_data_per_session:
            session_crops_dir = circular_crops_root / session_id
            session_crops_dir.mkdir(parents=True, exist_ok=True)

            radius_mm = 50.0
            scale = compute_uv_to_mm_scale(
                render_data['forearm_uv'], render_data['forearm_V'], render_data['forearm_faces'],
            )
            radius_uv = radius_mm / scale
            margin = radius_uv * circular_crop_margin

            # Session-fixed circle centers from the 'all' gesture
            all_gdata = render_data['per_gtype'].get('all')
            if all_gdata is None or all_gdata['centroid_uv'] is None:
                logger.warning(
                    "[Session RF Boundary Comparison] %s: no 'all' gesture data — skipping circular crops.",
                    session_id,
                )
                continue

            session_centroid = all_gdata['centroid_uv']
            session_peak = all_gdata.get('peak_uv')
            session_contour_center = compute_highest_contour_center(
                all_gdata['grid_u'], all_gdata['grid_v'], all_gdata['grid_z'], n_levels=6,
            )

            session_crop_centers: list[np.ndarray] = [session_centroid]
            if session_peak is not None:
                session_crop_centers.append(session_peak)
            if session_contour_center is not None:
                session_crop_centers.append(session_contour_center)

            centers_arr = np.array(session_crop_centers)
            shared_xlim = (
                float(centers_arr[:, 0].min()) - radius_uv - margin,
                float(centers_arr[:, 0].max()) + radius_uv + margin,
            )
            shared_ylim = (
                float(centers_arr[:, 1].min()) - radius_uv - margin,
                float(centers_arr[:, 1].max()) + radius_uv + margin,
            )

            centroid_dir = session_crops_dir / 'centroid'
            peak_dir = session_crops_dir / 'peak'
            contour_center_dir = session_crops_dir / 'contour_center'
            for d_path in (centroid_dir, peak_dir, contour_center_dir):
                d_path.mkdir(parents=True, exist_ok=True)

            for gtype, gdata in render_data['per_gtype'].items():
                if gdata['centroid_uv'] is None:
                    continue

                gtype_peak = gdata.get('peak_uv')
                gtype_contour_center = compute_highest_contour_center(
                    gdata['grid_u'], gdata['grid_v'], gdata['grid_z'], n_levels=6,
                )

                crop_jobs: list[tuple[np.ndarray, np.ndarray, Path]] = [
                    (session_centroid, gdata['centroid_uv'],
                     centroid_dir / f'{session_id}_rf_circular_centroid_{gtype}.png'),
                ]
                if session_peak is not None:
                    crop_jobs.append((
                        session_peak, gtype_peak if gtype_peak is not None else gdata['centroid_uv'],
                        peak_dir / f'{session_id}_rf_circular_peak_{gtype}.png',
                    ))
                if session_contour_center is not None:
                    crop_jobs.append((
                        session_contour_center, gtype_contour_center if gtype_contour_center is not None else session_contour_center,
                        contour_center_dir / f'{session_id}_rf_circular_contour_center_{gtype}.png',
                    ))

                for center_uv, marker_uv, out_path in crop_jobs:
                    crop_kwargs = dict(
                        u_grid=gdata['grid_u'],
                        v_grid=gdata['grid_v'],
                        interp_grid=gdata['grid_z'],
                        forearm_uv=render_data['forearm_uv'],
                        forearm_V=render_data['forearm_V'],
                        forearm_faces=render_data['forearm_faces'],
                        center_uv=center_uv,
                        radius_mm=radius_mm,
                        vmax=global_vmax,
                        vmin=global_vmin,
                        vertex_colors=render_data['slim_vertex_colors'],
                        heatmap_space=heatmap_space,
                        cmap=cmap,
                        dpi=300,
                        contour_levels=6,
                        centroid_uv=marker_uv,
                        xlim=shared_xlim,
                        ylim=shared_ylim,
                    )
                    # Original crop — preserved unchanged (no RF boundary overlay).
                    render_population_rf_circular_crop(output_path=out_path, **crop_kwargs)
                    logger.info(
                        "[Session RF Boundary Comparison] %s: saved circular crop → %s",
                        session_id, out_path.name,
                    )
                    # Duplicate crop with the RF boundary overlaid: a multi-level
                    # method (contour.levels non-empty) draws every level in its
                    # fixed colour; a single-level one its closed contour in
                    # contour_color.
                    boundary_path = out_path.with_name(f'{out_path.stem}_rfboundary{out_path.suffix}')
                    render_population_rf_circular_crop(
                        output_path=boundary_path,
                        boundary_color=contour_color,
                        **boundary_overlay_kwargs(
                            records_by_session[session_id][method_name][gtype].contour,
                        ),
                        **crop_kwargs,
                    )
                    logger.info(
                        "[Session RF Boundary Comparison] %s: saved circular crop → %s",
                        session_id, boundary_path.name,
                    )
    else:
        logger.warning(
            "[Session RF Boundary Comparison] no valid heatmap data found across sessions "
            "— skipping circular crop rendering."
        )

    _write_sentinel(sentinel_path, n_sessions=len(session_configs))


def all_methods_overlay_png_name(session_id: str) -> str:
    return f'{session_id}_rf_population_all_circular_centroid_local_rfboundary_all_methods.png'


def _run_all_methods_overlay(
    session_configs: list[tuple[Path, Path]],
    output_dir: Path,
    methods: list[str],
    records_by_session: dict[str, dict],
    force_processing: bool,
    iff_metric: str,
    heatmap_space: str,
    cmap: str,
    circular_crop_margin: float,
) -> None:
    """Render, per session, every method's 'all' RF outline on one circular crop.

    Output: ``output_dir/circular_crops/<sid>/<sid>_rf_population_all_circular_centroid_local_rfboundary_all_methods.png``
    plus a ``all_methods_overlay_done.json`` sentinel (own staleness gate, so a
    forced re-run of the task regenerates it and an unforced run fills it in once).

    Every session must carry every discovered method's boundary NPZ and
    response-fields NPZ (raise otherwise). A method whose 'all' outline is absent
    (the detector legitimately found none) is drawn as a legend-only
    ``"<method>: no outline found"`` entry.
    """
    sentinel_path = output_dir / 'all_methods_overlay_done.json'
    if sentinel_path.exists() and not force_processing:
        logger.info("[Session RF Boundary Comparison] all-methods overlay up-to-date, skipping.")
        return

    unstyled = [m for m in methods if m not in _OVERLAY_OUTLINE_DASHES]
    if unstyled:
        raise ValueError(
            f"[Session RF Boundary Comparison] no overlay dash style for boundary "
            f"method(s) {unstyled}; add them to _OVERLAY_OUTLINE_DASHES."
        )

    for sc_csv_path, sc_db_path in session_configs:
        session_id = session_id_from_path(Path(sc_csv_path))
        session_dir = boundary_session_extract_dir(Path(sc_db_path), iff_metric, session_id)
        out_path = output_dir / 'circular_crops' / session_id / all_methods_overlay_png_name(session_id)
        _render_session_all_methods_overlay(
            session_id=session_id,
            session_dir=session_dir,
            methods=methods,
            session_records=records_by_session[session_id],
            output_path=out_path,
            heatmap_space=heatmap_space,
            cmap=cmap,
            circular_crop_margin=circular_crop_margin,
        )
        logger.info(
            "[Session RF Boundary Comparison] %s: saved all-methods overlay → %s",
            session_id, out_path.name,
        )

    _write_sentinel(sentinel_path, n_sessions=len(session_configs))


def _render_session_all_methods_overlay(
    session_id: str,
    session_dir: Path,
    methods: list[str],
    session_records: dict[str, dict],
    output_path: Path,
    heatmap_space: str,
    cmap: str,
    circular_crop_margin: float,
) -> None:
    """One session's cross-method 'all' outline overlay (see :func:`_run_all_methods_overlay`).

    Mirrors the boundary stage's ``*_all_circular_centroid_local_rfboundary`` crop
    (session-local colour scale, 50 mm radius, 6 iso-contours) except that the
    circle is centred on the method-independent highest-contour centre and the
    viewport is the union of every present method's crop viewport.
    """
    missing = [m for m in methods if m not in session_records]
    if missing:
        raise FileNotFoundError(
            f"[Session RF Boundary Comparison] {session_id}: boundary NPZ missing for "
            f"method(s) {missing} — expected "
            f"{[str(boundary_contour_npz_path(session_dir, m, session_id)) for m in missing]}"
        )

    shared: dict[str, np.ndarray] | None = None
    shared_from = None
    vertex_colors: np.ndarray | None = None
    heatmaps: list[np.ndarray] = []
    for method_name in methods:
        npz = load_boundary_npz_view(session_dir, method_name, session_id, session_records[method_name])
        stored_method = str(npz['boundary_method'])
        if stored_method != method_name:
            raise ValueError(
                f"[Session RF Boundary Comparison] {session_id}: response-fields NPZ in "
                f"{method_name!r} folder records boundary_method={stored_method!r}"
            )
        arrays = {k: np.asarray(npz[k]) for k in _OVERLAY_SHARED_KEYS}
        # Absent key = the boundary stage had no PLY vertex colours and drew a grey
        # mesh; render the same way. Presence must still agree across methods.
        method_colors = (
            np.asarray(npz['slim_vertex_colors'], dtype=np.float64)
            if 'slim_vertex_colors' in npz else None
        )
        method_heatmaps = [
            np.asarray(npz[f'heatmap_{g}'], dtype=np.float64) for g in npz['gesture_types']
        ]
        if shared is None:
            shared, shared_from = arrays, method_name
            vertex_colors, heatmaps = method_colors, method_heatmaps
            continue
        for key in _OVERLAY_SHARED_KEYS:
            if not np.array_equal(shared[key], arrays[key], equal_nan=True):
                raise ValueError(
                    f"[Session RF Boundary Comparison] {session_id}: {key!r} differs between "
                    f"the {shared_from!r} and {method_name!r} response-fields NPZs — re-run "
                    "spatial_extract_boundaries so all methods share one grid."
                )
        if (vertex_colors is None) != (method_colors is None) or (
            vertex_colors is not None and not np.array_equal(vertex_colors, method_colors)
        ):
            raise ValueError(
                f"[Session RF Boundary Comparison] {session_id}: 'slim_vertex_colors' differs "
                f"between the {shared_from!r} and {method_name!r} response-fields NPZs."
            )
        if len(heatmaps) != len(method_heatmaps) or not all(
            np.array_equal(a, b, equal_nan=True) for a, b in zip(heatmaps, method_heatmaps)
        ):
            raise ValueError(
                f"[Session RF Boundary Comparison] {session_id}: per-gesture heatmaps differ "
                f"between the {shared_from!r} and {method_name!r} response-fields NPZs."
            )

    forearm_uv = shared['forearm_uv'].astype(np.float64)
    forearm_V = shared['forearm_V'].astype(np.float64)
    forearm_faces = shared['forearm_faces'].astype(np.int32)
    grid_u, grid_v, grid_z = shared['grid_u_all'], shared['grid_v_all'], shared['grid_z_all']

    vmax, vmin = compute_session_colour_limits(heatmaps, session_id)
    center_uv = compute_highest_contour_center(grid_u, grid_v, grid_z, n_levels=_OVERLAY_CONTOUR_LEVELS)
    if center_uv is None:
        raise ValueError(
            f"[Session RF Boundary Comparison] {session_id}: the 'all' heat map has no "
            "highest-contour centre (empty or constant grid)."
        )
    radius_uv = _OVERLAY_RADIUS_MM / compute_uv_to_mm_scale(forearm_uv, forearm_V, forearm_faces)
    margin = radius_uv * circular_crop_margin

    outlines: list[CircularCropOutline] = []
    viewport_centers: list[np.ndarray] = [center_uv]
    centroid_drawn = False
    for method_name in methods:
        record = session_records[method_name].get('all')
        contour_uv = centroid_uv = None
        if record is not None:
            contour_uv = np.asarray(record.contour.contour_uv, dtype=np.float64)
            centroid = np.asarray(record.contour.centroid_uv, dtype=np.float64)
            viewport_centers += [centroid, np.asarray(record.contour.peak_uv, dtype=np.float64)]
            if method_name == _OVERLAY_CENTROID_METHOD:
                centroid_uv = centroid
                centroid_drawn = True
        outlines.append(CircularCropOutline(
            label=method_name,
            contour_uv=contour_uv,
            centroid_uv=centroid_uv,
            linestyle=_OVERLAY_OUTLINE_DASHES[method_name],
            color=_OVERLAY_OUTLINE_COLOR,
            gapcolor=_OVERLAY_OUTLINE_GAPCOLOR,
            linewidth=_OVERLAY_OUTLINE_LINEWIDTH,
        ))

    # Union of the per-method boundary-stage viewports (centroid, peak and
    # contour centre of each, ± radius + margin) so every outline fits.
    centers_arr = np.array(viewport_centers)
    xlim = (
        float(centers_arr[:, 0].min()) - radius_uv - margin,
        float(centers_arr[:, 0].max()) + radius_uv + margin,
    )
    ylim = (
        float(centers_arr[:, 1].min()) - radius_uv - margin,
        float(centers_arr[:, 1].max()) + radius_uv + margin,
    )
    legend_title = "'all' RF outline"
    if centroid_drawn:
        legend_title += f" (+ = {_OVERLAY_CENTROID_METHOD} centroid)"

    render_population_rf_circular_crop_outlines(
        u_grid=grid_u,
        v_grid=grid_v,
        interp_grid=grid_z,
        forearm_uv=forearm_uv,
        forearm_V=forearm_V,
        forearm_faces=forearm_faces,
        center_uv=center_uv,
        radius_mm=_OVERLAY_RADIUS_MM,
        vmax=vmax,
        vmin=vmin,
        output_path=output_path,
        outlines=outlines,
        legend_title=legend_title,
        xlim=xlim,
        ylim=ylim,
        vertex_colors=vertex_colors,
        heatmap_space=heatmap_space,
        cmap=cmap,
        dpi=300,
        contour_levels=_OVERLAY_CONTOUR_LEVELS,
    )


def level_summary_columns(contour, uv_to_mm: float) -> dict:
    """Per-level summary-CSV columns of a multi-level boundary (``{}`` otherwise).

    The row's top-level metrics are those of ``contour.primary_level``; these
    columns add, per level ``L`` (main island): ``level_L_area_uv_mm2`` (UV area x
    scale^2, like ``area_uv_mm2``), ``level_L_r_eq_mm`` (= sqrt(area / pi)),
    ``level_L_value`` (iso-value, response units) and ``level_L_censored``, plus
    ``primary_level``.
    """
    if not contour.levels:
        return {}
    if not (np.isfinite(uv_to_mm) and uv_to_mm > 0):
        raise ValueError(f"level_summary_columns: uv_to_mm must be > 0, got {uv_to_mm}")
    cols: dict = {'primary_level': str(contour.primary_level)}
    for name, lv in contour.levels.items():
        area_mm2 = float(lv.area_uv) * uv_to_mm ** 2
        cols[f'level_{name}_area_uv_mm2'] = area_mm2
        cols[f'level_{name}_r_eq_mm'] = float(np.sqrt(area_mm2 / np.pi))
        cols[f'level_{name}_value'] = float(lv.level_value)
        cols[f'level_{name}_censored'] = bool(lv.censored)
    return cols


def _global_metric_limits(
    df: pd.DataFrame,
    metrics: list[str],
) -> dict[str, tuple[float, float]]:
    """Per-metric (lo, hi) over every (session, gesture) row, with a 5% margin.

    Positive-only metrics are anchored at 0 so bar baselines stay visible.
    Metrics with no finite values raise — fail-fast per pipeline convention.
    """
    limits: dict[str, tuple[float, float]] = {}
    for m in metrics:
        col = df[m].to_numpy(dtype=float)
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            raise ValueError(
                f"_global_metric_limits: metric '{m}' has no finite values across "
                f"any session × gesture row — cannot determine shared limits."
            )
        lo = float(finite.min())
        hi = float(finite.max())
        if lo == hi:
            pad = abs(lo) * 0.05 if lo != 0.0 else 1.0
            limits[m] = (lo - pad, hi + pad)
            continue
        span = hi - lo
        margin = 0.05 * span
        lo_out = lo - margin if lo < 0.0 else 0.0
        hi_out = hi + margin if hi > 0.0 else 0.0
        limits[m] = (lo_out, hi_out)
    return limits


def _global_uv_limits(
    contour_data: dict[str, dict[str, np.ndarray]],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """(xlim, ylim) covering every contour across every session × gesture, with margin."""
    all_pts: list[np.ndarray] = []
    for gtype_contours in contour_data.values():
        for contour in gtype_contours.values():
            all_pts.append(contour)
    if not all_pts:
        return None
    pts = np.vstack(all_pts)
    u_min, u_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    v_min, v_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    u_margin = 0.05 * (u_max - u_min) if u_max > u_min else 1.0
    v_margin = 0.05 * (v_max - v_min) if v_max > v_min else 1.0
    return (u_min - u_margin, u_max + u_margin), (v_min - v_margin, v_max + v_margin)


def _load_boundary_metrics_from_npz(
    npz,
    session_id: str,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    gesture_types = list(npz['gesture_types'])

    forearm_uv = npz['forearm_uv'].astype(np.float64)
    forearm_V = npz['forearm_V'].astype(np.float64)
    forearm_faces = npz['forearm_faces'].astype(np.int32)
    uv_to_mm = compute_uv_to_mm_scale(forearm_uv, forearm_V, forearm_faces)

    rows: list[dict] = []
    contours_by_gtype: dict[str, np.ndarray] = {}
    centroids_by_gtype: dict[str, np.ndarray] = {}

    all_nan = True

    for gtype in gesture_types:
        contour_key = f'boundary_contour_uv_{gtype}'
        has_boundary = contour_key in npz

        if has_boundary:
            all_nan = False

            contour = npz[contour_key].astype(np.float64)
            centroid = npz[f'boundary_centroid_uv_{gtype}'].astype(np.float64)
            contours_by_gtype[gtype] = contour
            centroids_by_gtype[gtype] = centroid

            area_mm2 = float(npz[f'boundary_area_xyz_mm2_{gtype}'])
            perimeter_mm = float(npz[f'boundary_perimeter_xyz_mm_{gtype}'])
            circularity = float(npz[f'boundary_circularity_{gtype}'])
            pca_major_mm = float(npz[f'boundary_pca_major_uv_{gtype}']) * uv_to_mm
            pca_minor_mm = float(npz[f'boundary_pca_minor_uv_{gtype}']) * uv_to_mm
            pca_orientation_deg = float(npz[f'boundary_pca_orientation_deg_{gtype}'])
            mean_iff_on_contour = float(npz[f'boundary_mean_iff_on_contour_{gtype}'])
            iff_at_centroid_key = f'boundary_iff_at_centroid_{gtype}'
            iff_at_centroid = float(npz[iff_at_centroid_key]) if iff_at_centroid_key in npz else float('nan')
            area_uv_mm2 = float(npz[f'boundary_area_uv_{gtype}']) * uv_to_mm ** 2
            perimeter_uv_mm = float(npz[f'boundary_perimeter_uv_{gtype}']) * uv_to_mm
            centroid_xyz = npz[f'boundary_centroid_xyz_{gtype}'].astype(np.float64)

            pca_aspect_ratio = pca_major_mm / pca_minor_mm if pca_minor_mm != 0.0 else float('nan')

            row = {
                'session_id': session_id,
                'gesture_type': gtype,
                'uv_to_mm_scale': uv_to_mm,
                'area_mm2': area_mm2,
                'perimeter_mm': perimeter_mm,
                'circularity': circularity,
                'pca_major_mm': pca_major_mm,
                'pca_minor_mm': pca_minor_mm,
                'pca_aspect_ratio': pca_aspect_ratio,
                'pca_orientation_deg': pca_orientation_deg,
                'mean_iff_on_contour': mean_iff_on_contour,
                'iff_at_centroid': iff_at_centroid,
                'centroid_x_mm': float(centroid_xyz[0]),
                'centroid_y_mm': float(centroid_xyz[1]),
                'centroid_z_mm': float(centroid_xyz[2]),
                'area_uv_mm2': area_uv_mm2,
                'perimeter_uv_mm': perimeter_uv_mm,
            }
        else:
            row = {
                'session_id': session_id,
                'gesture_type': gtype,
                'uv_to_mm_scale': uv_to_mm,
                'area_mm2': float('nan'),
                'perimeter_mm': float('nan'),
                'circularity': float('nan'),
                'pca_major_mm': float('nan'),
                'pca_minor_mm': float('nan'),
                'pca_aspect_ratio': float('nan'),
                'pca_orientation_deg': float('nan'),
                'mean_iff_on_contour': float('nan'),
                'iff_at_centroid': float('nan'),
                'centroid_x_mm': float('nan'),
                'centroid_y_mm': float('nan'),
                'centroid_z_mm': float('nan'),
                'area_uv_mm2': float('nan'),
                'perimeter_uv_mm': float('nan'),
            }

        rows.append(row)

    if all_nan:
        logger.warning(
            "[Session RF Boundary Comparison] %s: no boundaries detected — all rows will be NaN",
            session_id,
        )

    return rows, contours_by_gtype, centroids_by_gtype


def _load_heatmap_rendering_data_from_npz(npz) -> dict:
    """Load mesh and per-gesture heatmap arrays from a session view for circular crop rendering.

    ``npz`` is a :class:`~...data.rf_boundary_io.BoundaryNpzView` exposing the grid
    NPZ plus the discovered boundary geometry under the legacy ``boundary_*`` keys.

    Returns a dict with:
    - ``forearm_uv`` (N, 2) float64
    - ``forearm_V``  (N, 3) float64
    - ``forearm_faces`` (F, 3) int32
    - ``slim_vertex_colors`` (N, 4) float64, or zeros array if key absent
    - ``per_gtype`` dict keyed by gesture type string, each value a dict with:
        - ``grid_u``, ``grid_v``, ``grid_z`` — interpolated heatmap meshgrids
        - ``centroid_uv`` — (2,) float64 centroid, or None if key absent for that gtype
    """
    forearm_uv = npz['forearm_uv'].astype(np.float64)
    forearm_V = npz['forearm_V'].astype(np.float64)
    forearm_faces = npz['forearm_faces'].astype(np.int32)

    if 'slim_vertex_colors' in npz:
        slim_vertex_colors = npz['slim_vertex_colors'].astype(np.float64)
    else:
        slim_vertex_colors = np.zeros((forearm_V.shape[0], 4), dtype=np.float64)

    # Discover gesture types from grid_u_* keys
    npz_keys = set(npz.files)
    gtypes = [k[len('grid_u_'):] for k in npz_keys if k.startswith('grid_u_')]

    per_gtype: dict[str, dict] = {}
    for gtype in gtypes:
        centroid_key = f'boundary_centroid_uv_{gtype}'
        centroid_uv = (
            npz[centroid_key].astype(np.float64)
            if centroid_key in npz_keys
            else None
        )
        peak_key = f'boundary_peak_uv_{gtype}'
        peak_uv = (
            npz[peak_key].astype(np.float64)
            if peak_key in npz_keys
            else None
        )
        contour_key = f'boundary_contour_uv_{gtype}'
        contour_uv = (
            npz[contour_key].astype(np.float64)
            if contour_key in npz_keys
            else None
        )
        per_gtype[gtype] = {
            'grid_u': npz[f'grid_u_{gtype}'],
            'grid_v': npz[f'grid_v_{gtype}'],
            'grid_z': npz[f'grid_z_{gtype}'],
            'centroid_uv': centroid_uv,
            'peak_uv': peak_uv,
            'contour_uv': contour_uv,
        }

    return {
        'forearm_uv': forearm_uv,
        'forearm_V': forearm_V,
        'forearm_faces': forearm_faces,
        'slim_vertex_colors': slim_vertex_colors,
        'per_gtype': per_gtype,
    }


def _centroid_distance_3d(
    df: pd.DataFrame,
    session_id: str,
    gtype_a: str,
    gtype_b: str,
) -> float:
    """Euclidean distance between the XYZ centroids of two gesture types for one session.

    Returns NaN when either gesture type has no inflection boundary (centroid is NaN).
    Raises if the session/gesture row is missing entirely — that indicates a corrupt
    DataFrame, not a valid absent-boundary case.
    """
    xyz_cols = ['centroid_x_mm', 'centroid_y_mm', 'centroid_z_mm']
    session_df = df[df['session_id'] == session_id]

    mask_a = session_df['gesture_type'] == gtype_a
    mask_b = session_df['gesture_type'] == gtype_b

    if not mask_a.any():
        raise ValueError(
            f"_centroid_distance_3d: session '{session_id}' has no row for gesture_type "
            f"'{gtype_a}' — DataFrame is structurally incomplete."
        )
    if not mask_b.any():
        raise ValueError(
            f"_centroid_distance_3d: session '{session_id}' has no row for gesture_type "
            f"'{gtype_b}' — DataFrame is structurally incomplete."
        )

    xyz_a = session_df.loc[mask_a, xyz_cols].to_numpy(dtype=np.float64).squeeze()
    xyz_b = session_df.loc[mask_b, xyz_cols].to_numpy(dtype=np.float64).squeeze()

    if not np.all(np.isfinite(xyz_a)) or not np.all(np.isfinite(xyz_b)):
        return float('nan')

    return float(np.linalg.norm(xyz_a - xyz_b))


def _add_centroid_shift_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add pairwise centroid shift distance columns to the summary DataFrame.

    Computes per session:
    - ``centroid_shift_tap_vs_stroke_mm``: Euclidean distance between 'tap' and 'stroke'
      centroids in 3D mm space.
    - ``centroid_shift_proximal_vs_distal_mm``: Euclidean distance between
      'stroke_proximal' and 'stroke_distal' centroids in 3D mm space.

    Both columns are NaN when either gesture type in the pair has no inflection boundary.
    The columns are broadcast to every row for that session (one value per session, repeated
    across all gesture-type rows), so bar chart renderers can pivot on any gesture type.
    """
    shift_tap_stroke: dict[str, float] = {}
    shift_prox_dist: dict[str, float] = {}

    for session_id in df['session_id'].unique():
        shift_tap_stroke[session_id] = _centroid_distance_3d(df, session_id, 'tap', 'stroke')
        shift_prox_dist[session_id] = _centroid_distance_3d(
            df, session_id, 'stroke_proximal', 'stroke_distal'
        )

    df = df.copy()
    df['centroid_shift_tap_vs_stroke_mm'] = df['session_id'].map(shift_tap_stroke).astype(np.float64)
    df['centroid_shift_proximal_vs_distal_mm'] = df['session_id'].map(shift_prox_dist).astype(np.float64)
    return df


def _build_summary_dataframe(
    session_configs: list[tuple[Path, Path]],
    method_name: str,
    records_by_session: dict[str, dict],
    iff_metric: str = "mean",
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    all_rows: list[dict] = []
    contour_data: dict[str, dict[str, np.ndarray]] = {}
    centroid_data: dict[str, dict[str, np.ndarray]] = {}

    for csv_path, db_path in session_configs:
        csv_path = Path(csv_path)
        db_path = Path(db_path)

        session_id = session_id_from_path(csv_path)
        session_records = records_by_session[session_id]
        if method_name not in session_records:
            logger.warning(
                "[Session RF Boundary Comparison] %s: no %s boundary folder — skipping session.",
                session_id, method_name,
            )
            continue
        session_dir = boundary_session_extract_dir(db_path, iff_metric, session_id)
        npz = load_boundary_npz_view(
            session_dir, method_name, session_id, session_records[method_name],
        )

        logger.info("[Session RF Boundary Comparison] loading %s / %s", session_id, method_name)
        rows, contours_by_gtype, centroids_by_gtype = _load_boundary_metrics_from_npz(
            npz, session_id
        )
        method_records = session_records[method_name]
        for row in rows:
            row.update(level_summary_columns(
                method_records[row['gesture_type']].contour, row['uv_to_mm_scale'],
            ))
        all_rows.extend(rows)

        for gtype, contour in contours_by_gtype.items():
            contour_data.setdefault(gtype, {})[session_id] = contour
        for gtype, centroid in centroids_by_gtype.items():
            centroid_data.setdefault(gtype, {})[session_id] = centroid

    df = pd.DataFrame(all_rows)
    df = df.astype({
        'session_id': str,
        'gesture_type': str,
        'uv_to_mm_scale': np.float64,
        'area_mm2': np.float64,
        'perimeter_mm': np.float64,
        'circularity': np.float64,
        'pca_major_mm': np.float64,
        'pca_minor_mm': np.float64,
        'pca_aspect_ratio': np.float64,
        'pca_orientation_deg': np.float64,
        'mean_iff_on_contour': np.float64,
        'iff_at_centroid': np.float64,
        'centroid_x_mm': np.float64,
        'centroid_y_mm': np.float64,
        'centroid_z_mm': np.float64,
        'area_uv_mm2': np.float64,
        'perimeter_uv_mm': np.float64,
    })

    df = _add_centroid_shift_columns(df)

    return df, contour_data, centroid_data


def _write_sentinel(sentinel_path: Path, n_sessions: int) -> None:
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sentinel_path, 'w') as f:
        json.dump({'done': True, 'n_sessions': n_sessions}, f)
    logger.info("[Session RF Boundary Comparison] wrote sentinel → %s", sentinel_path.name)
