"""Canonical layout of the ``4_analysed/`` output tree.

This module is the only place that knows how ``4_analysed/`` is organised.
Pipeline code never joins ``"4_analysed"`` itself: orchestration calls
:func:`analysed_dir` with one of the constants below and passes the resolved
``Path`` to each stage.

Layout rules
------------
- **Groups.** ``4_analysed/`` holds six fixed group folders:
  ``0_foundation``, ``1_manual_settings``, ``2_spatial``, ``3_stimulus``,
  ``4_cross`` and ``9_viewer``.
- **Stage numbers.** Inside a group every folder is named ``NN_<short name>``.
  Numbers go up in steps of 10 so a new step can be slotted in (``25_...``)
  without renaming others. Steps that run in parallel share a number.
- **Short name.** The DAG node name with its domain prefix (``touch_``,
  ``spatial_``, ``stimulus_``, ``cross_``) removed, e.g. node
  ``spatial_build_response_fields`` -> ``2_spatial/40_build_response_fields``.
  Because the folder no longer spells the full node name, each
  :class:`LayoutEntry` records its writing node(s) in ``nodes``; node ->
  folder is a lookup over :data:`LAYOUT`, never a string match.
- **Exceptions to the short-name rule.**
  ``2_spatial/50_extract_boundaries`` is shared by the aggregate node and the
  three ``spatial_extract_boundary__<method>`` nodes;
  ``4_cross/10_cluster_rf`` is shared by three ``cross_*_cluster_*`` nodes and
  matches none of them; ``4_cross/10_tuning_rf_metrics`` is written by
  ``spatial_tuning_rf_metrics`` (it reads stimulus outputs, hence the cross
  group).
- **Manual settings.** ``1_manual_settings/`` holds only files typed in
  through the GUI (camera, slim-UV config, stroke axis, contour params). They
  are pipeline inputs and never derived outputs.
- **Viewer state.** ``9_viewer/`` holds GUI caches and UI preferences that no
  pipeline node reads. Its entries carry no stage number and no node.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ANALYSED_ROOT = "4_analysed"

GROUPS: tuple[str, ...] = (
    "0_foundation",
    "1_manual_settings",
    "2_spatial",
    "3_stimulus",
    "4_cross",
    "9_viewer",
)
VIEWER_GROUP = "9_viewer"


@dataclass(frozen=True)
class LayoutEntry:
    """One folder (or viewer file) under ``4_analysed/``.

    ``order`` is ``None`` only for ``9_viewer`` entries, which are not stages.
    """

    constant: str
    group: str
    order: int | None
    name: str
    nodes: tuple[str, ...]
    contents: str

    @property
    def path(self) -> str:
        """Relative path under ``4_analysed/``."""
        if self.order is None:
            return f"{self.group}/{self.name}"
        return f"{self.group}/{self.order:02d}_{self.name}"


LAYOUT: tuple[LayoutEntry, ...] = (
    # -- 0_foundation ---------------------------------------------------------
    LayoutEntry("TOUCH_SUMMARIZE_BLOCKS", "0_foundation", 10, "summarize_blocks",
                ("touch_summarize_blocks",),
                "per-block session summary tables"),
    LayoutEntry("TOUCH_PREPARE_SESSIONS", "0_foundation", 10, "prepare_sessions",
                ("touch_prepare_sessions",),
                "<sid>_prepared.csv + gesture/metadata summaries"),
    LayoutEntry("TOUCH_COMPUTE_SERIES", "0_foundation", 20, "compute_series",
                ("touch_compute_series",),
                "<sid>_series_augmented.csv"),
    LayoutEntry("TOUCH_BUILD_TOUCH_TABLE", "0_foundation", 30, "build_touch_table",
                ("touch_build_touch_table",),
                "per_tap_fall_speed.csv, per_stroke_contact_speed.csv, touch_table_all.csv (+ .sha256), exports"),
    # -- 1_manual_settings (hand-entered in the GUI) --------------------------
    LayoutEntry("SPATIAL_SET_CAMERA", "1_manual_settings", 10, "set_camera",
                ("spatial_set_camera",),
                "rf_camera_settings.json"),
    LayoutEntry("SPATIAL_CONFIGURE_SLIM_UV", "1_manual_settings", 20, "configure_slim_uv",
                ("spatial_configure_slim_uv",),
                "<sid>/slim_uv_config.yaml"),
    LayoutEntry("SPATIAL_CONFIGURE_STROKE_AXIS", "1_manual_settings", 30, "configure_stroke_axis",
                ("spatial_configure_stroke_axis",),
                "<sid>/<sid>_stroke_axis.json"),
    LayoutEntry("SPATIAL_TUNE_RF_CONTOURS", "1_manual_settings", 40, "tune_rf_contours",
                ("spatial_tune_rf_contours",),
                "iff_<metric>/ per-session contour parameters"),
    # -- 2_spatial ------------------------------------------------------------
    LayoutEntry("SPATIAL_MAP_SINGLE_TOUCH", "2_spatial", 10, "map_single_touch",
                ("spatial_map_single_touch",),
                "<sid>/ single-touch RF maps npz"),
    LayoutEntry("SPATIAL_PRECOMPUTE_SLIM_UV", "2_spatial", 20, "precompute_slim_uv",
                ("spatial_precompute_slim_uv",),
                "<sid>/<sid>_slim_uv.npz"),
    LayoutEntry("SPATIAL_MAP_BASELINE", "2_spatial", 30, "map_baseline",
                ("spatial_map_baseline",),
                "<sid>/ baseline receptive-field maps"),
    LayoutEntry("SPATIAL_BUILD_RESPONSE_FIELDS", "2_spatial", 40, "build_response_fields",
                ("spatial_build_response_fields",),
                "<sid>/<sid>_response_fields.npz"),
    LayoutEntry("SPATIAL_EXTRACT_BOUNDARIES", "2_spatial", 50, "extract_boundaries",
                ("spatial_extract_boundaries",
                 "spatial_extract_boundary__radial",
                 "spatial_extract_boundary__gradient",
                 "spatial_extract_boundary__inflection",
                 "spatial_extract_boundary__nested_levels",
                 "spatial_extract_boundary__area_curve"),
                "iff_<metric>/<sid>/<method>/ boundary outputs"),
    LayoutEntry("SPATIAL_COMPARE_BOUNDARIES", "2_spatial", 60, "compare_boundaries",
                ("spatial_compare_boundaries",),
                "iff_<metric>/ cross-session boundary comparison"),
    LayoutEntry("SPATIAL_COMPARE_PROXIMAL_DISTAL", "2_spatial", 60, "compare_proximal_distal",
                ("spatial_compare_proximal_distal",),
                "iff_<metric>/ proximal-vs-distal RF centre comparison"),
    LayoutEntry("SPATIAL_COMPARE_TAP_STROKE", "2_spatial", 60, "compare_tap_stroke",
                ("spatial_compare_tap_stroke",),
                "iff_<metric>/ tap-vs-stroke comparison"),
    LayoutEntry("SPATIAL_EXTRACT_RF_PROFILES", "2_spatial", 60, "extract_rf_profiles",
                ("spatial_extract_rf_profiles",),
                "RF profile tables"),
    LayoutEntry("SPATIAL_BUILD_GLOBAL_RF", "2_spatial", 70, "build_global_rf",
                ("spatial_build_global_rf",),
                "unit_<neuron>_<contact>.pkl (small / large contact outlines), unit_summary.csv"),
    # -- 3_stimulus -----------------------------------------------------------
    LayoutEntry("STIMULUS_EXTRACT_FEATURES", "3_stimulus", 10, "extract_features",
                ("stimulus_extract_features",),
                "<aggregation>/<sid>_touch_summary.csv"),
    LayoutEntry("STIMULUS_RENDER_RADAR", "3_stimulus", 20, "render_radar",
                ("stimulus_render_radar",),
                "<group>/ touch-feature radar figures"),
    LayoutEntry("STIMULUS_COMPARE_SESSIONS", "3_stimulus", 20, "compare_sessions",
                ("stimulus_compare_sessions",),
                "<group>/ stimulus session comparison"),
    LayoutEntry("STIMULUS_RESPONSE_TUNING", "3_stimulus", 20, "response_tuning",
                ("stimulus_response_tuning",),
                "IFF tuning curves"),
    LayoutEntry("STIMULUS_RESPONSE_INSTRUCTION_TUNING", "3_stimulus", 20,
                "response_instruction_tuning",
                ("stimulus_response_instruction_tuning",),
                "iff_<metric>/ instruction tuning curves"),
    LayoutEntry("STIMULUS_ANALYSE_EFFICACY", "3_stimulus", 20, "analyse_efficacy",
                ("stimulus_analyse_efficacy",),
                "AP efficacy matrix"),
    LayoutEntry("STIMULUS_CLUSTER_TOUCHES", "3_stimulus", 20, "cluster_touches",
                ("stimulus_cluster_touches",),
                "<group>/<clusterer>/pooled_touch_summary_clustered.csv"),
    LayoutEntry("STIMULUS_COMPARE_CLUSTERS", "3_stimulus", 30, "compare_clusters",
                ("stimulus_compare_clusters",),
                "cluster comparison statistics"),
    # -- 4_cross (needs spatial and stimulus outputs) -------------------------
    LayoutEntry("CROSS_RENDER_SESSIONS", "4_cross", 10, "render_sessions",
                ("cross_render_sessions",),
                "grid/, grid_metrics/, session_comparison_heatmaps/"),
    LayoutEntry("CROSS_MAP_FEATURE_GRID", "4_cross", 10, "map_feature_grid",
                ("cross_map_feature_grid",),
                "[<group>/]<sid>/ population RF grid"),
    LayoutEntry("CROSS_CLUSTER_RF", "4_cross", 10, "cluster_rf",
                ("cross_extract_cluster_rf",
                 "cross_compute_cluster_metrics",
                 "cross_render_cluster_rf"),
                "<group>/<clusterer>/ clustered RF maps, metrics, figures"),
    LayoutEntry("SPATIAL_TUNING_RF_METRICS", "4_cross", 10, "tuning_rf_metrics",
                ("spatial_tuning_rf_metrics",),
                "<feature>/<gesture_subset>/ RF metrics per tuning bin"),
    LayoutEntry("CROSS_EXTRACT_GRID_METRICS", "4_cross", 20, "extract_grid_metrics",
                ("cross_extract_grid_metrics",),
                "[<group>/]<sid>/ grid metrics"),
    LayoutEntry("CROSS_RENDER_GRID_METRICS", "4_cross", 30, "render_grid_metrics",
                ("cross_render_grid_metrics",),
                "[<group>/]<metric>/ grid-metric heatmaps"),
    LayoutEntry("CROSS_TOUCH_RESPONSE_CURVES", "4_cross", 10, "touch_response_curves",
                ("cross_touch_response_curves",),
                "curve_fits.parquet, curve_summary.csv, tally.csv, sentences.md"),
    LayoutEntry("CROSS_FEATURE_OUTCOMES_INPUTS", "4_cross", 40, "feature_outcomes_inputs",
                ("cross_feature_outcomes_inputs",),
                "inputs_manifest.json (versions, SHA-256 of inputs, config snapshot, worker cap)"),
    LayoutEntry("CROSS_SEARCH_GROUPS", "4_cross", 50, "search_groups",
                ("cross_search_groups",),
                "groups.csv, s1_summary.json, search_budget.json"),
    LayoutEntry("CROSS_BUILD_GROUP_MAPS", "4_cross", 60, "build_group_maps",
                ("cross_build_group_maps",),
                "_cache/<key>.pkl, _rows/<key>.json"),
    LayoutEntry("CROSS_BUILD_GROUP_OUTCOMES", "4_cross", 70, "build_group_outcomes",
                ("cross_build_group_outcomes",),
                "group_outcomes.csv, footseed_groups.csv, missing_zone_values.csv"),
    LayoutEntry("CROSS_FIT_EQUATIONS", "4_cross", 80, "fit_equations",
                ("cross_fit_equations",),
                "cache/<unit>__<outcome>.json (fit + counted skipped grid points)"),
    LayoutEntry("CROSS_TEST_CHANCE", "4_cross", 90, "test_chance",
                ("cross_test_chance",),
                "cache_perm/<unit>__<outcome>__<kk>.json"),
    LayoutEntry("CROSS_COLLECT_FEATURE_OUTCOMES", "4_cross", 95, "collect_feature_outcomes",
                ("cross_collect_feature_outcomes",),
                "tables/*.csv, page_fits.json"),
    LayoutEntry("CROSS_VERIFY_FEATURE_OUTCOMES", "4_cross", 96, "verify_feature_outcomes",
                ("cross_verify_feature_outcomes",),
                "verify.json"),
    LayoutEntry("CROSS_REPORT_FEATURE_OUTCOMES", "4_cross", 97, "report_feature_outcomes",
                ("cross_report_feature_outcomes",),
                "rf_outcomes_vs_features.html (offline results page)"),
    # -- 9_viewer (GUI caches + UI state; never pipeline inputs) --------------
    LayoutEntry("VIEWER_EXPLORE_PRECOMPUTE_CACHES", VIEWER_GROUP, None,
                "explore_precompute_caches", (),
                "<sid>_series_augmented_explorer_cache.npz"),
    LayoutEntry("VIEWER_RF_EXPLORER_SETTINGS", VIEWER_GROUP, None,
                "rf_explorer_settings.json", (),
                "RF explorer UI preferences"),
)

# -- Constants (checked against LAYOUT at import) -----------------------------
# 0_foundation
TOUCH_SUMMARIZE_BLOCKS = "0_foundation/10_summarize_blocks"
TOUCH_PREPARE_SESSIONS = "0_foundation/10_prepare_sessions"
TOUCH_COMPUTE_SERIES = "0_foundation/20_compute_series"
TOUCH_BUILD_TOUCH_TABLE = "0_foundation/30_build_touch_table"
# 1_manual_settings
SPATIAL_SET_CAMERA = "1_manual_settings/10_set_camera"
SPATIAL_CONFIGURE_SLIM_UV = "1_manual_settings/20_configure_slim_uv"
SPATIAL_CONFIGURE_STROKE_AXIS = "1_manual_settings/30_configure_stroke_axis"
SPATIAL_TUNE_RF_CONTOURS = "1_manual_settings/40_tune_rf_contours"
# 2_spatial
SPATIAL_MAP_SINGLE_TOUCH = "2_spatial/10_map_single_touch"
SPATIAL_PRECOMPUTE_SLIM_UV = "2_spatial/20_precompute_slim_uv"
SPATIAL_MAP_BASELINE = "2_spatial/30_map_baseline"
SPATIAL_BUILD_RESPONSE_FIELDS = "2_spatial/40_build_response_fields"
SPATIAL_EXTRACT_BOUNDARIES = "2_spatial/50_extract_boundaries"
SPATIAL_COMPARE_BOUNDARIES = "2_spatial/60_compare_boundaries"
SPATIAL_COMPARE_PROXIMAL_DISTAL = "2_spatial/60_compare_proximal_distal"
SPATIAL_COMPARE_TAP_STROKE = "2_spatial/60_compare_tap_stroke"
SPATIAL_EXTRACT_RF_PROFILES = "2_spatial/60_extract_rf_profiles"
SPATIAL_BUILD_GLOBAL_RF = "2_spatial/70_build_global_rf"
# 3_stimulus
STIMULUS_EXTRACT_FEATURES = "3_stimulus/10_extract_features"
STIMULUS_RENDER_RADAR = "3_stimulus/20_render_radar"
STIMULUS_COMPARE_SESSIONS = "3_stimulus/20_compare_sessions"
STIMULUS_RESPONSE_TUNING = "3_stimulus/20_response_tuning"
STIMULUS_RESPONSE_INSTRUCTION_TUNING = "3_stimulus/20_response_instruction_tuning"
STIMULUS_ANALYSE_EFFICACY = "3_stimulus/20_analyse_efficacy"
STIMULUS_CLUSTER_TOUCHES = "3_stimulus/20_cluster_touches"
STIMULUS_COMPARE_CLUSTERS = "3_stimulus/30_compare_clusters"
# 4_cross
CROSS_RENDER_SESSIONS = "4_cross/10_render_sessions"
CROSS_MAP_FEATURE_GRID = "4_cross/10_map_feature_grid"
CROSS_CLUSTER_RF = "4_cross/10_cluster_rf"
SPATIAL_TUNING_RF_METRICS = "4_cross/10_tuning_rf_metrics"
CROSS_EXTRACT_GRID_METRICS = "4_cross/20_extract_grid_metrics"
CROSS_RENDER_GRID_METRICS = "4_cross/30_render_grid_metrics"
CROSS_TOUCH_RESPONSE_CURVES = "4_cross/10_touch_response_curves"
CROSS_FEATURE_OUTCOMES_INPUTS = "4_cross/40_feature_outcomes_inputs"
CROSS_SEARCH_GROUPS = "4_cross/50_search_groups"
CROSS_BUILD_GROUP_MAPS = "4_cross/60_build_group_maps"
CROSS_BUILD_GROUP_OUTCOMES = "4_cross/70_build_group_outcomes"
CROSS_FIT_EQUATIONS = "4_cross/80_fit_equations"
CROSS_TEST_CHANCE = "4_cross/90_test_chance"
CROSS_COLLECT_FEATURE_OUTCOMES = "4_cross/95_collect_feature_outcomes"
CROSS_VERIFY_FEATURE_OUTCOMES = "4_cross/96_verify_feature_outcomes"
CROSS_REPORT_FEATURE_OUTCOMES = "4_cross/97_report_feature_outcomes"
# 9_viewer
VIEWER_EXPLORE_PRECOMPUTE_CACHES = "9_viewer/explore_precompute_caches"
VIEWER_RF_EXPLORER_SETTINGS = "9_viewer/rf_explorer_settings.json"

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z]+)?$")


def _validate_layout() -> frozenset[str]:
    """Check LAYOUT's invariants and the constants against it; return the paths."""
    module_globals = globals()
    seen_constants: set[str] = set()
    seen_paths: set[str] = set()
    seen_nodes: set[str] = set()
    for entry in LAYOUT:
        if entry.group not in GROUPS:
            raise ValueError(f"LAYOUT {entry.constant}: unknown group {entry.group!r}")
        if (entry.order is None) != (entry.group == VIEWER_GROUP):
            raise ValueError(
                f"LAYOUT {entry.constant}: order must be None exactly for "
                f"{VIEWER_GROUP!r} entries (group={entry.group!r}, order={entry.order!r})"
            )
        if entry.order is not None and not 0 <= entry.order <= 99:
            raise ValueError(f"LAYOUT {entry.constant}: order {entry.order} not in 0..99")
        if (len(entry.nodes) == 0) != (entry.group == VIEWER_GROUP):
            raise ValueError(
                f"LAYOUT {entry.constant}: only {VIEWER_GROUP!r} entries may "
                f"have no nodes (nodes={entry.nodes!r})"
            )
        if not _NAME_PATTERN.match(entry.name):
            raise ValueError(f"LAYOUT {entry.constant}: invalid short name {entry.name!r}")
        rel = entry.path
        if ".." in rel or rel.startswith("/"):
            raise ValueError(f"LAYOUT {entry.constant}: unsafe path {rel!r}")
        if entry.constant in seen_constants:
            raise ValueError(f"LAYOUT: duplicate constant {entry.constant}")
        if rel in seen_paths:
            raise ValueError(f"LAYOUT: duplicate path {rel!r}")
        for node in entry.nodes:
            if node in seen_nodes:
                raise ValueError(f"LAYOUT: node {node!r} appears in two rows")
            seen_nodes.add(node)
        seen_constants.add(entry.constant)
        seen_paths.add(rel)
        if module_globals.get(entry.constant) != rel:
            raise ValueError(
                f"output_dirs constant {entry.constant} = "
                f"{module_globals.get(entry.constant)!r} does not match LAYOUT path {rel!r}"
            )
    return frozenset(seen_paths)


_LAYOUT_PATHS: frozenset[str] = _validate_layout()


def analysed_dir(database_path: Path, rel: str) -> Path:
    """Return ``database_path / 4_analysed / rel`` for a LAYOUT path.

    Raises ``ValueError`` if *rel* is not one of the :data:`LAYOUT` paths
    (use the module constants, never a hand-written string).
    """
    if rel not in _LAYOUT_PATHS:
        raise ValueError(
            f"{rel!r} is not a 4_analysed LAYOUT path; use an output_dirs constant."
        )
    return Path(database_path) / ANALYSED_ROOT / rel
