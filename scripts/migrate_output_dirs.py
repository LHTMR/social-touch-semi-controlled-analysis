"""Rename existing on-disk output directories under ``4_analysed/`` from legacy
names to the flat node-aligned names (the previous migration).

The legacy -> flat mapping lives in this script only (it was removed from
``analysis.pipeline.output_dirs``; git history keeps the original). Sentinels
are kept on move: no sentinel's content is read back for a skip decision
(analysed-layout-branches plan, resolved decision 3).

Usage::

    python code/scripts/migrate_output_dirs.py --database-path /path/to/data
    python code/scripts/migrate_output_dirs.py --database-path /path/to/data --dry-run
"""

import argparse
import shutil
from pathlib import Path

# Legacy name -> flat node-aligned name (old -> new), historical record.
RENAME_MAPPING: dict[str, str] = {
    "preparation": "touch_prepare_sessions",
    "series_transforms": "touch_compute_series",
    "session_summary": "touch_summarize_blocks",
    "single_touch_rf_maps": "spatial_map_single_touch",
    "rf_camera_settings": "spatial_set_camera",
    "receptive_field_maps_simple": "spatial_map_baseline",
    "forearm_slim_uv": "spatial_slim_uv",
    "population_response_fields": "spatial_extract_boundaries",
    "session_rf_boundary_comparison": "spatial_compare_boundaries",
    "rf_center_proximal_distal": "spatial_compare_proximal_distal",
    "spatial_compare_rf_centers": "spatial_compare_proximal_distal",
    "touch_features": "stimulus_extract_features",
    "touch_clusters": "stimulus_cluster_touches",
    "touch_comparisons": "stimulus_compare_clusters",
    "touch_feature_radar": "stimulus_render_radar",
    "stimulus_compare_sessions": "stimulus_compare_sessions",
    "stimulus_iff_tuning_curves": "stimulus_response_tuning",
    "stimulus_iff_instruction_tuning": "stimulus_response_instruction_tuning",
    "ap_efficacy": "stimulus_analyse_efficacy",
    "population_rf_grid": "cross_map_feature_grid",
    "population_rf_grid_metrics": "cross_extract_grid_metrics",
    "population_rf_grid_metrics_heatmaps": "cross_render_grid_metrics",
    "session_comparison": "cross_render_sessions",
    "receptive_field_maps_clustered": "cross_cluster_rf",
}


def migrate(database_path: Path, *, dry_run: bool) -> None:
    analysed_root = database_path / "4_analysed"
    if not analysed_root.is_dir():
        raise FileNotFoundError(
            f"Expected directory does not exist: {analysed_root}"
        )

    renamed = 0
    skipped = 0

    for old_name, new_name in RENAME_MAPPING.items():
        old_dir = analysed_root / old_name
        new_dir = analysed_root / new_name

        old_exists = old_dir.is_dir()
        new_exists = new_dir.is_dir()

        if old_exists and new_exists:
            raise RuntimeError(
                f"Ambiguous state: both old and new directories exist.\n"
                f"  old: {old_dir}\n"
                f"  new: {new_dir}\n"
                f"Resolve manually before re-running the migration."
            )

        if not old_exists:
            # Already migrated or never created — skip silently.
            skipped += 1
            continue

        # old_exists is True, new_exists is False → rename.
        if dry_run:
            print(f"[dry-run] would rename: {old_dir} -> {new_dir}")
        else:
            shutil.move(str(old_dir), str(new_dir))
            print(f"renamed: {old_dir} -> {new_dir}")
        renamed += 1

    # Summary
    mode = "[dry-run] " if dry_run else ""
    print(
        f"\n{mode}Migration complete: "
        f"{renamed} renamed, {skipped} skipped."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rename legacy output directories under 4_analysed/ to their "
            "flat node-aligned names."
        ),
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        required=True,
        help="Path to the parent directory that contains 4_analysed/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print what would be renamed without touching disk.",
    )
    args = parser.parse_args()

    database_path = args.database_path.resolve()
    if not database_path.is_dir():
        raise FileNotFoundError(
            f"Database path does not exist: {database_path}"
        )

    migrate(database_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
