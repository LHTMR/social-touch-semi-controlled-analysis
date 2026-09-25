"""One-shot move of ``4_analysed/`` (flat layout) to ``4_analysis/`` (grouped layout).

Before: ``<db>/4_analysed/`` with 29 flat folders named after DAG nodes
(``spatial_set_camera/``, ``spatial_build_response_fields/``, ...) plus
``rf_explorer_settings.json``.
After: ``<db>/4_analysis/`` (:data:`analysis.pipeline.output_dirs.ANALYSIS_ROOT`)
holding the six groups of :mod:`analysis.pipeline.output_dirs`
(``0_foundation`` ... ``9_viewer``) with ``NN_<short name>`` folders inside.

This script is the only place that knows the old root name and the old flat
names. Every target path comes from the ``output_dirs`` constants (validated
by ``analysed_dir``); no pipeline code imports this module.

What it does, in this order
---------------------------
- **Root rename.** ``<db>/4_analysed`` -> ``<db>/4_analysis``: one
  ``os.rename`` of the whole tree. Every step below then runs inside
  ``4_analysis/``. The full plan, including every step below, is built and
  checked inside ``4_analysed/`` before the root is renamed.
- **Top-level moves.** ``<flat name>`` -> ``analysed_dir(db, CONST)``,
  e.g. ``spatial_set_camera`` -> ``1_manual_settings/10_set_camera``.
- **slim_uv split, per session.** ``spatial_slim_uv/<sid>/slim_uv_config.yaml``
  -> ``1_manual_settings/20_configure_slim_uv/<sid>/``; every other entry of
  ``spatial_slim_uv/<sid>/`` -> ``2_spatial/20_precompute_slim_uv/<sid>/``.
  The emptied folders are removed; anything left over raises.
- **cross_render_sessions sub-runs.** Inside ``4_cross/10_render_sessions/``:
  ``cross_map_feature_grid/`` -> ``grid/`` and ``cross_extract_grid_metrics/``
  -> ``grid_metrics/``. Its nested ``spatial_set_camera`` is removed: a symlink
  is unlinked; a copied folder is removed only when every file in it is
  byte-identical to the canonical camera folder, otherwise the run raises.
- **Viewer state.** ``touch_compute_series/**/*_explorer_cache.npz`` ->
  ``9_viewer/explore_precompute_caches/`` and ``rf_explorer_settings.json`` ->
  ``9_viewer/``.
- **Sentinels are kept** (``*_done.json``, ``*_summary.json``): they move with
  their folders. No sentinel stores a path that is read back (plan resolved
  decision 3).

Safety
------
- Dry run by default; ``--apply`` performs the moves.
- The whole plan is built and checked before anything moves (the root rename
  included): both roots present, an unrecognised entry directly under the
  root, a collision (source and target both exist), a differing camera copy or
  two explorer caches with the same name raise before the first move.
- Moves are ``mkdir(parents=True)`` + ``os.rename`` (same volume, keeps
  mtimes). A cross-device rename (``errno.EXDEV``) raises; nothing is ever
  copied. Each move's mtime is checked after the rename. The mtimes of the
  directories a move or removal takes an entry out of or puts an entry into are
  restored afterwards, so no folder looks newer to ``should_process_task``.
- Rerunnable: target present + source absent is reported as "already done";
  both absent is reported as "absent". For the root: ``4_analysis`` present
  and ``4_analysed`` absent means the root rename is already done; both
  present raises; neither present raises. A run stopped after the root rename
  resumes inside ``4_analysis/``.

Move log
--------
With ``--apply`` the script writes ``_migration_log_<UTC stamp>.json`` in the
root and rewrites it after every record, so a run that stops mid-way still
leaves a log of what was done. The log is created before the root rename, so
it moves with the root and ends up in ``4_analysis/`` (it stays in
``4_analysed/`` only when the root rename itself fails)::

    {"script": ..., "database_path": ..., "analysis_root": ..., "started_utc":
     ..., "status": "in_progress" | "completed" | "failed", "error": str | null,
     "records": [{"src", "dst", "kind", "mtime_before", "mtime_after"}, ...]}

``src``/``dst`` are POSIX paths relative to ``database_path`` (the root rename
reads ``4_analysed -> 4_analysis``); mtimes are ``st_mtime_ns``. ``kind`` is
one of ``move_root``, ``move``, ``remove_link``, ``remove_copy_file``,
``remove_empty_dir``, ``already_done``, ``absent``.

Usage (from the repo root)::

    python scripts/migrate_output_dirs.py --database-path <DB_ROOT>          # dry run
    python scripts/migrate_output_dirs.py --database-path <DB_ROOT> --apply  # move

``<DB_ROOT>`` is the folder that contains ``4_analysed/`` (or, once the root
is renamed, ``4_analysis/``).
"""

from __future__ import annotations

import argparse
import errno
import filecmp
import json
import os
import stat
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis.pipeline.output_dirs import (  # noqa: E402
    ANALYSIS_ROOT,
    CROSS_CLUSTER_RF,
    CROSS_EXTRACT_GRID_METRICS,
    CROSS_MAP_FEATURE_GRID,
    CROSS_RENDER_GRID_METRICS,
    CROSS_RENDER_SESSIONS,
    GROUPS,
    LAYOUT,
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_COMPARE_BOUNDARIES,
    SPATIAL_COMPARE_PROXIMAL_DISTAL,
    SPATIAL_COMPARE_TAP_STROKE,
    SPATIAL_CONFIGURE_SLIM_UV,
    SPATIAL_CONFIGURE_STROKE_AXIS,
    SPATIAL_EXTRACT_BOUNDARIES,
    SPATIAL_EXTRACT_RF_PROFILES,
    SPATIAL_MAP_BASELINE,
    SPATIAL_MAP_SINGLE_TOUCH,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    SPATIAL_SET_CAMERA,
    SPATIAL_TUNE_RF_CONTOURS,
    SPATIAL_TUNING_RF_METRICS,
    STIMULUS_ANALYSE_EFFICACY,
    STIMULUS_CLUSTER_TOUCHES,
    STIMULUS_COMPARE_CLUSTERS,
    STIMULUS_COMPARE_SESSIONS,
    STIMULUS_EXTRACT_FEATURES,
    STIMULUS_RENDER_RADAR,
    STIMULUS_RESPONSE_INSTRUCTION_TUNING,
    STIMULUS_RESPONSE_TUNING,
    TOUCH_COMPUTE_SERIES,
    TOUCH_PREPARE_SESSIONS,
    TOUCH_SUMMARIZE_BLOCKS,
    VIEWER_EXPLORE_PRECOMPUTE_CACHES,
    VIEWER_RF_EXPLORER_SETTINGS,
    analysed_dir,
)
from analysis.receptive_field_mapping.rendering.rf_session_comparison_renderer import (  # noqa: E402
    GRID_METRICS_SUBDIR,
    GRID_SUBDIR,
)
from analysis.receptive_field_mapping.surface.slim_uv_config_io import (  # noqa: E402
    config_path_for_session,
)

# -- Old layout (this script only) --------------------------------------------
# Old name of the analysis root folder; renamed to output_dirs.ANALYSIS_ROOT.
LEGACY_ROOT = "4_analysed"
if LEGACY_ROOT == ANALYSIS_ROOT:
    raise ValueError("LEGACY_ROOT must differ from output_dirs.ANALYSIS_ROOT.")
# Flat entry directly under the root -> output_dirs constant it moves to.
FLAT_TO_LAYOUT: dict[str, str] = {
    "touch_prepare_sessions": TOUCH_PREPARE_SESSIONS,
    "touch_compute_series": TOUCH_COMPUTE_SERIES,
    "touch_summarize_blocks": TOUCH_SUMMARIZE_BLOCKS,
    "spatial_map_single_touch": SPATIAL_MAP_SINGLE_TOUCH,
    "spatial_set_camera": SPATIAL_SET_CAMERA,
    "spatial_map_baseline": SPATIAL_MAP_BASELINE,
    "spatial_configure_stroke_axis": SPATIAL_CONFIGURE_STROKE_AXIS,
    "spatial_build_response_fields": SPATIAL_BUILD_RESPONSE_FIELDS,
    "spatial_extract_boundaries": SPATIAL_EXTRACT_BOUNDARIES,
    "spatial_tune_rf_contours": SPATIAL_TUNE_RF_CONTOURS,
    "spatial_compare_boundaries": SPATIAL_COMPARE_BOUNDARIES,
    "spatial_compare_proximal_distal": SPATIAL_COMPARE_PROXIMAL_DISTAL,
    "spatial_compare_tap_stroke": SPATIAL_COMPARE_TAP_STROKE,
    "spatial_extract_rf_profiles": SPATIAL_EXTRACT_RF_PROFILES,
    "spatial_tuning_rf_metrics": SPATIAL_TUNING_RF_METRICS,
    "stimulus_extract_features": STIMULUS_EXTRACT_FEATURES,
    "stimulus_cluster_touches": STIMULUS_CLUSTER_TOUCHES,
    "stimulus_compare_clusters": STIMULUS_COMPARE_CLUSTERS,
    "stimulus_render_radar": STIMULUS_RENDER_RADAR,
    "stimulus_compare_sessions": STIMULUS_COMPARE_SESSIONS,
    "stimulus_response_tuning": STIMULUS_RESPONSE_TUNING,
    "stimulus_response_instruction_tuning": STIMULUS_RESPONSE_INSTRUCTION_TUNING,
    "stimulus_analyse_efficacy": STIMULUS_ANALYSE_EFFICACY,
    "cross_map_feature_grid": CROSS_MAP_FEATURE_GRID,
    "cross_extract_grid_metrics": CROSS_EXTRACT_GRID_METRICS,
    "cross_render_grid_metrics": CROSS_RENDER_GRID_METRICS,
    "cross_render_sessions": CROSS_RENDER_SESSIONS,
    "cross_cluster_rf": CROSS_CLUSTER_RF,
    "rf_explorer_settings.json": VIEWER_RF_EXPLORER_SETTINGS,
}
# Flat entries the nested steps below also look into.
FLAT_SETTINGS_FILE = "rf_explorer_settings.json"  # the one flat file; the rest are folders
FLAT_CAMERA = "spatial_set_camera"
FLAT_COMPUTE_SERIES = "touch_compute_series"
FLAT_RENDER_SESSIONS = "cross_render_sessions"
# Split per file into SPATIAL_CONFIGURE_SLIM_UV / SPATIAL_PRECOMPUTE_SLIM_UV.
FLAT_SLIM_UV = "spatial_slim_uv"
# Nested sub-run folders of cross_render_sessions -> their new names.
RENDER_SESSIONS_SUBRUN_RENAMES: dict[str, str] = {
    "cross_map_feature_grid": GRID_SUBDIR,
    "cross_extract_grid_metrics": GRID_METRICS_SUBDIR,
}
# The camera symlink/copy the old renderer placed inside cross_render_sessions.
RENDER_SESSIONS_CAMERA_DUPLICATE = "spatial_set_camera"
# Explorer caches the old loader wrote next to the series CSVs.
EXPLORER_CACHE_GLOB = "*_explorer_cache.npz"

MIGRATION_LOG_PREFIX = "_migration_log_"
MIGRATION_LOG_SUFFIX = ".json"


def _check_mapping_covers_layout() -> None:
    """Every LAYOUT path must be the target of exactly one migration rule."""
    special = {
        SPATIAL_CONFIGURE_SLIM_UV,
        SPATIAL_PRECOMPUTE_SLIM_UV,
        VIEWER_EXPLORE_PRECOMPUTE_CACHES,
    }
    for flat in (FLAT_SETTINGS_FILE, FLAT_CAMERA, FLAT_COMPUTE_SERIES, FLAT_RENDER_SESSIONS):
        if flat not in FLAT_TO_LAYOUT:
            raise ValueError(f"{flat!r} is missing from FLAT_TO_LAYOUT.")
    targets = list(FLAT_TO_LAYOUT.values())
    if len(targets) != len(set(targets)):
        raise ValueError("FLAT_TO_LAYOUT maps two flat names to one target.")
    covered = set(targets) | special
    layout_paths = {entry.path for entry in LAYOUT}
    if covered != layout_paths:
        raise ValueError(
            "migrate_output_dirs mapping does not match output_dirs.LAYOUT: "
            f"unmapped {sorted(layout_paths - covered)}, "
            f"unknown {sorted(covered - layout_paths)}"
        )


_check_mapping_covers_layout()


# -- Plan ---------------------------------------------------------------------

@dataclass(frozen=True)
class Action:
    """One planned step. Paths are absolute and valid at the time it runs."""

    kind: str
    src: Path | None
    dst: Path | None


def _is_reparse_point(path: Path) -> bool:
    """True for a Windows junction or other reparse point (not a symlink)."""
    attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _current_location(old: Path, new: Path) -> Path | None:
    """Where a folder is now: its old path, else its new path, else ``None``."""
    if os.path.lexists(old):
        return old
    if os.path.lexists(new):
        return new
    return None


def _raise_collision(src: Path, dst: Path) -> None:
    raise RuntimeError(
        f"Collision: both source and target exist.\n"
        f"  source: {src}\n"
        f"  target: {dst}\n"
        f"Resolve manually before re-running the migration."
    )


def _plan_mapping(src: Path, dst: Path, final_src: Path | None = None) -> Action:
    """Plan one src -> dst move. ``final_src`` is src's path when the move runs."""
    src_exists = os.path.lexists(src)
    dst_exists = os.path.lexists(dst)
    if src_exists and dst_exists:
        _raise_collision(src, dst)
    if src_exists:
        return Action("move", final_src if final_src is not None else src, dst)
    if dst_exists:
        return Action("already_done", src, dst)
    return Action("absent", src, dst)


def _layout_path(database_path: Path, root: Path, rel: str) -> Path:
    """*rel* (an ``output_dirs`` constant, validated by ``analysed_dir``) under *root*."""
    return root / analysed_dir(database_path, rel).relative_to(
        Path(database_path) / ANALYSIS_ROOT
    )


def _check_top_level(analysed_root: Path) -> None:
    """Raise if any entry directly under the root is not recognised."""
    unknown: list[str] = []
    wrong_type: list[str] = []
    for entry in sorted(analysed_root.iterdir()):
        name = entry.name
        if name in GROUPS or name == FLAT_SLIM_UV:
            if not entry.is_dir() or entry.is_symlink():
                wrong_type.append(name)
        elif name == FLAT_SETTINGS_FILE:
            if not entry.is_file() or entry.is_symlink():
                wrong_type.append(name)
        elif name in FLAT_TO_LAYOUT:
            if not entry.is_dir() or entry.is_symlink():
                wrong_type.append(name)
        elif name.startswith(MIGRATION_LOG_PREFIX) and name.endswith(MIGRATION_LOG_SUFFIX):
            if not entry.is_file():
                wrong_type.append(name)
        else:
            unknown.append(name)
    if unknown or wrong_type:
        raise RuntimeError(
            f"Unrecognised entries directly under {analysed_root} "
            f"(nothing was moved):\n"
            f"  unknown names: {unknown}\n"
            f"  unexpected file/folder type: {wrong_type}\n"
            f"Every entry must be a known flat folder, "
            f"'{FLAT_SETTINGS_FILE}', a group folder {list(GROUPS)} or a "
            f"migration log."
        )


def _plan_top_level(database_path: Path, analysed_root: Path) -> list[Action]:
    return [
        _plan_mapping(analysed_root / flat, _layout_path(database_path, analysed_root, rel))
        for flat, rel in FLAT_TO_LAYOUT.items()
    ]


def _plan_slim_uv(database_path: Path, analysed_root: Path) -> list[Action]:
    src_root = analysed_root / FLAT_SLIM_UV
    configure_dir = _layout_path(database_path, analysed_root, SPATIAL_CONFIGURE_SLIM_UV)
    precompute_dir = _layout_path(database_path, analysed_root, SPATIAL_PRECOMPUTE_SLIM_UV)
    if not os.path.lexists(src_root):
        kind = (
            "already_done"
            if os.path.lexists(configure_dir) or os.path.lexists(precompute_dir)
            else "absent"
        )
        return [Action(kind, src_root, configure_dir), Action(kind, src_root, precompute_dir)]

    actions: list[Action] = []
    for session_dir in sorted(src_root.iterdir()):
        if not session_dir.is_dir() or session_dir.is_symlink():
            raise RuntimeError(
                f"Unexpected non-session entry in {src_root}: {session_dir.name!r}. "
                f"Only per-session folders are expected."
            )
        session_id = session_dir.name
        config_target = config_path_for_session(configure_dir, session_id)
        for entry in sorted(session_dir.iterdir()):
            if entry.name == config_target.name:
                dst = config_target
            else:
                dst = precompute_dir / session_id / entry.name
            actions.append(_plan_mapping(entry, dst))
        actions.append(Action("remove_empty_dir", session_dir, None))
    actions.append(Action("remove_empty_dir", src_root, None))
    return actions


def _plan_camera_duplicate(
    duplicate: Path, final_duplicate: Path, camera_dir: Path | None,
) -> list[Action]:
    """Plan removal of the camera symlink/copy inside cross_render_sessions."""
    if duplicate.is_symlink():
        return [Action("remove_link", final_duplicate, None)]
    if _is_reparse_point(duplicate):
        raise RuntimeError(
            f"{duplicate} is a junction/reparse point, not a symlink or a copy. "
            f"Remove it by hand, then re-run."
        )
    if not duplicate.is_dir():
        raise RuntimeError(f"{duplicate} is expected to be a symlink or a folder.")
    if camera_dir is None:
        raise RuntimeError(
            f"Cannot verify the camera copy {duplicate}: the canonical camera "
            f"folder exists neither at its flat nor at its new path."
        )
    actions: list[Action] = []
    for entry in sorted(duplicate.iterdir()):
        canonical = camera_dir / entry.name
        if entry.is_symlink() or not entry.is_file():
            raise RuntimeError(f"Camera copy holds a non-file entry: {entry}")
        if not canonical.is_file() or not filecmp.cmp(entry, canonical, shallow=False):
            raise RuntimeError(
                f"Camera copy differs from the canonical camera folder; "
                f"nothing was moved.\n"
                f"  copy:      {entry}\n"
                f"  canonical: {canonical}\n"
                f"Decide which file is right, fix it by hand, then re-run."
            )
        actions.append(Action("remove_copy_file", final_duplicate / entry.name, None))
    actions.append(Action("remove_empty_dir", final_duplicate, None))
    return actions


def _plan_render_sessions(database_path: Path, analysed_root: Path) -> list[Action]:
    final_dir = _layout_path(database_path, analysed_root, CROSS_RENDER_SESSIONS)
    current = _current_location(analysed_root / FLAT_RENDER_SESSIONS, final_dir)
    if current is None:
        return []
    actions: list[Action] = []
    for old_name, new_name in RENDER_SESSIONS_SUBRUN_RENAMES.items():
        kind = _plan_mapping(current / old_name, current / new_name).kind
        # Planned against the current folder, run (and reported) at the final one.
        actions.append(Action(kind, final_dir / old_name, final_dir / new_name))
    duplicate = current / RENDER_SESSIONS_CAMERA_DUPLICATE
    if os.path.lexists(duplicate):
        camera_dir = _current_location(
            analysed_root / FLAT_CAMERA,
            _layout_path(database_path, analysed_root, SPATIAL_SET_CAMERA),
        )
        actions.extend(_plan_camera_duplicate(
            duplicate, final_dir / RENDER_SESSIONS_CAMERA_DUPLICATE, camera_dir,
        ))
    return actions


def _plan_explorer_caches(database_path: Path, analysed_root: Path) -> list[Action]:
    final_series_dir = _layout_path(database_path, analysed_root, TOUCH_COMPUTE_SERIES)
    cache_dir = _layout_path(database_path, analysed_root, VIEWER_EXPLORE_PRECOMPUTE_CACHES)
    current = _current_location(analysed_root / FLAT_COMPUTE_SERIES, final_series_dir)
    sources = sorted(current.rglob(EXPLORER_CACHE_GLOB)) if current is not None else []

    by_name: dict[str, Path] = {}
    for src in sources:
        if src.name in by_name:
            raise RuntimeError(
                f"Two explorer caches share the name {src.name!r}:\n"
                f"  {by_name[src.name]}\n  {src}"
            )
        by_name[src.name] = src

    actions = [
        _plan_mapping(src, cache_dir / src.name,
                      final_src=final_series_dir / src.relative_to(current))
        for src in sources
    ]
    if cache_dir.is_dir():
        for done in sorted(cache_dir.glob(EXPLORER_CACHE_GLOB)):
            if done.name not in by_name:
                actions.append(Action("already_done", None, done))
    if not actions:
        actions.append(Action("absent", None, cache_dir))
    return actions


def _plan_root(database_path: Path) -> Action:
    """Plan the root rename ``LEGACY_ROOT`` -> ``ANALYSIS_ROOT``."""
    legacy_root = Path(database_path) / LEGACY_ROOT
    final_root = Path(database_path) / ANALYSIS_ROOT
    legacy_exists = os.path.lexists(legacy_root)
    final_exists = os.path.lexists(final_root)
    if legacy_exists and final_exists:
        raise RuntimeError(
            f"Both analysis roots exist (nothing was moved):\n"
            f"  old: {legacy_root}\n"
            f"  new: {final_root}\n"
            f"Only one may exist. Merge or remove one by hand, then re-run."
        )
    if not legacy_exists and not final_exists:
        raise FileNotFoundError(
            f"Neither analysis root exists under {database_path}: expected "
            f"{LEGACY_ROOT}/ or {ANALYSIS_ROOT}/."
        )
    present = legacy_root if legacy_exists else final_root
    if not present.is_dir() or present.is_symlink() or _is_reparse_point(present):
        raise RuntimeError(f"The analysis root must be a plain folder: {present}")
    if legacy_exists:
        return Action("move_root", legacy_root, final_root)
    return Action("already_done", legacy_root, final_root)


def _rebase(path: Path | None, old_root: Path, new_root: Path) -> Path | None:
    return None if path is None else new_root / path.relative_to(old_root)


def plan_migration(database_path: Path) -> list[Action]:
    """Inspect the analysis root and return every step, raising on any problem.

    The first step is the root rename (or its "already done" record). Every
    later step is checked against the tree where it is now (inside
    ``LEGACY_ROOT`` while the rename is pending) and addressed at the path it
    will have when it runs (inside ``ANALYSIS_ROOT``).
    """
    root_action = _plan_root(database_path)
    current_root = root_action.src if root_action.kind == "move_root" else root_action.dst
    final_root = root_action.dst
    _check_top_level(current_root)
    inner = (
        _plan_top_level(database_path, current_root)
        + _plan_slim_uv(database_path, current_root)
        + _plan_render_sessions(database_path, current_root)
        + _plan_explorer_caches(database_path, current_root)
    )
    if current_root != final_root:
        inner = [
            Action(a.kind, _rebase(a.src, current_root, final_root),
                   _rebase(a.dst, current_root, final_root))
            for a in inner
        ]
    return [root_action] + inner


# -- Apply --------------------------------------------------------------------

class MoveLog:
    """JSON move log in the analysis root, rewritten in full after every record.

    Created in the root as it is when the run starts; :meth:`follow_root`
    points it at its new location once the root rename has moved it.
    """

    def __init__(self, database_path: Path, current_root: Path, final_root: Path) -> None:
        started = datetime.now(timezone.utc)
        stamp = started.strftime("%Y%m%dT%H%M%S_%fZ")
        self.database_path = Path(database_path)
        self.path = current_root / f"{MIGRATION_LOG_PREFIX}{stamp}{MIGRATION_LOG_SUFFIX}"
        if self.path.exists():
            raise FileExistsError(f"Migration log already exists: {self.path}")
        self.document: dict = {
            "script": "scripts/migrate_output_dirs.py",
            "database_path": str(self.database_path),
            "analysis_root": str(final_root),
            "started_utc": started.isoformat(),
            "status": "in_progress",
            "error": None,
            "records": [],
        }
        self._write()

    def follow_root(self, new_root: Path) -> None:
        """The root holding the log was renamed to *new_root*."""
        moved = new_root / self.path.name
        if not moved.is_file():
            raise FileNotFoundError(f"Migration log did not move with the root: {moved}")
        self.path = moved

    def _rel(self, path: Path | None) -> str | None:
        if path is None:
            return None
        return path.relative_to(self.database_path).as_posix()

    def add(self, action: Action, mtime_before: int | None, mtime_after: int | None) -> None:
        self.document["records"].append({
            "src": self._rel(action.src),
            "dst": self._rel(action.dst),
            "kind": action.kind,
            "mtime_before": mtime_before,
            "mtime_after": mtime_after,
        })
        self._write()

    def finish(self, status: str, error: str | None = None) -> None:
        self.document["status"] = status
        self.document["error"] = error
        self._write()

    def _write(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.document, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


class _KeepDirMtimes:
    """Restore the mtimes of existing directories after their content changes."""

    def __init__(self, *dirs: Path) -> None:
        self._saved = {
            d: os.stat(d) for d in dict.fromkeys(dirs) if d.is_dir()
        }

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info) -> None:
        for d, st in self._saved.items():
            if d.is_dir():
                os.utime(d, ns=(st.st_atime_ns, st.st_mtime_ns))


def _rename(src: Path, dst: Path) -> None:
    """``os.rename`` that never overwrites and never falls back to a copy."""
    if os.path.lexists(dst):
        _raise_collision(src, dst)
    try:
        os.rename(src, dst)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise RuntimeError(
                f"Cross-device rename refused (would need a copy, which changes "
                f"mtimes): {src} -> {dst}"
            ) from exc
        raise


def _run_action(action: Action) -> tuple[int | None, int | None]:
    """Perform one step; return (mtime_before, mtime_after) in ns."""
    if action.kind in ("move", "move_root"):
        src, dst = action.src, action.dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        before = os.lstat(src).st_mtime_ns
        with _KeepDirMtimes(src.parent, dst.parent):
            _rename(src, dst)
        after = os.lstat(dst).st_mtime_ns
        if after != before:
            raise RuntimeError(
                f"mtime changed by the rename {src} -> {dst}: {before} -> {after}"
            )
        return before, after
    if action.kind in ("remove_link", "remove_copy_file"):
        target = action.src
        if action.kind == "remove_link" and not target.is_symlink():
            raise RuntimeError(f"Expected a symlink: {target}")
        before = os.lstat(target).st_mtime_ns
        with _KeepDirMtimes(target.parent):
            os.unlink(target)
        return before, None
    if action.kind == "remove_empty_dir":
        target = action.src
        leftover = sorted(p.name for p in target.iterdir())
        if leftover:
            raise RuntimeError(f"Folder is not empty after its moves: {target} holds {leftover}")
        before = os.lstat(target).st_mtime_ns
        with _KeepDirMtimes(target.parent):
            os.rmdir(target)
        return before, None
    if action.kind in ("already_done", "absent"):
        return None, None
    raise ValueError(f"Unknown action kind {action.kind!r}")


def _describe(action: Action, database_path: Path) -> str:
    def rel(path: Path | None) -> str:
        return "-" if path is None else path.relative_to(database_path).as_posix()
    return f"{action.kind:<17} {rel(action.src)} -> {rel(action.dst)}"


def migrate(database_path: Path, *, apply: bool) -> list[Action]:
    """Plan (and with ``apply=True`` perform) the migration; return the plan."""
    database_path = Path(database_path)
    actions = plan_migration(database_path)
    prefix = "" if apply else "[dry-run] "
    for action in actions:
        print(prefix + _describe(action, database_path))

    if apply:
        root_action = actions[0]
        current_root = (
            root_action.src if root_action.kind == "move_root" else root_action.dst
        )
        log = MoveLog(database_path, current_root, root_action.dst)
        try:
            for action in actions:
                mtime_before, mtime_after = _run_action(action)
                if action.kind == "move_root":
                    log.follow_root(action.dst)
                log.add(action, mtime_before, mtime_after)
        except BaseException as exc:
            log.finish("failed", f"{type(exc).__name__}: {exc}")
            raise
        log.finish("completed")
        print(f"\nMove log: {log.path}")

    counts: dict[str, int] = {}
    for action in actions:
        counts[action.kind] = counts.get(action.kind, 0) + 1
    summary = ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))
    print(f"\n{prefix}Migration {'complete' if apply else 'plan'}: {summary}.")
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rename 4_analysed/ to 4_analysis/ and move its flat node-named "
            "folders to the grouped, numbered layout. Dry run unless --apply "
            "is given."
        ),
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        required=True,
        help="Path to the folder that contains 4_analysed/ (or 4_analysis/).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the moves (default: only print the plan).",
    )
    args = parser.parse_args()

    database_path = args.database_path.resolve()
    if not database_path.is_dir():
        raise FileNotFoundError(f"Database path does not exist: {database_path}")

    migrate(database_path, apply=args.apply)


if __name__ == "__main__":
    main()
