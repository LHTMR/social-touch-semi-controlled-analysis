"""Tests for ``scripts/migrate_output_dirs.py`` on a synthetic flat legacy-root tree.

Never touches the real database: every tree is built under ``tmp_path``.
"""

from __future__ import annotations

import errno
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from analysis.pipeline.output_dirs import (
    ANALYSIS_ROOT,
    CROSS_RENDER_SESSIONS,
    GROUPS,
    LAYOUT,
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_CONFIGURE_SLIM_UV,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    SPATIAL_SET_CAMERA,
    TOUCH_COMPUTE_SERIES,
    VIEWER_EXPLORE_PRECOMPUTE_CACHES,
    VIEWER_RF_EXPLORER_SETTINGS,
    analysed_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "migrate_output_dirs.py"

# 2026-01-01T00:00:00Z in ns: every synthetic file and folder carries this mtime.
FIXED_MTIME_NS = 1_767_225_600 * 1_000_000_000

CAMERA_JSON = b'{"azimuth": 12.5, "elevation": 30.0}'


def _load_script():
    spec = importlib.util.spec_from_file_location("migrate_output_dirs", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: dataclasses resolve annotations via sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mig = _load_script()
LEGACY_ROOT = mig.LEGACY_ROOT


def _write(path: Path, content: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _freeze_mtimes(root: Path) -> None:
    """Set every file and folder under *root* (bottom-up) to FIXED_MTIME_NS."""
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames + dirnames:
            os.utime(Path(dirpath) / name, ns=(FIXED_MTIME_NS, FIXED_MTIME_NS))


def _build_flat_tree(db: Path) -> Path:
    """Build a flat legacy-root tree covering every current flat entry."""
    root = db / LEGACY_ROOT
    for flat in mig.FLAT_TO_LAYOUT:
        if flat == mig.FLAT_SETTINGS_FILE:
            continue
        # Every flat folder gets one output file and one sentinel.
        _write(root / flat / "S1" / f"S1_{flat}_output.csv")
        _write(root / flat / f"{flat}_done.json", b'{"done": true}')

    _write(root / "spatial_set_camera" / "rf_camera_settings.json", CAMERA_JSON)

    series = root / "touch_compute_series"
    _write(series / "S1_series_augmented.csv")
    _write(series / "S1_series_augmented_explorer_cache.npz", b"cache-S1")
    _write(series / "sub" / "S2_series_augmented_explorer_cache.npz", b"cache-S2")

    slim = root / "spatial_slim_uv"
    _write(slim / "S1" / "slim_uv_config.yaml", b"n_iter: 10\n")
    _write(slim / "S1" / "S1_slim_uv.npz", b"npz")
    _write(slim / "S1" / "diagnostics" / "fig.png", b"png")
    # Edge case: config typed in, precompute never run.
    _write(slim / "S2" / "slim_uv_config.yaml", b"n_iter: 20\n")

    crs = root / "cross_render_sessions"
    _write(crs / "cross_map_feature_grid" / "S1" / "grid.npz")
    _write(crs / "cross_extract_grid_metrics" / "S1" / "metrics.csv")
    _write(crs / "session_comparison_heatmaps" / "mean_iff" / "summary.json")
    # The old renderer's copy fallback of the camera folder.
    _write(crs / "spatial_set_camera" / "rf_camera_settings.json", CAMERA_JSON)

    _write(root / "rf_explorer_settings.json", b'{"point_size": 3}')
    _freeze_mtimes(root)
    return root


def _snapshot(root: Path) -> dict[str, tuple[bool, int, bytes | None]]:
    """Relative path -> (is_dir, mtime_ns, content) for everything under *root*."""
    snap = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        is_dir = path.is_dir()
        snap[rel] = (is_dir, path.stat().st_mtime_ns, None if is_dir else path.read_bytes())
    return snap


def _files(root: Path) -> set[str]:
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and not p.name.startswith(mig.MIGRATION_LOG_PREFIX)
    }


def _logs(root: Path) -> list[Path]:
    return sorted(root.glob(f"{mig.MIGRATION_LOG_PREFIX}*{mig.MIGRATION_LOG_SUFFIX}"))


def _kinds(actions) -> dict[str, int]:
    counts: dict[str, int] = {}
    for action in actions:
        counts[action.kind] = counts.get(action.kind, 0) + 1
    return counts


def _expected_files(db: Path) -> set[str]:
    """Every file of the synthetic tree at its expected new relative path."""
    expected: set[str] = set()
    root = db / ANALYSIS_ROOT

    def rel(path: Path) -> str:
        return path.relative_to(root).as_posix()

    for flat, layout_rel in mig.FLAT_TO_LAYOUT.items():
        if flat == mig.FLAT_SETTINGS_FILE:
            continue
        target = analysed_dir(db, layout_rel)
        expected.add(rel(target / "S1" / f"S1_{flat}_output.csv"))
        expected.add(rel(target / f"{flat}_done.json"))
    expected.add(rel(analysed_dir(db, SPATIAL_SET_CAMERA) / "rf_camera_settings.json"))
    expected.add(rel(analysed_dir(db, TOUCH_COMPUTE_SERIES) / "S1_series_augmented.csv"))
    caches = analysed_dir(db, VIEWER_EXPLORE_PRECOMPUTE_CACHES)
    expected.add(rel(caches / "S1_series_augmented_explorer_cache.npz"))
    expected.add(rel(caches / "S2_series_augmented_explorer_cache.npz"))
    configure = analysed_dir(db, SPATIAL_CONFIGURE_SLIM_UV)
    precompute = analysed_dir(db, SPATIAL_PRECOMPUTE_SLIM_UV)
    expected.add(rel(configure / "S1" / "slim_uv_config.yaml"))
    expected.add(rel(configure / "S2" / "slim_uv_config.yaml"))
    expected.add(rel(precompute / "S1" / "S1_slim_uv.npz"))
    expected.add(rel(precompute / "S1" / "diagnostics" / "fig.png"))
    crs = analysed_dir(db, CROSS_RENDER_SESSIONS)
    expected.add(rel(crs / "grid" / "S1" / "grid.npz"))
    expected.add(rel(crs / "grid_metrics" / "S1" / "metrics.csv"))
    expected.add(rel(crs / "session_comparison_heatmaps" / "mean_iff" / "summary.json"))
    expected.add(rel(analysed_dir(db, VIEWER_RF_EXPLORER_SETTINGS)))
    return expected


@pytest.fixture
def flat_db(tmp_path: Path) -> Path:
    db = tmp_path / "db"
    (db / "3_merged" / "S1").mkdir(parents=True)
    _build_flat_tree(db)
    return db


# -- mapping ------------------------------------------------------------------

def test_mapping_targets_are_layout_paths():
    layout_paths = {entry.path for entry in LAYOUT}
    assert set(mig.FLAT_TO_LAYOUT.values()) <= layout_paths
    assert mig.FLAT_TO_LAYOUT["spatial_build_response_fields"] == SPATIAL_BUILD_RESPONSE_FIELDS
    # 29 flat folders = 28 whole-folder moves + the split spatial_slim_uv
    # (FLAT_TO_LAYOUT also holds the one flat file, rf_explorer_settings.json).
    whole_folder_moves = len(mig.FLAT_TO_LAYOUT) - 1
    assert whole_folder_moves + 1 == 29


def test_legacy_root_differs_from_analysis_root():
    assert ANALYSIS_ROOT == "4_analysis"
    assert mig.LEGACY_ROOT != ANALYSIS_ROOT


# -- dry run ------------------------------------------------------------------

def test_dry_run_changes_nothing(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    before = _snapshot(legacy)
    actions = mig.migrate(flat_db, apply=False)
    assert _snapshot(legacy) == before
    assert not (flat_db / ANALYSIS_ROOT).exists()
    assert _logs(legacy) == []
    assert actions[0].kind == "move_root"
    assert _kinds(actions)["move"] > 0


def test_dry_run_prints_flat_to_nested(flat_db: Path, capsys):
    mig.migrate(flat_db, apply=False)
    out = capsys.readouterr().out
    assert f"[dry-run] move_root         {LEGACY_ROOT} -> {ANALYSIS_ROOT}" in out
    assert "[dry-run] move" in out
    assert (
        f"{ANALYSIS_ROOT}/spatial_set_camera -> "
        f"{ANALYSIS_ROOT}/1_manual_settings/10_set_camera"
    ) in out


# -- apply --------------------------------------------------------------------

def test_apply_moves_to_groups(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    mig.migrate(flat_db, apply=True)
    assert not os.path.lexists(flat_db / LEGACY_ROOT)
    top = sorted(p.name for p in root.iterdir())
    logs = _logs(root)
    assert len(logs) == 1
    assert top == sorted(list(GROUPS) + [logs[0].name])
    assert (root / "2_spatial" / "40_build_response_fields" / "S1").is_dir()
    assert not (root / "spatial_build_response_fields").exists()
    assert _files(root) == _expected_files(flat_db)


def test_mtime_preserved(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    db_mtime = flat_db.stat().st_mtime_ns
    mig.migrate(flat_db, apply=True)
    for path in root.rglob("*"):
        if path.is_file() and not path.name.startswith(mig.MIGRATION_LOG_PREFIX):
            assert path.stat().st_mtime_ns == FIXED_MTIME_NS, path
    # Folders whose content changed keep their mtime too.
    assert analysed_dir(flat_db, TOUCH_COMPUTE_SERIES).stat().st_mtime_ns == FIXED_MTIME_NS
    assert analysed_dir(flat_db, CROSS_RENDER_SESSIONS).stat().st_mtime_ns == FIXED_MTIME_NS
    assert (analysed_dir(flat_db, CROSS_RENDER_SESSIONS) / "grid").stat().st_mtime_ns == FIXED_MTIME_NS
    # The database folder the root was renamed in keeps its mtime.
    assert flat_db.stat().st_mtime_ns == db_mtime


def test_sentinels_kept(flat_db: Path):
    mig.migrate(flat_db, apply=True)
    sentinel = analysed_dir(flat_db, SPATIAL_BUILD_RESPONSE_FIELDS) / "spatial_build_response_fields_done.json"
    assert sentinel.read_bytes() == b'{"done": true}'
    assert sentinel.stat().st_mtime_ns == FIXED_MTIME_NS


def test_rerun_idempotent(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    first = mig.migrate(flat_db, apply=True)
    after_first = _snapshot(root)
    second = mig.migrate(flat_db, apply=True)
    counts = _kinds(second)
    assert set(counts) == {"already_done"}
    # root + 29 top-level entries + 2 slim_uv halves + 2 sub-runs + 2 explorer caches.
    assert counts["already_done"] == 1 + len(mig.FLAT_TO_LAYOUT) + 2 + 2 + 2
    assert second[0].src == flat_db / LEGACY_ROOT and second[0].dst == root
    assert _kinds(first)["move"] > 0
    # Nothing but the new log file changed.
    after_second = _snapshot(root)
    new_entries = set(after_second) - set(after_first)
    assert len(new_entries) == 1 and next(iter(new_entries)).startswith(mig.MIGRATION_LOG_PREFIX)
    assert {k: v for k, v in after_second.items() if k in after_first
            and not k.startswith(mig.MIGRATION_LOG_PREFIX)} == {
        k: v for k, v in after_first.items() if not k.startswith(mig.MIGRATION_LOG_PREFIX)
    }


def test_rerun_after_full_migration_is_noop(flat_db: Path, capsys):
    """After a complete run, a dry run and an --apply both change no data."""
    root = flat_db / ANALYSIS_ROOT
    mig.migrate(flat_db, apply=True)
    before = {k: v for k, v in _snapshot(root).items()
              if not k.startswith(mig.MIGRATION_LOG_PREFIX)}
    capsys.readouterr()
    dry = mig.migrate(flat_db, apply=False)
    assert set(_kinds(dry)) == {"already_done"}
    assert not [line for line in capsys.readouterr().out.splitlines()
                if line.startswith(("[dry-run] move", "[dry-run] remove"))]
    applied = mig.migrate(flat_db, apply=True)
    assert set(_kinds(applied)) == {"already_done"}
    after = {k: v for k, v in _snapshot(root).items()
             if not k.startswith(mig.MIGRATION_LOG_PREFIX)}
    assert after == before
    assert not os.path.lexists(flat_db / LEGACY_ROOT)


def test_absent_folder_reported(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    for path in sorted((legacy / "stimulus_analyse_efficacy").rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    (legacy / "stimulus_analyse_efficacy").rmdir()
    actions = mig.migrate(flat_db, apply=True)
    absent = [a for a in actions if a.kind == "absent"]
    assert [a.src.name for a in absent] == ["stimulus_analyse_efficacy"]
    # Reported at its path inside the renamed root.
    assert absent[0].src.parent == flat_db / ANALYSIS_ROOT


# -- refusals -----------------------------------------------------------------

def test_both_roots_present_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    (flat_db / ANALYSIS_ROOT).mkdir()
    before = _snapshot(legacy)
    for apply in (False, True):
        with pytest.raises(RuntimeError, match="Both analysis roots exist"):
            mig.migrate(flat_db, apply=apply)
    assert _snapshot(legacy) == before
    assert list((flat_db / ANALYSIS_ROOT).iterdir()) == []
    assert _logs(legacy) == []


def test_no_root_raises(tmp_path: Path):
    db = tmp_path / "db"
    db.mkdir()
    with pytest.raises(FileNotFoundError, match="Neither analysis root exists"):
        mig.migrate(db, apply=False)


def test_collision_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    # A grouped camera folder next to the flat one, inside the legacy root.
    _write(legacy / SPATIAL_SET_CAMERA / "rf_camera_settings.json", CAMERA_JSON)
    before = _snapshot(legacy)
    with pytest.raises(RuntimeError, match="Collision"):
        mig.migrate(flat_db, apply=True)
    # Nothing moved: not even the root rename.
    assert _snapshot(legacy) == before
    assert not (flat_db / ANALYSIS_ROOT).exists()
    assert _logs(legacy) == []


def test_unknown_top_level_dir_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    (legacy / "mystery").mkdir()
    before = _snapshot(legacy)
    with pytest.raises(RuntimeError, match="mystery"):
        mig.migrate(flat_db, apply=True)
    assert _snapshot(legacy) == before
    assert not (flat_db / ANALYSIS_ROOT).exists()


def test_cross_device_rename_raises(flat_db: Path, monkeypatch):
    legacy = flat_db / LEGACY_ROOT

    def exdev_rename(src, dst):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src))

    monkeypatch.setattr(mig.os, "rename", exdev_rename)
    with pytest.raises(RuntimeError, match="Cross-device"):
        mig.migrate(flat_db, apply=True)
    # Nothing was copied: the root was not renamed and every flat folder is in place.
    assert (legacy / "spatial_set_camera" / "rf_camera_settings.json").is_file()
    assert not (flat_db / ANALYSIS_ROOT).exists()
    log = json.loads(_logs(legacy)[0].read_text(encoding="utf-8"))
    assert log["status"] == "failed"
    assert "Cross-device" in log["error"]
    assert log["records"] == []


def test_interrupted_run_resumes(flat_db: Path, monkeypatch):
    """A failure mid-run leaves a log of the moves done; a rerun finishes the job."""
    root = flat_db / ANALYSIS_ROOT
    real_rename = os.rename
    calls = {"n": 0}

    def flaky_rename(src, dst):
        calls["n"] += 1
        if calls["n"] == 4:
            raise PermissionError(errno.EACCES, "locked by sync", str(src))
        real_rename(src, dst)

    monkeypatch.setattr(mig.os, "rename", flaky_rename)
    with pytest.raises(PermissionError):
        mig.migrate(flat_db, apply=True)
    log = json.loads(_logs(root)[0].read_text(encoding="utf-8"))
    assert log["status"] == "failed"
    kinds = [r["kind"] for r in log["records"]]
    assert kinds.count("move_root") == 1 and kinds.count("move") == 2

    monkeypatch.setattr(mig.os, "rename", real_rename)
    actions = mig.migrate(flat_db, apply=True)
    assert _kinds(actions)["already_done"] >= 3
    assert _files(root) == _expected_files(flat_db)


def test_interrupted_after_root_rename_resumes(flat_db: Path, monkeypatch):
    """Stopped right after the root rename: the rerun resumes inside the new root."""
    root = flat_db / ANALYSIS_ROOT
    real_rename = os.rename
    calls = {"n": 0}

    def fail_after_root(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError(errno.EACCES, "locked by sync", str(src))
        real_rename(src, dst)

    monkeypatch.setattr(mig.os, "rename", fail_after_root)
    with pytest.raises(PermissionError):
        mig.migrate(flat_db, apply=True)
    # The root moved as a whole, flat content still flat, log moved with it.
    assert not os.path.lexists(flat_db / LEGACY_ROOT)
    assert (root / "spatial_set_camera" / "rf_camera_settings.json").is_file()
    log = json.loads(_logs(root)[0].read_text(encoding="utf-8"))
    assert log["status"] == "failed"
    assert [(r["kind"], r["src"], r["dst"]) for r in log["records"]] == [
        ("move_root", LEGACY_ROOT, ANALYSIS_ROOT),
    ]

    monkeypatch.setattr(mig.os, "rename", real_rename)
    actions = mig.migrate(flat_db, apply=True)
    assert actions[0].kind == "already_done"
    assert actions[0].dst == root
    assert _kinds(actions)["move"] > 0
    assert _files(root) == _expected_files(flat_db)
    for path in root.rglob("*"):
        if path.is_file() and not path.name.startswith(mig.MIGRATION_LOG_PREFIX):
            assert path.stat().st_mtime_ns == FIXED_MTIME_NS, path


# -- nested steps -------------------------------------------------------------

def test_slim_uv_split(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    mig.migrate(flat_db, apply=True)
    configure = analysed_dir(flat_db, SPATIAL_CONFIGURE_SLIM_UV)
    precompute = analysed_dir(flat_db, SPATIAL_PRECOMPUTE_SLIM_UV)
    assert (configure / "S1" / "slim_uv_config.yaml").read_bytes() == b"n_iter: 10\n"
    assert (configure / "S2" / "slim_uv_config.yaml").read_bytes() == b"n_iter: 20\n"
    assert sorted(p.name for p in (configure / "S1").iterdir()) == ["slim_uv_config.yaml"]
    assert (precompute / "S1" / "S1_slim_uv.npz").is_file()
    assert (precompute / "S1" / "diagnostics" / "fig.png").is_file()
    assert not (precompute / "S2").exists()
    assert not (root / "spatial_slim_uv").exists()


def test_slim_uv_stray_file_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    _write(legacy / "spatial_slim_uv" / "stray.txt")
    before = _snapshot(legacy)
    with pytest.raises(RuntimeError, match="stray.txt"):
        mig.migrate(flat_db, apply=True)
    assert _snapshot(legacy) == before


def test_cross_render_sessions_nested(flat_db: Path):
    heatmaps_before = (
        flat_db / LEGACY_ROOT / "cross_render_sessions" / "session_comparison_heatmaps"
        / "mean_iff" / "summary.json"
    ).stat().st_mtime_ns
    actions = mig.migrate(flat_db, apply=True)
    crs = analysed_dir(flat_db, CROSS_RENDER_SESSIONS)
    # S1/ and the sentinel are the generic per-folder fixture files.
    assert sorted(p.name for p in crs.iterdir()) == [
        "S1", "cross_render_sessions_done.json",
        "grid", "grid_metrics", "session_comparison_heatmaps",
    ]
    assert (crs / "grid" / "S1" / "grid.npz").is_file()
    assert (crs / "grid_metrics" / "S1" / "metrics.csv").is_file()
    summary = crs / "session_comparison_heatmaps" / "mean_iff" / "summary.json"
    assert summary.stat().st_mtime_ns == heatmaps_before
    kinds = _kinds(actions)
    assert kinds["remove_copy_file"] == 1
    # The canonical camera is untouched.
    camera = analysed_dir(flat_db, SPATIAL_SET_CAMERA) / "rf_camera_settings.json"
    assert camera.read_bytes() == CAMERA_JSON


def test_differing_camera_copy_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    copy = legacy / "cross_render_sessions" / "spatial_set_camera" / "rf_camera_settings.json"
    copy.write_bytes(b'{"azimuth": 99.0}')
    before = _snapshot(legacy)
    with pytest.raises(RuntimeError, match="differs"):
        mig.migrate(flat_db, apply=True)
    assert _snapshot(legacy) == before


def test_camera_copy_with_extra_file_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    _write(legacy / "cross_render_sessions" / "spatial_set_camera" / "notes.txt")
    with pytest.raises(RuntimeError, match="differs"):
        mig.migrate(flat_db, apply=True)
    assert (legacy / "spatial_set_camera").is_dir()


def test_camera_symlink_removed(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    duplicate = legacy / "cross_render_sessions" / "spatial_set_camera"
    for path in duplicate.iterdir():
        path.unlink()
    duplicate.rmdir()
    try:
        os.symlink(str(legacy / "spatial_set_camera"), str(duplicate), target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks cannot be created on this host: {exc}")
    actions = mig.migrate(flat_db, apply=True)
    assert _kinds(actions)["remove_link"] == 1
    crs = analysed_dir(flat_db, CROSS_RENDER_SESSIONS)
    assert not os.path.lexists(crs / "spatial_set_camera")
    assert (analysed_dir(flat_db, SPATIAL_SET_CAMERA) / "rf_camera_settings.json").is_file()


def test_viewer_moves(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    mig.migrate(flat_db, apply=True)
    caches = analysed_dir(flat_db, VIEWER_EXPLORE_PRECOMPUTE_CACHES)
    assert (caches / "S1_series_augmented_explorer_cache.npz").read_bytes() == b"cache-S1"
    assert (caches / "S2_series_augmented_explorer_cache.npz").read_bytes() == b"cache-S2"
    series = analysed_dir(flat_db, TOUCH_COMPUTE_SERIES)
    assert list(series.rglob(mig.EXPLORER_CACHE_GLOB)) == []
    assert (series / "S1_series_augmented.csv").is_file()
    settings = analysed_dir(flat_db, VIEWER_RF_EXPLORER_SETTINGS)
    assert settings.read_bytes() == b'{"point_size": 3}'
    assert not (root / "rf_explorer_settings.json").exists()


def test_duplicate_explorer_cache_name_raises(flat_db: Path):
    legacy = flat_db / LEGACY_ROOT
    _write(legacy / "touch_compute_series" / "other" / "S1_series_augmented_explorer_cache.npz")
    before = _snapshot(legacy)
    with pytest.raises(RuntimeError, match="share the name"):
        mig.migrate(flat_db, apply=True)
    assert _snapshot(legacy) == before


# -- log ----------------------------------------------------------------------

def test_log_written(flat_db: Path):
    root = flat_db / ANALYSIS_ROOT
    actions = mig.migrate(flat_db, apply=True)
    logs = _logs(root)
    assert len(logs) == 1
    log = json.loads(logs[0].read_text(encoding="utf-8"))
    assert log["status"] == "completed" and log["error"] is None
    assert log["database_path"] == str(flat_db)
    assert log["analysis_root"] == str(root)
    records = log["records"]
    assert len(records) == len(actions)
    assert (records[0]["kind"], records[0]["src"], records[0]["dst"]) == (
        "move_root", LEGACY_ROOT, ANALYSIS_ROOT,
    )
    assert records[0]["mtime_before"] == records[0]["mtime_after"]
    moves = [r for r in records if r["kind"] == "move"]
    assert {(r["src"], r["dst"]) for r in moves} == {
        (a.src.relative_to(flat_db).as_posix(), a.dst.relative_to(flat_db).as_posix())
        for a in actions if a.kind == "move"
    }
    assert (
        f"{ANALYSIS_ROOT}/spatial_set_camera",
        f"{ANALYSIS_ROOT}/1_manual_settings/10_set_camera",
    ) in {(r["src"], r["dst"]) for r in moves}
    for record in moves:
        assert record["mtime_before"] == record["mtime_after"]
    removals = [r for r in records if r["kind"].startswith("remove_")]
    assert {r["src"] for r in removals} >= {
        f"{ANALYSIS_ROOT}/4_cross/10_render_sessions/spatial_set_camera/rf_camera_settings.json",
        f"{ANALYSIS_ROOT}/4_cross/10_render_sessions/spatial_set_camera",
        f"{ANALYSIS_ROOT}/spatial_slim_uv",
    }
