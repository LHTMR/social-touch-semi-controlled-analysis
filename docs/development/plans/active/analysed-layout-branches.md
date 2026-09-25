# Plan: Analysed Layout Branches (numbered, grouped `4_analysis/`)

**Date:** 2026-09-25
**Author:** the repository author
**Status:** In Progress
**Base Branch:** `feature/depth-weighted-iff-attribution`
**Branch:** `feature/analysed-layout-branches`

---

## Overview

**What:** Rename the root `4_analysed/` to `4_analysis/` (Phase 5) and change
its 29 flat folders into six group folders
(`0_foundation`, `1_manual_settings`, `2_spatial`, `3_stimulus`, `4_cross`,
`9_viewer`). Inside each group, every folder is named `NN_<short name>`, where
the short name is the DAG node name with its domain prefix (`touch_`,
`spatial_`, `stimulus_`, `cross_`) removed. For example, node
`spatial_build_response_fields` writes to `2_spatial/40_build_response_fields/`.
Steps that run side by side share one number, and numbers go up in steps of 10.

**Why:** In a flat alphabetical listing the spatial, stimulus and cross folders
are mixed together. The listing shows neither the order of steps nor which
folders were typed in by hand. Several stages also find a sibling folder by
going up with `.parent` and then down again. That breaks as soon as folders are
nested, and three of those lookups already point at folder names that were
renamed in the last migration.

**How:** `src/analysis/pipeline/output_dirs.py` becomes the only file that
knows the layout. It holds one declarative table, the constants taken from that
table, and one path helper. The table records, for each folder, the DAG node
name(s) that write to it, so finding a node's folder is a table lookup and not a
string match. Orchestration resolves every folder and passes it to each stage.
Stages stop working out sibling paths. A rewritten
`scripts/migrate_output_dirs.py` moves the existing data once. It runs as a dry
run unless `--apply` is given, can be run again safely, and keeps file
timestamps.

## Problem Statement

1. **The listing tells you nothing.** `src/analysis/pipeline/output_dirs.py:3-38`
   defines 29 plain string constants. The four comment groups in that file
   (Foundation / Spatial / Stimulus / Cross) do not exist on disk. On disk, for
   example, `spatial_tune_rf_contours` (hand-entered) sits next to
   `spatial_tuning_rf_metrics` (derived, and it reads stimulus outputs).
2. **Manual inputs look like derived outputs.** Camera settings, slim-UV config,
   stroke axis and contour params are typed in through the GUI. They sit in the
   same flat list as recomputable outputs, so a cleanup of "derived outputs"
   could delete them. `spatial_slim_uv/<sid>/` holds a hand-entered
   `slim_uv_config.yaml` and a derived `<sid>_slim_uv.npz` in the same folder.
3. **The layout is repeated about 70 times.** Code builds paths as
   `db / '4_analysed' / CONST`. There is no helper, so the string `'4_analysed'`
   appears about 70 times.
4. **Sibling lookups break when folders are nested.** These places compute
   `output_dir.parent / CONST`:
   `rf_simple_pipeline.py:93`, `rf_cluster_metrics_pipeline.py:76`,
   `rf_cluster_visualization_pipeline.py:101`,
   `rf_population_grid_metrics_pipeline.py:229,248`,
   `rf_session_comparison_renderer.py:191`, and
   `rf_population_grid_metrics_renderer.py:225` (when `metrics_base_dir is None`).
5. **Three lookups are already broken.** They use pre-rename names and are
   reachable from the viewers DAG:
   - `rf_explorer_data.py:220,338` uses `series_csv.parent.parent / "rf_camera_settings"`.
     The freshness check at `:124` treats a missing camera file as mtime 0, which is a silent fallback.
   - `rf_gallery_data.py:247` uses `output_dir.parent / 'rf_camera_settings'`.
   - `rf_cluster_gui_launchers.py:326` uses `series_csv.parent.parent / 'touch_features'`.
6. **Silent defaults break the fail-fast rule.** `metadata_dir: touch_prepare_sessions`
   is hard-coded in `configs/analyse_workflow_processing_dag.yaml:552,578` and
   joined at `rf_response_tuning_pipeline.py:494-505`. Fallback defaults for it
   exist at `rf_response_tuning_pipeline.py:690`,
   `rf_response_instruction_tuning_pipeline.py:222` and
   `analysis_workflow_processing.py:1416`. Other silent fallbacks:
   `forearm_slim_uv.py:680,733` (`or "unknown"`), `rf_explorer_data.py:95-98`
   (a failed cache write is only logged), and `rf_session_comparison_renderer.py:169-205`
   (symlink, and a copy when the symlink raises `OSError`).
7. **Missing dependency edges.** Some DAG nodes read another node's folder
   without declaring `depends_on`, so the scheduler can run them too early
   (see Phase 2).

## Goals

### In Scope
1. Rewrite `output_dirs.py` into a declarative `LAYOUT` table, nested relative
   constants, `ANALYSIS_ROOT = "4_analysis"` and
   `analysed_dir(database_path, rel) -> Path`. Each `LAYOUT` row records the
   DAG node name(s) that write to the folder.
2. Replace every `'4_analysed'` literal outside `output_dirs.py` with
   `analysed_dir`. Orchestration passes resolved folders to stages. Remove the
   7 sibling lookups and fix the 3 stale reads.
3. Split `spatial_slim_uv` into `1_manual_settings/20_configure_slim_uv/`
   (yaml) and `2_spatial/20_precompute_slim_uv/` (npz).
4. Move GUI caches and UI state (explorer caches, `rf_explorer_settings.json`)
   into `9_viewer/`.
5. `cross_render_sessions`: pass the camera folder explicitly, delete the
   symlink/copy, and rename the nested sub-run folders to `grid/` and `grid_metrics/`.
6. DAG hygiene: add the undeclared `depends_on` edges, rewrite the stale
   `# Output:` comments, update registry descriptions, delete the dead
   `configs/analyse_workflow_dag.yaml`, and fix hard-coded folder names in
   doc-figure scripts and sandboxes.
7. Rewrite `scripts/migrate_output_dirs.py` as a one-shot, idempotent move from
   the current flat layout to the nested layout, tested only on a synthetic tree.
8. Remove the silent fallbacks listed in Problem Statement item 6.

### Out of Scope
- Renaming DAG nodes. Node names stay as they are; only folders move and get
  shorter names.
- Option D: a manifest/README generator for `4_analysis/`, and its staleness
  reporting. Possible follow-up.
- Renaming files inside folders. Legacy file names such as
  `single_touch_rf_maps*.npz` and `rf_camera_settings.json` stay.
- The deliberate behaviour where `spatial_precompute_slim_uv` uses DAG defaults
  when `slim_uv_config.yaml` is missing (`analysis_workflow_processing.py:228`,
  `:339-344`). It stays as is.
- Re-enabling disabled DAG nodes.
- Any reverse-migration tooling (see Rollback Plan).
- Running the migration on the real database. The user runs it; the
  implementer validates on `tmp_path` fixtures only.

## Success Criteria

- [ ] After migration, listing `4_analysis/` shows only `0_foundation`,
      `1_manual_settings`, `2_spatial`, `3_stimulus`, `4_cross`, `9_viewer`, and
      the migration move log (`_migration_log_<timestamp>.json`).
- [ ] The first processing-DAG run after migration skips every task that was up
      to date before migration. No mass recompute. The only exception is if
      the Phase 1 sentinel inspection (task 1.5) finds stored absolute paths,
      which switches resolved decision 3 to deleting sentinels; a full
      recompute is then expected and stated in the hand-over.
      *(This and the listing criterion above need the user's `--apply` run on
      the real database; open until then.)*
- [x] Verification grep 1: no `.parent / <output_dirs constant>` joins and no
      `parent.parent / '<folder>'` joins anywhere in `src/` or `scripts/`
      (zero hits).
- [x] Verification grep 2: none of the old flat folder names or legacy names
      (for example `spatial_build_response_fields`, `rf_camera_settings` used as
      a folder, `touch_features`, `spatial_slim_uv`) is used as a *path* outside
      `scripts/migrate_output_dirs.py`: no path join with such a literal, and no
      `4_analysis/<old name>` (or old-root `4_analysed/<old name>`) path text in
      code, comments, yaml or docs (zero hits). The same strings used as DAG
      node names (yaml keys, `depends_on` lists, registry keys, log messages)
      are allowed.
- [x] Verification grep 3: the root literal `'4_analysis'` / `"4_analysis"`
      appears only in `src/analysis/pipeline/output_dirs.py` (zero hits
      elsewhere in `src/`, `scripts/`, `sandbox/`), and the old root name
      `4_analysed` appears in code, configs and tests only in
      `scripts/migrate_output_dirs.py` (Phase 5).
- [x] Every former fallback for a missing camera settings file or touch-feature
      folder raises, naming the missing path and the task that needs it
      (Phase 5; `tests/test_required_inputs_fail_loud.py`).
- [x] The migration also renames the root `4_analysed/` → `4_analysis/`: both
      roots present raises, a rerun after a full migration is a no-op, and a run
      interrupted right after the root rename resumes (Phase 5).
- [x] `LAYOUT` unit tests pass: every constant is unique, has the right
      group/number prefix, its short name equals one of its node names with the
      domain prefix stripped (documented exceptions only), no node appears in
      two rows, and no constant value contains a full node name.
- [x] Migration tests on a synthetic tree pass: mtimes kept, a collision
      raises, a rerun changes nothing, slim_uv split, cross_render_sessions
      nested renames, 9_viewer moves, log written, dry run touches nothing.
- [ ] The full test suite passes. Collection errors from the missing `data`
      subpackage were already there before this work and are not caused by it.
      *(2026-09-25: not met as worded. 88 tests fail, but every one of them
      also fails at the pre-Phase-1 baseline `cafc84f`, and nothing that passed
      there fails now; no collection errors remain. See Phase 4 notes.)*
- [x] `configs/analyse_workflow_dag.yaml` is gone and
      `tests/test_rf_boundary_dag_wiring.py` asserts 2 live DAG yaml files.

## Definitions

- **Layout:** the mapping from each output constant to its relative path under
  `4_analysis/`, for example `SPATIAL_BUILD_RESPONSE_FIELDS = "2_spatial/40_build_response_fields"`.
- **Group:** a top-level folder under `4_analysis/` (`0_foundation` …
  `9_viewer`). Groups are fixed by the `LAYOUT` table.
- **Stage number (`NN`):** a two-digit prefix inside a group. Steps that run in
  parallel share a number. Numbers go up by 10, so a new step can be slotted in
  without renaming others (for example `25_...`).
- **Domain prefix:** the first word of a DAG node name: `touch_`, `spatial_`,
  `stimulus_` or `cross_`.
- **Short name:** the part of a folder name after `NN_`. It is the node name
  with its domain prefix removed, for example `spatial_set_camera` →
  `set_camera`. The exceptions are listed under "Target layout".
- **Manual setting:** a file the user types in through the GUI
  (camera, slim-UV config, stroke axis, contour params). It is a pipeline
  input. It lives only under `1_manual_settings/`, and no derived-output cleanup
  may delete it.
- **Viewer state:** a GUI cache or UI preference that no pipeline node reads as
  input. It lives only under `9_viewer/`.
- **Sibling lookup:** any path built by going up from one output folder and down
  into another (`x.parent / CONST`, `x.parent.parent / "name"`). Forbidden in
  stage code after this plan.
- **Resolved directory:** an absolute `Path` built by
  `analysed_dir(database_path, CONST)` in orchestration and passed to a stage as
  an argument.
- **Sentinel:** a `*_done.json` or `*_summary.json` file written by a stage and
  read by `should_process_task` to decide whether to skip.
- **Up to date (after migration):** `should_process_task` returns "skip" for a
  task whose outputs and inputs were all moved with their mtimes unchanged.
- **Idempotent migration:** running `--apply` a second time makes zero moves and
  reports every mapping as "already done". "Already done" means the target
  exists and the source does not.
- **Collision:** the source and the target both exist. This always raises.

---

## Technical Design

### Approach

This combines Alternatives A and B: numeric prefixes inside groups by branch,
with the node name minus its domain prefix after the number.

1. **One owner of the layout (pipeline-engineering 05 §3, 02 §7).**
   `output_dirs.py` holds a `LAYOUT` table. Each row has the constant name,
   group, stage number, short name, DAG node name(s) and a one-line description
   of what the folder contains. Because the folder name no longer contains the
   full node name, the `nodes` field is the only link from a node to its
   folder: node → folder is a lookup over `LAYOUT` rows, never a string match.
   The constants are derived from the table, or checked against it at import.
   `analysed_dir(database_path, rel)` is the only function that joins
   `ANALYSIS_ROOT`. Constant values become two-segment relative strings. That
   is safe because every current use is a pathlib `/` join: no f-string,
   dict-key, `.name`, `listdir` or glob use of the constants exists
   (`scripts/scan_edge_rfs.py:470,534` uses one as an argparse default, and it
   is still only a join).
2. **Orchestration owns paths; stages get them resolved (02 §2).**
   `scripts/analysis_workflow_processing.py` and
   `scripts/analysis_workflow_viewers.py` resolve every input and output folder
   and pass it in explicitly. Stages never go up with `.parent` to find a
   sibling, and never know about groups or `'4_analysed'`. This removes the
   7 sibling lookups and the 3 stale reads, and a future layout change touches
   one file only (05 §2/§4).
3. **Manual inputs are kept apart (02 §4).** `1_manual_settings/` holds only
   hand-entered files, so the output-cleanup code never touches them.
   `spatial_slim_uv` is split per file.
4. **Viewer state is kept apart.** Explorer caches and `rf_explorer_settings.json`
   go to `9_viewer/`. Nothing in `0_`–`4_` is a GUI cache.
5. **Fail fast (02 §8, repo CLAUDE.md).** No fallback reads of old paths and no
   detection of old layouts in pipeline code. Only the migration script knows
   the old names. The silent fallbacks listed in the Problem Statement become
   raises.
6. **One-shot, idempotent migration with a provenance log (02 §5, 02 §11,
   05 §4/§6).** This is one script, not a general migration framework. It runs
   as a dry run by default, does `mkdir(parents=True)` and then `os.rename`
   (same volume, keeps mtimes), raises on a cross-device move instead of
   copying, raises on collision, and writes a JSON move log.
7. **Smoke test on a fixture tree (02 §10).** The migration and layout are
   tested on a `tmp_path` tree built the way
   `tests/test_depth_weight_alpha_config.py:374-394` builds its fixtures.

Timestamps matter. `should_process_task` compares input and output mtimes
(parent-repo knowledge-base `note-artifact-serialization-formats.md` §5). The
camera JSON mtime also feeds `rf_visualization_summary.json`
(`camera_settings_mtime`) and the explorer npz cache freshness
(`note-rf-camera-settings-connections.md`). So a move that keeps mtimes and
keeps sentinels means no recompute. Any output that does not land at its new
path means every session is rerun.

### Target layout

```
4_analysis/
  0_foundation/
    10_summarize_blocks/
    10_prepare_sessions/
    20_compute_series/
  1_manual_settings/            # hand-entered in GUI; inputs, never "derived outputs"
    10_set_camera/
    20_configure_slim_uv/       # <sid>/slim_uv_config.yaml (split out of spatial_slim_uv)
    30_configure_stroke_axis/
    40_tune_rf_contours/
  2_spatial/
    10_map_single_touch/
    20_precompute_slim_uv/      # <sid>/<sid>_slim_uv.npz (split out of spatial_slim_uv)
    30_map_baseline/
    40_build_response_fields/
    50_extract_boundaries/
    60_compare_boundaries/
    60_compare_proximal_distal/
    60_compare_tap_stroke/
    60_extract_rf_profiles/
  3_stimulus/
    10_extract_features/
    20_render_radar/
    20_compare_sessions/
    20_response_tuning/
    20_response_instruction_tuning/
    20_analyse_efficacy/
    20_cluster_touches/
    30_compare_clusters/
  4_cross/                       # needs both spatial and stimulus outputs
    10_render_sessions/
      grid/                      # was cross_map_feature_grid/ (nested sub-run)
      grid_metrics/              # was cross_extract_grid_metrics/ (nested sub-run)
      session_comparison_heatmaps/
    10_map_feature_grid/
    10_cluster_rf/
    10_tuning_rf_metrics/        # node spatial_tuning_rf_metrics; reads stimulus_extract_features -> cross-branch
    20_extract_grid_metrics/
    30_render_grid_metrics/
  9_viewer/                      # GUI caches + UI state, never pipeline inputs
    explore_precompute_caches/<sid>_series_augmented_explorer_cache.npz
    rf_explorer_settings.json
  _migration_log_<timestamp>.json
```

**Folder ↔ node mapping.** For most folders the short name is its single node
name with the domain prefix stripped (`2_spatial/40_build_response_fields` ←
`spatial_build_response_fields`). The `LAYOUT` rows record these node names
explicitly. The documented exceptions are:

| Folder | Node(s) recorded in `LAYOUT` | Why it is an exception |
|--------|------------------------------|------------------------|
| `1_manual_settings/20_configure_slim_uv` | `spatial_configure_slim_uv` | Split out of the old shared folder `spatial_slim_uv`; the short name does match the stripped node name |
| `2_spatial/20_precompute_slim_uv` | `spatial_precompute_slim_uv` | Split out of `spatial_slim_uv`; the short name does match the stripped node name |
| `2_spatial/50_extract_boundaries` | `spatial_extract_boundaries`, `spatial_extract_boundary__radial`, `spatial_extract_boundary__gradient`, `spatial_extract_boundary__inflection` | Shared by the aggregate node and the method nodes; only the first node matches the short name |
| `4_cross/10_cluster_rf` | `cross_extract_cluster_rf`, `cross_compute_cluster_metrics`, `cross_render_cluster_rf` | Shared by three nodes; the short name matches none of them (it comes from the old folder `cross_cluster_rf`) |
| `4_cross/10_tuning_rf_metrics` | `spatial_tuning_rf_metrics` | The short name matches the stripped node name, but the node's `spatial_` prefix does not match its group `4_cross` |
| `9_viewer/*` | none | Viewer state, not written by a DAG node |

Worked example: a grep for `spatial_build_response_fields` finds the DAG node
in `configs/analyse_workflow_processing_dag.yaml` and the `LAYOUT` row whose
`nodes` field names it; that row gives the folder
`2_spatial/40_build_response_fields/`. A grep for the short name
`build_response_fields` finds both the node and the folder. `ls 4_analysis/2_spatial`
lists the spatial branch in run order: 10, 20, 30, 40, 50, and then the four
60s, which run in parallel.

Constant changes: `SPATIAL_SLIM_UV` is removed and replaced by
`SPATIAL_CONFIGURE_SLIM_UV` and `SPATIAL_PRECOMPUTE_SLIM_UV`. Two constants are
added: `VIEWER_EXPLORE_PRECOMPUTE_CACHES` (`"9_viewer/explore_precompute_caches"`)
and `VIEWER_RF_EXPLORER_SETTINGS` (`"9_viewer/rf_explorer_settings.json"`).
Constant *names* are unchanged (`SPATIAL_BUILD_RESPONSE_FIELDS` keeps its name;
only its value becomes `"2_spatial/40_build_response_fields"`).
`RENAME_MAPPING` (`output_dirs.py:41-66`) is deleted. That mapping was already
applied on disk, and git history keeps it.

### Resolved decisions

User choices, 2026-09-25:

1. **Name after the number: short name.** Drop the domain prefix
   (`2_spatial/40_build_response_fields`). Rationale: the group folder already
   carries the domain, so repeating it made paths long; the lost node↔folder
   grep link is replaced by the explicit `nodes` field in `LAYOUT` plus a unit
   test.
2. **`spatial_tuning_rf_metrics` goes to `4_cross/10_tuning_rf_metrics`.**
   Rationale: it reads `stimulus_extract_features`, so it needs both branches;
   the node name stays unchanged.
3. **Sentinels (`*_done.json`, `*_summary.json`) are kept by the migration**,
   unless the Phase 1 inspection (task 1.5) shows that a sentinel writer stores
   absolute paths that `should_process_task` or a reader compares. Rationale:
   keeping them avoids a full recompute; deleting them (as the current script
   does, `migrate_output_dirs.py:25-34,72-74`) is the fallback only if stored
   absolute paths would be read back wrongly.

   **Task 1.5 finding (2026-09-25): confirmed "keep".**
   `should_process_task` (`src/_vendor/should_process_task.py:55-121`) takes
   only path lists and compares mtimes; it never opens a sentinel. Of all
   sentinel writers, only three sentinels are ever parsed, all in
   `rf_extraction_io.py`: `extraction_summary.json` (loader never called; only
   `.exists()` and its stat mtime are used), `rf_visualization_summary.json`
   and `rf_metrics_computation_summary.json` (values compared with `==`:
   projection params and stored *mtimes*, no paths). Four sentinels do store
   absolute paths (`single_touch_rf_summary.json`: `blocks_dir`,
   `sidecar_path`, `source_block_file`; `*_population_response_fields_done.json`:
   `pngs`, `vertex_data_npz`; `*_rf_profiles_done.json`: `csvs`/`pngs`/`svgs`;
   `radar_sentinel.json`: `pngs`), but no code reads those keys back: they are
   checked by existence/mtime only, so the stored paths are provenance and go
   stale harmlessly. `os.rename` keeps the mtimes that are compared. The
   Phase 1 `migrate_output_dirs.py` therefore no longer deletes sentinels.
   Related, not a sentinel: `sessions_metadata.json` (rf_cluster_pipeline)
   stores an absolute `forearm_ply` path that is opened later, but that path
   points under the merged-session folder (`3_merged`), not `4_analysed`, so
   the migration does not move it.
4. **Layout contract and explicit path passing are one phase (Phase 1).**
   Rationale: the codebase never sits in a commit where removed names
   (`SPATIAL_SLIM_UV`, `RENAME_MAPPING`) are still imported.

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| A only: numeric prefixes, still flat | Order is visible; small change | Spatial/stimulus/cross branches still mixed in one listing; manual inputs still next to derived outputs | Rejected |
| B only: group folders, no numbers | Branches separated; manual inputs isolated | Order of steps inside a branch cannot be seen | Rejected |
| C: content-based folder names (e.g. `response_fields/`) | Reads naturally | No systematic link to node names; undoes the last migration (`RENAME_MAPPING`), which aligned folders to node names | Rejected |
| D: manifest/README in `4_analysis/` describing each folder | Self-documenting; could flag stale folders | Extra generator to keep correct; does not fix listing order or sibling lookups | Out of scope now (possible follow-up) |
| A + B, keep full node names after the number (`2_spatial/40_spatial_build_response_fields`) | Grep for a node name finds its folder | Long paths; the domain is repeated in group and folder name | Rejected (user chose shorter names, 2026-09-25) |
| **A + B: groups by branch + `NN_<node name minus domain prefix>` inside** | Branch, order and manual/derived split all visible from `ls`; short paths; parallel steps share a number | Node→folder link must be recorded in `LAYOUT` and tested; needs one migration; the 7 sibling lookups must be removed first | **Chosen** |

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs → Outputs | Must NOT know about |
|----------------|----------------|------------------|---------------------|
| `src/analysis/pipeline/output_dirs.py` | Only owner of the `4_analysis/` layout, including the node → folder mapping | none → `LAYOUT` table (with `nodes` per row), constants (relative nested paths), `ANALYSIS_ROOT`, `analysed_dir(database_path: Path, rel: str) -> Path` | Pipeline logic, session ids, database location, old/flat folder names |
| `scripts/analysis_workflow_processing.py`, `scripts/analysis_workflow_viewers.py` (orchestration) | Resolve every input/output folder once and pass it to stages | DAG config + `database_path` → resolved `Path` args for each stage call | How to build folder strings (no `'4_analysis'`, no `"NN_..."` literals; only `analysed_dir(db, CONST)`) |
| Stage pipelines / renderers / io modules (`src/analysis/**/pipelines/*`, `*_renderer.py`, `*_io.py`, `data/*`) | Do one computation on folders they are given | Resolved dirs/files as arguments → files written into the given output dir | Sibling folders via `.parent`, group names, `'4_analysis'`, other stages' folder names |
| `slim_uv_config_io.config_path_for_session` | Path of one session's slim-UV yaml | `configure_dir: Path`, `session_id` → `Path` | The precompute npz folder |
| `forearm_slim_uv` cache helpers | Load/save the per-session npz | `precompute_dir: Path`, `session_id` (explicit) → npz | Session id guessed from `cache_path.parent.name`; any `"unknown"` default |
| `rf_session_comparison_renderer` | Render session comparisons with its own grid sub-runs | `camera_dir`, `output_dir` (explicit) → `output_dir/{grid,grid_metrics,session_comparison_heatmaps}` | Where the camera folder sits relative to itself; symlinks or copies |
| `rf_explorer_data` | Build/load the explorer cache | `series_csv`, `camera_settings_path`, `cache_dir` (explicit) → npz in `cache_dir` | `touch_compute_series` layout; a mtime-0 fallback for a missing camera file |
| `scripts/migrate_output_dirs.py` | One-shot move from flat to nested; the only place old names exist | `--database-path`, `--apply` (dry run by default) → moved tree + JSON move log | Pipeline internals; it must not be imported by any pipeline code |

```python
# output_dirs.py (sketch)
ANALYSIS_ROOT = "4_analysis"

@dataclass(frozen=True)
class LayoutEntry:
    constant: str      # "SPATIAL_BUILD_RESPONSE_FIELDS"
    group: str         # "2_spatial"
    order: int         # 40
    name: str          # "build_response_fields"  (short name)
    nodes: tuple[str, ...]  # ("spatial_build_response_fields",)
    contents: str      # "per-session response-field npz + summary"

LAYOUT: tuple[LayoutEntry, ...] = (...)
# constants derived (or asserted) from LAYOUT:
SPATIAL_BUILD_RESPONSE_FIELDS = "2_spatial/40_build_response_fields"

def analysed_dir(database_path: Path, rel: str) -> Path:
    """Raises ValueError if rel is not a LAYOUT path."""
    ...
```

---

## Implementation Plan

Each phase can be committed on its own. After each phase the test suite must be
green.

### Phase 1: Layout contract and explicit path passing
**Started:** 2026-09-25
**Completed:** 2026-09-25

**Goal:** `output_dirs.py` becomes the single, tested definition of the nested
layout (including the node → folder mapping), resolved decision 3 is confirmed
from evidence, and no stage builds a path from `'4_analysed'` or from a sibling
folder. Orchestration passes every folder in. Both halves land together, so no
commit leaves a removed name (`SPATIAL_SLIM_UV`, `RENAME_MAPPING`) imported.

- [x] 1.1 Rewrite `src/analysis/pipeline/output_dirs.py:3-38` as the `LAYOUT`
      table plus derived/validated constants, following the target tree. Each
      row records its short name and its DAG node name(s), including the
      exceptions in the folder ↔ node table.
      Replace `SPATIAL_SLIM_UV` with `SPATIAL_CONFIGURE_SLIM_UV` and
      `SPATIAL_PRECOMPUTE_SLIM_UV`. Add the two `VIEWER_*` constants.
- [x] 1.2 Add `ANALYSED_ROOT` and `analysed_dir(database_path, rel)`. It raises
      `ValueError` for an unknown `rel`.
- [x] 1.3 Delete `RENAME_MAPPING` (`:41-66`). Note in the commit message that
      git history keeps it.
- [x] 1.4 Import-time checks: constants are unique, each value is
      `f"{group}/{order:02d}_{name}"`, groups come from the fixed set, no node
      appears in two rows, and no value contains `..` or a leading `/`.
- [x] 1.5 Inspect every sentinel writer (`*_done.json` / `*_summary.json`) and
      `should_process_task` for stored absolute paths that are read back or
      compared. Record the result under "Resolved decisions" item 3 (confirm
      "keep", or switch to "delete" if such paths exist) and fix the migration's
      sentinel behaviour accordingly.
- [x] 1.6 Add `tests/test_output_dirs.py` (see Testing Plan).
- [x] 1.7 Replace every `db / '4_analysed' / CONST` (about 70 places, 25
      importers of `output_dirs`: 18 in `src/`, 6 in `scripts/` including
      `analysis_workflow_processing.py:74`, `analysis_workflow_viewers.py:26`,
      `diagnose_stroke_direction.py:330`, `inspect_touch_feature_ranges.py:46`,
      `scan_edge_rfs.py`, `migrate_output_dirs.py`, and 1 test
      `tests/test_rf_tap_stroke_comparison.py:228`) with `analysed_dir(db, CONST)`.
- [x] 1.8 Remove the 7 sibling lookups by adding explicit dir parameters,
      filled in by orchestration:
      `rf_simple_pipeline.py:93`, `rf_cluster_metrics_pipeline.py:76`,
      `rf_cluster_visualization_pipeline.py:101`,
      `rf_population_grid_metrics_pipeline.py:229,248`,
      `rf_session_comparison_renderer.py:191`,
      `rf_population_grid_metrics_renderer.py:225`. For the last one,
      `metrics_base_dir` becomes required, so the `None` branch goes away.
- [x] 1.9 Fix the 3 stale reads:
      `rf_explorer_data.py:220,338` takes an explicit `camera_settings_path`,
      and `:124` raises when the camera file is missing (no mtime 0);
      `rf_gallery_data.py:247` takes an explicit camera dir;
      `rf_cluster_gui_launchers.py:326` takes an explicit features dir
      (`STIMULUS_EXTRACT_FEATURES`).
- [x] 1.10 `metadata_dir`: remove `metadata_dir: touch_prepare_sessions` from
      `configs/analyse_workflow_processing_dag.yaml:552,578`. Orchestration
      passes `analysed_dir(db, TOUCH_PREPARE_SESSIONS)`. Remove the defaults at
      `rf_response_tuning_pipeline.py:690`,
      `rf_response_instruction_tuning_pipeline.py:222` and
      `analysis_workflow_processing.py:1416`. The parameter becomes required, and
      the join at `rf_response_tuning_pipeline.py:494-505` uses the given dir.
- [x] 1.11 `cross_render_sessions` (`rf_session_comparison_renderer.py:169-205`):
      take `camera_dir` explicitly; delete the symlink and the copy-on-`OSError`
      code; name the nested sub-run folders `grid/` and `grid_metrics/`; keep
      `session_comparison_heatmaps/`.
- [x] 1.12 slim_uv split. The writer `rf_cluster_gui_launchers.py:532` goes
      through `slim_uv_config_io.config_path_for_session` (`:154-156`), which
      now takes the configure dir. Configure flow:
      `analysis_workflow_processing.py:241,254`. Precompute:
      `:339-344` writes to the precompute dir (the missing-yaml → DAG defaults
      behaviour at `:228` is unchanged). The npz readers get the precompute dir:
      `rf_boundary_io.py:177`, `rf_simple_pipeline.py:255`,
      `rf_spatial_tuning_pipeline.py:797`, `rf_cluster_gui_launchers.py:714`,
      `analysis_workflow_processing.py:1098,1713,1753`.
- [x] 1.13 `forearm_slim_uv.py:680,733`: take the session id as an explicit
      argument and delete the `cache_path.parent.name or "unknown"` fallback.
      An empty or missing id raises.
- [x] 1.14 Camera: the writer `rf_cluster_gui_launchers.py:468`
      (`rf_extraction_io.py:529`) and the readers
      `analysis_workflow_processing.py:413,1793` and
      `rf_session_comparison_renderer.py:189` use
      `analysed_dir(db, SPATIAL_SET_CAMERA)`. The contour-params IO
      (`rf_contour_params_io.py:106-116`) and stroke-axis IO
      (`rf_stroke_axis_io.py:51`, consumed at `rf_response_fields_pipeline.py:197`)
      take resolved dirs.
- [x] 1.15 Explorer cache: `rf_explorer_data.py:64-66` writes to the
      `VIEWER_EXPLORE_PRECOMPUTE_CACHES` dir, passed from
      `analysis_workflow_viewers.py:61,358-375` and read by `load_explorer_data`
      (`:224`). A failed write at `:95-98` now raises instead of logging.
- [x] 1.16 `rf_explorer_settings.json`: `rf_cluster_gui_launchers.py:116` uses
      `analysed_dir(first_database_path, VIEWER_RF_EXPLORER_SETTINGS)`.

**Implementation notes (Phase 1):**
- `9_viewer` rows carry `order=None` and `nodes=()`; their path is
  `f"{group}/{name}"`. Import-time checks enforce that only `9_viewer` rows
  may lack an order or nodes.
- `metadata_dir` became a required keyword `metadata_dirs: Mapping[database_path, Path]`
  (not one `Path`) because each session carries its own `database_path`;
  orchestration builds it with `analysed_dir(db, TOUCH_PREPARE_SESSIONS)` per
  database, and an unknown database raises.
- `rf_explorer_data.load_explorer_data` takes `camera_settings_dir` (like every
  other camera consumer and `load_rf_camera_rotation`) plus `cache_dir`. The
  GUI launchers (`rf_cluster_gui_launchers.py`), which already resolve every
  viewer path with `analysed_dir`, resolve both per session.
- `stroke_axis_root` was removed; `contour_params_root` now takes the resolved
  `SPATIAL_TUNE_RF_CONTOURS` dir. Neither IO module imports `output_dirs`.
- `scan_edge_rfs.py`: `--boundary-subdir` became `--boundary-dir` (absolute),
  since an arbitrary sub-folder name cannot go through `analysed_dir`.
- `scripts/migrate_output_dirs.py` (pre-Phase-3 minimal change): keeps a local
  copy of the legacy `RENAME_MAPPING` and no longer deletes sentinels
  (decision 3). Phase 3 rewrites it.
- Behavioural tests live in `tests/test_analysed_layout_explicit_paths.py`;
  layout tests in `tests/test_output_dirs.py`.

**Files Modified:**
- `src/analysis/pipeline/output_dirs.py` — LAYOUT, constants, helper; remove RENAME_MAPPING
- `tests/test_output_dirs.py` — new
- `docs/development/plans/pending/analysed-layout-branches.md` — record the evidence for decision 3
- `scripts/analysis_workflow_processing.py`, `scripts/analysis_workflow_viewers.py` — resolve and pass dirs
- `scripts/diagnose_stroke_direction.py`, `scripts/inspect_touch_feature_ranges.py`, `scripts/scan_edge_rfs.py` — `analysed_dir`
- `src/analysis/receptive_field_mapping/pipelines/rf_simple_pipeline.py`, `rf_cluster_metrics_pipeline.py`, `rf_cluster_visualization_pipeline.py`, `rf_population_grid_metrics_pipeline.py`, `rf_spatial_tuning_pipeline.py`, `rf_response_tuning_pipeline.py`, `rf_response_instruction_tuning_pipeline.py`, `rf_response_fields_pipeline.py`, `rf_cluster_gui_launchers.py` — explicit dir params
- `src/analysis/**/rf_session_comparison_renderer.py`, `rf_population_grid_metrics_renderer.py` — explicit dirs, no symlink/copy
- `src/analysis/**/rf_explorer_data.py`, `rf_gallery_data.py` — explicit camera/cache paths, raises
- `src/analysis/**/forearm_slim_uv.py`, `slim_uv_config_io.py`, `rf_boundary_io.py`, `rf_extraction_io.py`, `rf_contour_params_io.py`, `rf_stroke_axis_io.py` — take resolved dirs
- remaining `output_dirs` importers in `src/` (18 in total) — `analysed_dir`
- `configs/analyse_workflow_processing_dag.yaml:552,578` — drop `metadata_dir`
- `tests/test_rf_tap_stroke_comparison.py:228` — use `analysed_dir`

**Dependencies:** None

### Phase 2: DAG hygiene
**Started:** 2026-09-25
**Completed:** 2026-09-25

**Goal:** The DAG declares every folder it reads, comments and descriptions
match the new layout, and dead config is gone.

- [x] 2.1 Add `depends_on` edges in `configs/analyse_workflow_processing_dag.yaml`:
      `stimulus_response_tuning` and `stimulus_response_instruction_tuning` ←
      `touch_prepare_sessions` (`:563`, `:580`);
      `spatial_map_baseline` ← `spatial_precompute_slim_uv` (read at
      `rf_simple_pipeline.py:255`);
      `spatial_precompute_slim_uv` ← `spatial_set_camera` (read at
      `analysis_workflow_processing.py:413`);
      `cross_extract_grid_metrics`, `cross_compute_cluster_metrics`,
      `cross_render_cluster_rf` ← `spatial_precompute_slim_uv`
      (`analysis_workflow_processing.py:1098,1713,1753`).
- [x] 2.2 Trace every viewer node in `configs/analyse_workflow_viewers_dag.yaml`
      to the folders it reads (after Phase 1 these are the explicit args in
      `analysis_workflow_viewers.py`) and add any missing `depends_on`.
- [x] 2.3 Rewrite the stale `# Output: 4_analysed/...` comments to the new
      short-name paths, for example `# Output: 4_analysed/2_spatial/40_build_response_fields/`
      (`analyse_workflow_processing_dag.yaml` about `:34,49,83,120,133,150,392,456,615,654,665,684,707,890`).
- [x] 2.4 Update folder mentions in the descriptions in `configs/analysis_task_registry.yaml`.
- [x] 2.5 Delete `configs/analyse_workflow_dag.yaml`, which has no production
      loader. Remove the comments that point to it (`:3`/`:4` of the two live
      yamls). Change `tests/test_depth_weight_alpha_config.py:183` to load the
      live processing yaml. Change `tests/test_rf_boundary_dag_wiring.py:182-189`
      to assert exactly 2 `analyse_workflow*_dag.yaml` files.
- [x] 2.6 Replace hard-coded folder names with `output_dirs` constants plus
      `analysed_dir` in the doc-figure scripts:
      `generate_rf_single_touch_detail.py:291,316`,
      `generate_rf_workflow_doc_figures.py:74-76,334,354,359,365`,
      `generate_boundary_workflow_figures.py:89`,
      `generate_rf_boundary_detail.py:221`; and in the sandboxes:
      `sandbox_gradient_ridge_boundary.py:2098`,
      `sandbox/contour_explorer/app.py:257`,
      `sandbox/single_peak_contour/app.py:413`.

**Implementation notes (Phase 2):**
- 2.1: besides the listed edges, three direct reads that were only implied
  transitively got an edge, found by tracing every `analysed_dir(db, CONST)`
  read in orchestration and stages against `LAYOUT.nodes`:
  `spatial_build_response_fields` ← `touch_compute_series`
  (`rf_boundary_io.resolve_boundary_input_paths` raises without the series
  CSV; before this phase it was not even a transitive ancestor, it is now
  implied only via `spatial_precompute_slim_uv` ← `spatial_set_camera`),
  and `cross_map_feature_grid`, `cross_render_sessions` ←
  `touch_compute_series` (read in their flows). None of the three changes
  gating: `touch_compute_series` was already an ancestor.
- 2.1 gating effect: a disabled, non-bypassed dependency blocks its
  dependents (`dag_execution` row 4). `spatial_precompute_slim_uv` ←
  `spatial_set_camera` therefore skips the whole spatial branch whenever
  `spatial_set_camera` is disabled without `bypass: true`. The shipped toggles
  are unaffected (`spatial_map_single_touch` is disabled, which already blocks
  it). The camera is read only for the diagnostic renders
  (`save_diagnostics`); the edge is kept unconditional as the plan specifies.
- 2.1 not added: `spatial_extract_boundary__gradient` / `__inflection` read
  `SPATIAL_TUNE_RF_CONTOURS` only when `use_tuned_params: true` (shipped
  `false`, and tuned keys apply only to the radial schema); left as before.
- 2.2: no in-DAG edge was missing. The only viewer-produced folder is
  `9_viewer/explore_precompute_caches`, read by `explore_feature_space`, which
  already depends on `explore_precompute_caches`. Every other viewer read
  (camera, compute_series, single-touch maps, features, boundaries, cluster RF,
  prepared CSVs) is a processing-DAG output; `DagPlan` rejects a `depends_on`
  naming a task outside its own file, so these cannot be declared. The viewers
  yaml header now says so.
- 2.3: the `# Output:` / `# Saves to` comments now also show the sub-folders
  each flow adds (`iff_<metric>/`, `[<group_name>/]`), and
  `spatial_precompute_slim_uv` gained an `# Output:` line (the old "next to
  the forearm PLY" wording was stale).
- 2.4: also fixed the stale "next to the mesh" / "NPZ sidecar" wording for
  `spatial_precompute_slim_uv` and `explore_precompute_caches`.
- 2.5: `test_the_combined_reference_dag_does_not_define_this_stage` became
  `test_only_the_processing_dag_defines_this_stage`: it globs the live
  `analyse_workflow*_dag.yaml` files and asserts the processing DAG is the only
  one declaring `spatial_map_single_touch` (same mirror guard, live files).
- 2.6: sandboxes keep their hard-coded input block (sanctioned by the code
  conventions) but now hold the database root and build the folder with
  `analysed_dir(DATABASE_PATH, SPATIAL_EXTRACT_BOUNDARIES)`. The doc-figure
  scripts' pre-existing camera `try/except ValueError` → raw-axes fallback was
  left untouched (out of scope).

**Files Modified:**
- `configs/analyse_workflow_processing_dag.yaml`, `configs/analyse_workflow_viewers_dag.yaml` — edges, comments
- `configs/analysis_task_registry.yaml` — descriptions
- `configs/analyse_workflow_dag.yaml` — deleted
- `tests/test_depth_weight_alpha_config.py`, `tests/test_rf_boundary_dag_wiring.py` — updated
- the 4 doc-figure scripts and 3 sandbox files listed above

**Dependencies:** Phase 1 (edges refer to the split slim_uv nodes/dirs and
the explicit viewer args)

### Phase 3: Migration script
**Started:** 2026-09-25
**Completed:** 2026-09-25

**Goal:** A safe, rerunnable one-shot move of the real data, validated on a
synthetic tree, plus the exact command handed to the user.

- [x] 3.1 Rewrite `scripts/migrate_output_dirs.py`. The mapping from current
      flat names to nested paths lives only in this script, with nested values
      taken from `output_dirs` (for example `spatial_build_response_fields` →
      `2_spatial/40_build_response_fields`). Drop the legacy `RENAME_MAPPING`
      import. Fix the stale `code/scripts/...` docstring path.
- [x] 3.2 CLI: `--database-path` (required) and `--apply`. Without `--apply` it
      only prints the plan (replaces `--dry-run`, `:93-104`).
- [x] 3.3 Per mapping:
      - source present, target absent → `mkdir(parents=True)` on the target's
        parent, then `os.rename`;
      - both present → raise (as `:55-61`);
      - target present, source absent → report "already done";
      - both absent → report "absent" explicitly (replaces the silent skip at
        `:63-66`).
      An `OSError` with `errno.EXDEV` (cross-device) raises. The script never
      falls back to `shutil.move`/copy.
- [x] 3.4 slim_uv split, per session: `spatial_slim_uv/<sid>/slim_uv_config.yaml`
      → `1_manual_settings/20_configure_slim_uv/<sid>/`; every other file
      → `2_spatial/20_precompute_slim_uv/<sid>/`. When
      `spatial_slim_uv/` is empty afterwards, remove it; if anything is left,
      raise.
- [x] 3.5 `cross_render_sessions` nested folders: after the folder moves to
      `4_cross/10_render_sessions/`, rename `cross_map_feature_grid/` → `grid/`
      and `cross_extract_grid_metrics/` → `grid_metrics/` inside it. Remove the
      in-folder `spatial_set_camera` link. If it is a real directory (the copy
      fallback), delete it only after every file in it is byte-identical to the
      canonical camera folder; otherwise raise. Log each removal.
- [x] 3.6 Viewer moves: every `touch_compute_series/**/*_explorer_cache.npz` →
      `9_viewer/explore_precompute_caches/`. On a name collision, raise.
      `4_analysed/rf_explorer_settings.json` → `9_viewer/`.
- [x] 3.7 Sentinels: follow resolved decision 3 (keep by default; delete only
      if Phase 1 task 1.5 found stored absolute paths).
- [x] 3.8 Before any move, check that every folder directly under `4_analysed/`
      is either a known flat name or a group name. Anything unknown raises and
      stops the run, so a folder is never silently left behind.
- [x] 3.9 With `--apply`, write `4_analysed/_migration_log_<timestamp>.json`:
      one record `{src, dst, kind, mtime_before, mtime_after}` per move or
      removal, and every "already done" or "absent" mapping.
- [x] 3.10 Add `tests/test_migrate_output_dirs.py` (see Testing Plan).
- [x] 3.11 Hand-over command for the user. The implementer never runs it on the
      database:
      ```
      conda run -n social-touch-analysis python scripts/migrate_output_dirs.py --database-path <DB_ROOT>
      # read the printed plan, snapshot/OneDrive-version 4_analysed, then:
      conda run -n social-touch-analysis python scripts/migrate_output_dirs.py --database-path <DB_ROOT> --apply
      ```
      `<DB_ROOT>` is the folder that contains `4_analysed/` (since Phase 5 the
      run first renames it to `4_analysis/`). The printed plan shows, relative
      to `<DB_ROOT>`, the root rename `4_analysed -> 4_analysis` first, then the
      old flat names on the left and short-name nested paths on the right, for
      example `4_analysis/spatial_set_camera -> 4_analysis/1_manual_settings/10_set_camera`.

      **Hand-over (host `<host>`, run from the repo root; the implementer did
      not run these; updated in Phase 5 for the root rename).** `<DB_ROOT>` is
      the `database_path` the pipeline resolves on this host:
      ```
      # 1. dry run: prints every step (root rename first), changes nothing
      conda run -n social-touch-analysis python scripts/migrate_output_dirs.py --database-path "<team folder>_data\semi-controlled"
      # 2. check the plan lists every current folder; snapshot 4_analysed or
      #    confirm OneDrive version history; pause OneDrive sync; then:
      conda run -n social-touch-analysis python scripts/migrate_output_dirs.py --database-path "<team folder>_data\semi-controlled" --apply
      # 3. afterwards <DB_ROOT> holds 4_analysis/ (six groups + log), no 4_analysed/
      ```
      The dry run raises (and moves nothing) when both `4_analysed/` and
      `4_analysis/` exist, on an unrecognised entry under the root, a
      collision, a camera copy that differs from `spatial_set_camera/`, or two
      explorer caches with the same name. A raise during `--apply` leaves
      `_migration_log_<stamp>.json` (inside `4_analysis/` once the root is
      renamed) with `status: failed` and the moves done so far; fix the cause
      and rerun.

**Implementation notes (Phase 3):**
- The old flat names live only in `FLAT_TO_LAYOUT` (and the nested
  `cross_render_sessions` names) in the script; every target is an
  `output_dirs` constant resolved with `analysed_dir`. The sub-run targets
  `grid`/`grid_metrics` are imported from `rf_session_comparison_renderer`
  (`GRID_SUBDIR`, `GRID_METRICS_SUBDIR`) and the slim-UV yaml target from
  `slim_uv_config_io.config_path_for_session`, their owners. An import-time
  check raises if the mapping does not cover every `LAYOUT` path exactly once.
- Plan first, then act: the full list of steps is built and checked before the
  first rename, so every refusal (unknown top-level entry, collision, differing
  camera copy, duplicate cache name, stray file directly in `spatial_slim_uv/`)
  happens with nothing moved. Nested steps are checked against the folder's
  current location (flat or already moved), which makes a resumed run work.
- Beyond the plan: each rename's own `st_mtime_ns` is re-checked after the
  rename (raises if changed), and the mtimes of the directories an entry is
  moved out of or into (and of a folder whose child is removed) are restored.
  Otherwise `touch_compute_series/` (caches moved out) and
  `4_cross/10_render_sessions/` (sub-runs renamed) would look newer than
  before.
- Camera copy check: every file in the copy must exist in the canonical camera
  folder and be byte-identical (`filecmp.cmp(shallow=False)`); an extra file
  counts as different. A symlink is unlinked; a Windows junction raises.
  Symlinks cannot be created on this host without privilege (WinError 1314),
  so the old renderer most likely left a copy; the symlink test skips here.
- Explorer caches: "already done" is reported per cache already in
  `9_viewer/explore_precompute_caches/` with no source left.
- Log: `_migration_log_<YYYYMMDDTHHMMSS_ffffff>Z.json` (microseconds, so two
  runs in one second never collide), rewritten via tmp + `os.replace` after
  every record; header `script`, `analysed_root`, `started_utc`, `status`
  (`in_progress`/`completed`/`failed`), `error`; paths relative to
  `analysed_root`. Removals (`remove_link`, `remove_copy_file`,
  `remove_empty_dir`) are logged with `mtime_after: null`.
- Sentinels: kept (decision 3); they move with their folders.
- Test names differ slightly from the Testing Plan: the decision-3 test is
  `test_sentinels_kept`; the differing-copy case is its own
  `test_differing_camera_copy_raises` (plus `test_camera_copy_with_extra_file_raises`);
  the locked-file / partly-filled edge cases are `test_interrupted_run_resumes`;
  EXDEV is `test_cross_device_rename_raises`.
- Tests: `tests/test_migrate_output_dirs.py`, 21 tests (20 pass, 1 skipped:
  symlink creation not permitted on this host). Full suite 88 failed /
  1057 passed / 3 skipped vs 88 / 1037 / 2 after Phase 2: the 88 are the
  pre-existing failures; nothing imports the script.

**Files Modified:**
- `scripts/migrate_output_dirs.py` — rewritten
- `tests/test_migrate_output_dirs.py` — new

**Dependencies:** Phase 1 (nested constants; settles the
`cross_render_sessions` sub-run names and the 9_viewer targets)

### Phase 4: Docs and verification greps
**Started:** 2026-09-25
**Completed:** 2026-09-25

**Goal:** Docs describe the new layout, and the greps prove that no old path
construction is left.

- [x] 4.1 Update the docs listed in the Documentation Plan.
- [x] 4.2 Run the three verification greps (below) over `src/`, `scripts/`,
      `sandbox/`, `tests/`, `configs/` (and `docs/` for grep 2b). Each must
      return zero hits apart from the stated allowed file. This goes past the
      parent repo's `rf-output-dir-alignment.md` check, which only grepped
      constants and missed `parent.parent / 'legacy'` literals and yaml
      comments.

      Old flat names (`spatial_build_response_fields`, …) are still valid DAG
      node names, so grep 2 does not look for the bare names. It targets *path
      usage* only: a join with an old-name literal, and old names written as
      path text after `4_analysed/`. That the constant values themselves no
      longer contain full node names is checked by the unit test
      `test_no_full_node_name_in_paths`, not by grep.
      ```
      # 1 sibling-relative joins
      rg -n "\.parent(\.parent)?\s*/\s*([A-Z_]{3,}|['\"][a-z_0-9]+['\"])" src scripts sandbox
      # OLD = touch_prepare_sessions|touch_compute_series|touch_summarize_blocks|spatial_[a-z_]+|stimulus_[a-z_]+|cross_[a-z_]+|rf_camera_settings|touch_features|forearm_slim_uv
      # 2a path joins with an old-name literal (pathlib "/" or join/joinpath argument)
      rg -n "(/\s*|join(path)?\([^)]*)['\"](OLD)['\"]" src scripts sandbox tests --glob '!scripts/migrate_output_dirs.py'
      # 2b old names written as path text (comments, docstrings, f-strings, yaml "# Output:", docs)
      rg -n "4_analysed[/\\\\](OLD)" src scripts sandbox tests configs docs --glob '!scripts/migrate_output_dirs.py' --glob '!docs/development/plans/**'
      # 3 root literal (allowed only in output_dirs.py)
      rg -n "['\"]4_analysed['\"]" src scripts sandbox tests --glob '!src/analysis/pipeline/output_dirs.py'
      ```
      (`OLD` is substituted literally into 2a and 2b.) Any remaining 2a hit
      must be checked by hand and shown not to be a path (for example a node
      name passed to `dict.get(...)` inside a `join(...)` call); list such hits
      in the phase commit message.
- [x] 4.3 Run the full test suite.

**Implementation notes (Phase 4):**
- 4.1: `docs/claude/architecture.md` gained an "Output layout" section (groups,
  numbering, short-name rule, "only `output_dirs.py` knows the layout",
  migration script, links to the parent-repo knowledge-base notes). The two
  rf-boundary docs (active plan, 3 paths; brainstorm, 2 paths) now say
  `4_analysed/2_spatial/50_extract_boundaries/`.
  `docs/spatial_extract_boundaries/README.md` now states where the NPZ lands.
  `docs/receptive_field_workflow/README.md` and
  `docs/spatial_extract_boundaries/hessian_explainer.html` held no folder paths
  (only node names, which are unchanged), so they were left as they are.
  Plans under `docs/development/plans/completed/` are records and were not
  edited (4 grep 2b hits there).
- Test fixtures that modelled the real layout with `'4_analysed'` literals now
  use `analysed_dir`: `tests/test_depth_weight_alpha_config.py` and
  `tests/test_rf_depth_weighting_parity.py` (prepared CSVs under
  `TOUCH_PREPARE_SESSIONS`, stage output under `SPATIAL_MAP_SINGLE_TOUCH`),
  `tests/test_touch_playback_vertex_source.py` (series CSV under
  `TOUCH_COMPUTE_SERIES`).
- 4.2, commands as run (Git Bash; `rg` = ripgrep). `sandbox` is dropped from
  the paths: there is no top-level `sandbox/`, the sandboxes live in
  `scripts/sandbox/`, already covered by `scripts`. In 2b, `[/\\]` is written
  `[/\x5c]` because the Windows argument passing turned `\\` into a lone `\`
  (regex parse error); the match is the same.
  ```
  # 1  -> 0 hits
  rg -n '\.parent(\.parent)?\s*/\s*([A-Z_]{3,}|['"][a-z_0-9]+['"])' src scripts | rg -v 'Path\(__file__\)'
  # 2a -> 0 hits
  rg -n '(/\s*|join(path)?\([^)]*)['"](OLD)['"]' src scripts tests --glob '!scripts/migrate_output_dirs.py' --glob '!tests/test_migrate_output_dirs.py' | rg -v 'REPO_ROOT / "docs" / "spatial_extract_boundaries"'
  # 2b -> 0 hits
  rg -n '4_analysed[/\x5c](OLD)' src scripts tests configs docs --glob '!scripts/migrate_output_dirs.py' --glob '!docs/development/plans/completed/**'
  # 3  -> 0 hits
  rg -n '['"]4_analysed['"]' src scripts tests --glob '!src/analysis/pipeline/output_dirs.py' --glob '!tests/test_migrate_output_dirs.py'
  ```
  (shell quoting of `['"]` shown simplified; `OLD` substituted literally.)
  Exclusions and why:
  - grep 1, `Path(__file__)` lines (5 hits, all in `scripts/`): four
    `_SRC = Path(__file__).resolve().parent.parent / "src"` sys.path setups
    and `sandbox_gradient_ridge_boundary.py:2170` (scratch folder next to the
    script). They start from the source file, not from an output folder.
    `src/` alone gives 0 hits with no filter.
  - grep 2a, `REPO_ROOT / "docs" / "spatial_extract_boundaries"`
    (`generate_boundary_workflow_pptx.py:31`,
    `generate_boundary_workflow_figures.py:78`): the repo's docs folder, which
    happens to carry the node name; not a `4_analysed` path.
  - grep 2a and 3, `tests/test_migrate_output_dirs.py` (21 and 20 hits): it
    builds the old flat tree that the migration consumes, which can only be
    written with the old names (`analysed_dir` rejects them), and it pins the
    root literal independently of the constant it checks. It is the test of the
    one file the plan already allows.
  - grep 2b, `docs/development/plans/completed/**` (4 hits in
    `rf-radial-foot-boundary-island-cleaning.md`, `spatial-tune-rf-contours.md`,
    `spatial-configure-stroke-axis.md`): historical records. This plan and the
    other active plan give 0 hits, so the plan's broader
    `docs/development/plans/**` exclusion was narrowed.
- 4.3, failing-set check: a temporary worktree at `1c737b9~1` (`cafc84f`, the
  commit before Phase 1) and the current tree were each run with
  `python -m pytest -q -rf -p no:cacheprovider` (`pytest-randomly` is not
  installed, so the order is fixed). Baseline: 96 failed / 1002 passed / 2
  skipped. Now: 88 failed / 1057 passed / 3 skipped. No test fails now that
  passed at baseline. The 8 that failed only at baseline are all in
  `tests/test_depth_weight_alpha_config.py`, which passes 30/30 in isolation on
  both trees (order-dependent at baseline). The 88 remaining failures are the
  same test IDs at baseline: `test_vertex_weights.py` 31,
  `test_rf_depth_weighting_parity.py` 24 (identical 24 in isolation on both
  trees), `test_rf_tap_stroke_comparison.py` 21, `test_rf_grid_cell_metrics.py`
  11, `test_rf_boundary_verification.py` 1. No collection errors.

**Files Modified:**
- `docs/claude/architecture.md` — output layout section
- `docs/spatial_extract_boundaries/README.md` — NPZ location
- `docs/development/plans/active/rf-boundary-plugin-architecture.md`,
  `docs/development/brainstorms/rf-boundary-plugin-architecture.md` — boundary paths
- `tests/test_depth_weight_alpha_config.py`, `tests/test_rf_depth_weighting_parity.py`,
  `tests/test_touch_playback_vertex_source.py` — `analysed_dir` in fixtures

**Dependencies:** Phases 1–3

### Phase 5: Fail loud and rename root to 4_analysis
**Started:** 2026-09-25
**Completed:** 2026-09-25

**Goal:** The last silent fallbacks for a missing camera settings file or
touch-feature folder raise, naming the missing path and the task that needs
it; and the analysis root is renamed from `4_analysed/` to `4_analysis/`, with
the migration script moving the real tree in the same one-shot run.

- [x] 5.1 Camera settings file as a required freshness input:
      `rf_simple_pipeline.run_simple_rf_mapping` and
      `rf_population_grid_metrics_pipeline.run_population_rf_grid_metrics`
      drop `extra_inputs = [...] if camera_json.exists() else []`; a missing
      `rf_camera_settings.json` raises `FileNotFoundError` (path + task).
- [x] 5.2 `forearm_slim_uv.precompute_forearm_slim_uv`: remove the camera
      read's `except Exception: cam_settings = None` (and the `.get(session_id)`
      that silently gave `None`). Checked what the camera is for; see notes.
- [x] 5.3 `cross_render_sessions` flow (and the identical code in
      `cross_map_feature_grid`): the `STIMULUS_EXTRACT_FEATURES` folder is
      required; `touch_features_dir if exists else None` → raise.
- [x] 5.4 `touch_population_data.load_population_data`: a given
      `touch_features_dir` that is not a folder raises (was skipped by
      `is_dir()`).
- [x] 5.5 Tests on synthetic `tmp_path` fixtures proving each raise.
- [x] 5.6 `output_dirs.ANALYSED_ROOT = "4_analysed"` →
      `ANALYSIS_ROOT = "4_analysis"`; no alias for the old value.
- [x] 5.7 `scripts/migrate_output_dirs.py` renames the root before the inner
      moves (plan fully validated first), keeping every Phase 3 guarantee.
- [x] 5.8 Extend `tests/test_migrate_output_dirs.py` (both roots present,
      rerun after full migration, interrupted after the root rename).
- [x] 5.9 Update every other `4_analysed` reference in code, configs,
      comments, tests and docs (not `docs/development/plans/completed/` or
      `archived/`); re-run the verification greps with the new root.
- [x] 5.10 Check the parent repo (read-only) for code that reads or writes
      `4_analysed`.

**Implementation notes (Phase 5):**
- 5.1: the camera JSON is now always in `should_process_task`'s
  `input_paths`. Both stages already needed the camera to render
  (`load_rf_camera_settings` / `load_rf_camera_rotation`); the old guard only
  let a missing file skip the freshness check. The DAG edges already require
  it (`spatial_map_baseline` ← `spatial_precompute_slim_uv` ←
  `spatial_set_camera`; the grid-metrics nodes likewise via
  `spatial_precompute_slim_uv`), so no configuration legitimately runs these
  stages without the camera.
- 5.2: the camera is used by both the QC figures (step 16, always written)
  and the diagnostic figures (step 17, `save_diagnostics`); the QC figures
  fall back to the computed skin-normal view when `cam_settings is None`.
  Orchestration (`spatial_precompute_slim_uv_flow`) passes
  `camera_settings_dir` only when `save_diagnostics` is on, so in practice the
  camera is read only then. Implemented: `save_diagnostics=True` with
  `camera_settings_dir=None` raises `ValueError`; when `camera_settings_dir`
  is given, `_load_session_camera_settings` reads it strictly, **before** the
  SLIM computation (missing file → `FileNotFoundError`, invalid JSON or no
  entry for the session → `ValueError`); when it is `None` the camera file is
  not read at all (no try/except). Remaining explicit (not silent)
  configuration, reported rather than changed: with diagnostics off, the QC
  figures are drawn in the skin-normal view, not the saved camera view,
  because orchestration passes no camera dir. Making them always use the
  camera would mean passing the camera unconditionally (the DAG edge already
  requires it) — a behaviour change left to the user.
- 5.3: the same fallback also existed in `cross_map_feature_grid_flow`; both
  flows now raise before the session loop. Every grid feature comes from the
  Stage 3 CSVs (`pop_data.feature_names` is empty without them), so there is
  no configuration in which these flows work without the folder.
  `run_population_rf_grid` now reads `item["touch_features_dir"]` (was
  `.get(...)`, which gave `None` for a missing key).
- 5.4: `touch_features_dir=None` stays the explicit "no Stage 3 features"
  choice of the callers that do not use features (`rf_simple_pipeline`,
  `rf_spatial_tuning_pipeline`, `rf_boundary_io`,
  `generate_rf_workflow_doc_figures.py`); the population explorer and the grid
  pipeline always pass the resolved folder. Only "given but missing" changed
  (raise instead of skip), checked at function entry so it also covers the
  cache-hit path. Not changed (out of the requested scope, flagged for
  follow-up): `_merge_stage3_features` still logs and skips an unreadable CSV,
  a CSV without the key columns, and a failed join.
- 5.6: the constant was renamed to `ANALYSIS_ROOT` (used only by
  `output_dirs.analysed_dir`, the migration script and `tests/test_output_dirs.py`).
  The helper keeps its name `analysed_dir` (about 100 call sites; not asked).
- 5.7, migration order: **validate everything, then rename the root, then do
  the inner moves under `4_analysis/`.** `_plan_root` classifies the roots
  (`4_analysed` only → `move_root`; `4_analysis` only → `already_done`; both →
  `RuntimeError`; neither → `FileNotFoundError`; a root that is a symlink or
  junction → `RuntimeError`). All inner steps are planned and checked inside
  the root where the tree is *now* (targets via `_layout_path`, which still
  validates each constant with `analysed_dir`), then rebased to
  `4_analysis/`. Root first because (a) an interruption at any later point
  leaves the tree where the new pipeline code looks, and a rerun resumes
  there; (b) the log, created in the root before the rename, moves with it
  and ends inside `4_analysis/` (`MoveLog.follow_root`); if the root rename
  itself fails the log stays in `4_analysed/` with `status: failed` and zero
  records. The root rename is an ordinary `os.rename` step: EXDEV raises, its
  own `st_mtime_ns` is checked, and the database folder's mtime is restored.
  Log format change: `src`/`dst` are now relative to `database_path` (so the
  root record reads `4_analysed -> 4_analysis`); header keys are
  `database_path` and `analysis_root` (was `analysed_root`); new kind
  `move_root`. The literal `4_analysed` lives only in `LEGACY_ROOT` and the
  script's docstring/help; the tests use `mig.LEGACY_ROOT`.
- 5.8: `tests/test_migrate_output_dirs.py` 26 tests (25 pass, 1 skipped:
  symlink creation not permitted on this host). New:
  `test_legacy_root_differs_from_analysis_root`,
  `test_rerun_after_full_migration_is_noop`, `test_both_roots_present_raises`,
  `test_no_root_raises`, `test_interrupted_after_root_rename_resumes`; the
  existing tests now start from `4_analysed/` and check the result in
  `4_analysis/` (`test_collision_raises` plants the colliding grouped folder
  inside the legacy root, since a `4_analysis/` next to it now trips the
  both-roots check first; `test_mtime_preserved` also checks the database
  folder's mtime).
- 5.5: `tests/test_required_inputs_fail_loud.py`, 10 tests, all pass: the two
  camera freshness inputs, five SLIM UV camera cases (diagnostics without dir,
  missing file, invalid JSON, no session entry, no camera requested → not
  read), both cross flows (called via Prefect's `.fn`), and
  `load_population_data`.
- 5.9, blanket `4_analysed` → `4_analysis` in: both DAG yamls, the task
  registry, `docs/claude/architecture.md` (plus a sentence on the root
  rename), `docs/spatial_extract_boundaries/README.md`, the rf-boundary active
  plan and brainstorm, `scripts/analysis_workflow_processing.py`, three
  `scripts/diagnose_*.py` docstrings, `output_dirs.py`, seven
  `src/**` docstrings/comments, `tests/test_output_dirs.py`. In this plan only
  text describing the target was changed; the Problem Statement and the
  Phase 1–4 records keep the old name (they describe what was done then), as
  do the pre-`--apply` snapshot instructions (the snapshot is of the old root).
  Verification greps re-run with the new root (Git Bash, same exclusions as
  Phase 4; `OLD` as in Phase 4):
  ```
  # 1  -> 0 hits
  rg -n '\.parent(\.parent)?\s*/\s*([A-Z_]{3,}|['"][a-z_0-9]+['"])' src scripts | rg -v 'Path\(__file__\)'
  # 2a -> 0 hits
  rg -n '(/\s*|join(path)?\([^)]*)['"](OLD)['"]' src scripts tests --glob '!scripts/migrate_output_dirs.py' --glob '!tests/test_migrate_output_dirs.py' | rg -v 'REPO_ROOT / "docs" / "spatial_extract_boundaries"'
  # 2b -> 0 hits (new root) and 0 hits (old root)
  rg -n '4_analysis[/\x5c](OLD)' src scripts tests configs docs --glob '!scripts/migrate_output_dirs.py' --glob '!docs/development/plans/completed/**'
  rg -n '4_analysed[/\x5c](OLD)' src scripts tests configs docs --glob '!scripts/migrate_output_dirs.py' --glob '!docs/development/plans/completed/**'
  # 3  -> 1 hit: tests/test_migrate_output_dirs.py (pins ANALYSIS_ROOT == "4_analysis"; same allowance as Phase 4)
  rg -n '['"]4_analysis['"]' src scripts tests --glob '!src/analysis/pipeline/output_dirs.py'
  # 3b -> hits only in scripts/migrate_output_dirs.py (LEGACY_ROOT, docstring, help)
  rg -n 4_analysed src scripts tests configs
  ```
  `docs/` outside `plans/completed/` still mentions `4_analysed` only in
  this plan (49 mentions: historical text and the Phase 5 records).
- 5.10, parent repo `<parent repo>`
  (branch `feature/contact-interpolation`, read-only): **no code or config
  reads or writes `4_analysed`** (0 hits outside `*.md`; no `output_dirs`
  or `ANALYSED_ROOT` reference). Hits are documentation only: 59 `*.md` files,
  most under `docs/development/plans/completed/`, plus
  `docs/architecture/analysis-pipeline-outcomes.md`,
  `docs/development/knowledge-base/{note-rf-camera-settings-connections,note-spatial-alignment-pipeline,investigation-hotspot-images-not-produced}.md`,
  `docs/development/handover-touch-population-stage3.md`,
  `docs/implementation-report-since-2026-05-28.md`, and three plans
  (`pending/rf-output-dir-alignment.md`, `active/contact-interpolation-import.md`,
  `ideas/contact-point-heatmap-export.md`). The parent repo does not break
  after the rename; its docs describe the old path.
- Full suite: 88 failed / 1072 passed / 3 skipped (was 88 / 1057 / 3). The 88
  failing IDs are identical to a run of HEAD `0ccbbaf` in a temporary
  worktree (`diff` of the sorted `FAILED` lines is empty); the +15 are the new
  tests.
- CuPy-before-`preprocessing` rule: none of the touched scripts imports
  `preprocessing` or CuPy; nothing to order.

**Files Modified:**
- `src/analysis/receptive_field_mapping/pipelines/rf_simple_pipeline.py`,
  `rf_population_grid_metrics_pipeline.py` — camera freshness input required
- `src/analysis/receptive_field_mapping/surface/forearm_slim_uv.py` — strict,
  up-front camera read; diagnostics require the camera dir
- `scripts/analysis_workflow_processing.py` — features folder required (two
  flows); root name in docstrings
- `src/analysis/receptive_field_mapping/data/touch_population_data.py`,
  `pipelines/rf_population_grid_pipeline.py` — missing features folder raises
- `src/analysis/pipeline/output_dirs.py` — `ANALYSIS_ROOT = "4_analysis"`
- `scripts/migrate_output_dirs.py` — root rename step, log format
- `tests/test_required_inputs_fail_loud.py` — new
- `tests/test_migrate_output_dirs.py`, `tests/test_output_dirs.py` — root rename
- configs, docs and docstrings listed in note 5.9

**Dependencies:** Phases 1–4

---

## Testing Plan

### Unit Tests
- [x] `tests/test_output_dirs.py::test_constants_unique`: no two constants share a value.
- [x] `test_constant_shape`: every non-viewer value matches `^[0-4]_[a-z_]+/\d{2}_[a-z_]+$`
      and equals `f"{group}/{order:02d}_{name}"` from its `LAYOUT` row
      (`9_viewer/...` entries are checked against their own `LAYOUT` rows).
- [x] `test_short_name_matches_node`: for every non-viewer row, `name` equals
      one of its `nodes` with the domain prefix (`touch_`, `spatial_`,
      `stimulus_`, `cross_`) stripped. The only allowed exception is
      `4_cross/10_cluster_rf` (nodes `cross_extract_cluster_rf`,
      `cross_compute_cluster_metrics`, `cross_render_cluster_rf`). Example:
      `("2_spatial", 40, "build_response_fields", ("spatial_build_response_fields",))` passes.
- [x] `test_group_matches_domain`: each row's first node's domain prefix is
      allowed for its group (`touch_` → `0_foundation`; `spatial_` →
      `1_manual_settings` or `2_spatial`; `stimulus_` → `3_stimulus`; `cross_`
      → `4_cross`). The only allowed exception is `4_cross/10_tuning_rf_metrics`
      (node `spatial_tuning_rf_metrics`).
- [x] `test_nodes_unique`: no node name appears in two `LAYOUT` rows, so node →
      folder lookup gives at most one folder.
- [x] `test_no_full_node_name_in_paths`: no constant value contains any node
      name from `LAYOUT` (for example `spatial_build_response_fields` must not
      occur in any value).
- [x] `test_groups_fixed`: the set of groups equals the six expected groups.
- [x] `test_analysed_dir_joins`: `analysed_dir(Path("X"), SPATIAL_SET_CAMERA) == Path("X/4_analysis/1_manual_settings/10_set_camera")`.
- [x] `test_analysed_dir_rejects_unknown`: `analysed_dir(db, "spatial_slim_uv")` raises `ValueError`.
- [x] `test_forearm_slim_uv_requires_session_id`: an empty id raises (no `"unknown"`).
- [x] `test_explorer_cache_write_failure_raises`: a read-only cache dir → the exception propagates.
- [x] `test_explorer_missing_camera_raises`: missing camera json → raises (no mtime 0).
- [x] `test_response_tuning_requires_metadata_dir`: calling without `metadata_dir` raises `TypeError`/`ValueError`.
- [x] Phase 5, `tests/test_required_inputs_fail_loud.py`: a missing
      `rf_camera_settings.json` raises in `run_simple_rf_mapping` and
      `run_population_rf_grid_metrics` (message names the path and task);
      `precompute_forearm_slim_uv` raises for diagnostics without a camera dir,
      a missing camera file, invalid JSON and a missing session entry, and does
      not read the camera when none is given; `cross_map_feature_grid_flow` and
      `cross_render_sessions_flow` raise without the
      `3_stimulus/10_extract_features` folder; `load_population_data` raises
      for a given but missing features folder.
- [x] Phase 5, `tests/test_output_dirs.py::test_analysed_dir_joins`: the root is `4_analysis`.

### Integration Tests
All on a synthetic `tmp_path` tree built as in
`tests/test_depth_weight_alpha_config.py:374-394`
(`tmp_path/3_merged/<sid>` + `tmp_path/4_analysed/<flat dirs>`).
- [x] `tests/test_migrate_output_dirs.py::test_dry_run_changes_nothing`: the tree hash and all mtimes are identical before and after a run without `--apply`.
- [x] `test_apply_moves_to_groups`: afterwards `4_analysis` holds exactly the six groups + the log, and for example `spatial_build_response_fields/` is now `2_spatial/40_build_response_fields/`.
- [x] `test_mtime_preserved`: for each moved file, `st_mtime_ns` is unchanged. Example: a file set to `2026-01-01T00:00:00` with `os.utime` still has that mtime.
- [x] `test_collision_raises`: create both `spatial_set_camera/` and `1_manual_settings/10_set_camera/` → `RuntimeError`, and nothing is moved.
- [x] `test_rerun_idempotent`: a second `--apply` makes 0 moves and reports N "already done".
- [x] `test_slim_uv_split`: `spatial_slim_uv/S1/{slim_uv_config.yaml,S1_slim_uv.npz}` → yaml under `1_manual_settings/20_configure_slim_uv/S1/`, npz under `2_spatial/20_precompute_slim_uv/S1/`, and the old folder is gone.
- [x] `test_cross_render_sessions_nested`: under `4_cross/10_render_sessions/`, `grid/` and `grid_metrics/` exist, `session_comparison_heatmaps/` is untouched, and the camera symlink/copy is gone. A differing copy raises.
- [x] `test_viewer_moves`: `touch_compute_series/S1/S1_series_augmented_explorer_cache.npz` and `rf_explorer_settings.json` end up under `9_viewer/`.
- [x] `test_unknown_top_level_dir_raises`: `4_analysed/mystery/` → raises before any move.
- [x] `test_log_written`: the log JSON lists every move with `src`, `dst` and equal mtimes.
- [x] `test_sentinels_follow_decision3`: sentinels are kept (or deleted), as settled in Phase 1 task 1.5.
- [x] Existing node-name tests (`test_dag_plan.py`, `test_rf_boundary_dag_wiring.py`, `test_task_registry.py`) stay green (node names are unchanged).
- [x] Phase 5 root rename (`tests/test_migrate_output_dirs.py`): every test
      starts from `4_analysed/` and checks the result in `4_analysis/`;
      `test_both_roots_present_raises` (dry run and apply, nothing moved),
      `test_no_root_raises`, `test_rerun_after_full_migration_is_noop` (dry run
      and apply report only "already done", data unchanged),
      `test_interrupted_after_root_rename_resumes` (log moved with the root,
      rerun finishes, mtimes kept), `test_cross_device_rename_raises` (the root
      rename itself refused, log left in `4_analysed/`), `test_log_written`
      (first record `move_root 4_analysed -> 4_analysis`).

### Manual Verification
- [ ] The user runs the dry-run command and checks that the printed plan lists every current folder.
- [ ] The user snapshots or OneDrive-versions `4_analysed/`, then runs `--apply`.
- [ ] `ls 4_analysis` shows the six groups + log. `ls 4_analysis/2_spatial` is in stage order.
- [ ] The user launches the AnalysisRunnerGUI (`scripts/launch_analysis_runner_gui.py`) and runs the processing DAG. Every previously completed task is reported as skipped (or, if decision 3 switched to delete, reruns as expected).
- [ ] The user opens the viewers: the RF feature-space explorer loads its cache from `9_viewer/` and the camera from `1_manual_settings/10_set_camera/`; the gallery and cluster GUI launch without errors.

### Edge Cases
- [x] A session has `slim_uv_config.yaml` but no npz (precompute never run) → only the yaml moves, and nothing raises.
- [x] A group folder already exists but is partly filled (an earlier run was interrupted) → remaining moves are done, and completed ones are reported as "already done".
- [x] A file is locked by OneDrive sync → `os.rename` raises `PermissionError`, the script stops, and the log for moves done so far is still written (write the log incrementally or in `finally`).
- [x] `4_analysed` sits on another volume than a temp dir → not relevant, because every rename stays inside `4_analysed`. A real cross-device error raises `EXDEV`.
- [x] Two sessions produce the same explorer cache filename → raises.
- [x] A disabled DAG node's folder is absent → reported as "absent", not an error.

---

## Documentation Plan

- [x] `docs/claude/architecture.md:24` — replace the flat folder description with the group layout and the rules "only `output_dirs.py` knows the layout; stages get resolved dirs" and "folder names are node names minus the domain prefix; look up a node's folder in `LAYOUT`".
- [x] `docs/spatial_extract_boundaries/README.md` and `docs/spatial_extract_boundaries/hessian_explainer.html` — update paths.
- [x] `docs/receptive_field_workflow/README.md` — update paths (none were stale; node names only).
- [x] `docs/development/plans/active/rf-boundary-plugin-architecture.md` — update folder references.
- [x] `configs/analysis_task_registry.yaml` descriptions and the DAG yaml `# Output:` comments (Phase 2).
- [x] Module docstring of `output_dirs.py` — explain the groups, numbering (gaps of 10, shared numbers for parallel steps), the short-name rule and its exceptions, and the manual/viewer split.
- [x] Docstring of `scripts/migrate_output_dirs.py` — hand-over commands and log format.
- [x] No CLAUDE.md change beyond the `architecture.md` link target.

---

## Rollback Plan

1. **Code:** each phase is its own commit. Revert in reverse order
   (Phase 4 → 1). If the migration has not been applied, reverting the code
   alone is enough.
2. **Data:** there is no `--reverse` flag, by design (05 §4/§6: no general
   migration framework for a one-shot move). The move log lists every
   `src → dst`, so a reverse move is a one-off manual script over the log. It
   must run *before* the code is reverted, because the reverted code reads the
   flat layout.
3. **Safety net before `--apply`:** the user snapshots `4_analysed/` or confirms
   OneDrive version history is on for it. A restore then brings the flat tree
   back directly.
4. **If sentinels were deleted (decision 3 switched to delete):** a rollback
   also needs a recompute, or the snapshot restore.

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| The database is on a OneDrive-synced drive: rename triggers re-sync, or a file is locked mid-run | Med | Med | Every failure raises and stops; the script can be rerun (target present + source absent = done); the log is written incrementally; ask the user to pause sync during `--apply` |
| Mass recompute because an output does not land at its new path or an mtime changes | Med | High | `os.rename` only (keeps mtime); raise on `EXDEV` instead of copying; mtime test; unknown top-level dir raises; decision 3 confirmed from evidence (task 1.5); manual check that the first DAG run skips |
| A sibling lookup is missed, so a stage reads a non-existent path after nesting | Med | High | Verification grep 1 (covers `.parent` and `.parent.parent` with constants *and* literals); stages take required dir args, so a missed one fails at call time |
| Viewers read stale paths (3 already broken today) | High (today) | Med | Phase 1 task 1.9 fixes all 3; explicit args from `analysis_workflow_viewers.py`; Phase 2 task 2.2 traces viewer nodes |
| Short folder names hide which node writes a folder (grep for a node name no longer finds its folder) | Med | Low | `LAYOUT` records `nodes` per row; `test_short_name_matches_node`, `test_group_matches_domain` and `test_nodes_unique` pin the mapping; exceptions are listed in the plan and the module docstring |
| Grep 2 confuses node names with paths, so a stale path is missed or a node name is "fixed" by mistake | Med | Med | Grep 2 targets path usage only (joins, `4_analysed/<old>` text); constant values checked by `test_no_full_node_name_in_paths`; remaining hits reviewed by hand and listed in the commit message |
| Timestamps change on a cross-device move | Low | High | Detect `errno.EXDEV` and raise; never fall back to `shutil.move`/copy |
| Manual settings lost or overwritten | Low | High | Collision raises; `1_manual_settings/` is kept out of cleanup; user snapshot before `--apply` |
| Pre-existing collection errors (missing `data` subpackage) hide new failures | Med | Med | Record the baseline failing set before Phase 1; compare after each phase |

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|-------|-----------------|--------------|
| Phase 1: Layout contract and explicit path passing | 2.5–3.5 days (layout table + tests, about 25 files, 7 sibling lookups, 3 stale reads, slim_uv split) | None |
| Phase 2: DAG hygiene | 0.5–1 day | Phase 1 |
| Phase 3: Migration script + tests | 1 day | Phase 1 |
| Phase 4: Docs + verification greps | 0.5 day | Phases 1–3 |
| Phase 5: Fail loud + rename root to `4_analysis` | 0.5 day | Phases 1–4 |

---

## References

- `src/analysis/pipeline/output_dirs.py:3-38` (constants), `:41-66` (`RENAME_MAPPING`)
- `scripts/migrate_output_dirs.py` (current version: `:25-34`, `:55-61`, `:63-66`, `:72-74`, `:93-104`)
- `configs/analyse_workflow_processing_dag.yaml`, `configs/analyse_workflow_viewers_dag.yaml`, `configs/analysis_task_registry.yaml`
- Prior art: `<parent repo>\docs\development\plans\pending\rf-output-dir-alignment.md`
- Parent-repo knowledge base (linked, not copied), `<parent repo>\docs\development\knowledge-base\`:
  - `note-rf-camera-settings-connections.md` — the camera json is the single source of truth, and `load_rf_camera_rotation` raises when it is missing. Its mtime feeds `should_process_task` input_paths, `rf_visualization_summary.json` `camera_settings_mtime`, and the explorer npz cache freshness.
  - `note-artifact-serialization-formats.md` §5 — `should_process_task` idempotency and `clean_task_outputs`.
  - `note-kinect-depth-access-single-path.md` §5-6 — the single-access-path pattern and its grep audit.
- Pipeline-engineering guides `<claude config folder>`: 02 §2, §4, §5, §7, §8, §10, §11; 05 §2, §3, §4, §6.
- Repo rules: `CLAUDE.md` (fail-fast, authorship), `docs/claude/fail-fast-pipeline.md`, `docs/claude/yaml-handling.md` (ruamel.yaml for any yaml edits).
- Related plan: `docs/development/plans/active/rf-boundary-plugin-architecture.md`

## Modified Files

<!-- auto-generated by /plan-implement — do not edit manually -->
- configs/analyse_workflow_dag.yaml
- configs/analyse_workflow_processing_dag.yaml
- configs/analyse_workflow_viewers_dag.yaml
- configs/analysis_task_registry.yaml
- docs/claude/architecture.md
- docs/development/brainstorms/rf-boundary-plugin-architecture.md
- docs/development/plans/active/analysed-layout-branches.md
- docs/development/plans/active/rf-boundary-plugin-architecture.md
- docs/spatial_extract_boundaries/README.md
- scripts/analysis_workflow_processing.py
- scripts/analysis_workflow_viewers.py
- scripts/diagnose_depth_weight_delta_vs_distance.py
- scripts/diagnose_depth_weight_variation.py
- scripts/diagnose_stroke_direction.py
- scripts/diagnose_vertex_reassignment.py
- scripts/generate_boundary_workflow_figures.py
- scripts/generate_rf_boundary_detail.py
- scripts/generate_rf_single_touch_detail.py
- scripts/generate_rf_workflow_doc_figures.py
- scripts/inspect_touch_feature_ranges.py
- scripts/migrate_output_dirs.py
- scripts/sandbox/contour_explorer/app.py
- scripts/sandbox/single_peak_contour/app.py
- scripts/sandbox_gradient_ridge_boundary.py
- scripts/scan_edge_rfs.py
- src/analysis/pipeline/output_dirs.py
- src/analysis/receptive_field_mapping/data/rf_boundary_io.py
- src/analysis/receptive_field_mapping/data/rf_contour_params_io.py
- src/analysis/receptive_field_mapping/data/rf_explorer_data.py
- src/analysis/receptive_field_mapping/data/rf_gallery_data.py
- src/analysis/receptive_field_mapping/data/rf_stroke_axis_io.py
- src/analysis/receptive_field_mapping/data/touch_population_data.py
- src/analysis/receptive_field_mapping/gui/rf_contour_tuning_viewer.py
- src/analysis/receptive_field_mapping/gui/rf_stroke_axis_viewer.py
- src/analysis/receptive_field_mapping/pipelines/rf_cluster_gui_launchers.py
- src/analysis/receptive_field_mapping/pipelines/rf_cluster_metrics_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_cluster_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_cluster_visualization_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_population_grid_metrics_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_population_grid_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_population_response_field_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_response_fields_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_response_instruction_tuning_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_response_tuning_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_simple_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_spatial_tuning_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_stimulus_session_comparison_pipeline.py
- src/analysis/receptive_field_mapping/pipelines/rf_touch_feature_radar_pipeline.py
- src/analysis/receptive_field_mapping/rendering/rf_population_grid_metrics_renderer.py
- src/analysis/receptive_field_mapping/rendering/rf_session_comparison_renderer.py
- src/analysis/receptive_field_mapping/surface/forearm_slim_uv.py
- src/analysis/receptive_field_mapping/surface/slim_uv_config_io.py
- src/analysis/touch_analytics/clustering_pipeline.py
- src/analysis/touch_analytics/extraction_pipeline.py
- src/analysis/touch_analytics/gui/preparation_viewer_data.py
- tests/test_analysed_layout_explicit_paths.py
- tests/test_depth_weight_alpha_config.py
- tests/test_forearm_slim_uv.py
- tests/test_migrate_output_dirs.py
- tests/test_output_dirs.py
- tests/test_required_inputs_fail_loud.py
- tests/test_rf_boundary_dag_wiring.py
- tests/test_rf_depth_weighting_parity.py
- tests/test_rf_tap_stroke_comparison.py
- tests/test_touch_playback_vertex_source.py
