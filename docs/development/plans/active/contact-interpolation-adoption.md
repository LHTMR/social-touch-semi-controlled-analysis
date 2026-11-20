# Plan: Adopt the Upstream Contact Interpolation Stage

**Date:** 2026-09-24
**Author:** the repository author
**Status:** In Progress — P1-P6 implemented on the branch
**Base Branch:** `feature/depth-weighted-iff-attribution` (commit `4086411`)
**Branch:** `feature/contact-interpolation-adoption`

---

## Overview

The parent repository now ends postprocessing with a new terminal stage,
`3_merged/<session>/blocks_contact_interpolated/`. Between two consecutive Kinect
frames that both carry contact, it fills every nerve-rate CSV row with the contact
morphed *along the forearm surface*, snapped to real forearm-PLY vertices, with a
blended penetration depth. Everything is delivered in a new long-form parquet, the
**interpolated contact depth field**, keyed by the block CSV's positional `row`.

This repository currently fills the same rows by **holding the last Kinect frame**
(forward-fill of `contact_points` + `frame_index`) and, in two loaders, by
**nearest-vertex snapping** with a 15 mm cut-off. This plan moves the analysis onto
the upstream artefact and retires both.

Worked example — one Kinect frame every ~33 rows, frames 10 and 11 both in contact:

| CSV row | old (forward-fill) | new (interpolated parquet) |
|---|---|---|
| 330 (anchor, frame 10) | vertices of frame 10 | same vertices, `is_measured=True` |
| 331 … 362 | frame 10 held for 32 rows | morph from frame 10 to 11, one step per row, `is_measured=False` |
| 363 (anchor, frame 11) | vertices of frame 11 | same, `is_measured=True` |
| 364 … 396, frame 12 has no contact | frame 11 held for 33 rows | **no entry — no contact** (offset gap, left empty) |

## Upstream input contract (read from the parent repo, branch `feature/contact-interpolation`)

Mirrored from `code/src/postprocessing/contact_interpolation/interpolated_depth_field_io.py`
and `code/src/postprocessing/depth_field_stage_io.py` (code reading only):

* Block parquet `<block>_contact_depth_field_interpolated_pca-xyz.parquet`, schema
  `contact_depth_field_interpolated`, version `"2"` (version 1 is the standalone
  tool's output and must be refused). Columns exactly, in order:
  `row int32, time_nerve float64, x y z float32, signed_depth_mm float64,
  vertex_id int32, is_measured bool`. Sorted by `row`; floats finite; ids ≥ 0.
* Required block metadata: `coordinate_space, reference_ply,
  reference_ply_vertex_count, dedup_epsilon, units, sign_convention,
  pipeline_stage, schema, schema_version, source_schema_version, produced_by,
  source_commit, merged_csv, contact_mode, gap_counts` (+ `param_*`).
  `units=mm`, `sign_convention=negative_is_penetrating`,
  `coordinate_space ∈ {pca_calibrated, rf_centered}`,
  `contact_mode ∈ {single, multi, none}`, `gap_counts` a JSON map of ints.
* Session parquet `<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet`,
  schema `contact_depth_field_interpolated_session` version `"1"`: block columns
  + `source_block_file string, block_order_id string`; required metadata
  `CARRIED_KEYS + schema, schema_version, produced_by, blocks` (`blocks` JSON
  lists every block with its `block_order_id`).
* Name rule: `<block>_merged_data_pca-xyz.csv` →
  `<block>_contact_depth_field_interpolated_pca-xyz.parquet` (marker substitution).
* The reference forearm is `forearm_rf_centered/<session>_forearm.ply`.
* Join: `(block_order_id, row)`, `row` = 0-based positional row of the block CSV,
  i.e. on the aggregated session CSV `groupby("block_order_id", sort=False).cumcount()`.

## Goals

### In Scope

1. **(a) Leak + stage dir.** `contact_points_is_interpolated` (bool) and the new
   positional key never become features. `blocks_stage_dir` points at
   `blocks_contact_interpolated` everywhere; `forearm_ply_path_for_sidecar` maps it.
2. **(b) Join key + reader + playback.** Preparation computes the positional key on
   the raw aggregated CSV before any filtering and keeps `block_order_id` a string.
   A local strict, streaming reader for the block and session parquets. The RF
   playback path (`touch_playback_data.py` → `rf_single_touch_pipeline.py` and the
   playback GUI) reads vertex identity, depth, position and `is_measured` off the
   parquet by `(block_order_id, row)`; no forward-fill.
3. **(c) KDTree retirement.** `touch_population_data.py` and `rf_explorer_data.py`
   take `vertex_id` from the parquet; `coordinate_space` is read from its metadata.
4. Docs: data contract section, stale "cubic" wording, architecture path, notes.

### Out of Scope

* Vendoring upstream code (upstream is unmerged; a local reader mirrors it).
* Re-deriving anything from `contact_points` text for the RF paths.
* The preparation viewer's contact-point display (see Decision D7).
* `rf_cluster_pipeline` (see Decision D10).
* Per-block streaming of the whole RF accumulation (see Risks).

## Decisions

* **D1 — Key column name `block_row`.** The prepared/series CSVs carry the parquet's
  `row` as a column named `block_row` (a bare `row` column in a wide CSV is
  ambiguous). `block_row == parquet.row` exactly; documented in the contract.
* **D2 — Join through the per-block parquet.** The playback/population/explorer
  loaders open the block parquet named from the CSV's own `source_block_file`
  (as the sidecar join did) and join on `row`; the block file's `block-order-NN`
  must equal the row's `block_order_id` string, else raise. Equivalent to the
  session-level `(block_order_id, row)` join and lets row-group statistics on the
  sorted `row` column skip everything outside the touches. The session parquet
  reader exists and is tested but no loader needs it yet.
* **D3 — Row-group statistics are required.** The streaming reader skips row groups
  by their `row` min/max statistics and checks global sortedness from them. A row
  group without statistics raises (the producer's writer always writes them).
* **D4 — Coordinate spaces.** Accepted: the two the upstream contract allows
  (`rf_centered`, `pca_calibrated`), read from metadata, recorded in provenance
  (playback summary JSON, `PopulationData.coordinate_spaces`,
  `ExplorerData.coordinate_spaces`). `kinect_space_1` is no longer accepted in the
  RF paths (upstream refuses it too). A code search of `receptive_field_mapping`
  and the scripts found **no caller that uses the origin as the RF centre**: the
  loaders use vertex indices, SLIM centres come from IFF-weighted centroids, metrics
  measure from centroids. So no caller raises on `pca_calibrated`; the only
  absolute-position values are the `mean_contact_x/y/z` touch features, outside the
  RF package. This is a code-reading result, not checked on data.
* **D5 — Duplicates.** Measured rows keep duplicate `(row, vertex_id)` entries
  verbatim, exactly as commit `a29b4ba` did for sidecar rows: each is one contact
  point, summed downstream by `np.add.at`. Filled rows are unique per
  `(row, vertex_id)` by construction. *Amended 2026-09-24 (D13):* the loaders still
  carry them verbatim, but the single-touch estimator collapses each
  `(row, vertex_id)` to its deepest entry before weighting.
* **D6 — `frame_index` is excluded from feature aggregation** together with
  `block_row` and `contact_points_is_interpolated`. It is a join key that was
  silently aggregated into features before this change; excluding it changes
  existing feature tables (they lose `frame_index_*` columns).
* **D7 — Forward-fills left in place.** `preparation/interpolation.py` fills
  `contact_points` for the preparation viewer and no RF path reads it any more;
  `preparation_viewer_data.py` displays the prepared CSV as-is (a viewer of the
  preparation output, not vertex geometry). Both unchanged.
* **D8 — `TouchEvent.frame_is_measured`** is a new required field, one bool per
  contact point, aligned with `frame_vertex_indices`. No default (fail-fast).
* **D9 — One config block per DAG.** `parameters.contact_depth_field.blocks_stage_dir`
  in each DAG YAML feeds every task that reads contact vertices (nine processing
  nodes, four viewers); the task-level blocks of `spatial_map_single_touch` and
  `explore_touch_playback` were folded into it. Nine copies of one key per YAML
  would be nine chances to disagree. The workflow scripts raise if it is absent.
* **D10 — `rf_cluster_pipeline` left on `contact_points`.** It reads the raw
  aggregated CSV and merges on `(block_order_id, trial_id, single_touch_id)`, which
  in the raw CSV are populated only on Kinect rows (per the comment on
  `GROUP_FFILL_COLUMNS` in `preparation/interpolation.py`), so its per-touch
  forward-fill does not carry geometry into gap rows that survive the key merge.
  Moving it to the interpolated field means first deciding its 1 kHz touch
  membership (e.g. reading the prepared CSV), which changes spike attribution.
  Deferred. Inferred from code comments; not verified on data.
* **D11 — Provenance field name kept.** `DepthFieldProvenance.sidecar_path` (and
  the summary JSON key) now names the interpolated parquet; the name is kept so
  scripts and saved summaries stay comparable.
* **D12 — Cache invalidation.** Playback, population and explorer caches are
  version-bumped (6 / 7 / 2) and are also rejected when a parquet they were built
  from is newer or missing, or was read from another blocks directory.
* **D13 — Single-touch estimator divides by the penetrating-frame count (2026-09-24).**
  Per touch and vertex, `sum(w * IFF)` over the 1 kHz rows on which the vertex has
  `signed_depth_mm < 0`, divided by the number of those rows `n_pen`; grazing entries
  count in neither; duplicate entries of one row collapse to the deepest; the max map
  uses the same rows. Recorded as `rf_estimator` in the `.npz` files and the summary,
  with per-vertex `rf_n_penetrating_frames`; readers refuse files without it. Full
  rationale and consequences: `depth-weighted-iff-attribution.md`, decision D-npen.
  On this branch a "frame" is a CSV row (measured or filled), so `n_pen` counts
  filled rows too.

## Implementation Plan

### P1 — Feature exclusion + stage dir
* Add `contact_points_is_interpolated`, `block_row`, `frame_index` to
  `_EXCLUDE_FROM_AGGREGATION` (used by extraction, statistical, IFF-windowed);
  clustering discovers features from the extracted columns, so it is covered.
* `blocks_stage_dir: blocks_contact_interpolated` in both DAG YAMLs (comments
  updated); scripts' constants and `--blocks-stage-dir` defaults.
* `_BLOCKS_TO_FOREARM_DIR["blocks_contact_interpolated"] = "forearm_rf_centered"`.
* Tests: exclusion, config value, forearm mapping, unknown dir still raises.

### P2 — Interpolated parquet reader
* New `data/contact_depth_field_interpolated_io.py`: constants mirroring upstream,
  path rule, metadata readers (block, session), `iter_block_row_groups`,
  `read_block_rows(path, rows, columns)` (row-group skipping), session equivalents,
  reference-forearm count check.
* Tests on synthetic parquets with several row groups.

### P3 — Preparation carries `block_row`, `block_order_id` as str
* `load_session_csv` reads `block_order_id` as `str`; preparation computes
  `block_row` before interpolation/filtering, with checks (non-null ids, one
  contiguous run per block, one `source_block_file` per block).
* Every RF reader of prepared/series CSVs reads `block_order_id` as `str`.

### P4 — Playback path migration
* `load_playback_data` joins the parquet on `(block_order_id, block_row)`; removes
  `_BlockVertexSource`, the ordered-correspondence join and the forward-fill.
* Cache v6 (flat per-frame layout + `is_measured`), provenance keeps the parquet
  path and declared space. `rf_single_touch_pipeline` summary updated.

### P5 — KDTree retirement + coordinate space
* `load_population_data` / `load_explorer_data` take `depth_blocks_dir` and read
  vertex ids off the parquet; caches bumped; every caller threads the configured
  blocks stage dir (D9). `load_population_rf_data` compares block ids numerically
  (the single-touch npz now carries `'04'`, the population keys `4`).

### P6 — Docs
* `docs/data-contracts/contact-depth-field.md`: interpolated-parquet section, join
  rules, the forward-fill ban now satisfied. "cubic" → "linear" fixes;
  `architecture.md` path; this plan's notes.

## Risks and Mitigations

* **Memory.** The playback data now holds one entry per filled row instead of one
  shared array per held frame (~33× more distinct entries). Whole-hand blocks reach
  100–150 M parquet rows. Only touch rows are read (row-group skipping), but a
  whole-hand session may still exceed RAM. Mitigation deferred: per-block streaming
  accumulation in `rf_single_touch_pipeline`.
* **Scientific change.** Maps change: gaps that were held are now morphed or empty,
  so per-vertex `/N` counts change (fewer held samples at onsets/offsets, filled
  samples inside touches). Expected; rerun everything downstream of preparation.

## Notes for `docs/development/brainstorms/rf-depth-weighted-envelope.md`

That brainstorm is untracked in the main checkout (not on this branch). Text to add:
> With the interpolated contact field, the per-vertex sample count `N` counts
> *filled* rows (`is_measured=False`) as well as measured ones, and no longer
> counts held rows across onset/offset/skip gaps. `/N` envelopes computed before
> the adoption are not comparable with ones computed after it.
