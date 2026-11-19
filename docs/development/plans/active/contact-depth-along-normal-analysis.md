# Plan: Contact depth along the normal in the analysis pipeline

**Date:** 2026-11-04
**Author:** the repository author
**Status:** In Progress
**Base Branch:** `feature/touch-response-curves-firing`
**Branch:** `feature/contact-depth-along-normal`

Repo-relative paths are under `<repo>\`. `<DATA>` is `<data root>/`. `<REVIEW>` is `<figure-review folder>\`. `<INV>` is `<REVIEW>rf_boundary_methods_investigation\`.

---

## Overview

**What:** Carry `contact_depth_along_normal` through this repository beside the old `contact_depth`, rebuild `<DATA>4_analysed`, and fit the touch response curves on new depth in new folders.
**Why:** Old nearest-surface depth stops following the hand above about 5 mm, so curves on depth may be reading a saturated measure.
**How:** Extract the new depth at prepare with the same 1 kHz treatment as the old, write a second column with the rows that depend on a flagged frame emptied, keep flags and counts out of features, test on ST13-01 in a scratch folder, back up, rebuild with the DAG runner, rebuild the curve inputs outside the frozen tables, and report old against new per neuron × contact type.

New depth is overlap between rigid models, not how far the skin was pressed. No text produced by this plan may say otherwise.

## Problem Statement

1. `<DATA>3_merged` was rewritten on 2026-11-04 with new columns. Nothing in this repository reads them, and three of them would become features by accident: `statistical.py:57-61` aggregates every numeric column not on its exclusion list.
2. The curves take depth from a frozen table built outside this repository, so no repository step can move them onto new depth.
3. `4_analysed` predates the rewrite, and file-time checks now read much of it as stale.

Numbers behind the flag decision, from a subagent's recheck and the producer's report, on different denominators:

| Share of contact frames flagged | Touch list or file | Source |
|---|---|---|
| 0.73% (worst 4.60%, ST14-02 × tap) | 6723 valid touches, aggregated file | Subagent recheck, 2026-11-04 |
| 0.92% | 7156-touch list, aggregated file | Subagent recheck, 2026-11-04 |
| 1.45% | Inside a validated touch, `_unified.csv` | Handover |
| 7.64% of 145,223 | All contact frames | Handover |

None of these is on the current 7145 valid touches. Phase 6 computes that figure.

*Added at Stage 1, measured read-only on all 11:* on the current 7145 the share is 901 of 97,770 contact frames, 0.92%, and the worst neuron × contact type is ST13-01 × tap at 258 of 2771, 9.31%, no longer ST14-02 × tap (4.93%). The 0.73% and its 4.60% are reproduced exactly on the 6723 list, where ST13-01 × tap is 66 of 1885, 3.50%: the taps returned by fall speed bring 192 flagged frames in 886 contact frames. A contact frame here is a Kinect row with new depth above 0. File: `<REVIEW>depth_along_normal_one_session_2026-11-04\tables_for_readme\point5_flag_share_all_sessions.csv`.

## Goals

### In Scope
1. Add new depth under its own name through prepare, series and feature extraction.
2. Keep `implausible_geometry`, `implausible_geometry_reasons`, both `_count` columns and `contact_depth_along_normal_1khz` out of features, under one shared definition.
3. Name new depth in catalogues, labels and DAG feature lists; give it its own DAG limit.
3b. Add `contact_depth_along_normal_unflagged`, always produced at prepare, selected only by naming it in a consumer's config (Decision 11).
4. Test on ST13-01 in a scratch folder, with a stop condition.
5. Rename the old `4_analysed` to the backup and rebuild into a fresh `4_analysed`, starting from `1_manual_settings` and ST13-01's copied data; measure the time. `area_curve`, `nested_levels`, `4_cross\10_touch_response_curves*` and `0_foundation\10_summarize_blocks` stay only in the backup (Decision 12, 13:07).
6. Fit new-depth curves in new folders, both with flagged frames kept and excluded.
7. Report old against new per neuron × contact type.

### Out of Scope
- **Pressure and MOS on new depth.** They stay on old depth (Decision 1).
- **Per-vertex maps on new depth.** `signed_depth_mm` and `contact_depth_field_io.py` layouts are untouched; 3_merged sidecars keep the old schema (Decision 4).
- **Stored group IDs** (Decision 5).
- **Curves on ranks.** See Decision 3 below.
- **Tasks with no output on disk today:** `stimulus_cluster_touches`, `stimulus_compare_clusters`, `stimulus_analyse_efficacy`, `spatial_tuning_rf_metrics`, `cross_map_feature_grid`, `cross_extract_grid_metrics`, `cross_render_grid_metrics`, the three `cross_*cluster*` tasks.
- `touch_summarize_blocks`: its folder stays as built, because it was not named in the rebuild scope. `<DATA>4_analysed\0_foundation\10_summarize_blocks` is listed in the report as not rebuilt.
- Label-against-measured figures, the group viewer config, and the depth label comparison. They stay on old depth.
- Changes to `<DATA>3_merged`, `<DATA>2_processed` or the producing repository.

## Decisions Recorded

Taken by the researcher on 2026-11-04. Not reopened by this plan.

1. New depth is added beside old as `contact_depth_along_normal`. `contact_depth` keeps its meaning. Pressure and MOS stay on old depth until he says otherwise; reports state this.
2. Flagged frames are kept. Results are reported both ways. Touches containing at least one flagged frame are counted before anything is excluded.
3. Whole hand stays in millimetres. The depth-area association is reported per neuron × contact type, old and new. Ranks only if it is strong. Depth and area always stay separate dimensions.
   - *Implementation reading (this plan's assumption):* "strong" is |Spearman ρ| ≥ 0.7. **This threshold is a proposal and every table labels it so.** Where it is met, the report lists the neuron × contact type and proposes a rank-based follow-up. No rank curves are built here.
4. Per-vertex RF maps stay on the old field; `signed_depth_mm` is untouched. Reports say curves use new depth while map weighting uses old.
5. Stored group IDs: later.
6. The uncommitted work is committed on the base branch; the new branch starts from that commit. Confirmed: `b50d2aa`, tree clean at 2026-11-04.
7. Depth boxes stay ±0.5 mm for the first run; the report gives how many boxes fall below 10 touches.
   - Since 2026-11-02 the box builder applies no minimum (`docs/development/plans/active/touch-response-curves-state.md` section 4; `fs2_valid_groups.build` filters nothing). So this is a count only; no box is removed.

8. Flagged-excluded runs remove flagged rows from new depth only. Area and velocity keep them, so any difference between the two runs comes from depth alone. A touch is dropped only if all its contact rows are excluded.
9. The maps and the forearm flattening are rebuilt, after the ST13-01 test in Phase 3.
10. The figure label is "Depth along normal (mm)". Figure text states it is overlap between rigid models, not how far the skin was pressed.
11. Added 2026-11-04 during implementation. New column `contact_depth_along_normal_unflagged`, always produced at prepare, per block, in both the `contact_from_1khz` true and false paths. It is selected by naming it in a consumer's config, like old versus new depth; there is no on/off setting and no new `preparation` key.
   - `contact_depth_along_normal` keeps every value, flagged or not, and stays the depth used by default. The new column changes nothing unless a config names it. `contact_depth`, area, velocity, pressure and MOS are untouched.
   - The column equals new depth except on rows excluded with flagged frames (Definitions), which are empty whether their value is zero or not, so flagged no-contact frames also leave the mean. This refines Decision 8: rows go from depth only, and a flagged no-contact 0 goes with them. Rows that have no number stay empty, and rows never bridge two blocks.
   - A missing `implausible_geometry` raises. A flag other than 0, 1 or empty raises. A touch with every row excluded gets an empty `_mean`, never 0.
   - It produces `contact_depth_along_normal_unflagged_<agg>` in every family, so it stays out of the non-feature set. Its figure label is "Depth along normal, flagged ignored (mm)". No default radar, comparison or tuning group names it.
12. Added 2026-11-04 by the researcher. Staged rollout, each stage gated on his review:
   - **Stage 1:** ST13-01 full single-session pass in the scratch folder (Phase 3, tasks 3.1 to 3.15), then STOP for his review.
   - **Stage 2:** two more neurons in parallel in scratch (proposed: ST14-02 and ST18-01; he may swap), only after he agrees Stage 1 looks good; then stop again.
   - **Stage 3:** Phase 4 backup and rebuild for all sessions, only after checking with him.
   - An `auto` run no longer reaches the PR automatically: it stops at each gate.
   - *Stage 1 reviewed, 2026-11-04 13:00.* the researcher: "looks good to me, process the other neurons". Read by the orchestrator as all 11 sessions now, with no pause at two neurons: Stage 2 is folded into Stage 3. Backup and rebuild of `4_analysed` are authorised for Phase 4 only.
   - *2026-11-04 13:02.* the researcher, relayed by the orchestrator: do not rebuild ST13-01; copy its data from the scratch pass and rebuild only the other 10. See Phase 4, "What can be copied".
   - *2026-11-04 13:07.* the researcher: "make sure to start from a fresh 04_analysis folder". Read by the orchestrator as `4_analysed`: the rebuild writes into an empty folder, the old tree becomes the backup by a same-volume rename, nothing is deleted.
   - *2026-11-04 13:24.* the researcher: "1: yes, 2: sync pause, 3: ok, 4: ok", relayed by the orchestrator. (1) The 32 forearm sidecars in `3_merged` may be rewritten, those only: `_vertices.npy` and `_colors.npy` on all 11, `_mesh_bpa.obj` on all but ST18-01. Hashed before and after; any differing byte or any other changed file in `3_merged` stops the run. File times may move. (2) Rename as planned; the researcher handles the OneDrive pause, which cannot be verified here, and OneDrive settings are not touched. Locks are checked just before the rename; a failed rename stops, with no retry. (3) `tests/test_firing_results_unchanged.py` may be edited, overriding the plan's prohibition for this file only: it points at the backup, a missing folder raises, expected values and pinned SHAs stay. (4) ST13-01 is rebuilt with the other 10, all 11 in one run, with no copying from the scratch pass. This replaces the 13:02 instruction. The fresh folder holds only `1_manual_settings` at the start.
   - *Orchestrator's decisions, 2026-11-04:* depth boxes stay ±0.5 mm (Decision 7) and the ±1.25 mm idea is not run. `area_curve` and `nested_levels` have no builder on this branch and their inputs are expected unchanged; under the fresh folder they stay only in the backup.

The PC is free for the rebuild. CPU rule: total workers ≤ 12 of 16 cores, at Idle priority.

**Storage (measured 2026-11-04).** F: is NTFS with 328 GB free. G: (`KinectBckup`, USB, exFAT) has 362 GB free and holds other backups, and Windows reports the volume as dirty, so its last unmount was unclean; the repair needs the researcher's admin rights and is his to run.
- Nothing is written to G: while `fsutil dirty query G:` reports dirty. The researcher offered G: for temporary copies, but writing to an unrepaired volume could damage what is already there.
- The `4_analysed` backup stays on F: in every case. It is the only copy of the old results, 20 GB fits, and NTFS keeps exact file times.
- Phase 3 scratch uses `<temp folder>` if G: is clean when Phase 3 starts, otherwise the `<REVIEW>` folder named in Phase 3. Exact file times don't matter for scratch. The folder and any other temporary copy are listed in the Phase 6 report as safe to delete.

## Success Criteria

- [ ] No column named `implausible_geometry*`, `*_no_value_count*`, `*_incomplete_count*` or `*_1khz*` appears in any file under `<DATA>4_analysed\3_stimulus\10_extract_features\`.
- [ ] `contact_depth_along_normal_<agg>` and `contact_depth_along_normal_unflagged_<agg>` appear in every aggregation family.
- [ ] ST13-01: every old feature value equals existing `4_analysed`, or each difference has a traced cause written down. Writing nothing under `4_analysed` is shown by a before-and-after file list.
- [ ] Backup verified: the renamed tree has the same file count and total bytes as `4_analysed` had before the rename; free space checked first.
- [ ] Rebuild exit code 0, 11 sessions, wall-clock time recorded.
- [ ] Old-named feature columns, single-touch maps, response fields, SLIM UV and boundaries are compared with the backup per file; every difference is listed.
- [ ] `1_manual_settings` in the fresh folder is byte- and time-identical to the backup's. The backup's `1_manual_settings`, `area_curve`, `nested_levels` and `4_cross\10_touch_response_curves*` are unchanged in the backup. `<DATA>3_merged\` and every frozen table named by the 13 pinned lines are byte-identical before and after. In `3_merged` only the 32 forearm sidecars may be rewritten, with identical bytes and new file times (Decision 12, 13:24); no other file there changes in any way.
- [ ] `git diff` shows no change to the 13 SHA lines. `tests/test_firing_results_unchanged.py` changes only in its folder path and in raising on a missing folder (Decision 12, 13:24), its expected values and SHAs unchanged, and it passes, not skips.
- [ ] New curve outputs exist for 13 outcomes, with flagged frames kept and excluded.
- [ ] The report answers each question in Phase 6 with a file and a worked example, and states the three required sentences.

## Definitions

- **Old depth:** `contact_depth`, nearest-surface, overwritten by `contact_depth_1khz` at prepare.
- **New depth:** `contact_depth_along_normal`, overwritten by `contact_depth_along_normal_1khz` at prepare. Overlap between rigid models along one direction per scan.
- **Non-feature column:** a numeric or text column of the prepared or series CSV that must never produce `<col>_<agg>`. The set lives in one module (Technical Design).
- **Flagged frame:** a Kinect frame with `implausible_geometry == 1`. Verified on all 11 sessions: the flag is filled on every Kinect row and only there (equal to the rows holding `frame_index`, 10646 on ST13-01 and 14870 on ST14-02), and empty on rows between.
- **Row excluded with flagged frames:** a flagged Kinect row, or a filled 1 kHz row between two Kinect rows of its own block where at least one is flagged, since its value depends on the flagged value. A value of 0 is excluded like any other. Rows with no number stay as they are. This is the one definition; the one implementation is `rows_excluded_with_flagged_frames` in `preparation/flagged_frames.py`.
- **New depth, flagged ignored:** `contact_depth_along_normal_unflagged`, equal to new depth except empty on rows excluded with flagged frames. Its touch depth is `contact_depth_along_normal_unflagged_mean`, empty if every row of the touch is excluded. Named `touch_depth_along_normal_flagged_excluded` in the curve tables.
- **Touch containing a flagged frame:** a touch with at least one flagged Kinect row.
- **Touch depth:** mean of rows holding a number in the series CSV, grouped on `(block_order_id, trial_id, single_touch_id)`, as `<col>_mean`. These are contact rows plus one 0 per no-contact frame (`depth_force_investigation_2026-11-03\touch_depth_code_check\README.md`). The docstring of `export_touch_features.py` says "mean over contact frames", which that check found wrong.
- **Valid touch, new-depth runs:** `touch_depth_along_normal > 0`, `touch_area > 0`, velocity above 0, velocity being tap fall speed or stroke contact speed. Same rule as `valid_touch_rebuild.py:146` with depth swapped. The count is measured, not assumed; today it is 7145 of 7156 on old depth.
- **Reproduces:** two values are equal after CSV reading with `float_precision="round_trip"`, comparing by column name and touch key. Any non-zero difference is listed. No tolerance applies until a cause has been written down.
- **Unexplained difference:** a difference with no cause shown by rerunning, inspecting the code, or comparing data.
- **Strong (proposal):** |Spearman ρ| ≥ 0.7 between touch depth and touch area over the valid touches of one neuron × contact type.

---

## Technical Design

### Approach

**System class (guide 01):** a file-based batch pipe-and-filter ETL under a DAG runner, with a sandbox stage outside the repository for the curves. No streaming, no warehouse.

**Prepare.** `contact_depth_along_normal` joins `CONTACT_1KHZ_BASE_COLUMNS` and `INTERPOLATED_COLUMNS` in `interpolation.py`. This gives identical treatment by construction: same `_1khz` overwrite, same `NaN` rows, same strict raise on a missing twin (`:238-244`), same skip at interpolation, and `CONTACT_1KHZ_COLUMNS` then excludes the twin from features automatically (`statistical.py:38`). No new `preparation` key is added; `:216` stays strict with one allowed key. New depth is not optional, and a session without it raises.

**New depth, flagged ignored (Decision 11).** `prepare_touch_columns` computes the excluded rows from the session as read, then adds the column last, from the final new depth, so it follows the clamp and both 1 kHz paths share one rule. The column is not in `INTERPOLATED_COLUMNS` and has no twin. Measured on all 11 sessions: each block is one run of rows with `time` strictly increasing; Kinect rows are 33 or 34 rows apart; `implausible_geometry` is filled exactly where `frame_index` is; and every filled row lies on the straight line between the Kinect rows either side of it (largest error 1.4e-14 mm, over all filled rows), so neighbouring Kinect rows are exactly what a filled value depends on. No preparation or series step drops the flag (shown by test on a synthetic session; the real series CSVs are only rebuilt in Phase 4). Because the rule rests on this order, a `time` that does not increase inside a block raises.

**The clamp (`interpolation.py:188-197`): applies to new depth by following old, and new depth does not feed it.**
- *Premise:* the mask decides when both `contact_depth` and `contact_area` go to 0 together. Comparing means is only sound when zeroed rows match.
- *So:* the mask stays computed from the old pair, and new depth is set to 0 on those same rows.
- *New depth stays out of the mask*, because a negative new value would otherwise zero old depth and area, and old depth would stop reproducing.
- *A negative new depth raises `ValueError`.* It is a maximum of distances, so negative means a broken input.
- *Measured on ST13-01 and ST14-02:* no negative value in the four depth columns, 0 mask mismatches between old and new at either rate, and no row where one is 0 and the other is above 0. Phase 3 repeats this on all 11. So I expect the clamp never to act on real data here (plausible, not proven until that check).

**Depth source as a config choice, and Decision 1.** The handover asks for a config choice rather than hard-coding. A single global `depth_source` switch would conflict with Decision 1, since it would make `contact_depth` or its features mean something else, and pressure and MOS must not move. So the choice sits at each consumer, where a YAML key already names a column:

| Consumer | Key |
|---|---|
| Curves | `dimensions[depth].columns` in the curve configs |
| Group curves | `dimensions[depth].column` and `touch_columns` |
| Radar, session comparison | `radar_groups.*.features`, `comparison_groups.*.features` |
| Tuning | `tuning_features` |
| Grids | `grid_groups.*.features` |

Both columns always exist. Pressure and MOS stay fixed in code on old depth (`pressure.py:6`, `mechanics.py:7`), and a test pins this.

**Non-feature columns: one definition.** Three of the seven sites already share one set: `extraction_pipeline.py:28` and `iff_windowed_mean.py:5` import `_EXCLUDE_FROM_AGGREGATION` from `statistical.py`. The other four (`touch_population_data.py:449-452`, `clustering_pipeline.py:839-843`, `rf_cluster_pipeline.py:274-280`, `inspect_touch_feature_ranges.py:69`) read touch summaries, whose columns are `<col>_<agg>`, so a set of frame-column names cannot filter them.

Chosen: move the set to `touch_analytics/non_feature_columns.py`, public, and add the four new columns there. Exclusion at the source means the four readers never see them. These readers call one guard that **raises** if a summary holds such a column, so a stale summary fails loudly rather than being filtered quietly. Old feature columns are unaffected: `Nerve_TTL`, `led_on`, `speed_metadata` and the like keep producing features, because changing them would break reproduction and is a separate question.

`implausible_geometry_reasons` is added too, though the brief did not name it: it is text, but a file with no flagged frame reads as all-empty float, the same trap noted at `statistical.py:30-31` for `contact_points`. Observed: 441 and 1329 non-empty values on ST13-01 and ST14-02, so it could be all empty only on a session with no flagged frame.

**Curves.** Depth reaches the curves from `<INV>stats_design\touch_response_curves_input\touch_table_7156.csv`, a frozen table, then `touch_response_curves_input_fall_speed`, then `touch_response_curves_input_contact_speed`. Following that practice, a new sandbox folder holds numbered scripts that import the earlier builders unedited (`fs2_valid_groups.build`, `valid_touch_rebuild`, `vt_compute`). No code in the repository reads depth by name: `grep` in `src/analysis/touch_response_curves` finds only config-driven use, so **new configs alone switch the depth dimension**. Consistent with the sandbox phase (`touch-curves-sandbox-phase` memory), no repository builder is written. Printed numbers must still be right.

The new table keeps `touch_depth` (old) and adds `touch_depth_along_normal`, and the excluded variant's table holds `touch_depth_along_normal_flagged_excluded`, read from `contact_depth_along_normal_unflagged_mean`. No sandbox script applies the flag rule itself. Velocities come from existing tables, pinned by hash.

**Rebuild.** The default DAG cannot rebuild, a finding that changes this plan's scope (Corrections item 5). A separate config, committed for provenance, is used: `configs/analyse_workflow_processing_rebuild_2026-11-04.yaml`. Its name deliberately does not match `analyse_workflow*_dag.yaml`, so the DAG wiring tests that glob on that pattern do not treat it as a shipped config.

### Corrections to the Brief

Each of these was checked by hand on 2026-11-04 on commit `b50d2aa`.

1. **Knowledge base location.** `docs/development/knowledge-base/` does not exist in this repository. The index and notes are at `<parent repo>\docs\development\knowledge-base\`, as `docs/claude/architecture.md` says.
2. **File paths.** `statistical.py` and `iff_windowed_mean.py` are under `src/analysis/touch_analytics/representation/feature_characterization/`. `should_process_task.py` is under `src/_vendor/`.
3. **Forearm PLY: all 11 sessions, not only ST16-05.** Every session's `<sid>_forearm.ply` is newer than the `ply_mtime` stored in its SLIM UV cache, by 2.78 to 2.82 million seconds. `forearm_slim_uv.py:1125-1127` therefore raises on all 11 until `spatial_precompute_slim_uv` reruns. PLY content is unchanged: SHA-256 of all 11 matches `backup_manifest.csv`. So the rerun is required by the file-time check, not by new content.
4. **`9_viewer` does not exist on disk.** The viewer caches actually live beside their source: `*_prepared_playback_cache.npz` in `0_foundation\10_prepare_sessions`, `*_series_augmented_population_cache.npz` in `0_foundation\20_compute_series`. `explore_precompute_caches` writes under `9_viewer` when run.
5. **The committed DAG cannot perform the rebuild.** `stimulus_extract_features`, `spatial_set_camera` and `spatial_configure_slim_uv` are `enabled: false`. A dependency that did not complete gives `SKIPPED_DEP` (`dag_execution.py` rows 2 and 4), which cascades to most spatial, stimulus and cross tasks.
6. **`3_stimulus/*` and `4_cross/*` hold less than the DAG lists.** On disk: `3_stimulus\` has `10_extract_features`, `20_compare_sessions`, `20_render_radar`, `20_response_instruction_tuning`, `20_response_tuning`. `4_cross\` has `10_render_sessions` and the curve folders. The rebuild covers those; curve folders are protected.
7. **The DAG limit at `:663` is inside a disabled task.** `cross_map_feature_grid` does not run in this rebuild. The new limit is added and parsed by tests, but no output exercises it.
8. **`configure_slim_uv` has no `interactive` key in the DAG, and its flow defaults to `True`** (`analysis_workflow_processing.py:236`). `spatial_set_camera` has no such option. Setting `interactive: false` is not enough for these two; see the rebuild config in Phase 4.
9. **`touch_population_data.py:442-444` swallows a join failure** with a warning, returning no features. The guard is placed outside that `try`. The swallowing itself is not changed here and is reported as debt.

Locations confirmed as cited: `statistical.py:15-45`, `:64-68`; `extraction_pipeline.py:420-424`; `iff_windowed_mean.py:29-33`; `touch_population_data.py:175-179,221,449-452`; `clustering_pipeline.py:60,839-843`; `rf_cluster_pipeline.py:274-280`; `inspect_touch_feature_ranges.py:69`; `interpolation.py:60-68,188-197,202-228,216,245-248`; `preparation_pipeline.py:105,127,180`; DAG `:56-63,:663`; `should_process_task.py:100-101`; `rf_explorer_data.py:151-182`; `touch_playback_data.py:296-323`; the six catalogue sites; `valid_touch_rebuild.py:146`; `export_touch_features.py:30,70`; 13 SHA lines in 8 configs; `tests/test_firing_results_unchanged.py:37`.

### Unverified

- Whether the external chain (`valid_touch_rebuild`, `stg_common`, `vt_compute`) reads anything the rebuild rewrites, and whether it raises on changed file times. No `4_analysed` path was found in `valid_touch_rebuild.py` or `vt_compute.py`, but their imports were not followed. Task 5.3 checks this.
- The path from `touch_features.csv` to `touch_table_7156.csv`, not traced link by link. The manifest names `analysis_v1\out\per_touch_fixed.csv` and the 72 added touches. Nothing depends on it, because task 5.1 reads depth from the series CSVs and compares.
- Whether SLIM UV rerun is deterministic, and whether a `spatial_*` task spawns workers. Phases 3 and 4 measure these.
- Old-to-new behaviour on sessions other than ST13-01 and ST14-02: column checks ran on those two only.
- The subagent recheck's numbers in the Problem Statement and its whole-hand typical gap of 13.3 mm were not recomputed for this plan. The worked example was: ST14-02 block 2, trial 3, touch 11, frame 879, old 10.59 mm, new 39.63 mm, not flagged.
- 4_analysed provenance: `git log` cannot show the code that built it on 10-04, because that code was uncommitted until `b50d2aa`.

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|---|---|---|---|
| Copy new depth at prepare with a dedicated function | Leaves the 1 kHz tuples alone | A second path that can drift, and the two means stop being comparable by construction | Rejected |
| Join `CONTACT_1KHZ_BASE_COLUMNS` | Same rows, zeros and raises; twin exclusion is automatic | Fixtures with no new twin must be updated | **Chosen** |
| New depth inside the clamp mask | Shortest edit | A negative new value would change old depth and area | Rejected |
| No clamp on new depth | Simplest | A row zeroed for old could stay above 0 for new | Rejected |
| Global `depth_source` setting | One place to change | Conflicts with Decision 1; one name would hold two meanings | Rejected |
| Per-consumer column naming | Fits existing keys; both stay visible | More lines when switching everything | **Chosen** |
| Add every new name to each of the seven sites' lists | No new module | Knowledge repeated seven times; summary names differ from frame names | Rejected |
| One frame-level set, guard on summary readers | One source; stale summaries raise | One small module, four one-line calls | **Chosen** |
| Filter on summary readers rather than raising | Never fails | A silent fallback, forbidden by `docs/claude/fail-fast-pipeline.md` | Rejected |
| Edit the committed DAG for the rebuild | One file | Mixes GUI state with a one-off run | Rejected |
| Rely on file times without forcing | Skips fresh work | A partial skip is hard to see (KB §5: oldest output against newest input) | Rejected |
| Flag rule only in the curve sandbox (`dn1`) | Pipeline stays as it was | The rule is out of reach of radar, comparison and tuning, and would need repeating there | Rejected |
| Flag-ignoring column, always produced, selected by name (Decision 11) | One definition at prepare; both depths visible; same choice mechanism as old and new | One more column in every prepared, series and summary file | **Chosen** |
| On/off setting or new `preparation` key for flags | One value in the column at a time | One name would hold two meanings, as with `depth_source` | Rejected |
| Empty only non-zero rows, keeping flagged no-contact zeros | Fewer rows move | A zero from a flagged frame would stay in the mean | Rejected (Decision 11) |
| Rewrite frozen tables and pinned SHAs | Fewer folders | Breaks the record and `test_firing_results_unchanged.py` | Rejected |
| Add curve folders to `LAYOUT` | Tracked | `analysed_dir` isn't used by these runs; earlier `*_contact_speed` folders aren't listed either (state file item 16) | Deferred |
| Restore PLY file times instead of rerunning SLIM | No recompute | Writes into `3_merged`, and hides that the check fired | Rejected |

### Knowledge Base Constraints

From `<parent repo>\docs\development\knowledge-base\`:

- **`note-artifact-serialization-formats.md` §5:** staleness compares the newest input with the **oldest** output, and a full reprocessing sweep is an intended, flagged cost. *Effect on design:* the rebuild forces every executed task and then checks that each expected output has a time after the run's start. Skip logic is not trusted to decide scope.
- **`note-rf-camera-settings-connections.md`:** camera JSON is the single source of orientation, and its time invalidates downstream outputs and the explorer cache. *Effect:* the backup is a copy, not a move, and keeps file times; `1_manual_settings` must come out byte- and time-identical. The note's path predates the current layout (`1_manual_settings\10_set_camera`).
- **`bug-slim-uv-non-manifold-flip.md`, `note-igl-slim-api-version-mismatch.md`:** SLIM has failed on specific sessions and depends on the installed library. *Effect:* the SLIM rerun is tested on ST13-01 first and compared with the existing cache. Per-session `slim_uv_config.yaml` applies (`forearm-ply-camera-frame` memory: ST18-01 alone uses delaunay).
- **`note-somatosensory-units-and-calculations.md`:** pressure is depth over area as a proportional proxy. *Effect:* confirms pressure's definition rests on old depth; Decision 1 keeps it there.

No approach rejected in the notes overlaps this work.

### Design Principles Applied

**Guide 02.** Stages stay independently callable; orchestration resolves folders; only `output_dirs.py` knows the layout. Reruns are idempotent because outputs are overwritten only after `clean_task_outputs`, and sandbox scripts open files with mode `x`, so they refuse to overwrite. Config is read once at the entry point with ruamel.yaml round-trip mode (`YAML(typ='rt')`); no PyYAML. Reports only render tables already computed.

**Guide 03.** Every run records code commit, config, input SHA-256 and seed (`seed: 20261101`, as the current configs). Associations are effect sizes with `n`, no p-value battery, so no multiple-comparison correction is needed. Zero and absent stay distinct: 0 means no contact and blank means no value. Dropped units are counted, never silently removed. A neuron × contact type whose ρ can't be computed is reported as not computable with its reason. Spearman uses average ranks for ties.

**Guide 05.** One definition for one piece of knowledge. No speculative switch: no `depth_source`, no on/off setting for flags, no new preparation key. The flag rule is written once, at prepare, and every later reader takes the resulting column. Tests are pinned on known answers.

**Fail-fast.** Missing twin, negative new depth, missing or invalid `implausible_geometry`, `time` out of order inside a block, unknown key, hash mismatch and summary columns that should not exist all raise. No version detection for old files: fixtures are updated and code is unconditional.

### Architecture & Module Contracts

| Module / layer | Responsibility | Inputs → Outputs | Must NOT know about |
|---|---|---|---|
| `touch_analytics/non_feature_columns.py` (new) | The set of non-feature frame columns; guard on summaries | Column names → `FRAME_NON_FEATURE_COLUMNS`; `raise_on_non_feature_summary_columns(columns, where)` raises `ValueError` | File paths, DAG, pandas frames |
| `preparation/flagged_frames.py` (new) | The one rule for rows excluded with flagged frames; raises on a missing or invalid flag or out-of-order rows | Session frame → bool Series | Any contact column, features, curves |
| `preparation/interpolation.py` | Same treatment for new and old depth; adds the flag-ignoring column | Session frame → filled frame | Features, how the flag rule works, curves |
| `feature_characterization/statistical.py`, `iff_windowed_mean.py`, `extraction_pipeline.py` | Aggregate numeric columns | Series frame → per-touch rows; import the set | What each excluded column means |
| `rendering/depth_along_normal_caveat.py` (new) | The rigid-model statement on any figure showing depth along the normal | Figure, shown names → text added or figure left alone | Which pipeline called it, data |
| `scripts/check_depth_along_normal_one_session.py` (new) | Run prepare, series, features, one map and SLIM in scratch; compare | Session, scratch dir → `comparison.csv`, `writes_check.csv` | Curves. Refuses a scratch dir inside `<DATA>4_analysed` |
| `configs/analyse_workflow_processing_rebuild_2026-11-04.yaml` (new) | One run's toggles | Read by the runner | Not read by the GUI list |
| `<INV>stats_design\touch_response_curves_input_depth_along_normal\code\dn*.py` (new, outside the repository) | Touch depth, valid list, boxes, group maps, tables, report | Rebuilt series CSVs, frozen velocity tables → new tables, group outcomes | Must not write to any existing input or result folder |
| `configs/touch_response_*_depth_along_normal*.yaml` (new) | Choose new depth; pin new SHAs | Read by existing runners | Existing configs stay byte-identical |

Interfaces changing: `_load_population_cache(series_csv_path, forearm_ply_path, depth_blocks_dir)` gains `touch_features_dir`, because its check at `:175-179` compares only the series CSV and the PLY, so a cache written before `stimulus_extract_features` keeps stale features (features are only supplemented when none are cached, `:518-521`). When the directory is given, a CSV in it newer than the cache means a miss. Callers already hold this directory (`:516`, `:531`). Cache schema version is bumped so existing caches are rebuilt rather than read.

---

## Implementation Plan

Commits are authored solely by the repository author, with no `Co-Authored-By` trailer, per `docs/claude/authorship.md`. One commit per phase on `feature/contact-depth-along-normal`, opened from `b50d2aa`. Conventional Commits; merge with `--no-ff`.

### Phase 1: Exclude non-feature columns and carry new depth through prepare
**Started:** 2026-11-04 07:43
**Completed:** 2026-11-04 08:47
**Goal:** New depth reaches the series CSV with old depth's treatment, and no flag or count becomes a feature.

- [x] 1.1 Run the full test suite on the base commit. Record passing and failing tests as the baseline (`branch-broken-imports` memory: earlier collection errors may persist).
  - *Baseline on `b50d2aa`:* 1765 passed, 4 skipped, no failures and no collection errors, in 32 min 39 s. The earlier collection errors no longer occur. File: `<scratchpad>`.
- [x] 1.2 Create `non_feature_columns.py`: move the set from `statistical.py:15-45`, add `implausible_geometry`, `implausible_geometry_reasons`, `contact_depth_along_normal_no_value_count`, `contact_depth_along_normal_incomplete_count`. Twin exclusion stays derived from `CONTACT_1KHZ_COLUMNS`.
  - *Addition:* the guard matches `<col>_<agg>` exactly, with a literal list of nine suffixes that a test pins to the extractor registry. `spike_count` is left out, because `Nerve_spike_count` is a real feature. Bare key columns pass. The guard passed on all 110 summary headers now on disk.
- [x] 1.3 Point `statistical.py`, `extraction_pipeline.py:28`, `iff_windowed_mean.py:5` to it. Remove the private name.
- [x] 1.4 Add `raise_on_non_feature_summary_columns` and call it in `touch_population_data._merge_stage3_features` (outside the `try` at `:440-445`), `clustering_pipeline.py:839`, `rf_cluster_pipeline.py:274`, `inspect_touch_feature_ranges.py:69` (after the read, outside its `try`).
  - *Correction:* the join `try` in `_merge_stage3_features` spans `:430-445`, with the `except` at `:443-445`. The guard runs per file, straight after each read, so a failing join can't skip it. In `clustering_pipeline.py` it sits before the `feature_cols_override` branch, so it covers both paths.
- [x] 1.5 `interpolation.py`: add `contact_depth_along_normal` to `INTERPOLATED_COLUMNS` and `CONTACT_1KHZ_BASE_COLUMNS`; update the "14 columns" comment and module docstring ("five" to "six"), and the matching text in `preparation_pipeline.py:7-10`.
- [x] 1.6 Clamp at `:188-197`: mask from the old pair only; zero new depth on the same rows; raise `ValueError` naming the row count if new depth holds a negative value, checked before the clamp.
  - *Addition:* the twin raise only covers `contact_from_1khz: true`, so `prepare_touch_columns` also raises on a missing `contact_depth_along_normal` when it is false. `interpolate_touch_columns` still tolerates absent columns, as it does for every column.
  - *Note:* the negative check runs after interpolation, so with the option off the count includes filled rows.
- [x] 1.7 Search for column-position reads. Already run: `iloc[:, n]`, `usecols=[n]`, `header=None`, `.columns[n]` in `src` and `scripts` gives one hit, `neuron_type_colors.py:72`, on an unrelated spreadsheet. Record it. Readers of the two old names found by the handover stay on old depth.
  - *Rerun 2026-11-04:* same single hit, `neuron_type_colors.py:72`.
- [x] 1.8 Tests (Testing Plan). Update fixtures needing the new twin.
  - *Fixtures updated:* `test_contact_from_1khz_preparation.py`, `test_contact_points_not_ffilled.py`, `test_preparation_block_row.py`. The private name also changed in `test_contact_interp_feature_exclusion.py`.

**Files Modified:**
- `src/analysis/touch_analytics/non_feature_columns.py` — new
- `src/analysis/touch_analytics/preparation/interpolation.py` — columns, clamp
- `src/analysis/touch_analytics/preparation_pipeline.py` — docstring
- `src/analysis/touch_analytics/representation/feature_characterization/statistical.py`, `iff_windowed_mean.py` — import
- `src/analysis/touch_analytics/extraction_pipeline.py` — import
- `src/analysis/touch_analytics/clustering_pipeline.py`, `src/analysis/receptive_field_mapping/pipelines/rf_cluster_pipeline.py`, `src/analysis/receptive_field_mapping/data/touch_population_data.py`, `scripts/inspect_touch_feature_ranges.py` — guard
- `tests/test_contact_from_1khz_preparation.py`, `tests/test_contact_interp_feature_exclusion.py`, `tests/test_contact_depth_along_normal_preparation.py` (new), `tests/test_non_feature_columns.py` (new), and any fixture task 1.1 and 1.8 show as needing the twin

**Dependencies:** None

### Phase 2: Config, feature names, catalogue, DAG limits, tests
**Started:** 2026-11-04 08:48
**Completed:** 2026-11-04 09:44
**Goal:** New depth has a name, a label and its own limit; existing figure groups keep their content.

- [x] 2.1 Add new depth to the six sites, unit mm, label "Depth along normal (mm)" (Decision 10): `_feature_catalog.py:7`, `clustering_pipeline.py:60`, `rf_touch_feature_radar_pipeline.py:54`, `touch_population_explorer.py:128`, `task_detail_panel.py:79` and `rf_response_tuning_renderer.py:46`. Old depth labels are unchanged.
  - *Note:* only two of the six hold a label, the radar and tuning-renderer maps. The explorer holds the unit. The other three hold the name. The session comparison imports the radar map.
  - *Gap, not closed here:* Decision 10 and the Risks table say figure text carries the rigid-model caveat, and only task 5.7 adds it, for the curve figures. Radar, session-comparison and tuning figures will show the label alone. No task covers them. *Closed in Phase 2b.*
- [x] 2.2 Edit `configs/analyse_workflow_processing_dag.yaml` by ruamel round trip. New groups, leaving existing groups unchanged so their outputs stay comparable:
  - `stimulus_render_radar.radar_groups.canonical_iff_depth_along_normal`
  - `stimulus_compare_sessions.comparison_groups.canonical_iff_depth_along_normal`
  - each with area, new depth and velocity under `mean_during_iff`; pressure stays in the comparison group on old depth, labelled so in its comment.
  - *Note:* the file has CRLF line endings, and ruamel drops 29 blank lines when it reads CRLF. Read as LF, the round trip is byte-identical, so the edit went through LF and CRLF was restored. The Phase 4 rebuild config (4.4) needs the same handling. `DagConfigModel` opens the file in text mode, so universal newlines give it the LF form.
  - *Note:* the radar, comparison and tuning tasks now raise on a summary with no new-depth column, so they can't run until `stimulus_extract_features` has rerun. This is intended. The committed DAG has that task disabled, so they give `SKIPPED_DEP`.
- [x] 2.3 Add `contact_depth_along_normal_mean` to `stimulus_response_tuning.tuning_features`, `count_category_by` (`force_metadata`, as old depth) and `secondary_color_by` (velocity).
- [x] 2.4 Add `cross_map_feature_grid.grid_groups.velocity_depth_along_normal_2d`, with `contact_depth_along_normal_mean: {min: 0.0, max: 40.0, step: 0.4, span: 0.8}` and the same velocity axis as `:664`. **Proposal:** 40 mm is the producer's flag limit, and 100 steps match the old grid's count. The old `{0, 10, 0.1, 0.2}` at `:663` stays. Phase 3 and Phase 6 report the share of touches above 40 mm. The task stays disabled.
- [x] 2.5 Update comments at `:57-62` ("five" to "six" columns).
- [x] 2.6 `_load_population_cache` gains `touch_features_dir`, schema version bumped (see Module Contracts).
  - *Correction:* "a CSV in it newer than the cache" is narrowed to CSVs of this session, the same files `_merge_stage3_features` reads, through one shared helper `_stage3_csv_paths`. Otherwise rewriting one session would invalidate all 11. The argument is required, with `None` meaning no features are needed. `load_population_data` is the only production caller.
  - *Side effect:* the bump to version 8 makes `load_viewer_session_data` show the mesh with no heatmap, with a warning, until the population cache is rebuilt. This is existing behaviour on a version mismatch, and it is not changed here.
- [x] 2.7 Tests.
  - *DAG layout and wiring:* no change needed. The layout file holds task coordinates only and this phase adds no task. `tests/test_rf_boundary_dag_wiring.py` and `tests/test_task_registry.py` read tasks, not groups.

**Files Modified:**
- The six catalogue files above
- `configs/analyse_workflow_processing_dag.yaml`
- `src/analysis/receptive_field_mapping/data/touch_population_data.py`
- `tests/test_depth_along_normal_catalogue.py` (new), `tests/test_population_cache_stage3_staleness.py` (new), `tests/test_population_explorer_interpolated.py` (call updated for the new argument)

**Dependencies:** Phase 1

### Phase 2b: Flag-ignoring depth column
**Started:** 2026-11-04 09:47
**Completed:** 2026-11-04 10:41
**Goal:** `contact_depth_along_normal_unflagged` exists beside new depth under one rule (Decision 11), with no change to any other column and no default group naming it.

- [x] 2b.1 Verify the row order the rule depends on, read-only, all 11 sessions.
  - *Result:* each block is one run; `time` strictly increases inside a block and is never empty; Kinect rows are 33 or 34 rows apart; `implausible_geometry` is filled exactly where `frame_index` is, holding only 0 or 1; no filled row lacks a Kinect row on either side; all filled rows lie on the line between those two Kinect rows (largest error 1.4e-14 mm).
  - *Note:* a flagged Kinect row can hold no number at 1 kHz: 224 rows across 8 sessions, none on ST13-01. So flagged frames and emptied flagged rows are separate counts in Q2.
  - *File:* `<scratchpad>`.
- [x] 2b.2 Add `preparation/flagged_frames.py` with `rows_excluded_with_flagged_frames`. It raises on a missing `implausible_geometry`, a flag other than 0, 1 or empty, a null block id, or a `time` not increasing inside a block.
  - *Addition:* the `time` check was not asked for; the rule is only right if rows are in time order, so it is enforced rather than assumed.
- [x] 2b.3 `prepare_touch_columns` computes the excluded rows first and adds the column last, on both 1 kHz paths. `implausible_geometry` stays in the prepared and series CSVs.
  - *Note:* with `contact_from_1khz: false` a touch with one Kinect row is filled with that one value, up to the next Kinect row, which may be another touch's. The row is emptied if that next Kinect row is flagged, though its value does not depend on it. This follows the rule as agreed; the option is not the default.
- [x] 2b.4 Features: the column stays out of `FRAME_NON_FEATURE_COLUMNS`, so it produces `<col>_<agg>` in every family except the spike count, as new depth does. The guard passes it and still catches flags and counts.
- [x] 2b.5 Add the column to the six catalogue and label sites as "Depth along normal, flagged ignored (mm)". No default group added; a test pins that the shipped DAG does not name it.
  - *Note:* a config naming it runs for radar, comparison, tuning and cluster group selection (tests). `cross_map_feature_grid` is disabled, so only its feature parsing is tested.
  - *Note:* the deprecated `feature_combinations` path of `clustering_pipeline.py` takes every numeric column and then `dropna()`, so there a touch with an empty cell would be dropped. No config in `configs/` uses that path. Not changed; recorded as debt.
  - *Note:* the longer label is cut off in the cross-neuron title at its 5-inch minimum width, and it is large on the radar. Cosmetic, only when a config names the column. Not changed.
- [x] 2b.6 Add the rigid-model statement (Decision 10). No caption or footnote mechanism existed, and a small edit sufficed: `rendering/depth_along_normal_caveat.py`, one line in each of the 10 render functions that can show a depth feature (radar, session comparison and its grid, cross-neuron, 4 tuning, 2 spatial tuning). It adds nothing when the figure shows no depth along the normal, so old figures are unchanged. Curve figures stay with task 5.7. Checked by eye on four rendered previews.
- [x] 2b.7 Tests (Testing Plan). Fixtures updated with the flag: `test_contact_from_1khz_preparation.py`, `test_contact_points_not_ffilled.py`, `test_preparation_block_row.py`.
- [x] 2b.8 Read-only check on ST13-01, comparing the working tree with `interpolation.py` at `fef07d6`. Nothing written to the data folder; the source file's time is unchanged.
  - *Share emptied, `contact_from_1khz: true`:* 12,487 of 170,296 prepared rows holding a number, 7.33% (393 flagged Kinect rows and 12,094 filled rows; 128 of the 393 hold 0). Touches: 142 of 576 hold a flagged Kinect row, and exactly those 142 change mean. None has every row excluded. Largest change of mean 14.68 mm, median of those changed 0.95 mm.
  - *`contact_from_1khz: false`:* 19,987 of 241,360, 8.28%, same 142 touches.
  - *Unchanged:* with the new column dropped, the whole prepared frame has the same SHA-256 under both codes on both paths, and so do `contact_depth` and `contact_depth_along_normal` alone.
- [x] 2b.9 Plan statements corrected: 5.1 no longer computes an old-depth excluded variant, because Decision 8 applies exclusion to new depth only and nothing used it. The edge case "every contact row excluded: blank" was incomplete: an unflagged no-contact 0 left in the touch gives a mean of 0, not blank (5.6).
- [x] 2b.10 Full suite, serial, Idle priority: 1942 passed, 4 skipped, 0 failed, in 33 min 35 s, against 1862 passed and 4 skipped after Phase 2.

**Files Modified:**
- `src/analysis/touch_analytics/preparation/flagged_frames.py` — new
- `src/analysis/touch_analytics/preparation/interpolation.py` — column
- `src/analysis/touch_analytics/preparation_pipeline.py` — docstring
- `src/analysis/receptive_field_mapping/rendering/depth_along_normal_caveat.py` — new
- `src/analysis/receptive_field_mapping/rendering/rf_touch_feature_radar_renderer.py`, `rf_stimulus_session_comparison_renderer.py`, `rf_cross_neuron_renderer.py`, `rf_response_tuning_renderer.py`, `rf_spatial_tuning_renderer.py` — caveat call; label in the tuning renderer
- `src/analysis/touch_analytics/clustering_pipeline.py`, `src/analysis/receptive_field_mapping/pipelines/rf_touch_feature_radar_pipeline.py`, `src/analysis/receptive_field_mapping/gui/touch_population_explorer.py`, `src/utils/gui/analysis_runner_gui/_feature_catalog.py`, `src/utils/gui/analysis_runner_gui/task_detail_panel.py` — catalogue
- `tests/test_contact_depth_along_normal_unflagged.py` (new), `tests/test_depth_along_normal_unflagged_consumers.py` (new), and the three fixtures above

**Dependencies:** Phase 2

### Phase 3: One-session test on ST13-01
**Started:** 2026-11-04 10:48
**Goal:** Old depth reproduces existing outputs. A scratch folder only; nothing under `4_analysed`.

*Scratch used:* `fsutil dirty query G:` reported dirty at start, so the folder is `<figure-review folder>\depth_along_normal_one_session_2026-11-04\`. Results for the researcher: its `README.md`.

Scratch: `<temp folder>` if `fsutil dirty query G:` reports clean, otherwise `<REVIEW>depth_along_normal_one_session_2026-11-04\` (see Storage). Stages are called directly with scratch output folders (`run_preparation`, `run_series_transforms`, `run_feature_extraction`, `run_single_touch_rf_mapping` all take them). `precompute_forearm_slim_uv` needs an explicit `cache_path`, because its default writes beside the PLY in `3_merged` (`forearm_slim_uv.py:864-867`).

- [x] 3.1 Preflight, read-only, all 11 sessions: new columns present; `contact_depth_1khz` and new twin have the same empty rows; no row where one is 0 and the other above 0; no negative value. Flag filled only on Kinect rows, and only 0 or 1. `contact_depth_along_normal_unflagged` is not expected in `3_merged`; prepare writes it. Any failure raises.
  - *Result:* passed on all 11. So the clamp expectation in Technical Design holds on all 11 for what this checks: no negative value, no row where one depth is 0 and the other above 0. File: `preflight_all_sessions.csv`.
- [x] 3.2 Write file lists with size and time for `<DATA>4_analysed` and `<DATA>3_merged\2022-06-14_ST13-01`.
  - *Addition:* the lists cover all of `3_merged`, `2_processed`, `backup_before_rerun` and the review folder outside scratch, not only the two named.
- [x] 3.3 Prepare, series and all ten aggregation families in scratch, with DAG options read from the committed DAG.
  - *Correction:* stages run through the real flows on a scratch copy, not called directly with scratch folders. The session's `3_merged` folder and `1_manual_settings` are copied to `<scratch>\data_root\`, laid out as the real root, and the flows get that as database path. Every default path, those beside the aggregated CSV included, then resolves inside scratch by construction, and the flow wiring the rebuild will use gets tested. SLIM's `cache_path` comes from its flow, inside scratch. A Python audit hook raises on any write under the data root, the backup or the review folder outside scratch.
  - *Note for Phase 4:* the configured root `<team folder>` is a link resolving to `<cloud folder> - <university>\...`, so a path guard must protect both spellings.
  - *Note for Phase 4:* with output redirected, `path_tools.py:40` raises `UnicodeEncodeError` on its check mark under cp1252. Set `PYTHONUTF8=1`, as the launcher here does.
  - *Note for Phases 4 and 5:* `PYTHONDONTWRITEBYTECODE=1` must be set before importing an external builder (`vt_compute` does not set it), or `__pycache__` lands in existing folders. The script refuses to run without it.
- [x] 3.4 Compare by name with `<DATA>4_analysed` on: prepared CSV, series CSV, each `<family>\2022-06-14_ST13-01_semicontrolled_touch_summary.csv` (file name corrected during Phase 1, from the listing on disk). Row count, key order, every shared column. Allowed extra columns: `contact_depth_along_normal`, `contact_depth_along_normal_unflagged`, the aggregations of both, and the flags or counts on frame files. Every old column must still reproduce strictly. Anything else fails. Report the share of touches with new depth mean above 40 mm.
  - *Result:* every shared column of the prepared file, series file and all ten families is exactly equal, with no tolerance; row counts and key order equal. No extra column outside the allowed ones. No touch mean is above 40 mm (largest 31.07 mm).
- [x] 3.5 **Tracing differences.** Existing outputs were built on 10-04 with older code. For each different column:
  - Rerun the scratch stages with the same code on the pre-rerun aggregated file in `<overnight folder>\backup_before_rerun\3_merged\` (read only). This separates a data cause from a code cause.
  - Check the aggregated backup's file time against the prepared file's time.
  - Read the code path of that column.
  - Write the column, size, cause and evidence into `comparison.csv`.
  - *Result:* no old column differs, so the rerun on the pre-rerun file was not needed and did not run. Other rows that are not equal (figures, time stamps, viewer caches, folders) carry their cause in `comparison.csv`.
- [x] 3.6 **Stop condition.** An unexplained difference halts the rebuild. Phases 4 to 6 don't start; the finding goes to the researcher. An explained difference that changes the meaning of an old result also goes to him before Phase 4.
  - *Result:* not triggered. `code\dn9_assemble.py` exits 1 on any row with no cause, and it exits 0.
- [x] 3.7 Run the single-touch map on ST13-01 in scratch; compare per array with `<DATA>4_analysed\2_spatial\10_map_single_touch`.
  - *Result:* every map array equal. The `metadata` text differs in two keys only, the PLY path and the commit.
- [x] 3.8 SLIM UV on ST13-01 in scratch with its own `slim_uv_config.yaml`; the config hash must equal the cached one. Compare the UV arrays with `<DATA>4_analysed\2_spatial\20_precompute_slim_uv`, exact then by largest difference in mm. A difference is an unexplained difference unless shown otherwise, since all map geometry downstream rests on it. Record the time.
  - *Result:* `V`, `F`, `uv`, `center_vid`, `boundary_vid`, `centroid_3d`, `ply_hash`, `mesh_method` and `config_hash` are exactly equal, so the largest difference is 0 mm. Only `ply_mtime` and `rf_npz_mtime` differ, which are file times. 18.6 s. Deterministic on this session; other sessions are unmeasured.
- [x] 3.9 **Trace the missing frames.** The aggregated file lacks 46,614 frames (27,968 contact) that `_unified.csv` has, all at block ends. ST13-01's row count equals the backup; the cause is unknown. On ST13-01, follow frames by `(block, frame_index)` through `<sid>_unified.csv`, `blocks_merged`, `blocks_filtered`, `blocks_rf_centered`, `blocks_contact_interpolated`, the aggregated file, and name the stage that drops them and the condition. Then count per session. This doesn't block the rebuild, since old outputs were built on the same rows, unless it shows the rerun dropped them. Then it halts like 3.6. Report in Phase 6.
  - *Result:* `filter_by_neural_quality`, from `blocks_merged` to `blocks_filtered`, cuts each block at the first row whose forward-filled `trial_id` reaches its lowest Not2Use trial (`filter_merged_by_neural_quality.py:146-152` in the producing repository, on by `discard_from_first_not2use: true`). This predicts rows and frames on 99 of 99 blocks. 46,614 frames, 27,968 contact, 34 of 99 blocks; ST13-01 has 1,689 and 1,272, block 4 only. **The rerun did not drop them:** row counts and per-block frame sets equal the backup. No halt. Files: `missing_frames\`.
- [x] 3.10 Repeat the file lists; diff against 3.2. Any change under `4_analysed` or `3_merged` halts.
  - *Result:* no file added, removed or changed under any listed folder: `4_analysed` 15,552, `3_merged` 2,649, `2_processed` 7,293, `backup_before_rerun` 2,285, review folder outside scratch 180,792. File: `writes_check.csv`.

**Full pass, Stage 1 (Decision 12).** Same scratch folder, same stop rules. Every stage's output path is checked before it runs, and the script refuses any output inside `<DATA>`. No window opens.

- [x] 3.11 Extend the script to every remaining single-session stage the rebuild would run for ST13-01: baseline, response fields, boundary extraction, profiles, per-session rendering, on top of prepare, series, all families, single-touch map and SLIM UV. Compare each with `<DATA>4_analysed` where a counterpart exists.
  - *Finding for Phase 4:* `<DATA>4_analysed\2_spatial\50_extract_boundaries`, `60_extract_rf_profiles` and the `60_compare_*` folders hold `area_curve` and `nested_levels` subfolders from boundary methods that this branch does not have. `d7acc39` (`feature/rf-boundary-area-curve`) is not an ancestor of HEAD. The rebuild as written leaves them with their old file times, or a clean step could remove them; the rebuild's table in 4.4 names only three methods. To settle with the researcher before Phase 4.
- [x] 3.12 A stage that can't run on one session is listed as NOT TESTED with the reason, never skipped silently. Cross-session figures are expected in that list. Record time per stage.
  - *Result:* the five cross-session stages all ran on one session, as crash checks only, and stay listed as not tested for their cross-session result. Script raises if a DAG task is neither run nor listed. File: `stage_list.csv`.
- [x] 3.13 External builders, ST13-01 only, in scratch, importing the Phase 5 builders unedited (sandbox wrapper in scratch where a builder hard-codes the whole-session list): touch depth under old, new and unflagged; valid touches; depth boxes; group maps; curves on new depth, kept and flagged-ignored, for ST13-01 × tap and ST13-01 × stroke.
  - *Wrapper:* `<scratch>\code\dn_one_session.py`. It also runs old depth as a control against the current run.
  - *Limit:* the new-depth box axis starts at ST13-01's own smallest value, because the other 10 neurons' new depth does not exist until the rebuild. Velocity and area axes are the real pooled ones. So box placement on new depth moves when the other neurons are added.
  - *Controls passed:* old depth through the same path reproduces, for this neuron, the current groups (515 of 515), all 6 map outcomes on all 515, and all 78 curve sets exactly (shape, fit, both predictions). Firing curves on velocity and area are unchanged (28 of 28).
  - *Valid touches:* 564 under all three depths, the current list, so references, perimeters and firing values are reused with no change. Group counts: 515 old, 943 kept, 949 flagged ignored, so 5.5's reuse of same-member maps covers much less. Maps took 82 s for 703 new at 9 workers, far under the earlier 2146 s for 2400 implies; time at scale stays to be measured.
  - *Correction to task 5.1's control:* recomputed old depth differs from frozen `touch_depth` on 35 of 565 touches, at most 8.9e-16 mm, so 5.1 needs a stated cause rather than strict equality. Rounding is inferred, not traced to the frozen table's code path. The script used a limit of 1e-9 mm to halt. Decide the limit before Phase 5.
- [x] 3.14 Write `README.md` in the scratch folder for the researcher: the ten points of Stage 1, the three required statements, every path absolute, each result tied to a file; time per stage and an estimate per session for the rollout, stating ST13-01 is among the smaller files.
- [ ] 3.15 **STOP for the researcher's review.** Stage 2 does not start until he agrees Stage 1 looks good. Stage 2: ST14-02 and ST18-01 in parallel in scratch (proposed; he may swap), then stop again.
  - *Stage 1 ended 2026-11-04 11:25, awaiting his review.* Targeted tests: 248 passed, 1 skipped. No code in `src` changed, so the full suite was not rerun.

**Files Modified:**
- `scripts/check_depth_along_normal_one_session.py` — new

**Dependencies:** Phase 2

### Phase 4: Back up and rebuild
**Started:** 2026-11-04 13:32
**Completed:** 2026-11-04 16:46
**Goal:** `4_analysed` rebuilt with a verified backup and measured time. No window opens.

**Gate (Decision 12):** this phase does not start without the researcher's say-so, given after Stages 1 and 2. An `auto` run stops here. Given at 13:00 on 2026-11-04.

*2026-11-04 13:20: stopped before the rename to ask about `3_merged`, the sync client and the firing test. Answered at 13:24 (Decision 12).*

**Pre-checks, read-only on the data.** Scratch: `<REVIEW>depth_along_normal_rebuild_2026-11-04\` (G: still reports dirty).

- **P1, flattening preview, passed.** The real flow ran on the other 10, on copies of their forearm files and existing maps. `V`, `F`, `uv`, `center_vid`, `boundary_vid`, `centroid_3d`, `ply_hash`, `mesh_method` and `config_hash` are exactly equal on all 10. Only the two stored file times differ, as on ST13-01. Folder `slim_preview\`.
- **P1 finding: the rebuild writes into `3_merged`.** `load_or_build_forearm_mesh`, `load_forearm_vertices` and `load_forearm_vertex_colors` rewrite `<sid>_forearm_mesh_bpa.obj`, `_vertices.npy` and `_colors.npy` beside the PLY whenever the PLY is newer, and it is on all 11. The preview shows byte-identical results on all 10 (ST18-01 uses delaunay, so its `.obj` files are not rewritten), and the ST13-01 scratch copy shows the same. So bytes stay, file times move, and OneDrive re-syncs them.
- **P2, cleaning: `clean_task_outputs` is safe, but forced stages are not.** It unlinks only the file paths passed to it and skips folders. No `rmtree` exists in `src` or the workflow, and the other `unlink`s are temporary files, one curve run file and one legacy report. `1_manual_settings` writers are the four window flows, all bypassed. `4_cross\10_touch_response_curves*` writers are only the curve task, disabled. **But `load_boundary_records` finds methods by listing folders**, so in place `spatial_extract_rf_profiles` and all three `spatial_compare_*` stages would process `area_curve` and `nested_levels` and overwrite their outputs, and `spatial_compare_boundaries` then raises `no overlay dash style`. Reproduced on a scratch copy, folder `discovery_repro\`: profiles wrote 46 files in each of the two folders; compare wrote 79 in each, then raised. The Stage 1 pass could not see this: its copy held no such folder. The fresh folder removes the problem. An in-place rerun would bring it back.
- **P3, passed.** No external builder or curve code tests a file time on anything rebuilt: no `st_mtime` or `getmtime` in `valid_touch_rebuild`, `stg_common`, `vt_compute`, `cs*`, `fs*`, `sb_compute` or `rfb`. `touch_labels_vs_measured.py:204` records times of the aggregated CSVs only. The 13 pinned inputs live under `<INV>`.
- **P4, passed at 13:13.** All 15,552 files opened exclusively with no lock. The only Python process then running was another agent's `04_render_frames.py`, Idle. No viewer on `4_analysed`.
- **Sync client: attached.** `<DATA>` lies in `<cloud folder> - <university>\_Teams\Social touch Kinect MNG`, a synced SharePoint library (`SocialtouchKinectMNG10`), and OneDrive is running. Team members see this library. Expected, not measured: the rename goes up as a folder move across 15,552 items, and the rebuilt tree then uploads as new files, about 20 GB. The longest path is 296 characters and the rename adds 21.

**Dependencies on what stays only in the backup.**

| Reader | Reads | Effect after the rename | Action |
|---|---|---|---|
| `tests/test_firing_results_unchanged.py:32-35` | `4_analysed\4_cross\10_touch_response_curves_valid` | Hard-coded in a test, with a `skipif` on the missing folder, so its delivered-run tests would skip silently | Points at the backup; a missing folder raises (Decision 12, 13:24) |
| `figures/figure_run_settings.py:15,40-41` | `4_cross\..._valid`, `..._map_outcomes` | Default settings in code. The older 16-outcome gallery raises or misreads when rebuilt with no settings file | Report; not needed by this plan |
| `figures/build_galleries.py:61` | `4_cross\10_touch_response_curves` through `analysed_dir` | Old gallery builder loses its tables | Report; not needed by this plan |
| `configs/touch_response_figures_contact_speed.yaml:3-4`, `..._fall_speed.yaml:3-4` | `firing_dir`, `map_dir` under `4_cross` | Config names the path | Change to the backup's absolute path at the rename |
| `cs7_compare.py:14`, `fs7_compare.py:13` (outside the repository) | `4_cross` curve folders | Finished comparisons; would raise if rerun | Report; not rerun |
| Phase 6 Q5 | Current curves, old depth | New report script | Reads the backup's absolute path |
| 13 pinned lines, curve and group-curve configs, `refs_masks*`, `moving_window*`, group viewer config | All under `<INV>` | None. `method.name: area_curve` is a cache key, not a folder | None |
| Phase 5 builders (`stg_common`, `touchdata`, `export_touch_features`, `stg_footprint`) | `10_map_single_touch`, `20_compute_series` with its population cache, `10_prepare_sessions` | Rebuilt by this run. None reads a boundary folder: area curve runs from `rfb\methods\area_curve.py` | Confirm the population cache exists for all 11 after the run |
| AnalysisRunnerGUI, boundary consumers | `load_boundary_records` lists what exists | `area_curve`, `nested_levels` simply absent | None |

**What a user no longer finds in `4_analysed` after the rename:** Area curve is the researcher's current perimeter method, and its pipeline folders, `area_curve` and `nested_levels` in `50_extract_boundaries`, `60_extract_rf_profiles` and `60_compare_*`, all 11 sessions, stay only in `<DATA>4_analysed - backup - 2026-11-04\2_spatial\`. Also there only: `4_cross\10_touch_response_curves*` (7 folders) and `0_foundation\10_summarize_blocks`. The curves' own perimeters are unaffected: they live under `<INV>`.

**Superseded at 13:24: nothing is copied; ST13-01 is rebuilt. Kept as the record of why a copy would have saved little.** What could have been copied from the ST13-01 scratch pass (13:02):
- *Code:* the pass ran after `26647dd` (10:42). `git diff 26647dd d60afc0` on `src` and `configs` is empty. Since then only `group_compare*.py` changed in `src`, which no stage imports. A change to `src` in this phase would void the copy.
- *Copied, 12 files:* `<sid>_prepared.csv`, `<sid>_series_augmented.csv`, 10 `<family>\<sid>_semicontrolled_touch_summary.csv`. No reference to scratch inside them, by byte search. About 95.8 s saved of the 341 s.
- *Cannot be copied, stored references:* the 4 single-touch stores and `single_touch_rf_summary.json` name the scratch PLY and blocks folder; the population cache holds `depth_field_paths` into scratch.
- *Cannot be copied, staleness chain:* single-touch maps run again, so the SLIM cache's stored `rf_npz_mtime` would be older than the map and `forearm_slim_uv.py:1149` raises. Baseline, response fields, boundaries and profiles follow.
- *Cannot be copied, pooled scales:* boundary composites (`render_global_composites`), radar `global`, both tuning stages and every cross-session stage compute scales from their input list, so they run on all 11. `gesture_type_summary.csv` is rewritten from the sessions in the run, so a 10-session run would drop ST13-01.
- *Mechanism, no change to `src`:* two runs of the workflow script on all 11 sessions. Run A: prepare, series and features with `force_processing: false`. ST13-01's copies read as up to date and the other 10 have no output, so exactly 10 get built, which a check after the run confirms by file time. Run B: those three `bypass: true`, everything else forced on 11. Session count is 11 in every task, and 10 built in Run A; a subset list would break the summary above.

**Tasks as rewritten for the fresh folder.** 4.1 applies to the rebuild's size only, since a rename uses no space. 4.2 is the rename, raising if the destination exists and stopping on a locked file, then a new empty `4_analysed` and `1_manual_settings` copied with times and hashed against the backup. 4.4 is one config, all 11 sessions, forcing every task it runs. 4.9 compares all 11 with the backup, and ST13-01 with the scratch pass too. 4.10 reads the backup and the sidecars.

- [x] 4.1 Measure: `<DATA>4_analysed` is 20 GB, 15,552 files, and F: has 332 GB free (measured 2026-11-04). Repeat immediately before copying. **Raise if free space is under 3 × the size of `4_analysed`** (the copy, a rebuild of similar size, and Phase 5 tables and group maps). The factor is a proposal.
  - *2026-11-04 13:35:* `4_analysed` 21,108,032,706 bytes, 15,552 files; F: 346,160,193,536 bytes free, above 3 x the size. Measured.
- [x] 4.2 Copy to `<data root>/4_analysed - backup - 2026-11-04`, same naming and whole-tree layout as `4_analysed - backup - 2026-10-02`. Raise if the destination exists. Use `robocopy /E /COPY:DAT /DCOPY:T /R:1 /W:1 /XJ`; any exit code ≥ 8 fails. File times must survive (`docs/claude/architecture.md`).
  - *Replaced by the rename (Decision 12, 13:07). Done 13:35:40.* All 15,552 files opened exclusively with none locked just before it. `[IO.Directory]::Move` on the same volume; the destination did not exist. Backup after it: 15,552 files, 21,108,032,706 bytes, equal. New empty `4_analysed` with `1_manual_settings` copied: 39 files, 13,524,096 bytes, hash, size and time equal to the backup's. OneDrive's pause is the researcher's and was not verified here.
- [x] 4.3 Verify file count and total bytes on both sides, by Python walk. Any mismatch stops. Also write a file list with SHA-256 of `1_manual_settings`, `4_cross\10_touch_response_curves*`, `3_merged` session roots and the frozen tables.
  - *13:32:* `runecords\*_before.csv` under `<REVIEW>depth_along_normal_rebuild_2026-11-04\`: 32 sidecars; 46 other session-root files, 14,089,957,280 bytes; 8 pinned files from 13 lines, each matching its pin; 4,829 protected files in the old tree (manual settings, `area_curve`, `nested_levels`, `4_cross` curves), 2,922,581,929 bytes; list of all 2,649 files of `3_merged`. Hashes taken before the rename.
- [x] 4.4 Write `configs/analyse_workflow_processing_rebuild_2026-11-04.yaml` from the committed DAG by ruamel, with only these differences:
  - *Done 13:33.* Split into two configs at 13:31 because of the 15:30 deadline (orchestrator, the researcher's priority): `analyse_workflow_processing_rebuild_2026-11-04_foundation.yaml` (prepare, series, features) and `..._spatial_figures.yaml` (the rest, with those three and the four window tasks bypassed). Viewer config: `analyse_workflow_viewers_rebuild_2026-11-04.yaml`, all 11. Preflight: camera, SLIM config and stroke axis exist for all 11.
  - *Correction:* `40_tune_rf_contours` holds files for ST13-01 and ST13-02 only. They are not needed, since all three boundary nodes have `use_tuned_params: false`; the preflight raises if that changes.
  - *Parallel sessions:* no stage in scope has a setting for them. The one `max_workers` belongs to `spatial_tuning_rf_metrics`, disabled here. So all stages run one session at a time.

| Tasks | Setting |
|---|---|
| `touch_prepare_sessions`, `touch_compute_series`, `spatial_map_single_touch`, `spatial_precompute_slim_uv`, `spatial_map_baseline`, `spatial_build_response_fields`, `spatial_extract_boundary__{radial,gradient,inflection}`, `spatial_extract_boundaries`, `spatial_compare_boundaries`, `spatial_compare_proximal_distal`, `spatial_compare_tap_stroke`, `spatial_extract_rf_profiles`, `stimulus_extract_features`, `stimulus_render_radar`, `stimulus_compare_sessions`, `stimulus_response_tuning`, `stimulus_response_instruction_tuning`, `cross_render_sessions` | `enabled: true`, `force_processing: true`, `bypass: false` |
| `spatial_set_camera`, `spatial_configure_slim_uv`, `spatial_configure_stroke_axis`, `spatial_tune_rf_contours` | `enabled: true`, `bypass: true`; `interactive: false` where the option exists. Bypass makes the runner skip the flow, so no window can open |
| `touch_summarize_blocks` and all out-of-scope tasks, including `cross_touch_response_curves` | `enabled: false` |

  Before running: bypass does no file check, so a preflight confirms that `1_manual_settings` has camera, stroke axis, SLIM config and tuned contour files for all 11. Boundaries read tuned JSONs independently of the flag (`analysis_workflow_processing.py:652,671`).
- [x] 4.5 Print the DAG plan's statuses and confirm every row above is as intended, and `input_count` is 11. `discover_input_items` skips a session silently, so raise unless exactly the 11 are found.
  - *Done 13:33*, from a no-op run of the real execution core on both configs: exit 0, exactly 11 sessions, every row as intended, no `SKIPPED_DEP`.
- [x] 4.6 Run `scripts/analysis_workflow_processing.py` with the rebuild config (`args.dag_config`, `:1919-1925`) in env `social-touch-analysis`, as a background process at Idle priority (PowerShell `PriorityClass = 'Idle'` on the started process; children inherit). No worktree, so import shadowing does not apply. Log start, end, per-task time from the run's events, and peak Python process count sampled every 60 s. If peak exceeds 12, stop and lower it. Handover's 1 to 1.5 h is unmeasured; the measured time replaces it.
  - *Changed at 13:31 for the researcher's 15:30 deadline: order only.* Foundation first, then spatial and figure stages. Limit for today 16 total, set by the orchestrator, 3 for these stages; they run serially, 1 process.
  - *Foundation, 13:35:59 to 14:05:18:* exit 0, 1761 s, 11 sessions. Compared at once with the backup, old-named columns of prepared, series and all families: 132 files, 405,602,544 values, 0 different. `FOUNDATION_READY.txt` written 14:07:39. Touches per session (feature file): ST13-01 576, ST13-02 262, ST13-03 328, ST14-01 242, ST14-02 754, ST14-04 135, ST16-02 755, ST16-03 88, ST16-05 1983, ST18-01 1836, ST18-04 213.
  - *Spatial and figure stages started 14:07:40.*
  - *Spatial and figure stages, 14:07:40 to 16:29:48:* exit 0, 8522 s. With the foundation, 10,283 s (2 h 51 min) measured, serial, sharing the machine with the curve runs, against the handover's unmeasured 1 to 1.5 h. Slowest: boundary inflection 1644 s, prepare 1294 s, single-touch map 979 s, boundary radial 946 s. Per-task times: `run	ask_times_*.csv`.
  - *Workers:* this rebuild peaked at 2 Python processes (run and conda wrapper) plus the task library's server, all Idle in every sample. Not Idle: the firing test's pytest processes, started at Normal at 13:37, in 2 samples. The orchestrator's 13:31 sample at Normal is most likely the conda wrapper of the hash record (inferred; not read at the time). The machine total peaked at 28 Python processes at 14:55, from the curve runs. No window from this run. File: `run\process_samples.csv`.
- [x] 4.7 Exit code must be 0 and every enabled task completed. Each expected output is newer than the run's start, listed by `LAYOUT` folder.
  - *Done 16:31.* Both runs exit 0, every enabled task completed, bypass as intended. 11,207 files in the 17 rebuilt stage folders; none older than its run's start. Population caches exist for all 11.
- [x] 4.8 Run the viewers DAG with only `explore_precompute_caches` enabled (`max_workers: 1`). Viewer tasks stay disabled, so no window opens. Playback and population caches rebuild when next loaded; those built during the run are checked to hold `contact_depth_along_normal_mean` where features are present.
  - *Done 16:34:54*, exit 0, 11 explorer caches in `9_viewer`, with a new viewer config because the committed one names ST14-02 only. Explorer caches hold no feature columns, so the check for `contact_depth_along_normal_mean` applies to the 11 population caches, which hold it (schema 8, 18 new features). Playback caches are not rebuilt until next loaded (the backup held 9).
- [x] 4.9 Compare with the backup, per session: old-named columns of `3_stimulus\10_extract_features`, arrays of `10_map_single_touch`, `20_precompute_slim_uv`, `40_build_response_fields`, boundary outputs. **Map values are expected unchanged, and this is what verifies it.** Any difference: stop before Phase 5, and trace it as in 3.5.
  - *Done 16:41.* All 17 stage folders, all 11 sessions, every file. **No numeric difference in any old-named column, map, flattening, response field or boundary.** File: `run\comparison_backup.csv`; evidence per class: `run	race_differences.txt`.
  - Equal: CSV columns 494,112,892 values; NPZ arrays 4,833,658,386 values; 7,582 PNG figures including every pooled-scale one on 11 sessions; population-cache old features 1,914,924 values.
  - Non-equal, each traced: `source.commit` in 44 store metadata (code commit, the only key that differs); `ply_mtime`, `rf_npz_mtime` in 22 rows (stored file times); `cache_schema_version`, `feature_names`, `feature_matrix` in 33 rows (schema 7 to 8, 18 new features, old features equal); 33 SLIM QC PNGs differing only in the bottom 2.3% of the image, where the footer's time stamp is (by position on all 33; content seen on one in Stage 1); 987 SVGs equal after removing dates and generated ids; 48 text files with `created_at`/`completed_at` only, and `n_features` 12 to 15 in the tuning sentinel (new-depth feature added by 2.3).
  - Only in the fresh folder: 496 files, the new-depth radar, tuning and comparison groups. Only in the backup: 4,736 files of `area_curve` and `nested_levels`, 2 of their methodology files, 9 playback caches. No extra, missing or unreadable column.
  - *ST13-01 against the scratch pass (16:42):* all data equal; `run\comparison_st13_01_scratch.csv`. Differences: stored scratch paths and time; 268 figures and 20 instruction-tuning tables with pooled scales or category lists, which were one-session in the pass and equal the backup here; 80 vector figures' dates. This settles the pooled-scale cause left open in Stage 1.
- [x] 4.10 Re-hash the protected list of 4.3; any change stops.
  - *Done 16:46:19.* 32 sidecars: 0 differ in bytes, 32 new file times, as allowed. 46 other session-root files, 8 pinned files, 4,829 protected files in the backup: 0 changed. `3_merged`: 2,649 files, 32 changed, 0 outside the sidecars. Backup: 15,552 files, 21,108,032,706 bytes, 0 changed.

**Files Modified:**
- `configs/analyse_workflow_processing_rebuild_2026-11-04.yaml` — new
- `scripts/compare_analysed_with_backup.py` — new, used by 4.3, 4.9, 4.10
- `configs/analyse_workflow_processing_rebuild_2026-11-04_foundation.yaml`, `..._spatial_figures.yaml`, `configs/analyse_workflow_viewers_rebuild_2026-11-04.yaml` — new; replace the one config named above
- `configs/touch_response_figures_contact_speed.yaml`, `configs/touch_response_figures_fall_speed.yaml` — `firing_dir`, `map_dir` point at the backup
- `tests/test_firing_results_unchanged.py` — folder path, missing folder raises (Decision 12, 13:24): 7 passed against the backup, 1 skipped (`RUN_FULL_FIRING_RERUN`)
- Outside the repository: `<REVIEW>depth_along_normal_rebuild_2026-11-04\` (`run\`, `slim_preview\`, `discovery_repro\`; the last two safe to delete)

**Dependencies:** Phase 3 passed

### Phase 5: New-depth curves in new folders
**Goal:** The 13 outcomes on new depth, kept and excluded, with no existing folder or table changed.

Script folder: `<INV>stats_design\touch_response_curves_input_depth_along_normal\` (`code\`, `logs\`, `README.md`). Groups: `<INV>moving_window_k30_fullrange\similarity_boxes_depth_along_normal\` and `..._groups\`, and each with `_flagged_excluded`. Results: `<DATA>4_analysed\4_cross\10_touch_response_curves_depth_along_normal\`, `10_touch_response_curves_map_outcomes_depth_along_normal\`, and each with `_flagged_excluded`. Inputs reused by hash: `touch_response_curves_input\touch_table_7156.csv`, `touch_response_curves_input_fall_speed\per_tap_fall_speed.csv`, `touch_response_curves_input_contact_speed\per_stroke_contact_speed.csv`.

- [x] 5.1 `dn1_touch_depth.py`: from rebuilt series CSVs, per touch of the 7156, on the integer key: `touch_depth` recomputed, `touch_depth_along_normal`, `n_contact_frames`, `n_flagged_frames`, and `touch_depth_along_normal_flagged_excluded`, read from `contact_depth_along_normal_unflagged_mean` in `<DATA>4_analysed\3_stimulus\10_extract_features\mean\`. This script does not recompute the flag rule (Decision 11). It joins by touch key, raises on a touch with no summary row, and keeps an empty mean empty. **Control:** recomputed old depth reproduces frozen `touch_depth` on all 7156, or the difference halts this phase. Count touches containing a flagged frame per neuron × contact type (Decision 2) and print before anything else.
- [x] 5.2 `dn2_valid_groups.py`: valid touches by the new rule; compare with `similarity_boxes_contact_speed_groups\valid_touches.csv`, printing each gained or lost touch. Report the count; no count is expected in code. Boxes come from `fs2_valid_groups.build` unedited, with ±25 mm/s, ±0.5 mm, ±100 mm², overlapping at half a width, and no minimum. Print groups and boxes under 10 touches.
- [x] 5.3 Check, by following imports, what `valid_touch_rebuild`, `stg_common` and `vt_compute` read from the data root. Expect the frozen per-touch matrices. Phase 4's unchanged maps are what makes them still valid; if any of these reads a rebuilt file, confirm it was unchanged.
- [x] 5.4 `dn3_perimeters.py`: if the valid list is identical to the current 7145, reuse `refs_masks_contact_speed.npz` by hash with no perimeter change, and assert firing columns equal the contact-speed table. If different, rebuild following `cs3_perimeters.py`, with its controls; report neurons affected, as perimeters are known to be fragile (ST18-01, ST13-02, ST14-04, ST13-01). Write `touch_table_depth_along_normal_<n>.csv` and its `.sha256`, mode `x`.
- [ ] 5.5 `dn4_group_maps.py`, following `cs4_group_maps.py`: references, group maps, 6 map outcomes, `median_depth_along_normal`. Maps with the same members are read from existing caches by hash. Up to 12 workers, Idle priority. Time unmeasured: the last run took 2146 s for 2400 new maps, and new depth's wider range is likely to create more groups (plausible). Run `sample` first and print an estimate.
- [ ] 5.6 Excluded variant: repeat 5.2 to 5.5 with `touch_depth_along_normal_flagged_excluded`, as read in 5.1. A touch with an empty mean has every row excluded and is invalid. A touch with every contact row excluded but a no-contact 0 left has a mean of 0, and is invalid by `> 0`. Both are counted and named, separately. Whole touches are not otherwise removed.
- [ ] 5.7 Configs, by copying contact-speed ones with ruamel, new file names: `touch_response_curves_depth_along_normal.yaml`, `touch_response_group_curves_depth_along_normal.yaml`, `touch_response_figures_depth_along_normal.yaml`, and `touch_response_curves_depth_along_normal_flagged_excluded.yaml`, `touch_response_group_curves_depth_along_normal_flagged_excluded.yaml`. Depth keys name the new columns; the excluded variants name `touch_depth_along_normal_flagged_excluded`, the table's copy of `contact_depth_along_normal_unflagged_mean`. New SHAs, counts, `expected_blank` and `n_groups` come from 5.4 and 5.5. Figure text must state: curves use new depth; map weighting and perimeters use old; pressure and MOS use old; new depth is overlap between rigid models. Figure example numbers are from this run.
- [ ] 5.8 Run `scripts/run_touch_response_curves.py <folder> --config ...` and `scripts/run_touch_response_group_curves.py run <folder> --config ... --workers 10`, seed 20261101. These two folders are not in `output_dirs.LAYOUT`, as with `*_contact_speed` (state file item 16). The existing-output check must not need forcing: new folders.
- [ ] 5.9 Build the gallery for the kept variant in `<REVIEW>touch_response_curves_gallery_2026-11-02\all_13_outcomes_depth_along_normal\` via `TOUCH_RESPONSE_FIGURE_SETTINGS`. Claim check and sentence check must pass. The excluded variant gets tables and sentences only.
- [ ] 5.10 Re-hash frozen tables and the 13 pinned inputs; run `tests/test_firing_results_unchanged.py`.

*2026-11-04 afternoon, the researcher and the orchestrator: flagged-ignored runs (5.6) and old-against-new comparisons are out of the 15:30 goal; two pages come first. 5.1: 7156 touches, 512 differ, largest 1.8e-15 mm. 5.2: 7145 valid, 0 gained, 0 lost; old-depth groups and axes reproduce; 10845 new groups. 5.3 result: a read trace on ST16-05 opened no file under the data root while building group maps; they read frozen per-touch matrices and references. 5.4: perimeters reused by hash, every contact-speed column equal. Map curves run per neuron, fewest groups first, and are joined by `dn4_group_maps.py combine`, which checks the join against each neuron's summary.*

**Files Modified:**
- 5 new YAML configs in `configs/`
- `tests/test_depth_along_normal_configs.py` — new
- Outside the repository: only the new folders named above

**Dependencies:** Phase 4 passed

### Phase 6: Old-against-new report
**Goal:** Answer each question per neuron × contact type, tied to a file and a worked example.

Folder: `<REVIEW>depth_along_normal_report_2026-11-04\`, with `README.md`, tables and `code\dn7_report.py`. Reads tables only; computes no fit. Plain words, no internal labels, every path absolute. No statement about kinds of neuron.

Required statements, at the top:
- "New depth is overlap between rigid models, not how far the skin was pressed."
- "Curves use new depth. Map weighting and perimeters use old depth."
- "Pressure and MOS use old depth."

| Q | Question | File | Content |
|---|---|---|---|
| 1 | Does old depth reproduce? | `q1_old_depth_reproduction.csv` | Touches compared, equal, largest difference; ST13-01 trace from Phase 3; backup comparison from 4.9 |
| 2 | How much is flagged? | `q2_flagged.csv` | Per neuron × contact type: contact frames, flagged frames, share, flagged no-contact frames removed, touches, touches containing a flagged frame, touches losing all rows, touches whose depth moved only because of flagged no-contact frames, per reason. Counts read from the series CSV's `contact_depth_along_normal` and `contact_depth_along_normal_unflagged`. Totals on 7145, 7156 and aggregated against `_unified.csv`, explaining why 0.73%, 0.92% and 1.45% differ |
| 3 | How strongly are depth and area linked? | `q3_depth_area_association.csv` | Per neuron × contact type: `n`, Spearman ρ old and new, Pearson on mm, "strong" marked *(proposal)*. List of those at or above the threshold, with the rank follow-up proposed |
| 4 | How many boxes fall under 10 touches? | `q4_boxes_under_10.csv` | Per neuron × contact type, boxes and distinct groups, old and new; new total. States no box was removed |
| 5 | How do the curves change? | `q5_curves_old_new.csv`, `q5_flagged_kept_excluded.csv` | Per neuron × contact type × outcome × dimension: shape, fit, prediction under old, new kept, new excluded. Tally of highest dimension. Curves of velocity and area are listed separately, since touch lists and boxes can move them |
| 6 | How many valid touches? | `q6_valid_touches.csv` | Counts against 7145, and each gained or lost touch |
| 7 | Where do the missing frames go? | `q7_missing_frames.csv` | From 3.9 |
| 8 | What did the rebuild take? | `q8_run.csv` | Measured time, peak workers, per-task time, against the handover's estimate |

Worked examples in the README:
- **Extreme:** ST14-02, block 2, trial 3, touch 11, frame 879: old 10.59 mm, new 39.63 mm, not flagged. **This is extreme**; the typical whole-hand largest gap is 13.3 mm (subagent recheck). Show the same touch's frames from `series_augmented.csv`, then its touch depth under both.
- Q3 and Q5: one neuron × contact type each, with the row quoted and its file.

- [ ] 6.1 Write `dn7_report.py`; every printed number is read from a table.
- [ ] 6.2 Write `README.md` and tables.
- [ ] 6.3 A fresh subagent recomputes five numbers chosen at random from the source tables.
- [ ] 6.4 Update docs (Documentation Plan). Move this plan to `active/` at branch opening and to `completed/` at finish.

**Files Modified:**
- `docs/touch_response_curves/README.md`, `docs/development/plans/active/touch-response-curves-state.md`, `docs/claude/architecture.md`

**Dependencies:** Phase 5

---

## Testing Plan

### Unit Tests
- [ ] `test_non_feature_columns.py`: each new column produces no aggregation in `StatisticalExtractor`, `_extract_statistical_batch` or the IFF-windowed path; `implausible_geometry_reasons` as all-empty float produces none; existing `contact_depth_mean` still produced.
- [ ] The guard raises on `implausible_geometry_mean`, `contact_depth_along_normal_no_value_count_max`; passes `contact_depth_along_normal_mean`, `contact_depth_mean`.
- [ ] `test_contact_depth_along_normal_preparation.py`, known answers:
  - Twin overwrites new depth, empty rows stay empty, twin dropped.
  - Missing new twin raises, naming it.
  - `contact_from_1khz: false` interpolates it linearly; twin excluded from features.
  - Zero row stays 0.
- [ ] Clamp: negative `contact_depth_1khz` sets depth, area and new depth to 0 (extends the case at `test_contact_from_1khz_preparation.py:161`); negative new depth raises and leaves no output.
- [ ] Old depth output identical with and without the new columns on a fixture; pressure and MOS values unchanged when new depth is changed (Decision 1).
- [ ] `resolve_contact_from_1khz` still refuses other keys.
- [ ] `test_depth_along_normal_catalogue.py`: all six sites name it; the DAG parses with ruamel; `contact_depth_mean` limit at old values; new limit distinct.
- [ ] `test_population_cache_stage3_staleness.py`: newer stage-3 CSV gives a miss; older gives a hit; old schema version gives a miss.
- [ ] `test_depth_along_normal_configs.py`: each new config loads with the strict reader; depth keys name new columns; the diff from contact-speed configs touches only allowed keys; hashes match the files; existing configs carry their original SHAs.

- [x] `test_contact_depth_along_normal_unflagged.py`, known answers: flagged Kinect row; filled row between flagged and unflagged; filled row between two unflagged stays; two blocks adjacent, in both directions; flagged no-contact zero leaves the mean; row with no number stays empty; missing flag raises; invalid flag raises; rows out of time order raise; both 1 kHz paths; old and new depth and every other column byte-identical with and without the column.
- [x] `test_depth_along_normal_unflagged_consumers.py`: six catalogue sites; shipped DAG does not name it; guard passes it and catches flags and counts.
- [x] Each radar, comparison, cross-neuron, tuning and spatial tuning renderer states the rigid-model caveat on depth along the normal, and adds nothing on old depth.

### Integration Tests
- [ ] A synthetic session through prepare, series and extraction: expected `contact_depth_along_normal_mean` equals old-rule arithmetic with a 0 per no-contact frame.
- [ ] Existing curve integration tests on the shipped configs pass unchanged.
- [ ] Full suite against the baseline of 1.1: no new failure.
- [x] Prepare, series and all ten families on a session holding a touch with every row excluded: empty cell in each family, not 0, and no crash; `contact_depth_along_normal_unflagged_mean` matches hand arithmetic.
- [x] A radar, a comparison and a tuning config naming the column run to figures on summaries with an empty value.
- [x] Read-only check on ST13-01: share of rows emptied; columns compared with the code at `fef07d6` (Phase 2b).

### Manual Verification
- [ ] Phase 3 `comparison.csv` read in full.
- [ ] A window count of zero during the rebuild, confirmed from the run log with no GUI task started.
- [ ] Gallery opened once; figures state new depth.
- [ ] Report recheck, 6.3.

### Edge Cases
- [ ] Touch with one Kinect row: new depth treated as old.
- [x] Touch with every row excluded: blank in `_mean`, never 0.
- [ ] Touch with every contact row excluded and a no-contact 0 left: mean 0, invalid, counted apart from the blank ones (5.6).
- [ ] A session with no flagged frame: reasons column all empty.
- [x] Filled row between flagged and unflagged Kinect rows: excluded.
- [ ] Neuron × contact type with constant depth: ρ not computable, reported so.
- [ ] Touch mean above the 40 mm limit: reported, not clipped.

---

## Documentation Plan

- [ ] `docs/touch_response_curves/README.md`: new depth runs, what uses which depth, and that the excluded runs read `contact_depth_along_normal_unflagged_mean`.
- [ ] `docs/development/plans/active/touch-response-curves-state.md`: inputs table and current results.
- [ ] `docs/claude/architecture.md`: non-feature column module; 9_viewer versus sidecar caches.
- [ ] `touch_response_curves_input_depth_along_normal\README.md`: definitions, counts, controls, in the style of the contact-speed README.
- [ ] Inline comments: why new depth stays out of the clamp mask.
- [ ] Top-level `README.md`, `CLAUDE.md`: no change needed. No new command for regular users.

---

## Rollback Plan

**Hard limit.** `<overnight folder>\backup_before_rerun\` must not be written to or deleted, in any phase or rollback. Read only.

1. **Code:** revert the phase's commit on `feature/contact-depth-along-normal`, or abandon the branch. Base branch is untouched.
2. **Before Phase 4:** nothing in the data root has changed. Delete the scratch folder if wanted.
3. **After Phase 4:** rename the fresh `<DATA>4_analysed` aside, for example to `4_analysed - rebuilt - 2026-11-04`, then rename `<DATA>4_analysed - backup - 2026-11-04` back to `4_analysed`, and verify count and bytes against the record from before the first rename. Nothing is deleted; deleting the set-aside folder is the researcher's call. Restored file times are older than `3_merged`, so stages read as stale again. An in-place rerun on the restored tree meets the method-folder problem in Phase 4, P2.
4. **After Phase 5:** delete only the new folders named in Phase 5. Existing folders and tables are byte-checked and unaffected.
5. **Data considerations:** no migration. `3_merged` isn't changed by this plan. To roll back `3_merged` itself, use the producer's `ROLLBACK.md`, which is a separate decision. After that the code from this branch would raise on the missing twin, as intended.

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Old features don't reproduce because code moved since 10-04 | Med | High | Stop condition 3.6; trace on backup input (3.5) |
| SLIM UV rerun isn't identical, moving all map geometry | Med | High | Measured on ST13-01 before any rewrite (3.8); stop if unexplained |
| SLIM fails on a session (earlier failure on ST13-02) | Low | High | Per-session configs; task failure gives exit 1; backup holds the old cache |
| Bypass vouches for a manual file that is missing | Low | High | Preflight in 4.4 |
| Force rewrites something outside scope | Low | Med | Protected file hashes before and after (4.3, 4.10) |
| Valid list changes and flips fragile perimeters | Med | Med | Reported per neuron, with the known fragile ones named; controls from `cs3` |
| New depth's range multiplies groups, and map time grows | High | Med | Time sample first (5.5); same-member maps reused; 12 workers |
| Boxes under 10 touches give weak curves | High | Med | Count reported (Decision 7); nothing filtered |
| A reader expects a fixed depth range elsewhere | Med | Low | Old figures stay on old depth; new limit is its own, labelled a proposal |
| New depth read as indentation | Med | High | Required statements in the report and figure text; the label says depth, so the figure text must carry the caveat |
| Placement error drives new depth (plausible, per the handover, about half of fingertip and three quarters of whole-hand overlap) | Med | High | Stated in the report; flags reported both ways; not "improved" force curves |
| Slope inflation on curved arm (1 mm at 80° read 3.53 mm on a synthetic cylinder) | Med | Med | Stated in the report; depth-area association shown (Q3) |
| Stale population cache missing new features | Med | Med | Cache check extended and version bumped (2.6) |
| Disk short during the rebuild | Low | High | Free space raise before copying (4.1) |
| OneDrive re-syncs the rename and uploads about 20 GB of rebuilt files to a shared library | High | Med | Reported before the rename; timing is the orchestrator's and the researcher's call |
| A folder in the backup is needed and looks missing from `4_analysed` | Med | Med | Dependency list in Phase 4; configs naming a path move to the backup path |
| A test skips silently once its folder moves (`test_firing_results_unchanged.py`) | High | High | The test points at the backup and raises on a missing folder (Decision 12, 13:24) |
| A forced stage on a tree holding `area_curve` overwrites it and raises | High if in place | High | Fresh folder; reproduced in `discovery_repro\` |
| PC needed during long runs | Med | Low | Idle priority, ≤ 12 workers |

---

## Timeline

| Phase | Estimated Effort | Dependencies |
|---|---|---|
| Phase 1 | Half a day of agent work | None |
| Phase 2 | 2 hours | Phase 1 |
| Phase 3 | 1 to 2 hours running, more if differences need tracing; SLIM time unmeasured | Phase 2 |
| Phase 4 | Copy under 1 hour for 20 GB (estimate); rebuild **unmeasured** (handover's 1 to 1.5 h is unmeasured, and does not include SLIM reruns) | Phase 3 |
| Phase 5 | Hours; group maps unmeasured, measured by sample at 5.5 | Phase 4 |
| Phase 6 | Half a day | Phase 5 |

---

## References

- Handover: `<overnight folder>\HANDOVER_for_analysis_repo.md`; `rerun-handover.md`, `rerun_verify_flagged.csv`, `ROLLBACK.md` in the same folder.
- Curve state: `docs/development/plans/active/touch-response-curves-state.md`, `touch-response-curves-handoff-2026-11-03.md`.
- Contact-speed input method: `<INV>stats_design\touch_response_curves_input_contact_speed\README.md`.
- Depth code check: `<REVIEW>depth_force_investigation_2026-11-03\touch_depth_code_check\README.md`.
- Producing code: branch `feature/contact-depth-fixed-direction`, worktree `<projects folder>\social-touch-depth-wt`. Not merged or pushed.
- Guides: `<claude config folder>` 01, 02, 03, 05. Repo rules: `docs/claude/fail-fast-pipeline.md`, `docs/claude/yaml-handling.md`, `docs/claude/authorship.md`.
