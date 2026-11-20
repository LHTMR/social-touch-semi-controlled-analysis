# Port the groups-of-5 analysis chain from the sandbox into the repo

**Date:** 2026-11-20
**Status:** In progress, Phase 0 done 2026-11-20 (see Phase 0 results)
**Base Branch:** bas1l/feature-groups-of-5 (identical to dev at 71c5d20; all work happens on this branch)
**Scope:** blueprint blocks 1 to 3 (single touches, global RF per neuron x contact type, groups-of-5 outcomes and equation search). Block 4 (stroke direction) is cancelled and out of scope.
**Commit rule:** Conventional Commits, authored solely by the repository author. NO Co-Authored-By trailer (repo CLAUDE.md overrides the default attribution reminder).

---

## 1. Overview

**What:** Move the chain that produced the 2026-11-19 groups-of-5 result (22 neuron x contact type units, 1365 groups, 154 equation fits, 1995 shuffles) from sandbox folders under <figure-review folder> into the analysis repo as DAG stages with tests and configs.
**Why:** Today the production result depends on a scratchpad (rfb), path-injected sandbox modules that apply the 25% coverage rule, an old-velocity-era table builder that averages zero rows, and hard-coded F:/ paths. The repo has none of the chain (audit 2026-11-20: rules a to g all FAIL or are absent on dev).
**How:** Phase 1 ports faithfully (same rules as the 2026-11-19 run, 25% value kept as an explicit config value) and proves it with equivalence tests against the stored sandbox outputs. Phases 2 to 6 then apply the settled rule changes one at a time, each with its own tests and a recorded effect on a 2-unit smoke subset. Phase 7 is one full rerun from repo code with verification and a comparison page against the 2026-11-19 results.

## 2. Problem statement

- dev holds no group search, no small/large split, no zone firing, no group outcomes, no Python equation search. Inputs and rules live in sandbox code that was never reviewed as a package.
- dev still applies the 25% vertex-coverage rule (rf_population_heatmap.py:67-83, rf_boundary_preparation.py:210-216, rf_boundary_types.py:53 default 25.0, DAG min_overlap_pct: 25 at 6 nodes, vertex_threshold_ratio: 0.25 at 4 nodes) and nothing raises when it is active.
- dev's per-single-touch depth/area means include no-contact rows (extraction_pipeline.py:426-439); the sandbox table builder dn1_touch_depth.py:22-27 does the same.
- Validity (depth > 0, area > 0, velocity > 0) is only a count check on a frozen table (touch_response_curves/touch_table.py:106-124); velocity is computed only in sandbox scripts (fs1_fall_speed.py, cs1_contact_speed.py); retired names tap_approach_w100 / stroke_tangential remain in 4 live configs.
- Many repo configs hard-code sandbox paths (touch_response_curves_*.yaml, touch_labels_vs_measured*.yaml, group viewer config).

## 3. Goals

### In scope
1. Faithful port of the chain with equivalence tests (Phase 1).
2. Remove the 25% coverage rule everywhere in repo map code and DAG; the pipeline raises if any coverage / minimum-share rule is configured (Phase 2).
3. Per-single-touch depth and area means over contact rows only (Phase 3).
4. One strict valid-single-touch function, invalid ones listed with reason (Phase 4).
5. Velocity computed inside the repo: tap fall speed, stroke contact speed only; legacy velocity configs retired (Phase 5).
6. No sandbox paths in repo configs; explicit edge-case handling (Phase 6).
7. One full rerun from repo code, verify, comparison page against 2026-11-19 (Phase 7).

### Out of scope
- Block 4 stroke direction (cancelled 2026-11-20).
- Baseline per-single-touch curves and the Gaussian 7-term eqsearch family (blueprint decisions 5 and 14 open): src/analysis/touch_response_curves stays as is except config path/velocity clean-up in Phase 5 and 6; the other ~20 eqsearch modules are NOT ported.
- Clock-offset correction (decision 3), flagged-frame depth (decision 24), stroke-direction proximal/distal code removal.
- R, mgcv, splines, hinge shape, simulations on planted truth.

## 4. Success criteria

- [ ] Phase 1 equivalence: on the smoke units the ported stages reproduce groups.csv exactly (byte-identical), group maps to rtol 1e-6 with identical outline masks and areas, group_outcomes.csv to 1e-9 relative, and at least 2 equation fits (shape per feature, equation text, deviance scores to 1e-9) and 1 shuffle fit exactly.
- [ ] After Phase 2 the repo contains no code path that applies a minimum-share rule; configs with min_overlap_pct / vertex_threshold_ratio / minimum_share raise.
- [ ] Phase 3 to 5 each have a before/after ledger line (what changed on the smoke units) and tests.
- [ ] grep of src/, configs/, scripts/ finds no sandbox path (figure_review, <projects folder>) and no tap_approach_w100 / stroke_tangential outside configs/legacy/.
- [ ] Final run: 22 units, groups-of-5 tables, 7 outcomes per group, fits, 19 shuffles per tier B/C fit, verify.json passes, comparison page lists how many groups / shapes / outcomes changed versus 2026-11-19.

## 5. Definitions

- **Single touch:** one tap or one stroke (never bare "touch"). **Unit:** neuron x contact type; 22 units, each analysed alone.
- **Contact row:** a 1 kHz row with contact_area > 0.
- **Valid single touch:** depth > 0 AND area > 0 AND velocity > 0 (velocity = tap fall speed for taps, stroke contact speed for strokes); one function; missing value raises.
- **Coverage rule:** any rule that blanks a vertex because fewer than a share (or count above 1) of single touches pressed it. Production threshold = 1 (a vertex pressed by >= 1 single touch keeps its value). The 25% value exists only in Phase-1 legacy config.
- **Small / large:** single-touch area < 350 mm2 / >= 350 mm2. An outline needs >= 30 single touches (count, config value).
- **Group of 5:** exactly 5 valid single touches of one unit, disjoint from other groups of the unit, spread <= 50 mm/s velocity, <= 3.8 mm depth, <= 0.22 in log10 area.
- **Hotspot / start:** group outline starts at the highest smoothed vertex of the group map that lies inside the unit's small-contact FOOT mask. Large-contact outlines start at the area-weighted centre of the small-contact CORE.
- **7 outcomes per group:** mean IFF in core, mid ring (mid minus core), foot ring (foot minus mid) inside the group's own outlines; largest raw IFF per single touch averaged over the 5; core, mid, foot area.
- **Equivalence:** defined per artefact in section 8 (exact / tolerance stated).

## 6. Technical design

### Approach
Port bottom-up (libraries first, pipeline stages last), keeping each sandbox function's numerics unchanged in Phase 1 so equivalence is provable, then change one rule per phase. Dead sandbox code is excluded by evidence: run the sandbox smoke chain once under coverage.py (P0) and port only functions that executed; everything else (da_block.py, make_figures.py, sensitivity helpers not reached, covmatch, foot_dice, peak distance, coverage-matched variants, reference-outline dice) stays behind. Expected consequence: production group maps need NO per-unit reference pickle (references were only used for dice/peak outputs that are dropped); the only reference needed is the unit's small-contact foot mask from block 2.

### Alternatives considered
| Approach | Pros | Cons | Decision |
|---|---|---|---|
| Faithful port first, rule changes in later phases | equivalence provable; each change attributable | two passes over some code | Chosen |
| Port with rule changes applied immediately | one pass | nothing to compare against; cannot attribute shape changes | Rejected |
| Call sandbox code from the repo (sys.path) | no port | scratchpad dependency, 25% rule, hard-coded paths | Rejected |
| Port all eqsearch (27 modules, Gaussian 7-term) | one equation package | ~4400 lines, not used by the 154 fits, family question (decision 14) open | Rejected; port only shapes, grids, tie_rule, GridsConfig subset |
| Keep sandbox old/new scan branches (init_old / init_new) | matches sandbox | ST18-01 special-casing in production | Phase 1 only (frozen inputs); removed by Phase 6 |

### Module layout (all under src/)
| Module | Responsibility | In -> Out | Must NOT know about |
|---|---|---|---|
| analysis/equation_search/shapes.py, grids.py, tie_rule.py, config.py | 9 production shapes + flat, number grids, one-SE tie rule, typed config (GridsConfig subset) | config -> shape specs | groups, maps, paths |
| analysis/equation_search/glm.py, cv.py, terms.py, selection.py, fit_task.py, sensitivity.py | Gamma log-link GLM, folds, term search, <=1 pair term, nested held-out score, tiers, shares / GP ceiling if executed | (X, y, unit, outcome) -> fit dict | neurons' meaning, files |
| analysis/equation_search/chance_test.py | 19 shuffles, full selection redone, p = (1+#>=real)/20, seeded per (unit, outcome, k) | fit task -> perm fit | page |
| analysis/receptive_field_mapping/groups/search.py | validate, adjacency, bitmasks, bounds, constructive starts (m3/m4/m5/m6), ruin-and-recreate local_search, unit_seed (sha256 "neuron|contact type"), 50,000 steps | valid-touch features -> groups | maps |
| analysis/receptive_field_mapping/groups/group_map.py | mean of the 5 single-touch weighted maps at each vertex with count >= threshold (1), harmonic interpolation to 150x150, largest island, per-vertex count | single-touch maps + SLIM UV -> map, valid mask | outcomes |
| analysis/receptive_field_mapping/groups/outline.py | area-curve outline with optional allowed-start mask (grow); wraps dev's metrics/rf_area_curve_boundary.py smooth_nan / analyse_hill | map, valid, mask -> masks + status | where the mask came from |
| analysis/receptive_field_mapping/groups/outcomes.py | 7 outcomes, status per group (ok, no_value_inside_reference, outline_failed), missing counted never filled | group, masks, single-touch grid maps -> row | fitting |
| analysis/receptive_field_mapping/global_rf/{split.py, unit_map.py, small_large.py, outcomes.py} | 350 mm2 split, unit map per half, small start (highest smoothed vertex), large start (small-core centroid, raise if outside core), 7 outcomes with 2000-resample bootstrap | single-touch maps + table -> unit pickle / tables | groups |
| analysis/touch_analytics/single_touch/velocity.py (tap_fall_speed, stroke_contact_speed) | per-single-touch velocity from series CSV | series -> per_tap_fall_speed, per_stroke_contact_speed | table, validity |
| analysis/touch_analytics/single_touch/table.py (depth_area), validity.py | per-single-touch depth (along normal), area (contact-row means), strict validity, invalid list with reason | prepared + series + velocity -> touch_table.csv + .sha256 + invalid list | groups |
| analysis/feature_outcomes/{pipeline entry points, inputs_manifest.py, collect.py, report_page.py, verify.py, compare_runs.py} | stage glue for the DAG, input manifest (SHA-256, coverage = 0), collected tables, results page, final checks, comparison vs 2026-11-19 | stage outputs -> tables / HTML | numerics |
| analysis/pipeline/compute_limits.py | worker cap (<= 12 of 16), Idle priority + power-throttling off (port of nlib.set_idle; Windows API behind an explicit platform check that raises elsewhere), BLAS 1 thread per worker | config -> process setup | stages |

### DAG stages and output folders (4_analysed/, numbering follows output_dirs.py LAYOUT; confirm free numbers against tests/test_output_dirs.py at implementation)
| New node | Depends on | Folder | Content |
|---|---|---|---|
| touch_compute_velocity | touch_compute_series | 0_foundation/25_compute_velocity | per_tap_fall_speed.csv, per_stroke_contact_speed.csv |
| touch_build_touch_table | touch_compute_velocity, touch_compute_series | 0_foundation/30_build_touch_table | touch_table.csv + .sha256, invalid_single_touches.csv |
| spatial_build_global_rf | touch_build_touch_table, spatial_map_single_touch, spatial_precompute_slim_uv | 2_spatial/70_build_global_rf | unit_<neuron>.pkl (small/large masks), outcomes_long.csv |
| cross_feature_outcomes_inputs | the two above | 4_cross/40_feature_outcomes_inputs | inputs_manifest.json (versions, SHA-256, coverage 0, worker cap) |
| cross_search_groups | inputs | 4_cross/50_search_groups | groups.csv, s1_summary.json, search_budget.json |
| cross_build_group_maps | groups | 4_cross/60_build_group_maps | _cache/<key>.pkl, _rows/<key>.pkl |
| cross_build_group_outcomes | maps, global RF | 4_cross/70_build_group_outcomes | group_outcomes.csv, footseed_groups.csv, missing_zone_values.csv |
| cross_fit_equations | outcomes | 4_cross/80_fit_equations | cache/<unit>__<outcome>.json (22 x 7, or fewer with declared exclusions) |
| cross_test_chance | fits | 4_cross/90_test_chance | cache_perm/...__<kk>.json |
| cross_report_feature_outcomes | chance test | 4_cross/95_report_feature_outcomes | tables/*.csv, page_fits.json, rf_outcomes_vs_features.html, verify.json |
Each node is registered in configs/analysis_task_registry.yaml (label + description; tests/test_task_registry.py enforces), in output_dirs.LAYOUT, in scripts/analysis_workflow_processing.py as a Prefect flow, and in tests/test_dag_plan.py / test_rf_boundary_dag_wiring-style wiring tests. The sandbox run_overnight.py (stage list, watchdog, resumability via .done files) is replaced by the DAG runner's stage skipping (should_process_task mtime caching); the watchdog is kept only as a scripts/ utility if still needed.

### Config files (ruamel.yaml round-trip only)
- configs/feature_outcomes.yaml: inputs; groups (group_size 5, tolerances 50 / 3.8 / 0.22, search_steps 50000, seed rule "sha256 of neuron|contact type, first 8 bytes"); coverage block (Phase 1: legacy share 0.25 with rounding ceil for group maps and round for references; Phase 2: threshold_count 1, shares forbidden); contact split (split_threshold_mm2 350, min_touches 30); area_curve (sigma_mm 2, n_r 150, flat_ratio 0.35, min_foot_mm 2, sat_frac 0.5, cens_frac, min_seg_mm, fill_holes, level_method: copied from AC.DEFAULTS at port time); outcomes (7 names); bootstrap (n_boot 2000, seed scheme); equation_search (shapes list of 9 + flat, no hinge, family gamma, link log, max_pair_terms 1, nested outer parts/repeats, tier limits 20 / 100, one-SE factor, seeds); chance_test (n_shuffles 19); compute (max_workers 12, idle_priority true); expected (units 22, expected counts, expected_no_small_outline list with reason).
- configs/single_touch_table.yaml: contact-row rule, velocity definitions, expected counts (7156 total, 7145 valid, 2580 taps, 4565 strokes), invalid list expectations.
- DAG YAML edits in configs/analyse_workflow_processing_dag.yaml plus the two rebuild_2026-11-04 DAG files (Phase 2 only touches min_overlap_pct / vertex_threshold_ratio there).

## 7. Edge-case decisions proposed (fail-fast, no silent fallback)

1. **ST16-03 tap (25 small single touches < 30, so no small-contact outline; sandbox NO_REF_UNITS used an unrestricted start).** Proposal: Phase 1 reproduces the sandbox behaviour only through an explicit legacy config key unrestricted_start_units with a reason string, and every affected row carries status unrestricted_start_by_config. Phase 6 deletes that key. Production rule: a unit without a small-contact outline gets groups searched and the outline-free outcome (max raw IFF) fitted; the 6 outline-dependent outcomes are recorded with status no_reference_outline and NOT fitted (fits 154 -> 148). configs expected.no_small_outline_units: [{unit: "ST16-03 tap", reason: "25 small single touches, below min_touches 30"}] is checked by verify in both directions (actual set must equal declared set, so a new unit cannot slip in and a fixed unit cannot stay listed). Why: an unrestricted start contradicts the foot-start rule and fail-fast; excluding is explicit, counted and reversible. Blueprint decision 7 is open, so the researcher confirms before Phase 6.
2. **Groups whose map has no value inside the small foot (7 in the last run) and groups where the outline fails:** keep statuses no_value_inside_reference / outline_failed with reason; their outline outcomes are blank and counted; fits use the groups that have the outcome; the number dropped per fit is stored with the fit and printed on the page. No fall back to the global peak.
3. **Large-contact start outside the small core:** raise (decision 27); the sandbox "nearest core cell" branch (never triggered) is not ported.
4. **Halves with < 30 single touches or no core:** status no_outline recorded in outcomes_long.csv, never skipped silently.
5. **Missing zone values** (no single touch of the group pressed the zone): counted per group (n_finite), outcome blank, listed in missing_zone_values.csv.
6. **Any fit that errors:** raises and stops the stage (the sandbox "stop if any of 154 missing" check stays); no per-task try/except that writes a placeholder.
7. **Single touch with no contact rows:** area/depth contact-only mean undefined -> invalid with reason no_contact_rows (Phase 3/4); expected invalid count recomputed and reported, not assumed 11.
8. **ST18-01:** after Phase 6 only the repo-built table from the reprocessed cloth-free scan is used; the zero-area-face step (already in dev, 5324afb) requires max_degenerate_faces_removed (5 allowed). Two code branches for old/new scan disappear.
9. **Workers:** config cap 12 (sandbox allowed 14); exceeding raises.
10. **Windows-only Idle priority:** other platforms raise instead of silently running at normal priority.

## 8. Implementation plan

Each phase ends with passing tests and one or more commits on bas1l/feature-groups-of-5 (feat(scope): subject). Effort in working days of one engineer-agent including tests; machine run times listed separately. Equivalence data: tiny fixtures committed under tests/fixtures/groups_of_5/ (subset of groups.csv, 2 fit JSONs, one map, one outline); the heavy comparisons read the sandbox run through the environment variable GROUPS5_REFERENCE_DIR and are selected with pytest -m equivalence (they fail, not skip, when the variable is missing and the marker is selected).

### Phase 0: Reference snapshot and dependency map (0.5 d)
- P0.1 Copy the 2026-11-19 outputs needed for comparison (tables/groups.csv, group_outcomes.csv, footseed_groups.csv, s1_summary.json, inputs, rf_fits_rank1/{cache,cache_perm,tables}, 3 maps/_cache pickles, page) to <figure-review folder>/port_reference_2026-11-19/ with a SHA-256 manifest; the scratchpad rfb folder and the live sandbox chain are NOT trusted to survive.
- P0.2 Run the sandbox smoke chain (run_overnight.py --smoke, units ST13-03 stroke, ST18-04 tap, ST18-01 tap capped at 4 groups) under coverage.py; list executed functions of: footseed_lib, core_repro, nlib, s0-s9, rf_fits_rank1/code, moving_window.py (run_map, _unpack, characteristics), vt_compute.py (get_ref, X._win_hash), cs4_group_maps.py (compute_group), valid_touch_rebuild.py (AM, REGION_OUTCOMES, STG_CACHE, SOURCE_CACHE), ext_common.py, plus modules the user list did not name but the chain reaches: stratified_methods.py (SM.load_touch), rfb harness.py (load_real, load_method, run_one), rfb touchdata.py (make_map, resampled_session), rfb methods/area_curve.py, data_inventory/load_rf_maps.py, stg_common.py / stg_compute.py (single_touch_vs_group), av1_maps.py (analysis_v1, read_regions), small_large and touch_level_rfs builders (01_build.py, 02_build_halves.py seeded_hill, 07_seeded_build.py, 03_outcomes.py). Output: docs list "port_manifest.md" (function -> repo target) kept in the plan folder.
- P0.3 Confirm which backup of rfb is complete: the handoff_blueprint_code/scratchpad_dependencies_backup_2026-11-19/ copy contains data_inventory/load_rf_maps.py; the older rf_boundary_methods_investigation/_backup_scratchpad_rfb/ copy does not (per inventory). Record the survivor in the manifest.
- Tests: none (documentation + snapshot). Commit: docs(groups-of-5): port manifest and reference snapshot index.
#### Phase 0 results (2026-11-20)
- **P0.1 snapshot:** <figure-review folder>/port_reference_2026-11-19/ , 5257 files plus MANIFEST_SHA256.txt (manifest SHA-256 3525e1595843afd6933e90354de58368ba4563002f0ef90b5614418763cc0592). Holds the whole run (tables, all 1365 maps/_cache and _rows pickles, rf_fits_rank1 with cache 259, cache_perm 1995, tables, code, page, logs), both frozen input tables (hashes equal inputs_manifest.json), the sandbox modules the chain executed (executed_sandbox_modules/, 50 files incl. the whole eqsearch package) and 23 scratchpad modules. Not copied: rfb results caches _touch (293 MB) and _sessions, whole_rf_comparison touch_level_rfs/cache, st18-01_reprocess ext/out, similarity-box reference pickles (read-only in the sandbox, listed in port_manifest.md).
- **P0.2 executed-function inventory:** port_manifest.md in this folder. Smoke chain ran under coverage.py (exit 0, 1381 s, final checks passed) from a code copy at <figure-review folder>/port_baseline_2026-11-20/ ; raw coverage.json and executed_functions.json are there.
- **P0.3 backup verdict:** handoff_blueprint_code/scratchpad_dependencies_backup_2026-11-19/ is complete (adds data_inventory/ with load_rf_maps.py); the older _backup_scratchpad_rfb/ is byte-identical for every rfb file and lacks only data_inventory/. The live scratchpad rfb still exists and its 109 .py files equal both backups.
- **Findings that change the plan:**
  1. The smoke chain does not reach Tier C and da_block code paths (units under 100 groups): sensitivity.shares and _value, pipeline.importance_order, run_task.added (key da_block in 77 fits) and curves_for_singles are needed by the full run (keys shares in 39 fits, da_block in 77). Phase 1.1 must port them from source and test them on a tier C fit (the 1.1 equivalence already asks for one fit per tier A, B, C). Pool-worker functions (run_all.work/init, perm.work/init/shuffle_seed) ran but coverage did not flush worker data; they are ported from source.
  2. The assumption in section 6 that production group maps need no per-unit reference pickle is not yet proven. s2 compute_group loads the per-unit reference session and outline (vt_compute.get_ref, raises when the reference Area curve status is not ok) and calls moving_window.characteristics against it; s3 reads the resulting maps/_rows rows. Phase 1.3 first determines which _rows columns reach group_outcomes.csv. If none, the call is dropped and the reference reduces to session geometry (vertex array, touch weights) from the repo inputs. If any does, the reference outline is rebuilt in the repo before Phase 1 is accepted.
  3. rfb load_rf_maps.py is NOT executed by the chain: harness.load_real read the cached session pickles in rfb/results/_sessions (33 files, present in both backups and live) and touchdata._paths was not reached. The real scratchpad data dependency is the rfb results caches (_touch 11 files, _sessions 33), not the loader. The equivalence environment variable must point to a folder containing them.
  4. The 25 percent rule enters the chain by monkey patch: cs4.compute_group raises unless repo rf_population_heatmap.compute_threshold_from_ratio is replaced by sb_compute.threshold_ceil. Phase 1 therefore reproduces the ceil rule inside group_map.py through config, not by patching repo code (the repo functions rf_population_heatmap.apply_vertex_threshold and clean_heatmap_islands also ran).
  5. The sandbox chain imports the MAIN tree src through the editable install (rf_grid_interpolation.interpolate_on_mesh, rf_population_heatmap, touch_config, neuron_type_colors, neuron_categories). Content equals this worktree (CRLF differences only), but equivalence runs need PYTHONPATH pointing at the worktree src and the sandbox code both resolved explicitly.
  6. This branch already carries fe1af71 (equation-search package, phase 1.1 by a parallel agent).


### Phase 1: Faithful port with equivalence (about 14 d total; sub-phases committed separately)
Rules identical to the 2026-11-19 run: 25% coverage (config values coverage.legacy_share 0.25, group maps ceil, references round), old-table inputs through explicit frozen-input config paths (inputs.legacy_frozen_table, inputs.legacy_st1801_table), all-rows depth/area means as stored in the frozen table, ST16-03 tap unrestricted start via unit flag.
- 1.1 equation_search package (2 d): port shapes/grids/tie_rule/GridsConfig subset from eqsearch, glm, cv, terms, selection, fit_task (from pipeline.run_task, tier_of, importance_order, lin_fit, curves), nested_score, chance_test (perm.work, shuffle_seed), sensitivity only where executed, aggregate/export_page_fits. Seeds and constants move to config. Equivalence: fit one unit x outcome per tier (A, B, C) and compare with rf_fits_rank1/cache/<unit>__<outcome>.json (selected shapes, number values 1e-9, scores 1e-9); one shuffle k compared exactly with cache_perm. Tests also: shape list is exactly the 9 + flat (no hinge); family gamma/log; <= 1 pair term; fit raising on non-positive y.
- 1.2 group search (1.5 d): core_repro functions to groups/search.py; features() and validity read from the frozen table. Equivalence: groups.csv byte-identical for at least 3 units (smallest two plus ST14-02 stroke where last improvement was latest); search_budget.json 50000; seed equals unit_seed; reruns with 1 and 3 workers identical; no wall-clock or global RNG use (test seeds numpy/random to different values and results unchanged).
- 1.3 map layer (3 d): group_map.py and the single-touch grid-map step (vertex -> 150x150 harmonic interpolation, largest island, per-vertex count) fed by dev's spatial_map_single_touch npz and SLIM UV npz instead of rfb _touch pickles; outline.py wrapping dev's smooth_nan / analyse_hill. Equivalence: z map vs maps/_cache/<key>.pkl rtol 1e-6 (sandbox float32 single-touch maps), valid masks identical, outline masks and areas identical; area-curve parity of dev's rf_area_curve_boundary.py against the sandbox methods/area_curve.py on the 3 stored maps (existing parity scripts under ac_port/). If masks differ, stop and investigate; no tolerance on masks.
#### Phase 1.3 results (2026-11-20)
- **Ported:** `groups/group_map.py` (single-touch fields, legacy threshold, harmonic interpolation via the repo's `interpolate_on_mesh` and `clean_heatmap_islands`, largest island, per-vertex press count, group key, opt-in matplotlib memoisation for speed), `groups/outline.py` (area-curve outline, zone areas, packed masks), `groups/map_config.py` + `configs/groups_maps.yaml`, `groups/map_stage.py` (pool over the groups table). Tests: `tests/test_groups_maps.py` (22 unit tests), `tests/test_groups_maps_equivalence.py` (3 tests, marker equivalence).
- **25% rule is an explicit config value, no monkey patching:** `coverage: {legacy_share_pct: 25, rounding: ceil}` gives `max(1, ceil(0.25 n))` = 2 of 5. The sandbox replaced `compute_threshold_from_ratio` by `sb_compute.threshold_ceil` in every worker; the port never touches the repo function and keeps its own 3-line `apply_vertex_threshold` (so the phase-2 deletion of the repo copy does not break the group maps). Phase 2 replaces the `coverage` block by threshold count 1; the config loader then raises on the old keys.
- **Area-curve parity verdict: the repo function `metrics/rf_area_curve_boundary.compute_area_curve` is reused; the sandbox `rfb/methods/area_curve.py` is NOT ported again.** Evidence: on all 1365 stored group maps the repo outline gives masks (core, mid, foot) exactly equal to the stored sandbox masks, and on 455 of them (every third map) it also equals a fresh run of the sandbox function: masks, peaks and levels identical, 0 differences. Parameters are the sandbox `DEFAULTS` (config `area_curve` block), main hill only (`multi_peak` must be false, checked).
- **Reference pickle: not needed. Columns of the per-group `_rows` row that reach `group_outcomes.csv` (traced through `s3_outlines_and_outcomes.chunk_work`):** only `status` (copied as `map_status`; 'ok' in all 1365 groups) and `area_core_mm2`, `area_mid_mm2`, `area_foot_mm2` (used as the outline areas whenever the foot-restricted regrow equals the unrestricted one). Not reaching any outcome: `foot_dice`, `peak_dist_mm`, `coverage_mm2`, `status_area_curve`, `error_area_curve`, `reason`, the per-outcome `status__*` columns, `map_seconds`, `reused_map`, `pid`. The only users of the per-unit reference outline (`vt_compute.get_ref`, `moving_window.characteristics` against it) are `foot_dice` and `peak_dist_mm`, both dropped. So `compute_group` is ported without `get_ref` and without `characteristics`; the cell size comes from the published session. The 3 stored areas equal `mask cells x cell area` of the stored masks bit for bit (checked on all 1365). Phase 0 finding 2 is therefore settled: the unit reference pickle is dropped; the later foot-restricted regrow (step 1.5) takes the small-contact foot mask from block 2, not from the group-map layer.
- **Not ported (never needed once the above holds):** `vt_compute` references (`get_ref`, `ref_task`), `moving_window.characteristics`/`run_map` caching by method hash, `stg_common` beyond the bending-matrix memoisation, Wide rank, `harness.run_one/support_mask/dice`. The per-touch matrix builder `touchdata.build` (raw population cache + single-touch store -> sparse R, M, C on SLIM vertices) is also not ported in 1.3: the group maps read the frozen rfb results caches (`_touch/<neuron>.pkl`, `_sessions/<neuron>_<contact>.pkl`) whose folders are config values (`single_touch_sources`: the scratchpad backup for 10 neurons, the snapshot's `maps/_rfb_results` copy for ST18-01, reprocessed scan). Rebuilding R, M, C from the repo's `spatial_map_single_touch` npz stays open for the Phase-6 canonical table.
- **Group key:** `GM.group_key` = neuron, contact type and a SHA-1 of the sorted single-touch indices. It is not the sandbox cache name (that hashed the sandbox method files); the equivalence test finds stored pickles through the `group_key` column of the stored `group_outcomes.csv`.
- **Speed:** the memoisation (barycentric coordinates and HCT bending matrices of matplotlib's cubic interpolator, pure functions of mesh and grid) is an explicit worker-initialiser call and a config flag (`performance.memoise_interpolation`). Maps are bit-identical with and without it (unit test on a synthetic mesh in a fresh interpreter; the in-process equivalence test runs unpatched on 6 groups). 1365 maps at 6 Idle workers: 21 min.
- **Equivalence result (GROUPS5_REFERENCE_DIR = sandbox run folder, all 22 units, 1365 groups):** valid masks, the three outline masks and peaks exactly equal; maps bit-identical in 1365 of 1365 (largest absolute deviation 0.0, tolerance was rtol 1e-6); zone areas exactly equal to the stored `_rows` areas; threshold 2 of 5 for every group; ST16-03 tap and ST18-01 tap/stroke included.

- 1.4 global RF (3 d): split at 350, unit map per half with legacy 25% rule, outlines, small start, large start at small-core centroid, 7 outcomes + bootstrap 2000. Equivalence: unit_<neuron>.pkl small/large masks identical, outcomes_long.csv medians and intervals to 1e-9 for 2 neurons (one old-scan, ST18-01 from the reprocessed table).
- 1.5 group outlines and outcomes (1.5 d): grow with allowed foot mask, read_regions zone means, max raw IFF, areas; statuses. Equivalence: group_outcomes.csv and footseed_groups.csv equal (floats 1e-9) on the smoke units incl. ST16-03 tap (flagged unrestricted) and ST18-01 tap 4 groups.
- 1.6 block 1 table builder (2 d): faithful port of dn1_touch_depth.py (+ dn_common), fs1_fall_speed.py, cs1_contact_speed.py into single_touch/{velocity,table}.py with all-rows means and old validity expression; it reads repo prepared/series CSVs. Equivalence: touch_table_depth_along_normal_7145.csv reproduced to 1e-12 for the 20 old-scan units and touch_table_valid_ST18-01.csv for ST18-01, SHA-256 compared for column subset.
#### Phase 1.6 results (2026-11-20)
- **Ported:** `src/analysis/touch_analytics/single_touch/` (`config.py`, `session_io.py`, `kinect_blocks.py`, `velocity.py`, `table.py`, `build.py`), `configs/single_touch_table.yaml`, `tests/test_single_touch_table.py` (30 unit tests), `tests/test_single_touch_table_equivalence.py` (3 tests, marker equivalence). Legacy behaviour is explicit config: `depth_area_mean_rows: all_rows_legacy`, `validity_rule: legacy_depth_area_velocity_above_zero`.
- **Sandbox scripts the chain really used:** dn1_touch_depth.py (series mean per single touch, series against feature file) with dn_common.py (paths only); fs1_fall_speed.py (tap fall speed); cs1_contact_speed.py with gc1_compute.py (stroke contact speed, column v_gc only); both through av2_velocity.py (Block, pooled, normal_at, parse_points); dn2_valid_groups.py (validity expression); dn3_perimeters.py (merge into the 7145 table); x1c_touch_table.py (ST18-01 table); ext_common.py only for its write guard, Idle priority and paths (not ported). valid_touch_rebuild.py plays no part in the two tables (its `valid_rule` is unused, as the manifest said).
- **Single-touch identity:** index `touch` = row number in the touch summary; single touches = tap / stroke_distal / stroke_proximal rows. The frozen list of the run (touch_table_7156.csv) decides membership and supplies `source` and `own__max_iff_raw_hz` (config `frozen_touch_list`, legacy, removed in phase 6). Five summary rows are not in it and are listed one by one in `excluded_single_touches` (4 taps with no contact row; ST18-01 stroke 1254, classified stroke_unknown on the original scan); any other difference raises.
- **Not rebuilt (input the repo cannot reach):** the six `fix__*` perimeter-firing columns of the 7145 table (from the sandbox perimeter masks), and `own__max_iff_raw_hz` / `source` (carried from the frozen list). The ST18-01 rows of the 7145 table (original scan) cannot be rebuilt: the data root now holds the reprocessed scan.
- **Equivalence (all 5312 rows of the 10 neurons scanned once, 1833 rows of ST18-01):** ids and row order equal; tap_fall_speed, stroke_contact_speed, touch_depth_along_normal, counts and own__max_iff_raw_hz bit-identical; touch_depth max relative deviation 7.7e-15, touch_area 1.3e-15 (summation order); the ST18-01 file is byte-identical (SHA-256 8c660cdc...). The 16-column subset of the 7145 table is not byte-identical (SHA differs from the last-digit depth/area deviations). Valid counts 7145 (tap 2579, stroke 4566; ST18-01 548 / 1285). Build time 452 s with 6 Idle workers.

- 1.7 stages, DAG and page (2 d): the nodes in section 6, flows, registry, layout, inputs_manifest, collect, report_page (build_page.py + template), verify (port of s9_verify checks: validity, disjointness, group count bound, ST18-01 only reprocessed, reruns of the 2 smallest units identical, 154 fits, 19 shuffles each, two refits equal to 1e-9, page has no internal labels). Tests: DAG wiring, registry, layout, config schema, stage skipping.
#### Phase 1.7 results (2026-11-20)
- **Ported:** `src/analysis/feature_outcomes/` (config, common, inputs_manifest, stages, fits, collect, verify, report_page + page template), `src/analysis/pipeline/{compute_limits,stage_state}.py`, `configs/feature_outcomes.yaml` (production, 22 units, 19 shuffles) and `configs/feature_outcomes_smoke.yaml` (3 units, 1 shuffle, folders get the suffix `_smoke`), 11 DAG nodes at the end of `configs/analyse_workflow_processing_dag.yaml` (disabled by default, about 13 h when run in full) and the smoke DAG `configs/analyse_workflow_processing_feature_outcomes_smoke.yaml`, 11 Prefect flows in `scripts/analysis_workflow_processing.py`, registry rows, LAYOUT rows, layout sidecar positions.
- **Nodes and folders (4_analysed/):** touch_build_touch_table 0_foundation/30_build_touch_table (also writes per_tap_fall_speed.csv and per_stroke_contact_speed.csv: velocity and table come out of one pass, so there is no separate 25_compute_velocity node), spatial_build_global_rf 2_spatial/70_build_global_rf, cross_feature_outcomes_inputs 4_cross/40, cross_search_groups 50, cross_build_group_maps 60, cross_build_group_outcomes 70, cross_fit_equations 80, cross_test_chance 90, cross_collect_feature_outcomes 95, cross_verify_feature_outcomes 96, cross_report_feature_outcomes 97. The plan's single report node is split in three so that the page is only built after verify.json passed.
- **Rerun rule:** every stage folder ends with `stage_info.json` (input key = SHA-256 of the stage's configs, scope and the keys of the stages it reads). Same key: skipped; different key or unfinished foreign work: raises unless `force_processing`; fits and shuffles resume per file only for the same key.
- **Skipped grid points:** `terms.grid_fit_term` skips a grid point whose GLM cannot be fitted without telling anyone. `terms.grid_fit_term` counts each skipped grid point natively (`terms.reset_skipped_grid_points()` / `terms.skipped_grid_points()`, a per-process counter; the first 1.7 version used a wrapper module `skip_counter.py`, removed in phase 1.8); the count is stored as `grid_points_skipped` in every fit and shuffle file and verify compares the non-zero ones with `expected.skipped_grid_points` in both directions.- **Smoke run through the DAG (ST16-03 tap, ST18-01 tap, ST13-03 stroke; 6 workers, Idle):** all 11 nodes completed, exit code 0, 16 min; a second run reported every stage up to date. groups.csv byte-identical to the 2026-11-19 rows (138 groups); group_outcomes.csv equal in every column except the new `start_rule` and the group key, floats to relative 0.0; outline statuses and missing-zone list equal; 21 of 21 fits equal in every key (deviation 0.0, 0 skipped grid points); 14 of 14 shuffle files exactly equal; the repo-built single-touch table equals the frozen tables (largest relative deviation 3e-16). verify.json: 187 checks passed, scope marked partial (1 of 19 shuffles), so no chance-test result is shown on the page.
- 1.8 Phase-1 gate (0.5 d + run): run the full DAG chain on the 3 smoke units with 2 workers at Idle priority and compare every artefact to the P0 snapshot (smoke subset of the 2026-11-19 outputs): this is the Phase-1 equivalence report committed as docs. Phase 1 is accepted only if all stated equalities hold; otherwise fix the port, do not loosen tolerances.

#### Phase 1.8 results (2026-11-20): Phase 1 DONE
- **Native skipped-grid-point counter:** `terms.grid_fit_term` increments a per-process counter on every skipped grid point (`reset_skipped_grid_points()`, `skipped_grid_points()`); `feature_outcomes/skip_counter.py` and its test are removed; `grid_points_skipped` stays in every fit and shuffle file and in the verify check. New tests: `tests/test_equation_search_skipped_grid_points.py` (5).
- **Full-chain group check on the repo-built table:** the single-touch table was rebuilt from the repo's own data for all 11 neurons (6 Idle workers), its valid single touches split into the 22 neuron x contact type units, and the group search (50,000 steps, seed rule, spread limits of configs/groups_search.yaml) run on them: **22 of 22 units and 1365 of 1365 groups identical** to the stored groups.csv (same groups, same order, same single touches in the same order); no group differs, so no single touch or spread limit needs reporting.
- **Equivalence marker suite** (pytest -m equivalence, the two all-154 equation-search tests deselected): 16 passed, 0 failed, including tests/test_groups_outcomes_equivalence.py (1365 groups, worst relative deviation 2.9e-16) and the tier A, B, C single fits, the da_block and shares fits and one shuffle (max relative deviation 0.0). The all-154 test passed in commit 2467606 and was not rerun. Default suite (pytest tests): 3064 passed, 52 skipped, 0 failed, 18 deselected (the equivalence marker, incl. the 2 all-154 tests); the equation-search unit tests, the 5 new counter tests and the feature-outcome tests are inside that run.
- **Phase-1 gate verdict:** every stated equality holds (groups, maps, outlines, outcomes, fits, shuffles, touch table); the only non-equal artefact is the 16-column subset of the 7145 table, whose last-digit depth and area deviations (<= 7.7e-15 relative) come from summation order. Phase 1 is accepted.

### Phase 2: Remove the 25% coverage rule (rule a) (2 d)
- Delete / rewrite: rf_population_heatmap.py (compute_threshold_from_ratio, apply_vertex_threshold), rf_boundary_preparation.py:210-216, rf_boundary_types.py:53 default and toggle (:87), rf_population_response_field_pipeline.py:141 docs, DAG min_overlap_pct at 6 nodes (lines 300, 328, 350, 379, 449, 522) and vertex_threshold_ratio at 4 (794, 811, 821, 875), the two rebuild_2026-11-04 DAG files, tune_rf_contours GUI parameter and its help text, test_rf_population_heatmap.py and cross-map tests. Replace by threshold count 1 (vertex pressed by >= 1 single touch). No parameter remains; a config containing min_overlap_pct, vertex_threshold_ratio, minimum_share or any coverage share raises at load (stage 0 records coverage = 0 in inputs_manifest.json).
- Group maps and unit maps use count >= 1; store per-vertex single-touch count (new) in the map pickle.
- Tests: config raises for each forbidden key; maps keep a vertex pressed by exactly one single touch; groups with no 1-of-5 vertex have bit-identical maps to the Phase-1 maps (blueprint stage 9 check); report of groups whose hotspot now sits on a 1-of-5 vertex; per-unit before/after report for global RF (decision 6: rebuild-and-report).
- Ledger: smoke-unit change in groups' outcomes and shapes.

#### Phase 2 results (2026-11-20, no coverage rule)

**What was removed (before -> after).**
- Before: a vertex pressed by fewer than a share of the single touches of its subset was blanked (-1, then NaN in the grid). The share was 25 % (`min_overlap_pct: 25`, `vertex_threshold_ratio: 0.25`, `compute_threshold_from_ratio` + `apply_vertex_threshold` in `rf_population_heatmap.py`, default `min_overlap_pct = 25.0` in `rf_boundary_types.py`, `LegacyCoverageRule` / `LegacyRoundedShareRule` in the groups-of-5 chain, `coverage:` blocks in `configs/groups_maps.yaml` and `configs/global_rf.yaml`).
- After: no parameter, no function and no config key. Every vertex pressed by at least one single touch keeps its value; the per-vertex press count stays stored with each map (`GroupMap.vertex_count`, `HalfMap.vertex_count`, `unique_count_<gesture>` in the response-fields NPZ). `utils/pipeline/coverage_guard.py` raises at load for `min_overlap_pct`, `vertex_threshold_ratio`, `vertex_threshold`, `minimum_share`, `min_share`, `share_pct`, `legacy_share_pct` anywhere in a DAG YAML (`DagConfigHandler`, `DagConfigModel`), and additionally for a `coverage` block in `groups_maps.yaml`, `global_rf.yaml` and `feature_outcomes.yaml`. The inputs manifest records `coverage = {share_rules: 0, min_single_touches_per_vertex: 1}` and verify checks it.
- Removed in the DAG files (processing DAG and both rebuild_2026-11-04 files): `min_overlap_pct` at 6 nodes each, `vertex_threshold_ratio` at 4 nodes each, `vertex_threshold` at 1 node each. Tuned-contour JSON files lose the key `min_overlap_pct` and the toggle `param_enabled.min_overlap_pct`; a JSON that still has them raises.
- Consumers changed: `rf_boundary_preparation`, `rf_boundary_types` (`BoundaryParams`, `ContourParamToggles`, `GestureContourParams`, `PreparedBoundaryData`), `rf_contour_params_io` (`build_session_grid` no longer takes a share), `rf_boundary_io` (no `min_overlap_pct` / `threshold_<gesture>` in the NPZ), `boundary/vertex_context.py` (`GestureVertexContext.threshold` removed), the two tap-stroke / proximal-distal comparison pipelines, grid pipeline, grid-metrics pipeline, spatial-tuning pipeline, response-field pipeline, session-comparison renderer, boundary renderers (titles no longer print a threshold), `rf_contour_tuning_viewer` (spinner, toggle, help text), `touch_population_explorer` (the "Min overlaps" control), `grid_group_dialog`, `task_detail_panel`, `scripts/analysis_workflow_processing.py`, `scan_edge_rfs.py`, the sandbox contour scripts and the two pptx generators.
- Not touched (flagged): `src/analysis/rf_drivers` and `configs/rf_driver_analysis.yaml` keep their own analysis variant `support_min_overlap_pct` / support rule `min_overlap` (a separate descriptor study that thresholds a stored map itself; it still reads `unique_count` from the NPZ). It is not a pipeline map rule, so it was left for the researcher to decide.
- Legacy numbers stay provable: `tests/legacy_coverage.py` pins the 2026-11-19 rule (group maps: max(1, ceil(25 % x 5)) = 2 of 5; global halves: max(1, round(25 % x n))) and installs it into the worker processes of the equivalence tests (`pytest -m equivalence`). Nothing in `src/` or `configs/` knows it.

**Attribution ladder, smoke units** (ST16-03 tap, ST18-01 tap, ST13-03 stroke; 138 groups; phase-1 smoke `*_smoke` folders against `*_smoke_phase2` folders built from `configs/feature_outcomes_smoke_phase2.yaml`; DAG `configs/analyse_workflow_processing_feature_outcomes_smoke_phase2.yaml`; 6 workers, Idle priority; verify.json passed, 187 checks).

| Item | Phase-1 smoke (25 % rule) | Phase 2 (no rule) | Change |
|---|---|---|---|
| single-touch table | | | identical rows |
| groups (membership, search does not read maps) | 138 | 138 | 0 groups changed |
| group outline status | 135 ok, 3 outline_failed (ST18-01 tap groups 17, 40, 85) | 138 ok | 3 groups gain an outline |
| groups whose hotspot cell moved (start inside the small foot) | | | 50 of 138 (ST13-03 stroke 6 of 26, ST16-03 tap 1 of 6, ST18-01 tap 43 of 106) |
| groups whose hotspot now sits on a vertex pressed by 1 of the 5 single touches | 0 by construction | 18 of 138 | ST13-03 stroke 2, ST16-03 tap 0, ST18-01 tap 16 |
| global RF small half, cells core / mid / foot | ST13-03 stroke 18 / 167 / 734; ST18-01 tap 73 / 103 / 160 | 37 / 163 / 490; 205 / 277 / 410 | outlines change; ST16-03 tap (25 < 30) unchanged: no outline |
| global RF large half, cells core / mid / foot | ST18-01 tap 1477 / 1842 / 1962 | 2241 / 2499 / 2884 | ST13-03 stroke (9) and ST16-03 tap (11) still no outline |

| Outcome | groups compared | changed (> 1e-9 relative) | median relative change of the changed | maximum relative change |
|---|---|---|---|---|
| area core | 135 | 121 | 45 % | 2275 % |
| area mid | 135 | 129 | 18 % | 1048 % |
| area foot | 135 | 133 | 30 % | 624 % |
| max raw IFF per single touch (outline-free) | 138 | 0 | - | 0 |
| mean IFF core | 135 | 125 | 3.0 % | 887 % |
| mean IFF mid ring | 119 | 118 | 2.1 % | 3035 % |
| mean IFF foot ring | 135 | 135 | 11.8 % | 561 % |

The three groups that gained an outline add values to the area and mean outcomes (3 blank-status changes each; the mid ring has 17 because ring values also flip between blank and filled). Fits: 21 of 21 re-fitted, **7 chose a different shape set** (ST13-03 stroke area core; ST18-01 tap area core, mid, foot and the three mean-IFF zones), 12 equation texts changed, median |change| of the nested held-out score over the 14 fits with an equation 0.10 (the largest, 991, is ST13-03 stroke area foot: nested score -991.7 in phase 1 against -0.59 in phase 2). Attribution: every change in this table is caused by the rule removal alone (groups, table and the outcome-free raw IFF are unchanged, so nothing else moved).

**Tests.** Default `pytest`: 3069 passed, 52 skipped, 18 deselected (the `equivalence` marker), 0 failed. Equivalence tests under the pinned legacy rule (`pytest -m equivalence tests/test_groups_maps_equivalence.py tests/test_global_rf_equivalence.py`, reference snapshot port_reference_2026-11-19): 4 passed. 138 of 138 group maps bit-identical (largest deviation 0.0) and 22 of 22 units' global outlines identical (35 outline sets, largest start deviation 0.0). New tests: `tests/test_coverage_guard.py` (every forbidden key raises at any depth, DAG files and GUI model raise), forbidden-key tests in `tests/test_groups_maps.py` and `tests/test_global_rf.py`, removed-flag tests in `tests/test_rf_contour_params.py`, one-touch-vertex tests in `tests/test_rf_population_heatmap.py`, `tests/test_rf_population_grid_pipeline.py` and `tests/test_groups_maps.py`, and the bit-identical-without-1-of-5-vertex check (blueprint stage 9).

### Phase 3: Contact-row depth/area means (rule b) (1.5 d)
- Fix src/analysis/touch_analytics/extraction_pipeline.py:426-439 (group aggregates apply contact filter for contact_depth*, contact_area columns; document which columns) and single_touch/table.py (depth_area). Decision 22 resolved as: the table builder computes the contact-only means itself.
- Tests: synthetic single touch with 10 contact rows and 6 zero rows gives the contact-only mean; touches with zero contact rows -> undefined -> flagged for Phase 4; feature extraction column parity test for non-affected columns; documented effect size (zero rows bias taps 2-7% low; 7 taps cross 350 mm2) recomputed and printed.
- Expect groups.csv to change from here on; ledger records changed group counts per smoke unit.

### Phase 4: Strict validity (rule c) (1 d)
- single_touch/validity.py: one function valid_single_touch(table) = depth > 0 & area > 0 & velocity > 0, NaN raises; invalid_single_touches.csv with reason (depth_zero, area_zero, velocity_zero, no_contact_rows, velocity_missing). Replace the sandbox variants (nlib.load_old_valid presence tests, valid_touch_rebuild.valid_rule, cs4 check). touch_response_curves/touch_table.py count check is rewritten to call it.
- Tests: truth table over all combinations; expected counts (7156 total, 7145 valid, 2580 taps, 4565 strokes, 11 invalid: 1 tap, 10 strokes) asserted in single_touch_table.yaml and compared; any difference is reported, not forced.

### Phase 5: Velocity inside the repo, new definitions only (rule d) (3 d)
- single_touch/velocity.py is already ported in 1.6; here: remove old-velocity dependence everywhere. Tap = fall speed (tap_fall_speed), stroke = contact-group speed on the skin, time-weighted median over groups (stroke_contact_speed); fewer than 2 genuine contact frames = no velocity = invalid.
- Retire configs naming tap_approach_w100 / stroke_tangential: configs/touch_response_curves.yaml, touch_labels_vs_measured.yaml, touch_response_curves_group_viewer.yaml, touch_response_group_curves.yaml move to configs/legacy/ with a header (RETIRED velocity, not runnable under production rules); touch_response_curves_fall_speed.yaml (mixed tap_fall_speed + stroke_tangential) is fixed or moved. Collapse the contact_speed / fall_speed / depth_along_normal triplets only if the researcher agrees (baseline decision open); otherwise just move retired ones. A test scans non-legacy configs and src for the retired names.
- Tests: velocity equivalence to per_tap_fall_speed.csv / per_stroke_contact_speed.csv (Phase 1.6 tolerance), edge frame counts, no import of old 3-D hand speed in the groups path.

### Phase 6: Configs without sandbox paths, edge cases, legacy flags removed (2 d)
- Replace every hard-coded sandbox path (touch tables, invalid lists, box axes, perimeter files) in repo configs by DAG-resolved data-root paths or remove the config (legacy folder). Add tests/test_no_sandbox_paths.py (grep src/configs/scripts for "figure_review", "<projects folder>", "rfb", "scratchpad"; allowed only in docs/).
- Delete legacy keys: coverage.legacy_share, inputs.legacy_frozen_*, unrestricted_start_units; implement edge cases 1 to 10 of section 7 with tests (ST16-03 tap excluded outcomes and verify symmetry; large start outside core raises; worker cap raises; non-Windows raises).
- Canonical single-touch table: one table from the repo for all 22 units (ST18-01 from the reprocessed scan), no old/new branch.
- Ledger update for smoke units; parity of 20 old-scan units' table against touch_table_depth_along_normal_7145.csv now expected to DIFFER by Phase 3 and 4 (documented, listed).

### Phase 7: Full rerun, verify, comparison page (3 d work + about 13 h machine time)
- Environment: conda env social-touch-analysis; set PYTHONPATH=<worktree>/src (otherwise the env imports the main tree's src, see worktree-import-shadowing); workers <= 12 of 16, Idle priority, BLAS 1 thread per worker; the sandbox full run took about 11 h with 14 workers (18:20 to 05:42), so expect about 13 h at 12 workers.
- Gate before the run (no expensive run until all pass): full pytest, smoke chain on 3 units, ruff-free syntax check, git clean, plan phases 0 to 6 committed. Run once; rerun only invalidated stages. A disk/process watchdog (utility script) logs progress; ETAs verified on disk.
- Verify step: port of s9_verify with new checks (threshold 1 everywhere, coverage = 0 in manifest, no min-share keys, ST18-01 only reprocessed, groups disjoint and valid, group count <= bound, reruns of the 2 smallest units byte-identical, 22 x 7 fits or 22 x 7 minus declared exclusions, 19 shuffles per tier B/C fit, two refits equal to 1e-9, page has no internal labels).
- Comparison page 4_cross/95_report_feature_outcomes/comparison_vs_2026-11-19.html (HTML with figures; the researcher reads figures, not CSV): per unit group count old vs new and the number of groups whose membership changed; per (unit, outcome) selected shape per feature old vs new (how many of 154 changed); held-out score old vs new; shuffle pass count (old 77 of 105); outcomes whose fit exists / no longer exists (ST16-03 tap); attribution ladder from the smoke-unit ledgers (effect of Phase 2, 3, 4, 5 each). States on the page that the 25% rule is off.
- Final commits: docs and changelog (docs/changelogs/groups-of-5-port.md), plan moved to completed/ by /plan-finish; merge to dev with --no-ff.

## 9. Testing plan

### Unit tests (tests/)
- test_equation_search_shapes.py (9 shapes + flat, no hinge), test_equation_search_gamma_glm.py, test_equation_search_selection.py (one-SE tie rule, <= 1 pair term, tiers), test_equation_search_nested_score.py, test_chance_test.py (19 shuffles, p formula, seeds).
- test_groups_search.py (validity, disjointness, spread limits, seed from sha256, 50,000 steps, determinism across worker counts), test_group_map.py (threshold 1, per-vertex count), test_group_outline_start.py (start inside allowed mask, no_value_inside_reference status), test_group_outcomes.py (7 outcomes, zone ring definitions, missing counted).
- test_global_rf_split.py (350 boundary: 349.99 small, 350 large), test_global_rf_start.py (large start = small-core centroid; raises outside core), test_global_rf_min_touches.py (30).
- test_single_touch_validity.py, test_single_touch_depth_area_contact_only.py, test_velocity_fall_contact.py.
- test_no_coverage_rule.py, test_no_sandbox_paths.py, test_no_retired_velocity.py, test_feature_outcomes_config.py (ruamel only, required keys, forbidden keys).
- DAG/registry/layout: extend test_dag_plan.py, test_task_registry.py, test_output_dirs.py.

### Equivalence tests (pytest -m equivalence, GROUPS5_REFERENCE_DIR)
- groups.csv, group maps, outlines, group_outcomes.csv, footseed_groups.csv, outcomes_long.csv, 2 fits + 1 shuffle, touch table 7145 rows to 1e-12; tolerances as in section 4.

### Manual verification
- Open comparison page and results page; spot-check 3 group maps with outlines; confirm no GUI window opened (interactive false).

### Edge cases
- ST16-03 tap, ST18-01 tap capped, unit with < 20 groups (tier A), unit with >= 100 groups (shares), single touch with zero contact rows, vertex pressed once, group whose peak sits on a 1-of-5 vertex.

## 10. Documentation plan
- Update CLAUDE.md architecture table (new packages, data flow lines, groups-of-5 stages) and the Development Commands (how to run the chain, smoke command).
- docs/changelogs/groups-of-5-port.md; docs/data-contracts/single-touch-table.md (columns, validity, counts); docs/receptive_field_workflow/README.md section for groups of 5.
- Memory pointers are updated by the researcher's upkeep, not by this plan.

## 11. Rollback plan
- All work is on bas1l/feature-groups-of-5 in small commits per phase; revert by phase commit range. Phase 2 deletes live code paths (25% rule): keep it in its own commits so it can be reverted without touching the port. Data: outputs go to new numbered folders under 4_analysed; no existing output is overwritten or deleted by any phase; the P0 snapshot keeps the 2026-11-19 results. The unmerged feature branches (contact-interpolation-adoption, rf-boundary-area-curve, rf-driver-*) are not touched.

## 12. Risks and unknowns
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Scratchpad-only dependency: moving_window.py chain reaches rfb harness.py / touchdata.py / methods/area_curve.py / load_rf_maps.py in a scratchpad (hard-coded in stratified_methods.py:39-41); two backups differ (only handoff_blueprint_code/scratchpad_dependencies_backup_2026-11-19 holds load_rf_maps.py); scratchpad may be cleaned any time | High | High | P0 snapshot first; copy outputs and the three missing modules into the reference folder; do not depend on the live chain after P0 |
| Dev area-curve port (metrics/rf_area_curve_boundary.py) not bit-identical to sandbox methods/area_curve.py (parity results never read) | Med | High | parity test in 1.3 on stored maps; fix dev code only with a failing test first |
| Single-touch grid maps: repo single_touch_rf npz vs sandbox touchmaps_clean / rfb _touch pickles differ in precision (float32) or definition | Med | High | tolerance rtol 1e-6 on values, exact on masks; if masks differ, stop |
| ST16-03 tap handling needs the researcher's confirmation (decision 7 open) | High | Med | Phase 1 reproduces old behaviour behind an explicit flag; decision before Phase 6 |
| Rule changes (3, 4, 5) change groups.csv entirely, so Phase 7 cannot match 2026-11-19; comparison is descriptive, not an equality test | Certain | Med | attribution ladder on smoke units per phase; page states what changed |
| Equivalence needs sandbox files (maps/_cache, caches, tables) that may be moved | Med | Med | P0 snapshot with SHA-256 manifest |
| Full run about 13 h at 12 workers; failure late wastes time | Med | Med | smoke chain gate, per-stage .done caching, watchdog, verify before page |
| Group-search time for the largest units (263 groups, 50,000 steps) in repo env | Low | Low | same algorithm; sandbox calibration shows convergence by 13,879 steps |
| eqsearch / rank1 imports under env social-touch-analysis (sklearn for GP ceiling) | Low | Med | rank1 chain already ran under that env (run_overnight.py E path); confirm in 1.1 |
| Open blueprint decisions touching scope: 5 (baseline fate), 8-10 (shape instability, absurd held-out scores, mid-ring blanks), 11, 12, 14, 17, 24, 25, 28, 29 (sandbox phase declared over?) | High | Med | port reproduces current behaviour and reports these quantities on the comparison page; none is resolved silently by the port |
| Clock offset (decision 3) not corrected: position-based results carry the ~24 ms uncertainty | Known | Low | stated on the page; out of scope |
| Phase 2 touches shared map code used by viewers / other DAG tasks (population maps, cross grids) | Med | Med | own commits, tests for each caller, keep before/after report |
| Windows-only Idle priority / power throttling calls | Low | Low | isolated in compute_limits.py with explicit platform raise |

## 13. Open items for the researcher (nothing here blocks Phase 0 to 5)
- Confirm the ST16-03 tap rule (section 7.1).
- Baseline per-single-touch curves: retire or keep (decides whether config triplets are collapsed in Phase 5/6).
- Whether to keep the plan folder name docs/development/plans/pending/ (repo convention found; docs/plans does not exist).
