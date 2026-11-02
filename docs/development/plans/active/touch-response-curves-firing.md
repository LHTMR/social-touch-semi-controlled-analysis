# Plan: Touch response curves for the 7 firing outcomes

**Date:** 2026-11-01
**Author:** the repository author
**Status:** In Progress
**Base Branch:** `feature/analysed-layout-branches`
**Branch:** `feature/touch-response-curves-firing`

---

## Overview

**What:** for each neuron × contact type × firing outcome × touch dimension (velocity, depth, area), fit candidate curves and report the shape in words, how strongly the curve predicts the outcome, and where touches exist along the range.
**Why:** to write two sentences: "ST14-01 × stroke: mean core firing rises with velocity, then levels off (range 19–175 mm/s, predicts X% on unseen touches)" and "mean core firing follows velocity in N of 11 strokes". Friday's pass/fail tests cannot say this.
**How:** a new repository stage reads one validated per-touch table, fits six shapes per dimension, scores them on held-out random touches, then writes tables, sentences and figure galleries.

Design record: `docs/development/brainstorms/touch-dimension-drivers.md`. The 9 group-map outcomes follow in a later plan.

## Problem Statement

The results from 2026-10-30 (`docs/rf_stats_hub/`) count significance passes, and pass counts grow with touch number. They assume straight-line velocity and test depth and area jointly. They also lack 72 touches. None of this says which dimension predicts an outcome, how strongly, or with what shape.

All per-touch inputs are produced by scripts outside git, under `<figure-review folder>\rf_boundary_methods_investigation\`.

## Decisions already taken by the researcher (2026-11-01)

These are fixed. Implementation must not reopen them.

1. Depth and area are always two separate dimensions. Merging them into "contact" is forbidden.
2. The only measure of importance is how weakly or strongly the fit predicts the outcome.
3. Sentences use behaviour words backed by fitted curves, allow "flat" and "several shapes fit", and state the range and the fit strength.
4. Logarithmic is a candidate shape.
5. Block and touch order are irrelevant to the neuron: no block or order terms, no splitting by block.
6. Touch position (contact centre on the forearm) is left out.
7. Skin location is one value per neuron, so it belongs to the between-neuron stage.
8. Results stay per neuron. A count across neuron × contact types is a tally, not a statement about a neuron type.
9. Combinations of dimensions (pairs, triplets) are parked, not rejected.
10. No arbitrary touch minimum. A result is left out only when it cannot be computed.
11. Measured values only, never protocol condition labels.
12. Among tied shapes, the answer is the simplest tied shape: fewest parameters, then the order flat, linear, logarithmic, quadratic, exponential, sigmoid. The highest-scoring shape and the tied list stay reported. The words describe the named shape's curve.
13. Every sentence keeps a shape word and relies on the printed strength. No R² floor and no "no usable fit" wording. A low held-out R² is the reader's guard: a sigmoid at 1.44% is not a usable fit, and the number shows it.

## Choices proposed in this plan, for the researcher to accept or change

Each is mine, not yet the researcher's. Each is one config value or one small rule, so changing it is cheap.

| # | Choice | Proposed | Why |
|---|---|---|---|
| P1 | 37 taps with approach speed ≤ 0 mm/s (minimum −530.8) | Left out of velocity curves only, kept for depth and area, counted in the output | A logarithm cannot use them, and every shape must be compared on the same touches. No reason column explains them |
| P2 | 4 touches with no contact (depth and area 0): ST13-03 taps 16 and 21, ST14-04 tap 12, ST16-05 tap 1156 | Left out, listed by id | A touch with no contact has no depth, area or firing to attribute |
| P3 | Which touches each curve uses | Each dimension uses every touch valid for that dimension and outcome, so `n` differs slightly by dimension | The probes dropped velocity-less touches from all three dimensions, which wastes 217 ST18-01 strokes for depth and area |
| P4 | Axis scale | Raw mm/s, mm and mm² | Logarithmic is its own candidate shape, so a log axis is not needed. Friday used log2 area |
| P5 | "Several shapes fit" | Shapes whose held-out R² is within one standard error of the best, over repeats. The simplest tied shape is the one named (the researcher's decision 12; the margin itself stays as proposed) | Avoids a fixed margin chosen by hand |
| P6 | Perimeter behind the 6 region outcomes | Keep Friday's: one fixed perimeter per neuron, from the all-touch map of both contact types | Inherited from Friday's teammate design, never explicitly approved. It already includes the 72 touches, so nothing rebuilds |
| P7 | Input table | Freeze a validated snapshot of today's outputs, read through a declared path | See Alternatives. Porting all producers is a separate plan |
| P8 | Thresholds for behaviour words and coverage gaps | 25% and 10% of the curve's change; 10 bins, under 2% of touches | Needed to turn a curve into words. Chosen by hand, with no basis in the data |

## Goals

### In Scope
1. Add the 72 missing touches to a single validated per-touch input table.
2. Fit flat, linear, quadratic, logarithmic, exponential and sigmoid curves per neuron × contact type × outcome × dimension: 22 × 7 × 3 = 462 curve sets.
3. Report per curve set: best shape, tied shapes, behaviour words, held-out R², R² on the fitted touches, `n`, range, and coverage gaps.
4. Report a tally per outcome × contact type × dimension.
5. Generate one sentence per curve set from the table, with no hand-edited numbers.
6. Produce figure galleries with the `scientific-article-writing` figure procedure, for the researcher to choose from.

### Out of Scope
- The 9 group-map outcomes.
- Pairs and triplets of dimensions.
- Significance testing, multiple-comparison correction, or any trust assessment. The researcher moved these to a later stage.
- Between-neuron analysis, skin location, statements about neuron types.
- Porting the producers outside git into the repository.
- Changing Friday's hub page.
- Curves "adjusted for" other dimensions. Each curve uses one dimension alone.

## Success Criteria

- [x] The input table holds exactly 7156 touches: Friday's 7084 plus the 72. The 4 no-contact touches are listed separately (7160 total, matching the all-touch map count). Rechecked 2026-11-02: `load_touch_table` passes its hash and counts, sources 7084 and 72, 4 no-contact touches.
- [x] Every one of the 462 curve sets has a row with an explicit status. A row left out says why. Rechecked 2026-11-02: 462 rows, all `scored`.
- [x] On simulated data with a known shape, the known shape is best or tied in at least 85% of runs at 200 touches. The 85% is hand-set, as the earlier 90% was.
- [x] On simulated data with no effect, the median best held-out R² is at most 0.02.
- [x] Every sentence's numbers re-read from the summary table with no mismatch, checked by a script. Rerun 2026-11-02 on the delivered folder: 462 curve-set and 42 tally sentences, no mismatch.
- [x] Rerunning with the same seed gives identical tables. Compared 2026-11-02, delivered run (6 workers) with the rerun of the same code (4 workers): all five tables byte-identical, `run_meta.json` differs only in worker count and timestamp.
- [x] `ST14-01 stroke`, `ST18-01 stroke` and `ST16-03 stroke` are traced by hand from input to sentence, as worked examples. The independent trace was rerun 2026-11-02 and reproduced the plan's figures in 3.4. On its second seed ST18-01 stroke names exponential, tied with sigmoid, at 10.0%, so the shape name there depends on the split. ST14-01 stroke is also traced in `docs/touch_response_curves/README.md`, where the ten repeat scores reproduce the table's 0.749668.
- [x] One gallery per result sits in the review folder, with `index.html` and `proposals.md`.

## Definitions

- **Neuron × contact type:** one neuron with its taps or its strokes (11 neurons, 22 combinations). Never "cell".
- **Curve set:** the six shapes fitted for one neuron × contact type × outcome × dimension.
- **Firing outcomes:**

| Outcome | Column | Touches with no value |
|---|---|---|
| Mean core firing | `fix__mean_core_iff_hz__basic` | 1657 |
| Max core firing | `fix__peak_core_iff_hz__basic` | 1657 |
| Mean mid-band firing | `fix__mean_ring_mid_iff_hz__basic` | 1200 |
| Max mid-band firing | `fix__peak_ring_mid_iff_hz__basic` | 1200 |
| Mean outer-band firing | `fix__mean_ring_foot_iff_hz__basic` | 412 |
| Max outer-band firing | `fix__peak_ring_foot_iff_hz__basic` | 412 |
| Max raw IFF | `own__max_iff_raw_hz` | 0 |

  Counts are before adding the 72 touches. A touch with no value pressed no skin in that region. It is absent for that outcome, never zero. A real 0 Hz stays 0.
- **Velocity:** tap = `tap_approach_w100`, approach speed over the 100 ms before contact. Stroke = `stroke_tangential`, speed along the skin during contact. Taps and strokes are never pooled, since they are different quantities.
- **Depth, area:** `touch_depth` (mm) and `touch_area` (mm²), means over contact frames.
- **Shapes:** with x standardised inside the fit and reported back in raw units:
  - flat: `a`
  - linear: `a + b·x`
  - quadratic: `a + b·x + c·x²`
  - logarithmic: `a + b·ln(x)`
  - exponential: `a + b·exp(c·x)`, levelling off for `c < 0`, speeding up for `c > 0`
  - sigmoid: `L + (U−L)/(1 + exp(−(x−x0)/s))`
- **Held-out R²:** `1 − Σ(y − pred)² / Σ(y − mean_train)²`, on touches the curve did not see. It can be negative, meaning worse than guessing the average. It is never clipped.
- **Best shape:** the simplest shape among those tied with the highest mean held-out R² over repeats, tied meaning within one standard error of it. So if flat is tied, the answer is "flat". The highest-scoring shape is reported separately.
- **Behaviour words:** computed from the best curve on a grid between the 5th and 95th percentile of x. Total change `Δ` = max − min of the curve.
  - **flat:** best shape is flat.
  - **peak / valley:** an interior extreme exceeds both ends by at least 25% of `Δ`.
  - **rises (falls), then levels off:** monotonic, and the last quarter of the range holds under 10% of `Δ`.
  - **rises (falls) slowly, then quickly:** monotonic, and the first quarter holds under 10% of `Δ`.
  - **rises (falls) steadily:** any other monotonic curve.
  - The 25% and 10% values live in config (proposed, P8).
- **Math name in a sentence:** shown only when its feature is visible. "Sigmoidal" requires `x0 ± 2s` inside the 5th to 95th percentile, and both plateaus inside the observed outcome range. Otherwise the table column keeps the name and the sentence uses words only.
- **Coverage gap:** the largest run of adjacent bins (10 equal-width bins between the 1st and 99th percentile) each holding under 2% of touches. It is reported with its limits and touch count. A sentence mentions it when the curve's largest change falls inside it (ST14-01 stroke: 68–104 mm/s, 1 of 88 touches). The definition gives ST18-01 stroke a gap at 303–335 mm/s (12 of 1065 touches), where the curve changes little, so its sentence names none. Its sparsest stretch below that, 47–79 mm/s with 22 touches, is just over the 2% limit of 21.3.
- **Tally:** per outcome × contact type × dimension: in how many neuron × contact types this dimension has the highest held-out R² among non-flat curves, the neuron × contact types where all three are flat, and the behaviour words. It also reports counts per strength band (under 10%, 10–25%, 25–50%, over 50%), so a win at 1.44% stays visible as weak. Bands are descriptive, not verdicts.

---

## Technical Design

### Approach

System type: batch, per-neuron analytics with reporting. The quality bar is reproducibility and traceability, not throughput. Three stages, with imports flowing one way: figures → tables → fitting → input.

**Scoring:** 5-fold random splits repeated 10 times, seeded per curve set with `SeedSequence`, so results do not depend on run order. Each fold's fit depends only on its training touches: its standardisation, search grid, limits and starts. A nonlinear shape scans a grid over its nonlinear parameters, with its intercept and slope in closed form, then refines the three lowest separated grid points locally. The fit on all touches gives only the reported parameters, the R² on fitted touches and the curve the words describe. It never reaches a fold. One repeat's held-out R² pools its squared errors across all folds before taking the ratio.

**Correction, 2026-11-01:** this paragraph first said that fits on all touches warm-start the fold fits, "which is what makes 50 × 462 × 6 fits feasible". That was a design error in this plan, found by the independent hand trace. A start computed from all touches has already seen the held-out touches, so those touches were not unseen as the Definitions require. On ST16-03 stroke, mean core firing and velocity, it gave sigmoid +2.2%. Searching on training touches alone gives −6.9%, with flat named. On shuffled firing the tracer found a median of +2.47% when the location was chosen on all touches and −10.73% when chosen on training touches. On simulated noise, sigmoid was named in 32.4% of runs with the warm start and 2.7% without. The grid search keeps the run feasible without it.

**A failed fit is a recorded result.** A nonlinear shape that does not converge gets status `did_not_converge` with its folds counted. It leaves the comparison for that curve set, visibly. Corrupt input raises.

**Cannot compute:** a shape is `not_computable` when a training fold holds no more touches than the shape has parameters, or when x has no variation. Logarithmic is `not_computable` if any `x ≤ 0` reaches it, which P1 prevents and an assertion guards. A small but computable result is reported with its `n`.

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|---|---|---|---|
| Choose shape by held-out R² | Directly measures prediction, the researcher's stated criterion | Slower; slight optimism from picking the best, bounded by the no-effect test | Chosen |
| Choose shape by AICc (used in the probes) | Fast | Favours extra bends as touches grow, gave no warning of poor prediction | Rejected; R² on fitted touches stays as a column |
| Nested splits for an unbiased best-shape score | No selection optimism | About 5× the fits, harder to explain | Rejected unless the no-effect test fails |
| Regression with all dimensions together | Separates correlated dimensions | the researcher asked for fit strength per dimension | Rejected. Correlated dimensions share credit, stated in output |
| PCA | Shows how features vary together | Has no target; firing loads weakly (median 0.24) | Rejected as method |
| Freeze a validated snapshot of Friday's outputs | Small, immediate, hash recorded | The producers stay outside git | Chosen (P7) |
| Port all producers into the repo first | Fully reproducible from raw data | Large separate job, delays the answer | Later plan |
| Reuse `rendering/fit_models.py` | Registry already exists | Sits in the rendering layer, so importing it into fitting points upward; its exponential only levels off; no flat or quadratic spec | New registry; `fit_models.py` left unchanged |

### Architecture & Module Contracts

New package `src/analysis/touch_response_curves/`.

| Module | Responsibility | Inputs → Outputs | Must NOT know about |
|---|---|---|---|
| `touch_table.py` | Load and validate the input table | path, expected counts → validated DataFrame; raises on any mismatch | Shapes, scoring, figures |
| `curve_shapes.py` | Registry of frozen shape specs (function, parameter count, start values) | x, y → fitted parameters or explicit non-convergence | Outcomes, neurons, splits, column names |
| `curve_scoring.py` | Repeated held-out scoring for one curve set | x, y, shapes, split settings, seed → per-shape scores | Neuron ids, outcomes, files |
| `curve_description.py` | Behaviour words, feature checks, coverage gaps | fitted curve, x, y, thresholds → words, flags, gap | Files, figures |
| `run_curves.py` | Loop over curve sets; write tables and run metadata | table, config, workers → `curve_fits`, `curve_summary`, `run_meta.json` | Plotting |
| `tally.py` | Tally and sentences from the summary | `curve_summary` → `tally.csv`, `sentences.md` | Fitting, raw touches |
| `presentation.py` | House style, palette, single `save_figure` | figure, fixed width and height → PNG, later SVG and EPS | Statistics |
| `figures/common.py` + gallery scripts | Prototypes from tables only, asserting denominators | tables → PNG, `index.html`, `proposals.md` | Fitting |

**Outputs** (under the node's folder, via `output_dirs.py`, not hard-coded):
- `curve_fits.parquet`: long table, one row per curve set × shape: status, parameters, `n`, R² on fitted touches, held-out R² mean and standard error, converged folds.
- `curve_summary.csv`: one row per curve set: best shape, tied shapes, words, held-out R², `n`, 5th and 95th percentile, gap, flags, correlation with the other two dimensions.
- `tally.csv`, `sentences.md`, `excluded_touches.csv`, `run_meta.json` (input hash, config, seed, library versions, timestamp).

**Config** (`configs/touch_response_curves.yaml`, read with ruamel.yaml at the entry point only): input path, outcomes, dimensions, shapes, folds, repeats, seed, word thresholds, coverage bins, workers.

**Integration:**
- `src/analysis/pipeline/output_dirs.py` — `LayoutEntry` for a `cross_touch_response_curves` node.
- `configs/analyse_workflow_processing_dag.yaml` and `.layout.json` — node.
- `configs/analysis_task_registry.yaml` — entry, enforced by `tests/test_task_registry.py`.
- `scripts/analysis_workflow_processing.py` — `@flow` and task entry.

**Environment:** the project env `social-touch-analysis` has scipy, scikit-learn and pyarrow. No new dependency. Friday's outside scripts need `<conda env>` for statsmodels, in Phase 1 only.

---

## Implementation Plan

### Phase 1: Complete the input table
**Started:** 2026-11-01T18:28+01:00
**Completed:** 2026-11-01T18:39+01:00
**Goal:** one validated table with the 72 touches. Runs outside the repo, on Friday's scripts.

- [x] 1.1 Run `av1_add72.py own --workers 4` under `...\stats_design\analysis_v1\code\`. The stopped job left only `refcheck.json` and `rawmax_72.csv`. About 2.5 CPU-minutes by scaling, unmeasured for session loading.
- [x] 1.2 Read the six region outcomes for the 72 from the existing fixed perimeters, unchanged.
- [x] 1.3 Compute velocity for the 72 with `av2_velocity.py`. It takes touch ids from `_own.csv`, so extend its touch list. Confirm the 7084 existing velocities are unchanged.
- [x] 1.4 Write the merge step, which does not exist yet, as a script beside `av1_add72.py`, producing the snapshot and a hash. Do not touch `load_touches`.
- [x] 1.5 Check: 7156 rows, unique touch ids, the 7084 existing rows identical to Friday's values, 72 new rows per neuron × contact type matching `missing_touches.csv` (50 taps, 22 strokes).
- [x] 1.6 Report the 72's real velocities, since Friday's "fastest" is contradicted on the old velocity (tap median 92.6 vs 189.8 mm/s). Correct `docs/rf_stats_hub/TRANSPARENCY.md` in Phase 5.

**Files:** outside git only, under `...\stats_design\`.
**Dependencies:** none.

### Phase 2: Fitting core
**Started:** 2026-11-01T18:44+01:00
**Completed:** 2026-11-01T19:30+01:00, simplest-shape naming and 85% bar added after the researcher's decisions the same day.
**Goal:** shapes, scoring and description, proven on simulated data before real data.

- [x] 2.1 `curve_shapes.py`, registry and multi-start fitting.
- [x] 2.2 `curve_scoring.py`, seeded repeated splits, each fold fitted on its training touches alone (corrected from warm starts, see Technical Design).
- [x] 2.3 `curve_description.py`, words, feature checks, gap.
- [x] 2.4 Tests below, including the known-shape and no-effect simulations. The tests are written and run, and all pass at the 85% bar.
- [x] 2.5 Measure seconds per curve set. Set the worker count from it: at most 12 workers in total across concurrent jobs, Idle priority. First result, with the warm start: 1.58 s mean, 0.89 s median, 8.44 s maximum per set, over 42 of the 462 real curve sets, timing only. Result after removing it (Phase 3): 3.34 s mean, 1.67 s median, 16.39 s maximum per set, over the same 42 sets on one worker, projected 1544 s for all 462. The full run took 11 min on 6 workers while 6 other Idle workers ran simulations. Workers: 6 at Idle priority. Set one BLAS thread per worker.

**Measured results, re-measured on 2026-11-01 after the warm start was removed. 1000 simulated runs per row, 200 touches, true curve explains half the outcome variance. The test itself uses the first 200 of these runs:**

| True shape | Best or tied | Named (simplest tied) | Best or tied, test's 200 runs | Bar (≥ 85%) |
|---|---|---|---|---|
| Linear | 89.3% | 89.3% | 88.0% | Met |
| Logarithmic | 88.1% | 88.1% | 89.5% | Met |
| Quadratic | 100.0% | 100.0% | 100.0% | Met |
| Exponential, levelling off | 91.6% | 88.5% | 90.5% | Met |
| Exponential, speeding up | 91.9% | 87.6% | 91.5% | Met |
| Sigmoid | 97.8% | 94.9% | 97.5% | Met |

The bar applies to "best or tied"; the named share is reported, not tested.

At 20% signal (100 runs per row, about ±4 points, not tested): best or tied is linear 82%, logarithmic 84%, quadratic 100%, exponential levelling off 47%, exponential speeding up 82%, sigmoid 54%. Only quadratic reaches 85%, so at weak signal the named shape is often not the true one. Named shares: 82%, 82%, 100%, 35%, 57%, 46%.

No effect, same size: median best held-out R² 0.0000 (bar ≤ 0.02, met, also over the test's 200 runs), 90th percentile 0.0127. Named shape: flat 76.9%, linear 7.8%, logarithmic 5.3%, exponential 5.1%, sigmoid 2.7%, quadratic 2.2%. Before the correction these were flat 53.5% and sigmoid 32.4%. On pure noise 23.1% of curve sets still name a non-flat shape, and the printed strength is the guard (decision 13). Sigmoid did not converge in 15 of the 1000 runs.

**Choices the plan did not fix, made in Phase 2:**
- One repeat's held-out R² pools all its folds, so there is one R² per repeat. The standard error is taken over repeats, using the best shape's value.
- A shape needs all its folds to converge to enter the comparison. On the real data, sigmoid leaves in 5 of 462 curve sets (50 with the warm start and its old search). No other shape leaves.
- Nonlinear search limits in `curve_shapes.py`, each computed from the touches being fitted: exponential total exponent change at most 30 across the x range; sigmoid width from 0.001 to 10 ranges, centre at most one range beyond the data. Without them, in a 20-run trial with a 200-evaluation budget, sigmoid fits failed in 70 to 100% of runs on linear, logarithmic and exponential curves.
- Solver budget 1000 evaluations, relative tolerance 1e-6, as `SolverSettings`. Phase 3 config needs these two values.
- A shape also needs as many distinct x values as parameters, otherwise `not_computable`.
- Fewer touches than folds gives status `too_few_touches_for_folds`.
- A curve reversing by less than the peak threshold takes the words of its net direction.
- "Largest change inside the gap" means no window of the gap's width holds more change, so a straight line across a gap counts.

**Files:** the three modules, `tests/test_curve_shapes.py`, `tests/test_curve_scoring.py`, `tests/test_curve_description.py`.
**Dependencies:** none, can run alongside Phase 1.

### Phase 3: Real run, tables, sentences
**Started:** 2026-11-01T20:11+01:00
**Completed:** 2026-11-02T00:14+01:00, after the correction to the scoring in Technical Design. Every number here comes from the corrected run.
**Goal:** all 462 curve sets and their sentences.

- [x] 3.1 `touch_table.py`, `run_curves.py`, `tally.py`, config.
- [x] 3.2 Run in full. Report status counts first.
- [x] 3.3 Sentence check script: re-read each number from `curve_summary.csv`, stop on mismatch.
- [x] 3.4 Hand-trace the 3 worked examples from raw rows to sentence, in a fresh agent that has not seen the fitting code's notes. Record: `<scratchpad>`, searching each fold on training touches only. All three reproduce after the correction: ST14-01 linear (pipeline 75.0%, tracer pooled 75.6% and 75.4% on its two seeds), ST18-01 sigmoid (10.1%, tracer 10.1% and 10.0%, exponential close behind) and ST16-03 flat.
- [x] 3.5 Register the node (`output_dirs.py`, DAG YAML, layout JSON, registry, flow script).

**Files:** the modules, `configs/touch_response_curves.yaml`, the integration files, `tests/test_touch_table.py`, `tests/test_tally.py`.
**Dependencies:** Phases 1 and 2.

### Phase 4: Figure galleries
**Started:** 2026-11-02T00:36+01:00
**Completed:** 2026-11-02T00:49+01:00, galleries delivered. No figure is final; that is the researcher's choice.
**Goal:** candidates for the researcher to choose from. This phase ends when galleries are delivered; iteration then follows the researcher's picks and only ends on the researcher's words about a named version.

- [x] 4.1 `presentation.py`. The repo has no shared presentation layer and the figure procedure requires one. Reuse the Okabe-Ito order in `rendering/neuron_type_colors.py` for colours only, never to label neuron types.
- [x] 4.2 Claim check per result, in one or two sentences, before any drawing.
- [x] 4.3 One gallery per result, about 14 distinct encodings each, ids `P01`, PNG only, with `index.html`, `proposals.md`, and `common.py` asserting denominators:
  - **Result A:** one neuron × contact type × outcome × dimension: touches, best curve, words, strength, coverage.
  - **Result B:** all 22 × 7 × 3 strengths and shapes at a glance.
  - **Result C:** the tally per outcome and contact type.
- [x] 4.4 Put galleries in a durable folder, `<figure-review folder>\touch_response_curves_gallery_<date>\`, not in Temp and not in staged figures. Delivered in `...\touch_response_curves_gallery_2026-11-02\`: `result_A` 15 prototypes, `result_B` 15, `result_C` 14.

**Choices the plan did not fix, made in Phase 4:**
- Width 456 pt, taken from the figure procedure, because no journal is chosen. It is one value in `figures/build_galleries.py`.
- Strength levels on figures: flat apart from the band under 10%, since a flat curve prints 0.0% and is a different statement from a shape word at low strength. Under 10% is grey and hatched wherever fills allow.
- `save_figure` raises on transparency, on content past the canvas, on a text with an underscore, and on overwriting a file unless `--redraw` is given. `figures/common.py` also raises on the sentences' forbidden terms in figure text and on the pages.
- Loading the tables also recomputes, for all 462 curve sets, the touch count, the R² on fitted touches and the curve's total change from the reported parameters. All agree with the summary. No fit runs.
- The claim check was a script over the tables, run before drawing, not a separate agent as the figure procedure describes.

**Files:** `presentation.py`, `figures/`; gallery output outside git.
**Dependencies:** Phase 3.

### Phase 5: Documentation
**Started:** 2026-11-02T00:52+01:00
**Completed:** 2026-11-02T01:02+01:00
- [x] 5.1 Add the method and how to run it, below.
- [x] 5.2 Update the brainstorm's status and open questions.

**Choices and checks the plan did not fix, made in Phase 5:**
- The ST14-01 stroke clump numbers were rechecked by rerunning `oddities.py` from the scratchpad against the delivered tables: 0.341, 0.274, 0.653.
- Split-seed sensitivity had no measurement, so all 462 curve sets were run once more with seed 20261102, into the scratchpad folder `p5\other_seed_run`, leaving the delivered outputs untouched. Named shape changes in 60 of 462, words in 33, flat versus non-flat in 10, strength band in 11. Median strength move 0.22 points, largest 10.0 points, at n = 8. Sigmoid fails to converge in 10 curve sets instead of 5. One extra seed only.
- The percentiles for the 72 touches were recomputed from the frozen table: each added touch ranked among the earlier touches of its neuron × contact type. Ranking among all touches, the 72 included, gives different values (depth 91.7 and 98.6).
- The depth and area correlation on the method page is 0.87, the median over the 154 rows of the delivered summary. The 0.86 in Risks is the earlier probe's.

**Dependencies:** Phase 3.

---

## Testing Plan

### Unit Tests
- [x] Each shape recovers known parameters from noisy simulated data.
- [x] Exponential recovers both levelling-off and speeding-up forms.
- [x] Held-out R² is computed against the training mean and can go negative, unclipped.
- [x] Altering a fold's held-out touches leaves its fit and its predictions unchanged, for every shape. The score equals an independent loop over training-only fits.
- [x] One repeat's R² pools its errors across folds.
- [x] Shuffled outcome on a small set gives no systematic positive held-out R².
- [x] Known shape best or tied in at least 85% of runs at 200 touches. The 85% is hand-set. Tested at 50% signal.
- [x] No-effect data: median best held-out R² at most 0.02. Flat is named in most runs (over 50%, hand-set; measured 76.9%) and a sigmoid in at most 10% (hand-set; measured 2.7%). These bars catch the leak; for real data the printed strength stays the guard (decision 13).
- [x] Each behaviour word on a hand-built curve, including peak vs "rises then levels off".
- [x] Sigmoid name withheld when a plateau is outside the observed range (the −7.7 Hz case).
- [x] Coverage gap found on two clumps, absent on uniform data.
- [x] Same seed gives identical scores regardless of order and worker count.
- [x] Failed fit yields `did_not_converge`, never a low score or NaN.
- [x] `touch_table` raises on a duplicate id, wrong count or missing column.

### Integration Tests
- [x] Small simulated table through input → fits → summary → tally → sentences.
- [x] Sentence check script catches a deliberately altered number.

### Manual Verification
- [x] The 3 worked examples. See 3.4.
- [x] Compare with the probe in `shape_probe.py`: ST14-01 stroke velocity should stay high and ST16-03 stroke flat. Explain any large change. Result: ST14-01 stays high (75.0%) and ST16-03 stroke is flat, as expected, after the correction.
- [x] Held-out R² is at or below R² on fitted touches in nearly all curve sets. Result: all 462 for the named shape and all 2767 scored shape rows, ignoring differences below 1e-9 on flat curves.

### Edge Cases
- [x] ST16-02 tap with mean core firing: 8 touches. Training folds hold 6 touches, more than any shape's parameters (at most 4), so every shape is computed, with `n` shown. Only 5 or 6 touches make the sigmoid `not_computable` by count. Tested on simulated data; the real case is checked in Phase 3.
- [x] All firing values equal: R² undefined, explicit status.
- [x] Depth values near 0 (minimum 0.010 mm) with a logarithmic fit.
- [x] Many tied x values.

---

## Documentation Plan

- [x] `docs/touch_response_curves/README.md`: the question, how to read a sentence, one worked example, every file and column, the glossary terms.
- [x] `docs/claude/architecture.md`: add the package and node.
- [x] `docs/rf_stats_hub/TRANSPARENCY.md`: correct "fastest" for the 72 touches and add the 4 no-contact touches.
- [x] Docstrings cite the definitions above. Checked 2026-11-02: `curve_shapes.py`, `curve_scoring.py`, `curve_description.py`, `run_curves.py` and `tally.py` already do, and nothing changed.

---

## Rollback Plan

1. All work is on its own branch, and outputs sit in the new node's folder. Delete the branch and folder to revert.
2. The snapshot is a new file. Friday's outputs are read only and stay unchanged, confirmed by 1.5.
3. Integration edits are one commit, revertible alone.

---

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| The base branch holds about 34 uncommitted files, including the untracked 2×2 store | High | Med | Land them with `/wrap-up` before branching, or branch knowing they stay in the tree. This plan needs only the layout files, so it must not sweep them in. Decide at `/plan-implement` |
| Correlated dimensions share credit, so a dimension can look strong through another (depth and area rank correlation median 0.86) | High | High | Inherent to single-dimension curves and accepted by the researcher. Every row shows the correlations with the other dimensions |
| Random splits look optimistic if nearby touches resemble each other | Med | Med | Accepted, since order is irrelevant by the researcher's decision. Reported as "unseen touches", with both R² columns |
| Curves bridge two speed clumps, so the shape in the gap is unsupported | High | High | Coverage gap column and sentence wording; Result A figure shows touches |
| Sigmoid and exponential fits unstable at few touches | Med | Med | Convergence counted, tied shapes shown, `n` shown |
| Region outcomes differ in which touches they use, so strengths across outcomes rest on different touches | High | Low | `n` per row |
| Snapshot drifts from the producers outside git | Low | Med | Hash in `run_meta.json`; porting is a later plan |
| Stopped 72-touch job or Friday's scripts behave differently now | Low | Med | Step 1.5 stops on any change to the existing 7084 rows |
| CPU contention | Med | Low | At most 12 workers in total, Idle priority |

---

## Timeline

| Phase | Effort | Dependencies |
|---|---|---|
| 1 Input table | Half a session; compute minutes | None |
| 2 Fitting core | One session | None |
| 3 Real run | One session; compute measured in 2.5 | 1, 2 |
| 4 Galleries | One session per result, then the researcher's rounds | 3 |
| 5 Docs | Part of a session | 3 |

---

## References

- Brainstorm: `docs/development/brainstorms/touch-dimension-drivers.md`
- Friday's hub: `docs/rf_stats_hub/rf_stats_hub.html`, `docs/rf_stats_hub/TRANSPARENCY.md`
- Figure procedure: `<claude config folder>`
- Engineering guidance: `<claude config folder>`
- Trial scripts, temporary, to copy if wanted: `<scratchpad>`

## Modified Files

<!-- auto-generated by /plan-implement — do not edit manually -->
- configs/analyse_workflow_processing_dag.layout.json
- configs/analyse_workflow_processing_dag.yaml
- configs/analysis_task_registry.yaml
- configs/touch_response_curves.yaml
- docs/claude/architecture.md
- docs/development/brainstorms/touch-dimension-drivers.md
- docs/development/plans/active/touch-response-curves-firing.md
- docs/rf_stats_hub/TRANSPARENCY.md
- docs/touch_response_curves/README.md
- scripts/analysis_workflow_processing.py
- scripts/check_touch_response_sentences.py
- scripts/migrate_output_dirs.py
- src/analysis/pipeline/output_dirs.py
- src/analysis/touch_response_curves/__init__.py
- src/analysis/touch_response_curves/curve_config.py
- src/analysis/touch_response_curves/curve_description.py
- src/analysis/touch_response_curves/curve_output_names.py
- src/analysis/touch_response_curves/curve_scoring.py
- src/analysis/touch_response_curves/curve_shapes.py
- src/analysis/touch_response_curves/curves_workflow.py
- src/analysis/touch_response_curves/figures/__init__.py
- src/analysis/touch_response_curves/figures/build_galleries.py
- src/analysis/touch_response_curves/figures/common.py
- src/analysis/touch_response_curves/figures/gallery_pages.py
- src/analysis/touch_response_curves/figures/result_a_protos.py
- src/analysis/touch_response_curves/figures/result_b_protos.py
- src/analysis/touch_response_curves/figures/result_c_protos.py
- src/analysis/touch_response_curves/presentation.py
- src/analysis/touch_response_curves/run_curves.py
- src/analysis/touch_response_curves/sentence_check.py
- src/analysis/touch_response_curves/tally.py
- src/analysis/touch_response_curves/touch_table.py
- tests/test_curve_description.py
- tests/test_curve_scoring.py
- tests/test_curve_shapes.py
- tests/test_tally.py
- tests/test_touch_response_curves_integration.py
- tests/test_touch_response_presentation.py
- tests/test_touch_table.py
