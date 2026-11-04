# Touch response curves: current state of decisions and directions

**Last updated:** 2026-11-03
**Branch:** `feature/touch-response-curves-firing`
**Stage:** proof of concept and sandboxing. Clean-up and polish are deferred; printed numbers must still be right.
**Replaces as the overview:** `docs/development/plans/active/touch-response-curves-firing.md`, which covers only the first firing run on old inputs.

In this file, **Decided** means the researcher decided it. **Working choice** means an agent chose it to keep going and the researcher hasn't confirmed it. Anything can still change.

---

## 1. Goal

Two sentences, regardless for now of how strongly the data can be trusted (trust comes later):

- "Neuron N × contact type T: outcome follows dimension D with shape S", with its range and fit strength.
- "Outcome OC follows touch dimension D", as a tally across neuron × contact types.

Results stay per neuron × contact type. Conjecture about kinds of neuron waits for the between-neuron stage.

---

## 2. Where things stand

```mermaid
flowchart TD
  A[Tap fall speed and stroke tangential velocity] --> B[Valid touches]
  B --> C[Reference maps and fixed perimeters]
  B --> D[Overlapping boxes and group maps]
  C --> E[7 firing outcomes, per touch]
  D --> F[6 map outcomes, per group]
  E --> G[Curves, sentences, tally]
  F --> G
  G --> H[Review figures and page]
```

| Work | State on 2026-11-03 |
|---|---|
| **Current results:** tap fall speed and stroke contact speed | **Complete** 2026-11-03: 7145 valid touches, in new `*_contact_speed` folders; page `<figure-review folder>\touch_response_curves_gallery_2026-11-02\all_13_outcomes_contact_speed\index.html`. ST18-01's perimeter is unsettled: its region outcomes depend on it |
| Rebuild on tap fall speed only | Complete: 6935 valid touches, in `*_fall_speed` folders; now a comparison |
| Earlier results on 6723 touches, `tap_approach_w100` | Complete; superseded for tap velocity |
| Review page, 13 outcomes | Complete on current results |
| Depth, measured vs label | Complete on current results; firing comparable, map comparison not settled; goes out of date with the rebuild |
| Tap 24 cm/s investigation | Complete; led to the rebuild |
| Label vs measured figures | Complete on current velocity; tap needs redrawing after the rebuild |
| Commits | Nothing since `c570ecd` is committed |

---

## 3. Outcomes

**Decided: 13 kept** (2026-11-03).

| Family | Unit | Outcomes |
|---|---|---|
| Firing, 7 | One value per touch | mean core firing, max core firing, mean mid-band firing, max mid-band firing, mean outer-band firing, max outer-band firing, max raw IFF |
| Map, 5 | One value per group of similar touches | core area, mid area, foot area, foot Dice, peak shift |
| Coverage, 1 | One value per group | coverage area: kept among the outcomes, set apart, labelled "describes the touches" |

**Decided: dropped.** Coverage-matched foot Dice, peak shift and foot area ratio. The researcher: "we'll ignore "Coverage-matched reference foot" from now on." The earlier result tables keep their columns; the figures filter them out. The rebuild doesn't compute them.

Consequence: foot area ratio is gone entirely, and nothing now corrects plain foot Dice and peak shift for where the touches landed (open item 4).

---

## 4. Inputs

All **Decided** unless marked.

| Topic | State |
|---|---|
| Dimensions | Velocity, depth, area. Depth and area always separate, never merged into "contact" |
| Combinations of dimensions | Parked; the researcher is unsure what to ask of them yet |
| Touch position | Out |
| Skin location | One value per neuron (anatomy of the site); between-neuron stage only |
| Order, block, fatigue | No such terms. Neurons don't care about order, and the protocol handles fatigue |
| Tap velocity | Fall speed per tap (2026-11-03), at the contact point, 12 Hz low-pass, hard limits only, one skin normal per trial (rebuild's working choices). Not an absolute speed: ST13-01 whole hand reads 395 mm/s at 24 cm/s, unconfirmed. Definition: `...\stats_design\touch_response_curves_input_fall_speed\README.md` |
| Stroke velocity | **Speed of the contact on the skin** (2026-11-03): groups by the 4 mm rule, merges and splits handled, group centres, median across groups per frame, no skin normal and no radius. Rebuild running in `*_contact_speed` folders. Whole-hand strokes read high when slow (37 mm/s at a nominal 10) |
| Retired | Old 3-D hand speed; `tap_approach_w100`; `stroke_tangential` |
| Valid touch | Has depth, area and velocity, all above 0. An invalid touch leaves everything, including reference maps and fixed perimeters. Currently 6723 of 7156; the rebuild will change this |
| Boxes | ±25 mm/s, ±0.5 mm, ±100 mm², neighbours overlapping at half a width, pooled anchoring per contact type. **No minimum touches per box** |
| Map outcomes' placement | Keep the overlapping boxes |
| Perimeters | New perimeters accepted for now. Core, mid and foot |

---

## 5. Method

All **Decided** unless marked.

| Topic | State |
|---|---|
| Shapes compared | Flat, linear, logarithmic, quadratic, exponential, sigmoid |
| Naming a shape | Prediction names it. Ties go to the simplest tied shape; the tied list is kept |
| Ties | One standard error across groups (map outcomes); hide one group at a time, leaving out groups that share a touch with it |
| Shown per curve | Fit to its own points and prediction, both |
| Minimum strength | None. Every sentence keeps a shape word and relies on the printed strength |
| Flat wording | "is flat across area (predicts 0.0%; a quadratic fits 82.3% of its own touches and predicts −39.7%; ...)" |
| Very low prediction | Printed as "below −100%", never the raw number |
| Map scores | Both printed, each named: against the training average and against the overall average |
| Reporting | Per neuron × contact type; tallies allowed; no statements about kinds of neuron |
| **Working choice** | A shape whose solver fails leaves that comparison (sigmoid in 26 of 594 sets on current results) |

---

## 6. Figures

| Figure | State |
|---|---|
| Result A | **Decided** design: P15, all outcomes per neuron × contact type. Now 13 outcomes on one PNG and on 5 pages |
| Result B, base | **Decided**: P02 v1 stacked, merged with P11 triangles, datapoints being neurons. Built as P02 v3 stacked; the researcher hasn't yet said whether it's kept |
| Result B, headers | **Decided** direction: tiered ("core" over "mean Hz", "max Hz" over velocity, depth, area). Built |
| Result C | **Decided**: dropped |
| Label vs measured | **Decided**: dots style from the tap investigation's figure A is available as default; histograms kept |
| **Working choices** | Neurons numbered 1 to 11 in triangles; transposed version turns only the grid; overlap list under crowded triangles; P04 still present; dropped P02 and P11 layouts still present |
| Outcome guide | **Decided**: on by default, one drawing, firing arrows on the left, map arrows on the right, viewer colours. Numbers are made up and labelled so |

---

## 7. Findings so far

Each rests on current results and may move with the rebuild, unless stated.

- **Tap velocity fault.** `tap_approach_w100` reads too low on fast taps: 100 ms window overrun, nearly still knuckle point on whole-hand taps, 6 Hz filter. Labels are right (570 of 570 trials match raw logs). The toucher also varies tap size. Extraction share of 24 cm/s taps: ST14-02 93%, ST13-01 56%, ST16-05 33%, ST18-01 18%, ST13-03 10%.
- **Labels vs measured.** Medians rise in label order in 57 of 66 figures.
- **Depth label vs measured.** Measured predicts higher in 104 of 154 firing comparisons, label in 42, tied 4, no result 4. Map and coverage: 113 measured, 19 tied, 0 label of 132, but the hiding rule thins only the label's own data; keeping every other group gives 73, 55, 4.
- **Highest dimension, map outcomes excluding coverage (88 sets):** velocity 11, depth 18, area 59. Coverage (22): velocity 0, depth 1, area 21. Same on both scores.
- **Prediction scores.** With known answers, the training average lands nearer the truth; the overall average reads low, worst with few groups. Known shape names are unreliable at 51 groups (a strong sigmoid is best or tied in 30% of runs).
- **Perimeters.** ST13-02 core and mid and ST14-04 mid flip on tiny changes; foot was stable on all 11 before the rebuild. The ST18-01 jump comes largely from touches lost to a stroke velocity fault (open item 2). In the rebuild, ST13-01 core and mid also jump.

---

## 8. Open items

**Bearing on whether results can be trusted**

1. **Region max firing above max raw IFF**, in 5 to 8% of touches (core 244 of 5008, mid band 365 of 5648, outer band 510 of 6674), by up to 127 Hz. Max raw IFF was expected to be a ceiling. Not traced. It could affect the firing outcomes. The researcher hasn't decided whether to trace it.
2. **Whole-hand stroke touches lost: traced 2026-11-03; contact-speed velocity recovers 216 of 217 (rebuild running).** ST18-01 × stroke lost 217 touches to an extraction fault, not missing data: `stroke_tangential` looks for a skin normal at the average of the contact patch, and for a whole hand that average can land in a gap. 216 can be recovered from the forearm mesh. Removing them wasn't neutral (invalid touches have 1.69× the area and 1.38× the depth of valid ones in the same trial), and they explain most of the ST18-01 perimeter jump, which was earlier called mainly real. Evidence: `<figure-review folder>\tap_24cms_velocity_investigation_2026-11-03\st18_01_stroke\README.md`.
3. **Perimeter sensitivity.** New perimeters were accepted for the 6723-touch run; those from the rebuilds aren't reviewed. ST18-01 reads 61/136/230 mm² (core/mid/foot) on 1618 touches and 1028/1068/1175 on 1833, flips at 211 of the 215 returned touches, and reads 2/104/2395 with half of them. Thin bands leave ST18-01's mid and outer firing blank on most touches. ST13-02, ST14-04, ST13-01 also flip. Why is not traced.
4. **Plain foot Dice and peak shift partly reflect where touches landed.** 570 groups reached none of the reference foot, so their Dice is forced to 0. With coverage matching dropped, report these two curves with that caveat. Whether velocity, depth or area also change how much skin is reached: not measured.
5. **Fall speed reads low**, and its filter and contact point choices come from the investigation. Not separately reviewed.
6. **ST16-05 blocks 13 to 16:** corrected positions don't match the configured recipe. They hold no tap at 18 or 24 cm/s; origin unknown.

**Choices waiting for the researcher**

7. Merged Result B: keep it? Stacked or transposed? Keep P04?
8. Depth label vs measured: rerun after the rebuild? Design a fairer map comparison, or is firing enough?
9. Label figures: tap bars are every second heatmap box, stroke bars are shifted to share edges (10.25 mm/s, 0.41 mm, 5.97 mm²). Keep, or align stroke to its own boxes?
10. Result B header: "area" appears as both a map word and a touch dimension; rename to "map area"?
11. ST18-01 × tap known-shape runs (a few hours), optional.

**Parked from earlier**

12. Stability of shape names across seeds (second-seed comparison not rerun on valid touches); minimum transition touches for "sigmoid"; two-clump warning; failing-shape rule.
13. Between-neuron stage, including skin location, and combinations of dimensions.
14. Trust stage: what makes a fit trustworthy.

**Housekeeping, deferred while sandboxing**

15. Commit: all work since `c570ecd`, and the `explain-visually` skill edit. PR base branch (`feature/analysed-layout-branches` push or `dev`) undecided. The feature/analysed-layout-branches branch isn't pushed without the researcher's approval.
16. Pipeline node's output folder (`output_dirs.py`), and the method guide, viewer config, `all_16_outcomes` folder name and `score_decision.html` that still state old counts. 264 old figure files make the review page's claim check report 44 failures per score, by agreement.
17. `load_rf_maps.py` exists only in another session's temporary folder; other temporary records aren't yet somewhere durable.

---

## 9. Suggested order (proposal)

1. Finish the rebuild; review touch counts, perimeters and what changed in the curves.
2. Trace item 1, since all 7 firing outcomes depend on it.
3. Choose figures (item 7) on the rebuilt results.
4. Rerun depth label vs measured if still wanted (item 8), and redraw the label figures.
5. Commit, then decide on the between-neuron and trust stages.

---

## 10. Where things are

Current results and figures:

- Firing results: `<data root>/4_analysed\4_cross\10_touch_response_curves_valid\`
- Map results: `<data root>/4_analysed\4_cross\10_touch_response_curves_map_outcomes\`
- Review page: `<figure-review folder>\touch_response_curves_gallery_2026-11-02\all_16_outcomes\index.html` (13 outcomes; folder name out of date)
- Previous version with coverage matching: `<figure-review folder>\touch_response_curves_gallery_2026-11-02\all_16_outcomes_with_coverage_matched\`
- Valid-touch inputs: `<figure-review folder>\rf_boundary_methods_investigation\stats_design\touch_response_curves_input_valid\`
- Method guide: `<repo>\docs\touch_response_curves\README.md`

Rebuild, in progress:

- Results: `<data root>/4_analysed\4_cross\10_touch_response_curves_fall_speed\` and `...\10_touch_response_curves_map_outcomes_fall_speed\`
- Inputs: `<figure-review folder>\rf_boundary_methods_investigation\stats_design\touch_response_curves_input_fall_speed\`
- Review page: `<figure-review folder>\touch_response_curves_gallery_2026-11-02\all_13_outcomes_fall_speed\`

Side work:

- Tap investigation: `<figure-review folder>\tap_24cms_velocity_investigation_2026-11-03\README.md`
- Depth label vs measured: `<figure-review folder>\depth_label_vs_measured_2026-11-03\index.html`
- Label vs measured: `<figure-review folder>\touch_labels_vs_measured_2026-11-03\index.html`
- Group RF viewer: `scripts\launch_group_rf_viewer.py`; its config still names the old 7156-touch table

Superseded, kept as records: `<figure-review folder>\touch_response_curves_gallery_2026-11-02\score_decision.html`, `map_outcomes_decisions.html`, `reference_foot_explained.html` (half-edited, not rebuilt or checked after a stopped fix).
