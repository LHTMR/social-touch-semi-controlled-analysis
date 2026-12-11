# Stroke-direction hotspot: decision record (2026-12-11)

Status: approved by Basil, wrapped up. **Figure 1 (all speeds) is planned as a main figure of the paper.**

## Question

For one neuron at a time, strokes only: does the place where a single stroke drives the neuron hardest (its hotspot) differ between distal-going strokes (moving toward the wrist) and
proximal-going strokes (moving toward the elbow), measured along the arm from the neuron's average hotspot? Taps are not part of this analysis. Each neuron is analysed on its own; nothing is
pooled across neurons and there are no trial, block-order or touch-id terms.

## Definitions

- **Strokes used:** valid single touches of the final manually aligned data (`3_merged`), contact area below 350 mm2 (3000 strokes in 11 neurons).
- **Flattened map:** the aligned SLIM-UV forearm map in mm (`compute_uv_to_mm_scale`).
- **Hotspot of a stroke:** the pressed SLIM vertex with the highest depth-weighted mean instantaneous firing frequency of that single stroke; on an exact tie the centre of the tied vertices (more than 10 tied raises).
- **Average hotspot of a neuron:** the mean of its single-stroke hotspots, both directions together. The mean position shift is therefore exactly zero, and the two direction means have opposite signs by construction.
- **Arm axis and along-arm position:** the axis is the principal axis of the neuron's displacement vectors of small valid strokes (at least 10 mm). The elbow end is the one that agrees with the old
  (2026-11-19) researcher-drawn proximal/distal labels of the same strokes (agreement 99.8 to 100 % in all 11 neurons; below 90 % raises). Along-arm position = (hotspot - average hotspot) . w, w = unit vector toward the wrist.
- **Direction:** from the line-fitted start-to-end displacement of the stroke (`compute_stroke_uv_motion`): at least 10 mm and within 60 degrees of the axis; distal-going = toward the wrist, proximal-going = toward the elbow.
- **Gap:** mean position of distal-going strokes minus mean position of proximal-going strokes (mm).

## Tests (per neuron)

- Gap with a 95 % percentile bootstrap interval (20000 draws, strokes resampled inside each direction).
- Label shuffle: direction labels shuffled among the neuron's strokes, 200000 draws, two-sided, p = (1 + count) / (1 + draws); Holm over the 11 neurons. Welch t-test as cross-check.
- Location control: Freedman-Lane permutation test of the direction coefficient with the stroke midpoint along the arm in the model (t statistic, 20000 draws, Holm over 11 neurons).
- Effect size: gap divided by the SD of the neuron's single-stroke positions. A neuron with fewer than 10 strokes in a direction is drawn, labelled n<10 and left out of the Holm family (does not occur at all speeds).
- Error bars on the figure are 95 % t intervals of the mean, not spreads.

## Result per neuron (all speeds, strokes under 350 mm2)

| Neuron | n proximal / distal | Gap distal minus proximal, mm [95 % interval] | Holm p (label shuffle) | Level | Holm p, location fixed |
|---|---|---|---|---|---|
| N1 | 25 / 35 | -7.7 [-12.3, -3.5] | 0.0062 | ** | 0.0306 |
| N2 | 342 / 332 | -4.6 [-5.6, -3.5] | 0.0001 | *** | 0.0005 |
| N3 | 114 / 126 | -6.4 [-8.5, -4.2] | 0.0001 | *** | 0.0005 |
| N4 | 216 / 213 | +3.3 [+2.6, +4.0] | 0.0001 | *** | 0.0005 |
| N5 | 63 / 63 | -3.5 [-6.2, -0.8] | 0.0644 | ns | 0.2010 |
| N6 | 17 / 16 | -4.9 [-9.4, -0.5] | 0.1933 | ns | 0.1927 |
| N7 | 427 / 364 | +1.6 [+0.8, +2.4] | 0.0018 | ** | 0.0005 |
| N8 | 65 / 71 | +1.4 [-4.3, +7.3] | 1.0000 | ns | 0.7593 |
| N9 | 155 / 167 | +0.5 [-1.4, +2.3] | 1.0000 | ns | 0.2010 |
| N10 | 74 / 63 | +10.4 [+4.9, +15.8] | 0.0026 | ** | 0.0045 |
| N11 | 27 / 25 | +3.7 [-1.8, +9.0] | 0.5549 | ns | 0.5091 |

Six neurons differ (N1, N2, N3, N4, N7, N10); all six survive the location control. The sign differs between neurons: positive gaps (N4, N7, N10) = distal-going hotspots nearer the wrist; negative (N1, N2, N3) the opposite.
Neurons are not grouped by type in any statement.

## Timing-offset reading and the low-speed check

The final merge is aligned by hand, with no drift or sub-frame correction; a 7 to 24 ms video-nerve offset displaces a hotspot by 2 to 6 mm at the mean stroke speeds (78 to 255 mm/s), the size of several gaps.
A timing offset predicts that positive gaps shrink roughly in proportion to speed. Check, with thresholds fixed before looking at results (same strokes, zero and tests recomputed on the subset): strokes up to 100 mm/s
(offset effect at most 2.4 mm) and up to 50 mm/s (at most 1.2 mm). Gaps all speeds -> up to 100 -> up to 50 mm/s, mm: N1 -7.7, -8.8, -7.8; N2 -4.6, -7.7, -7.1; N3 -6.4, -1.6, -10.9; N4 +3.3, +2.1, +2.2;
N5 -3.5, +7.7, +10.0; N7 +1.6, +0.1, -0.5; N8 +1.4, +4.9, +10.5; N10 +10.4, +10.3, +11.4 (N6, N9, N11 fall below 10 strokes in a direction at the slow cuts). **The gaps do not shrink with speed,
so a timing offset is not the main cause of the large gaps** (N7 alone follows the prediction). The subsets hold only 8 to 48 strokes per direction and are noisy; they are set aside and not ported as a default.

## Final figure design (figure 1, all speeds)

- One panel; per neuron one pair read as violin | down triangle | up triangle | violin; **S3 spacing: 5 pt between the proximal and distal centre lines** (chosen from a 7-variant spacing gallery).
- Triangles: **distal = blue filled, pointing up; proximal = orange hollow, pointing down**; direction colours `#0072B2` and `#D55E00`; mean with 95 % interval of the mean; proximal drawn on top.
- Half violins (Scott bandwidth, same maximum width, direction colour at low alpha, drawn over the data range, clipped at the visible range) of the single-stroke positions, outer left of the proximal and outer right of the distal triangle.
- y axis: **spine trimmed to a distal/proximal double arrow from -8.2 to +8.2 mm (0.7 mm past the outermost ticks at +-7.5, set in the config)** with the words distal and proximal beyond its ends; top and right spines hidden, **visible range -10 to +10 mm**, dashed light-grey lines at +-2.5, +-5 and +-7.5, dark dashed zero line (average hotspot). **No x axis.**
- **One ink-aligned significance row** above the data: Holm-corrected label-shuffle level (***, **, *, ns), asterisks drawn as geometric markers and text labels shifted so all ink centres lie on one line (spread 0.06 pt, limit 0.5 pt). No brackets.
- Under each pair a bar and the neuron name (N1 to N11, Figure 2 mapping) in the neuron-type colour (SAI #E69F00, SAII #56B4E9, CT #009E73, Field #0072B2, HFA #D55E00); every other neuron on a light grey band; one type legend (types in order of first appearance along N1 to N11: SAI, SAII, Field, HFA, CT, derived from the neuron table of the config) and one marker legend above the plot.
- Figure 3 (hotspot position against stroke start position per neuron, ticks +-40) accompanies it. All design values live in `configs/stroke_direction_hotspot.yaml`.

## Where things are

- Review page (with the spacing gallery and the set-aside slow-stroke copies): `F:\GitHub\touch_projects\figure_review_2026-10-05\stroke_direction_hotspot_2026-12-10\stroke_direction_hotspot.html`
- Code: `src/analysis/stroke_direction/` (package), `configs/stroke_direction_hotspot.yaml`, `configs/stroke_direction_old_direction_labels.csv`, `scripts/stroke_direction_hotspot.py`, tests `tests/test_stroke_direction.py`.
- Exploratory sandbox scripts (not committed): `sandbox/stroke_direction_hotspot_2026-12-10/`.
- Reproduction: the ported script reproduces the sandbox tables (counts, gaps, intervals, p values, labels) to floating-point precision with the same seeds; the 200000-draw p values are identical.
- Branch: `bas1l/stroke-direction-analysis`.
