# Preferred versus not preferred combination (spider figure)

**This figure is planned as a MAIN figure of the groups-of-5 paper.**

Status 2026-12-11: implemented and verified on branch `bas1l/preferred-vs-unpreferred-touch` (not merged into `dev` yet). The figure must land in `dev` and in the manuscript.

## Purpose

For every neuron x contact type, which combination of velocity, depth and contact area goes with the highest mean peak IFF (instantaneous firing frequency) of a group of 5 single touches, and which with the lowest? Two overlaid triangles per neuron x contact type answer this on one scale per unit. Each unit is analysed alone (no pooling across neurons or contact types); no statement is made about neuron types.

## Data source

The final groups-of-5 run (`_cov25_final`, stage E, final data of 2026-12-09):

- `4_analysed/4_cross/70_build_group_outcomes_cov25_final/group_outcomes.csv` (outcome per group)
- `4_analysed/4_cross/50_search_groups_cov25_final/groups.csv` (group mean velocity, mean depth, geometric-mean area)

Both are joined 1:1 on unit + group id. The script raises when the two tables differ in rows or features, when a feature is blank or not positive, or when the groups per unit differ from `expected.groups_per_unit` of `configs/feature_outcomes_cov25_final.yaml`.

## Definition

Per neuron x contact type, over the groups with an outcome value (mean peak IFF = `own__max_iff_raw_hz`):

- Preferred set = the top 10 % of the groups by the outcome; not preferred set = the bottom 10 %. Size k = max(3, ceil(0.10 x groups)). A unit with fewer than 6 groups raises (smallest real count: 6).
- Preferred / not preferred combination = mean group velocity, mean group depth and geometric-mean group area over the set (area is averaged as a geometric mean).
- Bar = mean of the outcome over the set.
- Ties keep their input order (stable sort).
- Each axis of a spider runs from the unit's own minimum to its own maximum over all groups of the unit, so the two triangles of one spider share one scale and different spiders do not.

Float note: k uses `ceil(round(0.10 x n, 9))`, so n = 70 gives 7 and not 8 (0.1 x 70 = 7.000000000000001). No unit of the final run is affected (counts 6 to 263).

## Where things live

| What | Where |
|---|---|
| Settings | `configs/preferred_vs_unpreferred_spider.yaml` (ruamel.yaml, strict; paths relative to the project data root) |
| Selection and table | `src/analysis/feature_outcomes/preferred_spider/combination.py` |
| Geometry (axes, leader line, log ticks) | `src/analysis/feature_outcomes/preferred_spider/geometry.py` |
| Renderer (fixed final design, no style options) | `src/analysis/feature_outcomes/preferred_spider/figure.py` |
| Entry script | `scripts/render_preferred_vs_unpreferred_spider.py` |
| Tests | `tests/test_preferred_spider_combination.py`, `tests/test_preferred_spider_geometry.py` |
| Output folder | `<data root>/4_analysed/4_cross/98_preferred_vs_unpreferred_spider_cov25_final/` (figure PNG, table CSV, caption.txt) |

## Decisions (final) and reasons

Content
- One outcome only: mean peak IFF. The zone-mean core outcome and its cross-out of N11 tap are dropped (only three outcomes are kept for any reduced set; the core outcome has no value for N11 tap, mean peak IFF has for all 22 units).
- Overlay of the preferred and the not preferred triangle in ONE spider per neuron x contact type (asked for after round 1: the comparison is read inside one triangle, not across two).
- Warm = preferred (dark red #B2182B, filled dots), cold = not preferred (dark blue #253494, open dots). Neither colour is a neuron-type colour. Filled versus open dots keep the two readable without colour.
- Three axes velocity (up), depth (lower left), area (lower right). Area on a log scale with small unlabelled log ticks at round values (area is always on a log scale). Depth and area stay separate dimensions.
- Each axis from the unit's own minimum (small inner triangle) to its own maximum, so every unit uses its full range.
- Values are readable as black vertical value columns (velocity, depth, area from top to bottom; mm/s, mm, mm2; k for thousand). Black and without brackets: colour or brackets draw attention to the numbers, which are reference values and not the message.
- NOT PREFERRED at the left, PREFERRED at the right (final standard; the alternative preferred-left was drawn and discarded). The bars follow: not preferred on top, preferred below, so left matches top and right matches bottom.
- A thin leader line in the triangle's colour joins each column to an edge of its triangle, ending at least 25 % of the edge length from both vertices (never at a vertex, where it would read as a value of one axis). No other numbers on the spiders.
- IFF bars under each spider with the bare value at the bar end (Hz is in the title and the legend); one scale per contact row.
- Units with fewer than 11 groups (N6 stroke, N11 stroke, N11 tap) keep full colours and are marked by a grey (#B4B4B4) 45 degree hatch, 1 mm apart, inside the spider's outer triangle. Fading was discarded: it weakened the colours of exactly the units that are already least certain. A frame was discarded: it reads as a highlight. The hatch lies outside every number, so numbers stand on a plain surface. The legend shows the hatch with "< 11 groups".

Layout and typography
- Compact 2 x 11 at journal width: 174 x 77 mm, 300 dpi, Arial; row 1 stroke, row 2 tap (stroke before tap); columns N1 to N11.
- Alternating light grey band (#F2F2F2) behind N2, N4, N6, N8 and N10 so the eye stays in one neuron's column (contrast of the black values on the band about 19:1, checked).
- Text sizes: value columns 6 pt, IFF values and legend 7 pt, everything else 8 pt, panel letters 9 pt. No text below 6 pt (checked). No transparency anywhere. No sentences on the figure; all explanation is in the caption.
- "N#" header in the neuron-type colour (SAI #E69F00, SAII #56B4E9, CT #009E73, Field #0072B2, HFA #D55E00), no type text beside it; the colour key sits in the legend.
- Neurons are N1 to N11 (never ST ids on a figure); the mapping is `neuron_labels` in the config.
- Terms: "mean peak IFF", "single touch", "neuron x contact type".

Checks that raise (fail-fast, no fallbacks): width in pixels; font floor; every text inside the canvas and not on another text; no triangle vertex or edge under a value column; no leader line through a value column; leader end margin; the hatch does not touch a number; the set of hatched units equals `figure.expected_few_group_units`; all 22 units present; band contrast.

## Caption draft

Fig. n. Combinations of velocity, depth and area with the highest and the lowest mean peak IFF. (a) Stroke and (b) tap. Columns are the neurons N1 to N11, with the name in the colour of the neuron type (key at the bottom left). Every other column has a light grey band, which only guides the eye. In each spider the red triangle with filled dots is the preferred combination, taken from the 10 % of groups of 5 single touches with the highest mean peak IFF (at least 3 groups). The blue triangle with open dots is the not preferred combination, taken from the 10 % of groups with the lowest mean peak IFF (at least 3 groups). The three axes are velocity (up), depth (lower left) and area (lower right), as in the key at the bottom. Each axis runs from the lowest value (inner triangle) to the highest value (tip) of all groups of that neuron and contact type, so the two triangles of a spider share one scale and different spiders do not. The area axis is logarithmic, and its small ticks are at round values of area. Each vertex is the mean over the selected groups of the group velocity, group depth or group area (area as geometric mean). The three numbers at the upper left of a spider give these means for the not preferred combination, from top to bottom velocity (mm/s), depth (mm) and area (mm2, k for thousand). The three numbers at the upper right give the same for the preferred combination. A thin line in the colour of the triangle joins each set of three numbers to an edge of its triangle. The two bars under a spider give the mean of the mean peak IFF over the selected groups, not preferred above preferred, with the value in Hz at the bar end. Bar lengths share one scale within a row. Each group value is a mean over 5 single touches, so the bars do not show the highest or lowest value of one single touch. Units with fewer than 11 groups are marked by diagonal grey lines inside the outer triangle of the spider. CT, C-tactile afferent. HFA, hair follicle afferent. IFF, instantaneous firing frequency. SAI, slowly adapting type I afferent. SAII, slowly adapting type II afferent.

The same text is written by the script to `caption.txt` in the output folder (the superscript 2 of mm2 is a real superscript there).

## Verification (2026-12-11)

The production figure is pixel-identical to the chosen exploration image (`R7a_hatch_notprefleft_mean_peak_iff.png`, 2055 x 911 px, 0 differing pixels) and the caption text is identical to the exploration caption. 44 leader lines, 13 of them cross the other triangle (unavoidable for some overlaid pairs; they still end on the inner part of an edge).

## Exploration record

The seven rounds of style exploration (gallery with every variant, the reasons for and against each, and the discarded options: brackets, coloured value columns, preferred-left, fading, frame, second outcome) are kept outside the repository:

- Gallery (offline page): `F:\GitHub\touch_projects\figure_review_2026-10-05\preferred_vs_unpreferred_touch_2026-12-10\style_proposals\gallery.html`
- Exploration scripts, archived so the gallery stays reproducible by record: `F:\GitHub\touch_projects\figure_review_2026-10-05\preferred_vs_unpreferred_touch_2026-12-10\archive_scripts\`
- Earlier range figures and the first table: `F:\GitHub\touch_projects\figure_review_2026-10-05\preferred_vs_unpreferred_touch_2026-12-10\`

## Run

Conda env `social-touch-analysis` (activated, so the native libraries load), from the repo root:

    python scripts/render_preferred_vs_unpreferred_spider.py
