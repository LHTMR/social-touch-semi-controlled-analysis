# Brainstorm: Which touch dimension drives each outcome

**Started:** 2026-11-01   **Last matured:** 2026-11-02   **Status:** 7 firing outcomes built and documented, on branch `feature/touch-response-curves-firing` (plan: `docs/development/plans/active/touch-response-curves-firing.md`; method: `docs/touch_response_curves/README.md`). The 9 group-map outcomes remain open.

## Real goal (north star)
<!-- What the user is actually trying to achieve. May differ from the first-stated goal; revisit each session. -->
Confirmed by decision 2026-11-01. Two target sentences, with trust in the data handled later:
1. Neuron N × contact type T: its firing rate follows dimension D, and the relationship has shape S (linear, quadratic, sigmoidal, exponential).
2. Globally: outcome OC follows touch dimension D.
Parked by the researcher (2026-11-01), not rejected: "as X rises, what happens?" where X could be one dimension, a pair or a triplet. The researcher is unsure how this would work, so it stays aside for now. The region and landscape trial (combo_probe.py) is kept only as a record. The current focus is X as one dimension.
Results stay per neuron: no conjecture about groups or types of neurons (the researcher, 2026-11-01).
Decided 2026-11-01: skin location is a dimension; sentences use behaviour words backed by fitted curves, allow "flat" and "several shapes fit", and state the speed range and the share of variation explained. Logarithmic joins the candidate shapes. Figures are required to support the results, made with the procedure in the scientific-article-writing skill.
Status 2026-11-02 of the line above: "skin location is a dimension" no longer holds. The researcher corrected it the same day (see Threads explored): skin location is one value per neuron and belongs to the between-neuron stage. The other parts of that line stand. "Globally" in target sentence 2 is delivered as a tally, a count across neuron × contact types.

## Where it stands
<!-- One paragraph: the current best form of the idea. Rewritten as it matures. -->
For the 7 firing outcomes the idea is built. Each neuron × contact type × outcome × dimension (velocity, depth, area, one at a time) gets six shapes (flat, linear, logarithmic, quadratic, exponential, sigmoid), scored on held-out random touches, and the simplest shape tied with the highest score is named. All 462 curve sets have a result. Each has one generated sentence with behaviour words, the range, the share predicted on unseen touches and `n`. The global sentence is a tally per outcome × contact type × dimension, never an average, and says nothing about any kind of neuron. These results describe; trust in them is still the later stage. Three limits remain: weak fits keep a shape word and rely on the printed strength (the researcher's decision), correlated dimensions share credit, and a curve can rest on two clumps of touches. The 9 group-map outcomes are not started and have their own later plan. Figure galleries are delivered and await the researcher's choice. Full method and limits: `docs/touch_response_curves/README.md`.

## Alternatives on the table
<!-- Forms still worth considering, each with a one-line note. -->
Status 2026-11-02, for the 7 firing outcomes: behaviour words backed by fitted curves, a count for the global sentence, and held-out prediction were chosen. Plain regression and PCA were rejected as methods. Matched pairs were not built. The two parked items stay parked, and the unresponsive-neuron simulation stays open for the 9 group-map outcomes. The list below is kept as written.
- Shape reporting: behaviour words backed by fitted curves (current lean), or the mathematical names alone.
- Global rule: "follows D" stated as a count per outcome and contact type (current lean), or a majority threshold.
- Held-out prediction instead of AICc for choosing the shape, because AICc favours extra bends as touch count grows.
- Matched pairs: same neuron × contact type and skin location, two dimensions held equal, one differs. Now a check on the curves rather than the main method.
- PCA over velocity, depth, area, skin position and one outcome (the researcher's proposal, 2026-11-01): describes how the touch features vary together, but does not target the outcome. Trial on mean core firing: firing loads weakly on the first component (median 0.24) in the 22 neuron × contact types.
- Plain linear regression with standardised coefficients: simplest direct answer, but cannot show curves, and depth and area take large opposite coefficients when correlated (ST18-01 stroke: -0.42 and +1.16).
- Parked: firing landscape per pair of dimensions, with short rules for its high and low regions, checked by predicting held-out touches. Trial on mean core firing: combinations improved held-out prediction in 7 of 21 neuron × contact types, worsened it in 10, no change in 4.
- Parked: use similar-touch groups as landscape cells for the 9 group-map outcomes, since each group is already a small box in velocity, depth and area.
- Unresponsive-neuron simulation for the 9 group-map outcomes: a fixed RF stimulated by the real touches gives the change expected from the touches alone.

## Threads explored
<!-- Directions considered — kept / parked / dropped, one line of why for each. -->
- Forbidden by the researcher (2026-11-01): merging depth and area into a joint "contact" dimension. Depth and area stay two separate dimensions everywhere. Their strong correlation (median 0.86) is reported, with what each explains alone and what each adds.
- Kept: velocity is largely separable from depth and from area. Median absolute rank correlation across 22 neuron × contact types is 0.24 with depth and 0.20 with area.
- Dropped: straight-line velocity as the only form. Curves are now the question itself.
- Dropped for now: significance as the deciding criterion. The researcher moved trust to a later stage.
- Parked: reduce the 16 outcomes to a few families (firing level, size, overlap, position), since many are near-duplicates.
- Parked: 72 touches are missing from the per-touch firing results, plus 4 with no contact. The 72 are the deepest and largest, but slower than average on the old velocity (tap median 92.6 vs 189.8 mm/s), which corrects Friday's "fastest". They must return before any final answer.
- Parked: 35 of 2356 tap touches have an approach speed at or below 0 mm/s. Any shape needing positive speed must define what these mean.

- Kept (2026-11-01 trial): "follows" is not exclusive. Report every dimension that adds to the fit, not one winner. ST18-01 stroke mean core firing: location wins the fit comparison, yet velocity still adds 9.7% against location's 11.9%.
- Kept: logarithmic is a candidate shape. Best in 6 of 44 velocity fits, within 2 AICc points of the best in 14 of 44.
- Proposal, not yet accepted by the researcher: location is one dimension with two roles. The cubic surface measures how much it adds; distance to the firing centre gives a curve to describe.
- Proposal, not yet accepted by the researcher: drop share of the RF pressed as a location measure. A larger area presses more RF, so it mixes area with location, and the RF comes from the same neuron's firing.
- Withdrawn: a 60-touch minimum for the shares. A result is left out only when it cannot be computed, and small samples are flagged.

- Found 2026-11-01: the 16-term model has no combination terms and no touch-order or block terms. "Adds" percentages are measured on the fitted touches. Whole held-out blocks are predicted worse than a constant (median -2.76 over 14 neuron × contact types), and held-out random touches at a median 0.31. Blocks hold different speeds (median 42% of velocity variation lies between blocks), so velocity and block or time are entangled.

- Found 2026-11-01: speed differs by block. ST18-01 stroke alternates fast and slow blocks over time and firing repeats (about 35 Hz and 8 Hz), so time is not the explanation there. ST13-03 stroke runs fast to slow only, so speed and time cannot be told apart. "Upper estimate" was withdrawn: correcting for time could lower or raise an effect. Curves can rest on two speed clumps with few touches between them.

- Decided by decision 2026-11-01: neurons do not care about ordering, so block is irrelevant. The block and time findings above are closed; no block or order terms, and prediction is scored on held-out random touches. Uneven coverage along speed remains.

- Corrected by decision 2026-11-01: skin location is one value per neuron (bone proximity, skin thickness, fat underneath, flat or rounded surface), so it cannot vary within a neuron and belongs to the between-neuron stage. The "location" measured in the trials was touch position on the RF (`cu`, `cv`), a different quantity. The location proposals above no longer apply as a dimension. Within a neuron the dimensions are velocity, depth and area.

- Decided by decision 2026-11-01: touch position is left out. The only measure that matters is how weakly or strongly the fit predicts the outcome. So each dimension gets one curve and one fit strength; the "adds" percentages and the minimum-or-ranked question are dropped.

- Resolved 2026-11-01 to 2026-11-02, the two "Parked" items on missing touches above: the 72 touches are back in the input table (7156 touches), the 4 with no contact are listed by id and left out, and the 37 taps with approach speed at or below 0 mm/s are left out of velocity curves only. The 35 of 2356 above became 37 with the added touches.

## Open questions
<!-- Unresolved — carry forward, don't block on them. -->
- Parked, not rejected (the researcher's decision): which combinations of dimensions make firing predictable? Product terms add a median 2.2% for mean core firing, but they only catch a steadily changing slope. Flexible surfaces are untried.
- Sigmoid "both plateaus visible" may be a jump across a gap in sampled speeds; the check does not exclude very narrow steps. Measured on 2026-11-02: of 117 named sigmoids, the transition holds 2 touches or fewer in 47. Reported as a limit in the method page, not fixed.
- Coverage changes with the touch by construction (code check 2026-10-30: computed from touched skin only). Keep it as an outcome or use it as the yardstick for the other map outcomes? Belongs to the 9 group-map outcomes.
- Is the depth-area correlation physical, or partly built in because both come from the same hand-into-forearm geometry? Not checked.
- How much shape can group-map outcomes carry with 2 to 39 independent groups per neuron × contact type?
- The 9 group-map outcomes as a whole: not started, and they follow in a later plan.

Closed on 2026-11-02, kept for the record:
- Velocity shapes were fitted with velocity alone. Do they hold once location, depth and area are accounted for? Closed: out of scope. Each curve uses one dimension alone and correlated dimensions share credit, stated in the output with the rank correlations. Location left the question by the researcher's corrections above.
- Shares with few touches relative to the 16 terms are unstable (ST16-05 tap: 23 touches, 96% explained). How should they be flagged? Closed: the 16-term model is gone, there is no touch minimum, and `n` is printed in every sentence. The method page states the limit at low `n`.
- What minimum share of variation explained should "follows" require? Closed by the researcher's decision: none. Every sentence keeps a shape word and the printed strength is the guard.

## Session log
<!-- Append one dated line each time the idea is grown. -->
- 2026-11-01: Started from Friday's hub and transparency report. Tallied existing pass columns per outcome; no new analysis.
- 2026-11-01: Goal confirmed as two target sentences with shape. One-off curve probe on mean core firing and max raw IFF, 22 neuron × contact types, one dimension at a time, no pipeline change.
- 2026-11-01: Trial rerun with logarithmic curves and skin location. Figure pipeline added to the scientific-article-writing skill (uncommitted).
- 2026-11-01: The researcher forbade merging depth and area. Recounted with four separate dimensions and no touch minimum. Mean core firing's clearest dimension: velocity 9, location 4, area 3, depth 2, none 4 of 22.
- 2026-11-02: Built for the 7 firing outcomes (462 curve sets, all scored, galleries delivered) and documented in `docs/touch_response_curves/README.md`. Resolved open questions closed, skin location recorded as moved to the between-neuron stage, the 9 group-map outcomes stay open.
