"""Stage cross_report_feature_outcomes: the offline results page (one self-contained HTML file, plain words).

The page is built from the collected tables and the verified outputs; it refuses to build unless verify.json says the checks passed. Ported from the sandbox
build_page.py (template and script copied, internal labels removed). It is never opened by this code: check_page_text reads the HTML text for the words the
config forbids, for a bare "touch" (the data unit is a single touch) and for every unit of the run.
"""
from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import plotly.offline
from scipy.stats import spearmanr

from analysis.feature_outcomes.common import folders_for, key_of, load_steps, read_groups
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.pipeline import stage_state as SS
from analysis.receptive_field_mapping.rendering.neuron_type_colors import NEURON_TYPE_COLORS, NEURON_TYPE_ORDER

TEMPLATE = Path(__file__).resolve().parent / "templates" / "rf_outcomes_vs_features.template.tpl"
PLACEHOLDERS = ("__TITLE__", "__PLOTLY__", "__HEAD__", "__PAYLOAD__", "__NRF__", "__SRC__", "__NSHUF__", "__NUNITS__", "__PMIN__")
SHORT = {"flat": "no effect", "linear": "straight", "log": "log", "quadratic": "quadratic", "quadratic_log": "quadratic in log", "power": "power", "bell": "bell",
         "bell_log": "bell in log", "sigmoid": "sigmoid", "sigmoid_log": "sigmoid in log"}


def head_html(cfg: FeatureOutcomesConfig, steps, n_rf: int, n_units: int, run_box: str) -> str:
    parts, repeats = steps.equation.cv.parts, steps.equation.cv.repeats
    lim = steps.search
    half_v, half_d, half_a = lim.spread_velocity_mm_s / 2, lim.spread_depth_mm / 2, lim.spread_log10_area / 2
    shapes = ", ".join(SHORT[s] for s in steps.equation.shapes if s != "flat")
    small = steps.global_rf.split_threshold_mm2
    few = steps.equation.tiers.a_below
    return f"""{run_box}<b>Receptive-field outcomes against single-touch features, raw datapoints only</b>
<p><b>The situation.</b> <span class="real">real data</span>{n_rf} receptive fields (RFs) from {n_units} neuron × contact types. Each neuron × contact type is analysed alone: tap and stroke are treated like two separate studies, and nothing is pooled across them. The datapoints are the raw RFs. In red, on top of them, each neuron × contact type × outcome carries the equation chosen for it (one shape per feature from no effect, {shapes}; at most one pair term; log-link Gamma model; chosen by cross-validation, the simplest shape within one corrected standard error of the best) and its held-out score, shown in the box under the plots. Neuron × contact types with fewer than {few} RFs only get a separate two-parameter curve per feature, no joint equation.</p>
<p><b>How an RF is made.</b> {lim.group_size} single touches of one neuron × contact type that are alike are put together as a group, and one map of the neuron's response is built from them. "Alike" means all {lim.group_size} lie inside one box in the three single-touch features: velocity within ±{half_v:g} mm/s, depth within ±{half_d:g} mm and log10 area within ±{half_a:g} (so area within a factor of 10<sup>{half_a:g}</sup> ≈ {10 ** half_a:.2f} either way). Groups of the same neuron × contact type never share a single touch. The groups are chosen to be as many as possible (local search from the best of several simple packings, a fixed number of {lim.search_steps:,} steps and a random start that depends only on the neuron and the contact type, so the same groups come out every time). Each single touch is taken as is: no trial number, order or single-touch id is used.</p>
<p><b>One datapoint = one RF</b>, drawn at the average features of its {lim.group_size} single touches. Single touches are never plotted.</p>
<ul>
<li><b>Velocity</b> (mm/s): mean of the single touches; stroke = contact speed on the skin, tap = fall speed. Example: five strokes at 90, 100, 110, 95, 105 mm/s give 100 mm/s.</li>
<li><b>Depth</b> (mm): mean of the single touches' along-normal press depth. Example: 2.0, 2.4, 2.2, 2.6, 2.3 mm give 2.3 mm.</li>
<li><b>Area</b> (mm², log axis): geometric mean of the single touches' contact area, i.e. the mean on a log10 scale. Example: 100, 120, 80, 110, 90 mm² give about 97.7 mm² (the plain mean is 100). The area axis is logarithmic everywhere, so equal distances are equal ratios.</li>
<li><b>Core, mid, foot</b>: three nested outlines of the RF map, core the smallest and foot the largest. <b>Core / mid / foot area</b> (mm²) is the size of each outline. Each outline starts at the highest point of the RF map inside the foot outline of the neuron × contact type's small-contact single touches (contact area under {small:g} mm²). An RF with no point of that kind has no outline and no area values. The firing outcomes are <b>core</b> (inside the core outline), <b>mid-band</b> (between the core outline and the mid outline) and <b>outer-band</b> (between the mid outline and the foot outline).</li>
<li><b>Firing</b> (Hz) is the neuron's instantaneous firing frequency (IFF, in Hz, the firing rate read from the interval between successive spikes) during a single touch, read inside the outlines of that RF itself. <b>Mean firing</b> ("mean core firing" and so on) = average over the part of the single touch that presses into that zone. The RF's value is the mean over those of its single touches that pressed into the zone. Example: single touches giving 40, 50, 60, 45, 55 Hz give 50 Hz.</li>
<li><b>Max raw IFF</b> (instantaneous firing frequency, Hz): highest firing of a single touch anywhere on the skin, independent of any outline, averaged over the RF's single touches; every RF has one.</li>
<li><b>Missing value</b>: if none of the single touches pressed into a zone (for example none in the core), the RF has no value for that firing outcome. It is not plotted, and every panel says how many RFs lack a value.</li>
<li><b>Held-out score (R²)</b>: how well an equation predicts RFs it was not fitted on, which is what shows it is more than a description of the RFs already seen. Example: R² = 0.50 means the equation removes half of the miss that the neuron × contact type's own average would make on unseen RFs; 0 = no better than that average, below 0 = worse.</li>
<li><b>Selection redone in each fold</b>: the RFs of a neuron × contact type are split into {parts} parts; the shapes are chosen on {parts - 1} parts and scored on the part left out, for every part, and all of it is repeated {repeats} times with different splits. Purpose: the score must not be flattered by choosing the shapes on the same RFs that score them. Example: with 100 RFs, shapes are chosen on 90 RFs and scored on the other 10.</li>
<li><b>Log-link Gamma model</b>: the kind of model every equation is. Purpose: outcomes (firing in Hz, areas in mm²) are always positive and vary more when they are larger, and this model keeps every prediction positive and lets the spread grow with the size. Example: a predicted 20 Hz can never become −3 Hz.</li>
<li><b>One-standard-error rule (corrected)</b>: among the candidate shapes, the simplest one whose held-out score is within one standard error of the best one is kept. Purpose: avoid a complicated equation that is better only by luck. Example: if the best shape scores 0.50 with a standard error of 0.04, a straight line scoring 0.47 is kept. "Corrected" means the standard error is widened because the {parts} parts and {repeats} repeats reuse the same RFs, so the plain value would be too small.</li>
<li><b>Pair term</b>: one extra term, at most one per equation, that lets two features act together. Purpose: to see whether the effect of one feature depends on another. Example: depth matters more at high velocity than at low velocity. It is kept only when it improves the held-out score.</li>
<li><b>Gaussian-process reference score</b>: the held-out score of a flexible smooth surface with no fixed shape, fitted to the same RFs and scored on the same folds. Purpose: a yardstick for what the equation might be missing. Example: equation 0.45 against reference 0.60 means the equation misses shape that exists in the RFs.</li>
<li><b>z and u</b> (inside the equations): the features rewritten on a common scale so that their coefficients can be compared. z = (value − mean) / standard deviation, within one neuron × contact type; example: a velocity of 130 mm/s with mean 100 and standard deviation 30 mm/s gives z = 1. u = the value rescaled so that the smallest RF is 1 and the largest is 10; example: a value halfway between them gives u = 5.5.</li>
<li><b>Spearman rank correlation</b> (only in the overview table; a plain descriptive number, not a fit): +1 means the outcome always rises when the feature rises, −1 always falls, 0 no consistent direction. Example: outcomes 10, 20, 30 for velocities 50, 100, 150 give +1. With few RFs it swings widely, so squares with fewer than {few} RFs are shown in italics.</li>
</ul>
<p>Source of every figure: <code>__SRC__/groups.csv</code> joined with <code>group_outcomes.csv</code> on neuron × contact type + group number (__NRF__ rows each).</p>"""


def run_box(cfg: FeatureOutcomesConfig, steps, verify: dict, stage_infos: dict) -> str:
    sc = verify["scope"]
    chance = stage_infos["chance"]
    passes = ""
    if chance["complete"]:
        t = pd.read_csv(Path(stage_infos["collect_dir"]) / "tables" / "permutation_null.csv")
        passes = f"The chance test passes for {int(t.perm_pass.astype(bool).sum())} of {len(t)} fits with 20 or more RFs (the real held-out score is above every shuffled score)."
    else:
        passes = (f"Partial run: {sc['chance_shuffles_in_this_run']} of the {sc['chance_shuffles_complete_run']} shuffles per fit were run, so no chance-test result is shown "
                  f"(the page marks it as pending; that is not a failed test).")
    n_skipped = len(verify["fits"]["skipped_grid_points_actual"])
    skipped_text = "none" if n_skipped == 0 else f"{n_skipped} fits or shuffles are affected (counted, and each one is declared in the config)"
    scope = "all" if sc["complete"] else f"only {len(sc['units'])} of {len(cfg.expected.units)}"
    return f"""<div class='box' style='background:#e8f4ff;border:1px solid #6aa5d8;padding:6px 10px;margin-bottom:8px'>
<b>What this page covers</b>
<p>{html.escape(scope)} neuron × contact types ({html.escape(', '.join(sc['units']))}). {verify['checks_passed']} automatic checks passed (single-touch table against the frozen table, groups, outlines, equation fits, shuffles, repeated search and repeated fits, input hashes).
{html.escape(passes)} Grid points of the equation search that were skipped because their fit failed: {skipped_text}.</p>
</div>
"""


def units_ordered(cfg: FeatureOutcomesConfig, m: pd.DataFrame) -> list[str]:
    out = []
    for contact in ("stroke", "tap"):
        mine = [u for u in m.unit.unique() if u.endswith(" " + contact)]
        for t in NEURON_TYPE_ORDER:
            out += sorted(x for x in mine if cfg.neuron_types[x.split()[0]] == t)
    if sorted(out) != sorted(m.unit.unique()):
        raise ValueError("unit ordering lost or added units (a neuron type outside NEURON_TYPE_ORDER?)")
    return out


def _plain_fit_text(x):
    """Stored equation texts say 'SDs of the unit'; the page says neuron × contact type (the fit files stay as they were written)."""
    if isinstance(x, str):
        return x.replace("SDs of the unit", "SDs of this neuron × contact type")
    if isinstance(x, list):
        return [_plain_fit_text(v) for v in x]
    if isinstance(x, dict):
        return {k: _plain_fit_text(v) for k, v in x.items()}
    return x


def not_fitted(cfg: FeatureOutcomesConfig, units: list[str], outcome_cols: list[str], need: set[str]) -> list[dict]:
    """Per neuron × contact type, the outcomes without a fit and why (from the declared lists of the config); raises when an outcome is missing without a declared reason."""
    no_outline = {d.unit for d in cfg.expected.no_small_outline_units}
    declared = {(e.unit, e.outcome): e.reason for e in cfg.expected.excluded_fits}
    out = []
    for u in units:
        missing = [o for o in outcome_cols if f"{u}||{o}" not in need]
        if not missing:
            continue
        reasons = {"no reference outline" if u in no_outline and (u, o) not in declared else declared.get((u, o)) for o in missing}
        if None in reasons:
            raise ValueError(f"{u}: outcomes without a fit and without a declared reason: {missing}")
        out.append({"label": u, "n": len(missing), "reason": "; ".join(sorted(reasons))})
    return out


def build_payload(cfg: FeatureOutcomesConfig, steps, groups: pd.DataFrame, out: pd.DataFrame, fits: dict) -> dict:
    feats = steps.equation.features
    outs = steps.equation.outcomes
    m = groups[["unit", "neuron", "contact", "group_id", *[f.column for f in feats]]].merge(out[["unit", "group_id", *[o.column for o in outs]]], on=["unit", "group_id"], how="inner", validate="1:1")
    if len(m) != len(groups) or len(out) != len(groups):
        raise ValueError("groups and outcomes do not join one to one")
    for f in feats:
        if m[f.column].isna().any() or (m[f.column] <= 0).any():
            raise ValueError(f"feature {f.column} has missing or non-positive values")
    for o in outs:
        if (m[o.column].dropna() < 0).any():
            raise ValueError(f"{o.column} has negative values")
    units = units_ordered(cfg, m)
    types = {u: cfg.neuron_types[u.split()[0]] for u in units}
    present = [t for t in NEURON_TYPE_ORDER if t in set(types.values())]
    shown = {"mm2": "mm²"}
    payload = {"palette": NEURON_TYPE_COLORS, "typeOrder": NEURON_TYPE_ORDER, "typesPresent": present,
               "outcomes": [dict(key=o.column, name=o.name, unit=shown.get(o.unit, o.unit), group="firing" if o.unit == "Hz" else "geometry") for o in outs],
               "feats": [dict(key=f.column, name=f.name, unit=shown.get(f.unit, f.unit)) for f in feats], "units": []}
    for u in units:
        d = m[m.unit == u].reset_index(drop=True)
        ent = {"label": u, "type": types[u], "contact": d.contact.iloc[0], "n": len(d), "x": {f.name: [round(float(v), 4) for v in d[f.column]] for f in feats}, "y": {}, "rho": {}}
        for o in outs:
            y = d[o.column]
            ent["y"][o.column] = [None if pd.isna(v) else round(float(v), 4) for v in y]
            ent["rho"][o.column] = {}
            ok = y.notna().values
            for f in feats:
                n = int(ok.sum())
                r = float(spearmanr(d[f.column][ok], y[ok]).statistic) if (n >= 5 and y[ok].nunique() > 1) else None
                ent["rho"][o.column][f.name] = {"r": None if r is None else round(r, 3), "n": n}
        payload["units"].append(ent)
    excluded = cfg.expected.excluded_pairs([o.column for o in outs])
    need = {f"{u}||{o.column}" for u in units for o in outs if (u, o.column) not in excluded}
    if set(fits) != need:
        raise ValueError(f"page_fits.json covers {len(fits)} fits, the page needs {len(need)} (differences: {sorted(set(fits) ^ need)[:4]})")
    payload["fits"] = _plain_fit_text(fits)
    payload["notFitted"] = not_fitted(cfg, units, [o.column for o in outs], need)
    return payload


def visible_text(page: str) -> str:
    v = re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S)
    v = re.sub(r"<code>.*?</code>", " ", v, flags=re.S)
    return re.sub(r"<[^>]+>", " ", v)


def check_page_text(page: str, forbidden: tuple[str, ...], units: list[str]) -> None:
    """Raises when the visible text holds a forbidden internal label, a bare 'touch', a template placeholder, or when a unit is missing."""
    for ph in PLACEHOLDERS:
        if ph in page:
            raise ValueError(f"placeholder {ph} left in the page")
    vis = visible_text(page)
    bad = [w for w in forbidden if w in vis]
    if bad:
        raise ValueError(f"internal labels in the visible page text: {bad}")
    bare = re.findall(r"(?<!single )(?<!single-)\btouch(?:es)?\b", vis, flags=re.I)
    if bare:
        raise ValueError(f"{len(bare)} bare 'touch' in the visible page text")
    for u in units:
        if u not in page:
            raise ValueError(f"{u} missing on the page")


def run_report(cfg_path: str | Path, database_path: Path, workers: int, force: bool) -> Path:
    cfg = load_config(cfg_path)
    folders = folders_for(cfg, database_path)
    steps = load_steps(cfg, folders)
    verify_info = SS.read_info(folders.verify)
    key = key_of("cross_report_feature_outcomes", config=cfg.text_sha256, verify=verify_info["input_key"], template=SS.file_sha256(TEMPLATE))
    if SS.begin(folders.report, key, force) is SS.Decision.SKIP:
        print(f"[cross_report_feature_outcomes] up to date: {folders.report}", flush=True)
        return folders.report
    t0 = time.time()
    verify = json.loads((folders.verify / "verify.json").read_text(encoding="utf-8"))
    if verify.get("passed") is not True:
        raise ValueError("verify.json does not say passed; the page is not built")
    groups, out = read_groups(folders.search), pd.read_csv(folders.outcomes / "group_outcomes.csv")
    fits = json.loads((folders.collect / "tables" / "page_fits.json").read_text(encoding="utf-8"))
    payload = build_payload(cfg, steps, groups, out, fits)
    infos = {"chance": SS.read_info(folders.chance), "collect_dir": str(folders.collect)}
    n_shuf = steps.equation.chance_test.n_shuffles
    n_units = len(payload["units"])
    if n_units != len(cfg.scope.units) or n_shuf < 1 or verify["scope"]["chance_shuffles_complete_run"] != n_shuf:
        raise ValueError(f"page counts disagree: {n_units} neuron × contact types in the payload against {len(cfg.scope.units)} in scope; {n_shuf} shuffles against verify.json {verify['scope']['chance_shuffles_complete_run']}")
    box = run_box(cfg, steps, verify, infos)
    head = head_html(cfg, steps, len(groups), groups.unit.nunique(), box)
    page = (TEMPLATE.read_text(encoding="utf-8").replace("__HEAD__", head).replace("__TITLE__", html.escape(cfg.page.title))
            .replace("__PLOTLY__", plotly.offline.get_plotlyjs()).replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
            .replace("__SRC__", str(folders.search).replace("\\", "/")).replace("__NRF__", str(len(groups)))
            .replace("__NSHUF__", str(n_shuf)).replace("__NUNITS__", str(n_units)).replace("__PMIN__", f"{1 / (n_shuf + 1):.2f}"))
    check_page_text(page, cfg.page.forbidden_visible_words, [u["label"] for u in payload["units"]])
    target = folders.report / "rf_outcomes_vs_features.html"
    target.write_text(page, encoding="utf-8")
    SS.finish(folders.report, key, {"page_bytes": len(page.encode("utf-8")), "units": len(payload["units"]), "fits": len(fits), "seconds": round(time.time() - t0, 1),
                                    "files_sha256": {"rf_outcomes_vs_features.html": SS.file_sha256(target)}})
    return folders.report
