"""Draw the figures of all 13 outcomes and write their pages: index.html, proposals.md, README.md.

Usage, from the repository with ``PYTHONPATH=src``:

    python -m analysis.touch_response_curves.figures.all_outcomes_build A B
    python -m analysis.touch_response_curves.figures.all_outcomes_build B --redraw
    python -m analysis.touch_response_curves.figures.all_outcomes_build pages-only
    python -m analysis.touch_response_curves.figures.all_outcomes_build top-page-only
    python -m analysis.touch_response_curves.figures.all_outcomes_build P02-v3
    python -m analysis.touch_response_curves.figures.all_outcomes_build P02-v3-by-category

A draws Result A, B draws Result B, P02-v3 draws only those two PNGs, and pages-only draws nothing. Each runs for both map scores, one
folder per score, unless ``--score training_average`` or ``--score overall_average`` narrows it. Pages
are rewritten every time and raise if a figure they list is missing. An existing PNG raises unless
``--redraw`` is given. top-page-only rewrites the page that switches score and nothing else, and takes
no other argument. PNG only: this is the prototype stage. Workers run at Idle priority.
"""

from __future__ import annotations

import ctypes
import html
import json
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from matplotlib.image import imread

from analysis.touch_response_curves.curve_output_names import CURVE_FITS_FILENAME, CURVE_SUMMARY_FILENAME, RUN_META_FILENAME
from analysis.touch_response_curves.figures.figure_run_settings import SETTINGS
from analysis.touch_response_curves.figures.all_outcomes_data import (
    COVERAGE_MARK,
    EXCLUDED_MAP_OUTCOMES,
    LEVEL_BELOW_ZERO,
    LEVEL_FLAT,
    MAP_SCORES,
    N_MAP_SETS,
    N_OUTCOMES,
    PART_FIRING,
    PART_MAP,
    AllOutcomes,
    load_all_outcomes,
)
from analysis.touch_response_curves.figures.all_outcomes_result_a import (
    all_sections,
    draw_neuron_contact,
    grid_stem,
    page_specs,
    page_stem,
)
from analysis.touch_response_curves.figures.all_outcomes_result_b import (
    draw_curves_with_triangles,
    draw_grid_figure,
    draw_triangles_by_part,
    draw_triangles_per_outcome,
)
from analysis.touch_response_curves.figures.outcome_guide import (
    GUIDE_BUTTON,
    GUIDE_SCRIPT,
    build_guide_markup,
    raise_on_ignored_outcome_words,
    guide_style,
)
from analysis.touch_response_curves.presentation import POINTS_PER_INCH, RASTER_DPI
from analysis.touch_response_curves.touch_table import sha256_of_file

_N_WORKERS = 6
_WINDOWS_IDLE_PRIORITY_CLASS = 0x40
_PAGE_BACKGROUND = "#f7f1e3"
_REDRAW_FLAG = "--redraw"
_TOP_PAGE_ONLY = "top-page-only"

_worker_data: AllOutcomes | None = None


def _lower_own_priority_to_idle() -> None:
    if sys.platform != "win32":
        raise RuntimeError(f"Idle priority is only set up for Windows, this is {sys.platform}")
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _WINDOWS_IDLE_PRIORITY_CLASS):
        raise ctypes.WinError()


def _set_up_worker(firing_dir: Path, map_dir: Path, score_key: str) -> None:
    global _worker_data
    _lower_own_priority_to_idle()
    _worker_data = load_all_outcomes(firing_dir, map_dir, MAP_SCORES[score_key])


def _draw_one_neuron_contact(task: tuple) -> list[str]:
    neuron, contact_type, folder, manifest_folder, allow_overwrite = task
    paths = draw_neuron_contact(_worker_data, neuron, contact_type, folder, manifest_folder, allow_overwrite, "both")
    return [str(path) for path in paths]


@dataclass(frozen=True)
class Candidate:
    """A Result B candidate. Its files can be one PNG, or one per contact type."""

    id: str
    design: str
    layout: str
    file_stems: tuple[str, ...]
    encoding: str
    keeps: str
    loses: str
    sparse: str
    greyscale: str
    precedent: str
    rank_in_design: int
    rank_reason: str
    caption: str


def _candidates(data: AllOutcomes) -> tuple[Candidate, ...]:
    one_per_contact = tuple(f"P02_v2_{contact}" for contact in data.contact_types)
    icons_per_contact = tuple(f"P04_v2_{contact}" for contact in data.contact_types)
    curve_caption = (
        "Each square: the named curve between the 5th and 95th percentile of the dimension, scaled to the square. Fill: prediction on unseen points. "
        "Crossed out: not computable."
    )
    icon_caption = "Each icon: the shape's words. Line weight and colour: prediction on unseen points. Dashed orange: below 0. Dotted: named flat. Crossed out: not computable."
    share_caption = (
        "Each point: one neuron × contact type on one outcome, placed by its three dimensions' shares of prediction on unseen points. "
        "A score below 0 and a named-flat curve count as 0; all three at 0 is left out and counted under the triangle."
    )
    with_triangles = ("P02_v3_stacked", "P02_v3_stacked_by_category", "P02_v3_stacked_transposed")
    triangles_caption = (
        f"{curve_caption} Under each outcome: its triangle of shares, one point per neuron, named without its leading ST. "
        "A score below 0 and a named-flat curve count as 0; all three at 0 is left out and listed under the triangle."
    )
    return (
        Candidate(
            "P02 v3", "P02 real-curve squares", "tap and stroke on one page, a triangle per outcome × contact type; also with rows by neuron category, and with the grid transposed", with_triangles,
            "Real curve in a square, fill by prediction band; numbered points by share", "The trend per outcome beside its curves, and which neuron is which point",
            "Taller than a journal page, so it scrolls on screen", "Left-out and not-computable neurons are listed by name under each triangle",
            "As P02 v2; points carry names as well as colour", "Small multiples with ternary plots; standard",
            1, "Asked for on 3 November 2026: squares and triangles together, so the shares can be read per outcome.", triangles_caption,
        ),
        Candidate(
            "P02 v2", "P02 real-curve squares", "one page per contact type", one_per_contact,
            "Real curve in a square, fill by prediction band", "All 22 rows at full square size; every curve's shape; per touch above per group on each page",
            "Tap and stroke of one neuron are no longer on one page", "Below 0 is hatched; not computable is crossed out and keeps its place",
            "Below 0 keeps its hatch. 0–10% and 10–25% are the closest pair; a line on them stays dark", "Small multiples; standard",
            2, "Each page fits one screen and one journal page, so neuron rows stay easy to follow.", curve_caption,
        ),
        Candidate(
            "P02 v1", "P02 real-curve squares", "one page, per touch above per group", ("P02_v1_stacked",),
            "As P02 v2", "Tap and stroke on one page, nearest to the original", "Taller than a usual journal text height, so it scrolls on screen",
            "As P02 v2", "As P02 v2", "Small multiples; standard",
            3, "Same squares and the whole result on one page, at the cost of height.", curve_caption,
        ),
        Candidate(
            "P04 v2", "P04 word icons", "one page per contact type", icons_per_contact,
            "Icon of the words, weight and colour by prediction band", "Weak curves look weak at a glance; word key on each page",
            "The icon shows the word, not the fitted curve; tap and stroke are on different pages", "Flat is a pale dotted line, the faintest mark on the page; below 0 is dashed",
            "Weight and dash carry the levels; 0–10% and flat stay pale", "Line weight for certainty; from memory, unchecked",
            1, "Fits a screen, and the eye goes straight to the thick dark icons.", icon_caption,
        ),
        Candidate(
            "P04 v1", "P04 word icons", "one page, per touch above per group", ("P04_v1_stacked",),
            "As P04 v2", "Tap and stroke on one page", "The tallest candidate", "As P04 v2", "As P04 v2", "Line weight for certainty; from memory, unchecked",
            2, "Whole result on one page, but too tall for a journal page.", icon_caption,
        ),
        Candidate(
            "P11 v2", "P11 triangle of shares", "one small triangle per outcome × contact type", ("P11_v2_per_outcome",),
            "Ternary per outcome: position by share, size and colour by strongest dimension", "Which outcome sits where; coverage stands in its own framed column; a count under every triangle",
            "Points are small, with at most 11 in a triangle", "Each triangle prints how many of 11 are drawn, left out or not computable",
            "Colour steps survive; the hollow marker for 0–10% stays apart", "Ternary plots; standard",
            1, f"Keeps the {N_OUTCOMES} outcomes apart and fits one page. Pooling outcomes in one triangle stacks points along an edge.", share_caption,
        ),
        Candidate(
            "P11 v1", "P11 triangle of shares", "tap and stroke as columns; per touch, per group, coverage as rows", ("P11_v1_three_rows",),
            "Ternary per contact type, as the original", "Nearest to the original; points are larger; counts of what entered as 0 are printed",
            "Outcomes are pooled within a triangle, so one outcome cannot be followed", "Per group, many points lie on the bottom edge, where velocity counts as 0, and hide each other",
            "Colour steps survive; the hollow marker for 0–10% stays apart", "Ternary plots; standard",
            2, "Same design as the pick, but many per-group points stack along the bottom edge.", share_caption,
        ),
    )


def _draw_p02_v3(data: AllOutcomes, folder: Path, manifest_folder: Path, allow_overwrite: bool) -> None:
    for stem, transposed in (("P02_v3_stacked", False), ("P02_v3_stacked_transposed", True)):
        print(draw_curves_with_triangles(data, transposed, folder / stem, manifest_folder / f"{stem}.json", allow_overwrite), flush=True)
    _draw_p02_v3_by_category(data, folder, manifest_folder, allow_overwrite)


def _draw_p02_v3_by_category(data: AllOutcomes, folder: Path, manifest_folder: Path, allow_overwrite: bool) -> None:
    stem = "P02_v3_stacked_by_category"
    print(draw_curves_with_triangles(data, False, folder / stem, manifest_folder / f"{stem}.json", allow_overwrite, by_category=True), flush=True)


def _draw_result_b(data: AllOutcomes, folder: Path, manifest_folder: Path, allow_overwrite: bool) -> None:
    _draw_p02_v3(data, folder, manifest_folder, allow_overwrite)
    jobs = [
        ("curves", data.contact_types, "P02_v1_stacked"),
        ("icons", data.contact_types, "P04_v1_stacked"),
        *[("curves", (contact,), f"P02_v2_{contact}") for contact in data.contact_types],
        *[("icons", (contact,), f"P04_v2_{contact}") for contact in data.contact_types],
    ]
    for design, contact_types, stem in jobs:
        print(draw_grid_figure(data, design, contact_types, folder / stem, manifest_folder / f"{stem}.json", allow_overwrite), flush=True)
    print(draw_triangles_by_part(data, folder / "P11_v1_three_rows", manifest_folder / "P11_v1_three_rows.json", allow_overwrite), flush=True)
    print(draw_triangles_per_outcome(data, folder / "P11_v2_per_outcome", manifest_folder / "P11_v2_per_outcome.json", allow_overwrite), flush=True)


def _level_counts(data: AllOutcomes) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {PART_FIRING: {}, PART_MAP: {}}
    for record in data.records.values():
        level = data.level_of(record)
        counts[record.part][level] = counts[record.part].get(level, 0) + 1
    return counts


def _flat_message(data: AllOutcomes) -> str:
    scores = data.flat_map_scores()
    lowest, highest = data.percent(float(scores.min())), data.percent(float(scores.max()))
    if lowest == highest:
        below = "No curve falls in the below-0 band on this score, so that band is empty: it stays in the legend, marked as having none."
        return f"- Every named-flat map curve scores {lowest} {data.map_score.words}. {below}"
    return (
        f"- Every named-flat map curve scores below 0 {data.map_score.words}, from {lowest} to {highest}. It is drawn flat, not in the below-0 band, "
        "because the shape is named flat; the score is printed in Result A and its range on P02 and P04."
    )


def _count_row(data: AllOutcomes, counts: dict[str, int]) -> str:
    return ", ".join(f"{level} {counts.get(level, 0)}" for level in data.levels)


def _write_result_a_index(data: AllOutcomes, folder: Path) -> Path:
    """Write the selector page. It holds no external resource, and it raises on a missing PNG."""
    pages = page_specs(data)
    views = [{"key": "all", "label": f"All {N_OUTCOMES} outcomes on one PNG"}]
    views.extend({"key": str(index), "label": f"Page {index}: {page.title}"} for index, page in enumerate(pages, start=1))
    files: dict[str, str] = {}
    for neuron, contact in data.neuron_contact_types:
        relative = f"{grid_stem(neuron, contact)}.png"
        files[f"{neuron}|{contact}|all"] = relative
        for index, page in enumerate(pages, start=1):
            files[f"{neuron}|{contact}|{index}"] = f"pages/{page_stem(neuron, contact, index, page)}.png"
    missing = [name for name in files.values() if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} PNGs missing from {folder}, first {missing[0]}")
    state = {
        "neurons": list(data.neurons),
        "contacts": list(data.contact_types),
        "views": views,
        "files": files,
        "folder": str(folder),
    }
    title = f"Result A: all {N_OUTCOMES} outcomes, one neuron × contact type at a time. Colours and bands: prediction {data.map_score.words}"
    style = f"""
body {{ font-family: Arial, sans-serif; margin: 0; color: #222; background: {_PAGE_BACKGROUND}; }}
header {{ position: sticky; top: 0; background: {_PAGE_BACKGROUND}; padding: 10px 18px; border-bottom: 1px solid #bbb; z-index: 2; }}
h1 {{ font-size: 18px; margin: 0 0 8px; }}
label {{ font-size: 14px; margin-right: 12px; }}
select, button {{ font-size: 14px; padding: 3px 6px; }}
#buttons {{ margin-top: 8px; display: grid; grid-template-columns: repeat(11, minmax(70px, 1fr)); gap: 3px; max-width: 980px; }}
#buttons button {{ font-size: 12px; padding: 2px 3px; background: #fff; border: 1px solid #999; cursor: pointer; }}
#buttons button.on {{ background: #0A2F4E; color: #fff; }}
main {{ padding: 14px 18px; }}
img {{ display: block; width: 100%; max-width: 1200px; height: auto; background: #fff; border: 1px solid #bbb; }}
body.print-size img {{ width: 6.333in; }}
#path {{ font-family: Consolas, monospace; font-size: 12px; color: #444; margin: 0 0 8px; word-break: break-all; }}
p.note {{ font-size: 13px; margin: 8px 0 0; max-width: 980px; line-height: 1.35; }}
"""
    script = """
const state = STATE_JSON;
const neuron = document.getElementById('neuron');
const contact = document.getElementById('contact');
const view = document.getElementById('view');
const image = document.getElementById('image');
const path = document.getElementById('path');
const buttons = document.getElementById('buttons');
function fill(select, items, label) {
  for (const item of items) {
    const option = document.createElement('option');
    option.value = label ? item.key : item;
    option.textContent = label ? item.label : item;
    select.appendChild(option);
  }
}
fill(neuron, state.neurons, false);
fill(contact, state.contacts, false);
fill(view, state.views, true);
const pairs = [];
for (const c of state.contacts) for (const n of state.neurons) pairs.push([n, c]);
for (const [n, c] of pairs) {
  const button = document.createElement('button');
  button.textContent = n + ' ' + c;
  button.dataset.neuron = n;
  button.dataset.contact = c;
  button.addEventListener('click', () => { neuron.value = n; contact.value = c; show(); });
  buttons.appendChild(button);
}
function show() {
  const name = state.files[neuron.value + '|' + contact.value + '|' + view.value];
  image.src = name;
  image.alt = neuron.value + ' × ' + contact.value;
  path.textContent = state.folder + '\\\\' + name.replace('/', '\\\\');
  for (const button of buttons.children) {
    button.classList.toggle('on', button.dataset.neuron === neuron.value && button.dataset.contact === contact.value);
  }
  window.scrollTo(0, 0);
}
function step(offset) {
  const here = pairs.findIndex(([n, c]) => n === neuron.value && c === contact.value);
  const [n, c] = pairs[(here + offset + pairs.length) % pairs.length];
  neuron.value = n; contact.value = c; show();
}
neuron.addEventListener('change', show);
contact.addEventListener('change', show);
view.addEventListener('change', show);
document.getElementById('previous').addEventListener('click', () => step(-1));
document.getElementById('next').addEventListener('click', () => step(1));
document.getElementById('print-size').addEventListener('change', event => { document.body.classList.toggle('print-size', event.target.checked); });
document.addEventListener('keydown', event => {
  if (event.target.tagName === 'SELECT') return;
  if (event.key === 'ArrowLeft') step(-1);
  if (event.key === 'ArrowRight') step(1);
});
show();
""".replace("STATE_JSON", json.dumps(state, ensure_ascii=False))
    page = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{style}</style></head><body><header><h1>{html.escape(title)}</h1>"
        '<label>Neuron <select id="neuron"></select></label><label>Contact type <select id="contact"></select></label>'
        '<label>Show <select id="view"></select></label>'
        '<button id="previous">Previous</button> <button id="next">Next</button> '
        '<label style="margin-left:12px"><input type="checkbox" id="print-size"> real print size (456 pt wide)</label>'
        '<div id="buttons"></div>'
        "<p class=\"note\">Left and right arrow keys step through the 22 neuron × contact types. The one-PNG view is long and meant for scrolling; "
        "the pages show the same panels per outcome family and read at normal size. "
        '<a href="../../index.html">Page that switches between the two scores</a>.</p></header>'
        '<main><div id="path"></div><img id="image"></main>'
        f"<script>{script}</script></body></html>"
    )
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def _write_result_b_index(data: AllOutcomes, folder: Path) -> Path:
    """Write the contact sheet of all candidates, rank order within each design, greyscale switch included."""
    candidates = _candidates(data)
    figures = []
    for candidate in candidates:
        images = []
        for stem in candidate.file_stems:
            file_name = f"{stem}.png"
            if not (folder / file_name).is_file():
                raise FileNotFoundError(f"{folder / file_name} is missing")
            images.append(
                f'<img src="{html.escape(file_name)}" alt="{html.escape(candidate.id)}">'
                f'<div class="path">{html.escape(str(folder / file_name))}</div>'
            )
        figures.append(
            f'<figure id="{html.escape(candidate.id.replace(" ", "-"))}"><figcaption><span class="id">{html.escape(candidate.id)}</span> '
            f'<span class="rank">rank {candidate.rank_in_design} of this design</span> {html.escape(candidate.layout)}.<br>'
            f"{html.escape(candidate.caption)}<br>{html.escape(candidate.rank_reason)}</figcaption>{''.join(images)}</figure>"
        )
    title = f"Result B: all {N_OUTCOMES} outcomes, layouts of the three kept designs. Colours and bands: prediction {data.map_score.words}"
    style = f"""
body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; max-width: 1240px; background: {_PAGE_BACKGROUND}; }}
h1 {{ font-size: 20px; }}
.controls {{ position: sticky; top: 0; background: {_PAGE_BACKGROUND}; padding: 8px 0; border-bottom: 1px solid #bbb; z-index: 2; }}
.controls label {{ margin-right: 18px; font-size: 14px; }}
figure {{ margin: 22px 0 34px; border-bottom: 1px solid #ccc; padding-bottom: 18px; }}
figure img {{ display: block; width: 100%; max-width: 1200px; height: auto; background: #fff; border: 1px solid #bbb; margin-top: 8px; }}
body.print-size figure img {{ width: 6.333in; }}
body.greyscale figure img {{ filter: grayscale(100%); }}
figcaption {{ font-size: 14px; line-height: 1.4; max-width: 1000px; }}
.id {{ font-weight: bold; font-size: 16px; }}
.rank {{ color: #0072B2; font-weight: bold; }}
.path {{ font-family: Consolas, monospace; font-size: 12px; color: #444; word-break: break-all; }}
"""
    script = """
for (const name of ['print-size', 'greyscale']) {
  document.getElementById(name).addEventListener('change', event => {
    document.body.classList.toggle(name, event.target.checked);
  });
}
"""
    page = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{style}</style></head><body>'
        f"<h1>{html.escape(title)}</h1><p>Ranking and reasons are in proposals.md beside this page. Every candidate stays on the page. "
        '<a href="../../index.html">Page that switches between the two scores</a>.</p>'
        '<div class="controls"><label><input type="checkbox" id="print-size"> real print size (456 pt wide)</label>'
        '<label><input type="checkbox" id="greyscale"> greyscale</label></div>'
        f"{''.join(figures)}<script>{script}</script></body></html>"
    )
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


_TWO_VERSIONS = (
    "Map outcomes have two prediction scores. Both say how much better the curve guesses a hidden group than a plain average; they differ in which average.",
    "",
    "- **Against the training average**: the average of the same groups the curve was drawn from. A flat curve scores 0%.",
    "- **Against the overall average**: the average of all the groups, the hidden one and its neighbours included. A flat curve scores below 0%, because the groups left to draw from lack the hidden group's neighbours.",
    "",
    "Example, ST16-03 × stroke, coverage area against area, 51 groups: fits 64.0% of its own groups, predicts 71.6% against the training average and 56.2% against the overall average.",
    "",
    "Every map panel in Result A prints both by name, whichever the folder. The two folders differ in which score sets colours, line weights, bands and the triangle's shares. Firing outcomes have one score and look the same in both folders.",
    "",
    "On simulated curves with known answers, the training average was nearer the truth, and the overall average read low, worst with few groups. For example, with 51 groups and a weak signal the true share was 44.0%, the training average gave 39.0% and the overall average 13.1%; with 203 groups the same were 44.7%, 44.3% and 37.9%. Those simulated values are means of touches, unlike real map outcomes. These numbers are quoted from `docs\\touch_response_curves\\README.md` of the repository and were not recomputed here.",
    "",
    "The shape's name and the ties do not depend on the score.",
)


if SETTINGS.two_scores_example or SETTINGS.simulation_note:
    _TWO_VERSIONS = tuple(
        SETTINGS.two_scores_example if line.startswith("Example, ST16-03") and SETTINGS.two_scores_example
        else f"{line} {SETTINGS.simulation_note}" if line.startswith("On simulated curves") and SETTINGS.simulation_note
        else line
        for line in _TWO_VERSIONS
    )


def _table_label(map_dir: Path, outcome: str) -> str:
    """Return an outcome's words from the run's own settings, or raise if the run does not name it."""
    with open(map_dir / RUN_META_FILENAME, encoding="utf-8") as handle:
        outcomes = json.load(handle)["config"]["outcomes"]
    labels = [item["label"] for item in outcomes if item["column"] == outcome]
    if len(labels) != 1:
        raise ValueError(f"{outcome}: {len(labels)} labels in the run's settings")
    return labels[0]


def highest_dimension_counts(summary: pd.DataFrame, score_column: str) -> pd.Series:
    """Count, per outcome × contact type × dimension, the curves with the highest prediction among non-flat ones.

    The comparison runs across the dimensions of one neuron × contact type × outcome, as in the run's tally.
    """
    competing = summary["is_scored"] & ~summary["best_shape_is_flat"]
    strengths = summary[score_column].where(competing)
    highest = strengths.groupby([summary["outcome"], summary["neuron_id"], summary["contact_type"]]).transform("max")
    wins = strengths.notna() & (strengths == highest)
    return wins.groupby([summary["outcome"], summary["contact_type"], summary["dimension"]]).sum()


def _raise_unless_highest_counts_identical(map_dir: Path) -> int:
    """Recompute the highest-dimension counts of the outcomes shown, and raise unless both scores and the run's tally agree.

    Return their sum across the map rows.
    """
    tally = pd.read_csv(map_dir / "tally.csv", encoding="utf-8")
    tally = tally[~tally["outcome"].isin(EXCLUDED_MAP_OUTCOMES)].set_index(["outcome", "contact_type", "dimension"]).sort_index()
    summary = pd.read_csv(map_dir / CURVE_SUMMARY_FILENAME, encoding="utf-8")
    summary = summary[~summary["outcome"].isin(EXCLUDED_MAP_OUTCOMES)]
    counts = {}
    for key, score in MAP_SCORES.items():
        recomputed = highest_dimension_counts(summary, score.summary_column).sort_index()
        if not recomputed.astype(int).equals(tally[f"n_highest_among_non_flat_{key}"].astype(int).rename(recomputed.name)):
            raise ValueError(f"Highest-dimension counts on {key} differ from the run's tally")
        counts[key] = recomputed
    first, second = counts.values()
    if not first.equals(second):
        raise ValueError("Highest-dimension counts differ between the two scores")
    names = tally["highest_among_non_flat_neurons_training_average"].fillna("")
    if not names.equals(tally["highest_among_non_flat_neurons_overall_average"].fillna("")):
        raise ValueError("Highest-dimension neurons differ between the two scores")
    return int(first.sum())


def _count_flat_with_closest_above(data: AllOutcomes, part: str) -> int:
    return sum(
        1 for record in data.records.values()
        if record.part == part and record.is_flat and record.closest_prediction > record.prediction
    )


def _count_closest_below_lowest(data: AllOutcomes) -> int:
    return sum(1 for record in data.records.values() if record.is_flat and record.closest_prediction < -1.0)


def _write_proposals(data: AllOutcomes, folder: Path, n_highest: int) -> Path:
    candidates = _candidates(data)
    counts = _level_counts(data)
    flat_scores = data.flat_map_scores()
    lines = [
        f"# Result B, all {N_OUTCOMES} outcomes: layouts of P02, P04 and P11, colours and bands from the prediction {data.map_score.words}",
        "",
        "The ranking is advice, not a filter: every candidate stays in the folder and on index.html.",
        "",
        "## The two versions",
        "",
        *_TWO_VERSIONS,
        "",
        f"This folder uses the score {data.map_score.words}. The highest-dimension counts of the tally are identical under both scores ({n_highest} across the map rows), and so are the neurons behind them.",
        "",
        "## Key messages checked in the data (counts of curve sets, a tally and nothing more)",
        "",
        f"- Per touch, 462 curve sets: {_count_row(data, counts[PART_FIRING])}.",
        f"- Per group, {N_MAP_SETS} curve sets: {_count_row(data, counts[PART_MAP])}.",
        _flat_message(data),
        f"- {data.count_no_change()} firing curve sets say no change between the percentile limits. They are not named flat.",
        SETTINGS.proposals_not_computable_line or ("- 12 firing curve sets are not computable, ST13-02's two mid-band outcomes on 3 dimensions and 2 contact types. They stay crossed out in place."),
        f"- Of the named-flat curves, {_count_flat_with_closest_above(data, PART_FIRING)} per touch and {_count_flat_with_closest_above(data, PART_MAP)} per group have a closest curve that "
        "predicts higher than the flat line on this score. The flat name still stands: the simplest shape tied with the highest is named, and the closest curve is the highest fit, not the highest prediction.",
        f"- In {_count_closest_below_lowest(data)} named-flat curves the closest curve predicts below −100% on this score. The figures print those as \"below −100%\", as the sentences do, never the raw number.",
        "- Claims are descriptive only. No figure here compares per-touch with per-group strengths, or says anything about kinds of neuron.",
        "",
        "## Ranked picks",
        "",
    ]
    for design in ("P02 real-curve squares", "P04 word icons", "P11 triangle of shares"):
        lines.append(f"### {design}")
        lines.append("")
        for candidate in sorted((item for item in candidates if item.design == design), key=lambda item: item.rank_in_design):
            lines.append(f"{candidate.rank_in_design}. {candidate.id} ({candidate.layout}): {candidate.rank_reason}")
        lines.append("")
    lines.extend(
        [
            "## Candidates",
            "",
            "| Rank within design | Id | Files | Height (width 456 pt) | Encoding and unit | Keeps | Loses | Sparse levels | Greyscale | Precedent |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for candidate in candidates:
        files = ", ".join(f"{stem}.png" for stem in candidate.file_stems)
        heights = sorted({imread(folder / f"{stem}.png").shape[0] * POINTS_PER_INCH / RASTER_DPI for stem in candidate.file_stems})
        height_text = " and ".join(f"{height:.0f} pt" for height in heights)
        cells = (
            candidate.rank_in_design, candidate.id, files, height_text, candidate.encoding, candidate.keeps, candidate.loses,
            candidate.sparse, candidate.greyscale, candidate.precedent,
        )
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines.extend(
        [
            "",
            "## How below-0 strengths enter P11",
            "",
            "Shares need values of 0 or more. A prediction below 0 counts as 0, and so does a named-flat curve. If all three dimensions then count as 0, "
            "the point has no share and is left out; the count is printed under the triangle. Not computable sets are counted apart. The rule is printed on both figures.",
            "",
            "## What is common to every candidate",
            "",
            f"- Per-touch and per-group parts are separated and labelled. Their strengths are not directly comparable, because averaging removes noise.",
            f"- Coverage area stays among the {N_OUTCOMES}, framed, detached and labelled \"{COVERAGE_MARK}\".",
            f"- Levels: {', '.join(data.levels)}. Below 0 is its own hatched orange band (dashed orange in P04). \"{LEVEL_FLAT}\" takes priority over \"{LEVEL_BELOW_ZERO}\", as a named-flat curve shows as flat.",
            "- The lowest band reads 0–10%, not under 10%, because values below 0 have their own band.",
            "",
            "## Critical read",
            "",
            "- P02: curves are scaled to fill their square, so a curve moving 1 Hz and one moving 100 Hz look alike. Only the fill speaks to strength.",
            "- P04: a flat curve is the faintest mark, as in the original, while it is the most frequent level per group. If the flat rows should be read rather than skimmed, P02 shows them more plainly.",
            "- P11: shares hide absolute size, and two weak dimensions can sit in the same place as two strong ones. Size and colour show only the strongest. Dropping below-0 scores to 0 pushes many per-group points to an edge or corner, which is an effect of the rule.",
            "- The orange of below 0 shares its hue with the frame and banner of coverage. They never mark the same thing, but a reader could link them; the hatch tells them apart.",
            "",
        ]
    )
    path = folder / "proposals.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_readme(versions: dict[str, AllOutcomes], root: Path, firing_dir: Path, map_dir: Path, n_highest: int) -> Path:
    """Write the folder's README from the tables, one tally per version."""
    first = next(iter(versions.values()))
    pages = page_specs(first)
    page_lines = [f"  {index}. {page.title}" for index, page in enumerate(pages, start=1)]
    grid_height = {
        key: imread(root / key / "result_A" / (grid_stem(*first.neuron_contact_types[0]) + ".png")).shape[0] * POINTS_PER_INCH / RASTER_DPI
        for key in versions
    }
    lines = [
        f"# Touch response curves: all {N_OUTCOMES} outcomes, prototype figures",
        "",
        "PNG only, no final export. Numbers come from the tables' columns, not from a sentence file.",
        "",
        SETTINGS.readme_opening or (
            f"The map tables hold 9 outcomes and these figures show {len(first.map_outcomes)}: on 3 November 2026 the researcher chose to ignore "
            f"{', '.join(_table_label(map_dir, outcome) for outcome in EXCLUDED_MAP_OUTCOMES)}. No table changed and nothing was refitted. "
            "The folder's name still says 16."
        ),
        "",
        "## What is in this folder",
        "",
        "- `index.html`: choose score, neuron, contact type and figure on one page. Opens from disk, with no external resources.",
        "- `tests_of_the_checks\\`: the deliberate-damage test of the claim check and the headless-browser test of the selector pages.",
        "- `training_average\\` and `overall_average\\`: the whole result, built once on each score. Inside each:",
        f"  - `result_A\\P15_<neuron>_<contact type>_all_{N_OUTCOMES}_outcomes.png`: 22 PNGs, {N_OUTCOMES} outcomes × 3 dimensions, firing and map parts apart. {next(iter(grid_height.values())):.0f} pt tall at 456 pt wide, so they are for scrolling, not for reading at normal size.",
        f"  - `result_A\\pages\\`: the same panels on {len(pages)} pages per neuron × contact type ({22 * len(pages)} PNGs), which read at normal size:",
        *[f"  {line}" for line in page_lines],
        "  - `result_A\\index.html`: selector for that score.",
        "  - `result_B\\`: P02 real-curve squares, P04 word icons and P11 triangle of shares, each in two layouts, with `index.html` and `proposals.md` (ranked).",
        "  - `checks\\`: what each figure drew (`drawn\\`) and the report of the scripted claim check (`claim_check_report.txt`).",
        "",
        "## The two versions",
        "",
        *_TWO_VERSIONS,
        "",
        f"The highest-dimension counts of the tally are identical under both scores ({n_highest} across the map rows), and so are the neurons behind them.",
        "",
        "## What the scores mean",
        "",
        "- **Fits**: how closely the curve passes the points it was drawn from, in percent. Bendier curves always fit better, so it does not name the shape.",
        "- **Predicts**: how well the curve guesses points it never saw, in percent, where 0% is no better than a plain average. It names the shape. Below −100% prints as \"below −100%\".",
        "  - Firing: `best_shape_held_out_r2`. Touches are hidden in folds, one point per touch.",
        *[f"  - Map outcomes, `{key}\\`: `{data.map_score.summary_column}`." for key, data in versions.items()],
        "  - A hidden group is hidden with every group sharing a touch with it.",
        "- Per touch and per group are shown apart and not directly comparable, because averaging removes noise.",
        "",
        "## How some cases are shown",
        "",
        "- Named flat: drawn flat, with the closest curve tried, in the sentences' wording.",
        "- Below 0 is its own band, hatched orange (dashed orange on P04). Against the overall average it holds non-flat curves; against the training average it is empty, and the legend says so.",
        SETTINGS.readme_not_computable_line or ("- Not computable: ST13-02's mid-band firing outcomes, because its mid band is empty. They keep their place, crossed out."),
        f"- Coverage area: among the {N_OUTCOMES}, framed and labelled \"{COVERAGE_MARK}\".",
        "- No minimum: nothing is hidden for having few points, and n is printed.",
        "",
        "## Tally of levels",
        "",
    ]
    for key, data in versions.items():
        counts = _level_counts(data)
        lines.extend(
            [
                f"`{key}\\`:",
                "",
                f"- Per touch: {_count_row(data, counts[PART_FIRING])}.",
                f"- Per group: {_count_row(data, counts[PART_MAP])}.",
                "",
            ]
        )
    lines.extend(["## Tables drawn from", ""])
    for folder in (firing_dir, map_dir):
        for name in (CURVE_SUMMARY_FILENAME, CURVE_FITS_FILENAME):
            lines.append(f"- `{folder / name}`, SHA-256 `{sha256_of_file(folder / name)}`")
    lines.append("")
    path = root / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_top_index(versions: dict[str, AllOutcomes], root: Path) -> Path:
    """Write the page that switches score. It holds no external resource, and it raises on a missing PNG."""
    first = next(iter(versions.values()))
    pages = page_specs(first)
    views = [{"key": "all", "label": f"Result A: all {N_OUTCOMES} outcomes on one PNG", "per_unit": True}]
    views.extend({"key": str(index), "label": f"Result A, page {index}: {page.title}", "per_unit": True} for index, page in enumerate(pages, start=1))
    for candidate in _candidates(first):
        for stem in candidate.file_stems:
            views.append({"key": stem, "label": f"Result B, {stem.replace('_', ' ')}", "per_unit": False})
    files: dict[str, str] = {}
    for score in versions:
        for neuron, contact in first.neuron_contact_types:
            files[f"{score}|{neuron}|{contact}|all"] = f"{score}/result_A/{grid_stem(neuron, contact)}.png"
            for index, page in enumerate(pages, start=1):
                files[f"{score}|{neuron}|{contact}|{index}"] = f"{score}/result_A/pages/{page_stem(neuron, contact, index, page)}.png"
        for view in views:
            if not view["per_unit"]:
                files[f"{score}|{view['key']}"] = f"{score}/result_B/{view['key']}.png"
    missing = [name for name in files.values() if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} PNGs missing from {root}, first {missing[0]}")
    state = {
        "scores": [{"key": key, "label": f"Prediction {data.map_score.words}"} for key, data in versions.items()],
        "neurons": list(first.neurons),
        "contacts": list(first.contact_types),
        "views": views,
        "files": files,
        "folder": str(root),
    }
    title = f"All {N_OUTCOMES} outcomes: figures on either prediction score"
    style = f"""
body {{ font-family: Arial, sans-serif; margin: 0; color: #222; background: {_PAGE_BACKGROUND}; }}
header {{ position: sticky; top: 0; background: {_PAGE_BACKGROUND}; padding: 10px 18px; border-bottom: 1px solid #bbb; z-index: 2; }}
h1 {{ font-size: 18px; margin: 0 0 8px; }}
label {{ font-size: 14px; margin-right: 12px; }}
select, button {{ font-size: 14px; padding: 3px 6px; }}
main {{ padding: 14px 18px; }}
img {{ display: block; width: 100%; max-width: 1200px; height: auto; background: #fff; border: 1px solid #bbb; }}
#path {{ font-family: Consolas, monospace; font-size: 12px; color: #444; margin: 0 0 8px; word-break: break-all; }}
p.note {{ font-size: 13px; margin: 8px 0 0; max-width: 980px; line-height: 1.35; }}
{guide_style(_PAGE_BACKGROUND)}
"""
    script = """
const state = STATE_JSON;
const ids = ['score', 'neuron', 'contact', 'view'];
const [score, neuron, contact, view] = ids.map(id => document.getElementById(id));
const image = document.getElementById('image');
const path = document.getElementById('path');
function fill(select, items, value, label) {
  for (const item of items) {
    const option = document.createElement('option');
    option.value = value(item);
    option.textContent = label(item);
    select.appendChild(option);
  }
}
fill(score, state.scores, item => item.key, item => item.label);
fill(neuron, state.neurons, item => item, item => item);
fill(contact, state.contacts, item => item, item => item);
fill(view, state.views, item => item.key, item => item.label);
function show() {
  const chosen = state.views.find(item => item.key === view.value);
  neuron.disabled = !chosen.per_unit;
  contact.disabled = !chosen.per_unit;
  const key = chosen.per_unit ? [score.value, neuron.value, contact.value, view.value].join('|') : [score.value, view.value].join('|');
  const name = state.files[key];
  image.src = name;
  image.alt = key;
  path.textContent = state.folder + '\\\\' + name.split('/').join('\\\\');
  window.scrollTo(0, 0);
}
for (const select of [score, neuron, contact, view]) select.addEventListener('change', show);
function step(offset) {
  const pairs = [];
  for (const c of state.contacts) for (const n of state.neurons) pairs.push([n, c]);
  const here = pairs.findIndex(([n, c]) => n === neuron.value && c === contact.value);
  const [n, c] = pairs[(here + offset + pairs.length) % pairs.length];
  neuron.value = n; contact.value = c; show();
}
document.getElementById('previous').addEventListener('click', () => step(-1));
document.getElementById('next').addEventListener('click', () => step(1));
document.addEventListener('keydown', event => {
  if (event.target.tagName === 'SELECT') return;
  if (event.key === 'ArrowLeft') step(-1);
  if (event.key === 'ArrowRight') step(1);
});
show();
""".replace("STATE_JSON", json.dumps(state, ensure_ascii=False))
    links = " ".join(
        f'<a href="{key}/result_A/index.html">{key.replace("_", " ")}: Result A</a> · <a href="{key}/result_B/index.html">Result B</a> ·'
        for key in versions
    )
    page = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{style}</style></head><body><header><h1>{html.escape(title)}</h1>"
        '<label>Colours and bands <select id="score"></select></label>'
        '<label>Neuron <select id="neuron"></select></label><label>Contact type <select id="contact"></select></label>'
        '<label>Show <select id="view"></select></label>'
        f'<button id="previous">Previous</button> <button id="next">Next</button>{GUIDE_BUTTON}'
        "<p class=\"note\">Map outcomes have two prediction scores, and each panel of Result A prints both. This choice sets which one drives colours, line weights, "
        "bands and shares. Against the training average: compared with the average of the groups the curve was drawn from; a flat curve scores 0%. Against the overall average: "
        "compared with the average of all groups; a flat curve scores below 0%. Firing outcomes have one score and look the same either way.</p>"
        + (f'<p class="note"><b>{SETTINGS.page_note}</b></p>' if SETTINGS.page_note else "")
        + f'<p class="note">{links} README.md explains the two versions.</p></header>'
        '<div id="page-body"><main><div id="path"></div><img id="image"></main>'
        f"{build_guide_markup(all_sections(first), first.outcome_label)}</div>"
        f"<script>{script}{GUIDE_SCRIPT}</script></body></html>"
    )
    raise_on_ignored_outcome_words(page)
    path = root / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(arguments: list[str]) -> None:
    # ---------------- Configuration ----------------
    firing_dir = SETTINGS.firing_dir
    map_dir = SETTINGS.map_dir
    root = SETTINGS.root
    # -----------------------------------------------

    allow_overwrite = _REDRAW_FLAG in arguments
    asked = [item for item in arguments if item != _REDRAW_FLAG]
    score_keys = list(MAP_SCORES)
    if "--score" in asked:
        position = asked.index("--score")
        score_keys = [asked[position + 1]]
        del asked[position : position + 2]
    unknown = sorted(set(asked) - {"A", "B", "P02-v3", "P02-v3-by-category", "pages-only", _TOP_PAGE_ONLY}) + sorted(set(score_keys) - set(MAP_SCORES))
    if unknown or not asked:
        raise ValueError(f"Name A, B, pages-only or {_TOP_PAGE_ONLY}, and a score from {sorted(MAP_SCORES)}, got {arguments}")
    if _TOP_PAGE_ONLY in asked and arguments != [_TOP_PAGE_ONLY]:
        raise ValueError(f"{_TOP_PAGE_ONLY} takes no other argument, got {arguments}")

    _lower_own_priority_to_idle()
    if _TOP_PAGE_ONLY in asked:
        versions = {key: load_all_outcomes(firing_dir, map_dir, score) for key, score in MAP_SCORES.items()}
        print(_write_top_index(versions, root))
        return
    for score_key in score_keys:
        data = load_all_outcomes(firing_dir, map_dir, MAP_SCORES[score_key])
        folder_a = root / score_key / "result_A"
        folder_b = root / score_key / "result_B"
        manifest_a = root / score_key / "checks" / "drawn" / "result_A"
        manifest_b = root / score_key / "checks" / "drawn" / "result_B"
        if "A" in asked:
            tasks = [(neuron, contact, folder_a, manifest_a, allow_overwrite) for neuron, contact in data.neuron_contact_types]
            with ProcessPoolExecutor(max_workers=_N_WORKERS, initializer=_set_up_worker, initargs=(firing_dir, map_dir, score_key)) as pool:
                for paths in pool.map(_draw_one_neuron_contact, tasks):
                    print(paths[0], f"and {len(paths) - 1} pages", flush=True)
        if "B" in asked:
            _draw_result_b(data, folder_b, manifest_b, allow_overwrite)
        if "P02-v3" in asked:
            _draw_p02_v3(data, folder_b, manifest_b, allow_overwrite)
        if "P02-v3-by-category" in asked:
            _draw_p02_v3_by_category(data, folder_b, manifest_b, allow_overwrite)

    # Pages need both versions, so they wait until both exist.
    if not all((root / key / "result_A").is_dir() and (root / key / "result_B").is_dir() for key in MAP_SCORES):
        print("Pages not written: both score folders must hold Result A and Result B first", flush=True)
        return
    versions = {key: load_all_outcomes(firing_dir, map_dir, score) for key, score in MAP_SCORES.items()}
    n_highest = _raise_unless_highest_counts_identical(map_dir)
    for key, data in versions.items():
        print(_write_result_a_index(data, root / key / "result_A"))
        print(_write_result_b_index(data, root / key / "result_B"))
        print(_write_proposals(data, root / key / "result_B", n_highest))
    print(_write_top_index(versions, root))
    print(_write_readme(versions, root, firing_dir, map_dir, n_highest))


if __name__ == "__main__":
    main(sys.argv[1:])
