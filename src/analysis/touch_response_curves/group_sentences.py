"""Sentences of the map-outcome curves, their tally, and the check that re-reads every number.

Per curve set the sentence states the behaviour words, the range, the fit, both prediction scores by
name (the researcher's decision of 2026-11-02) and the number of groups. A curve set named flat also reports
the closest curve tried, with its fit and both of its scores. The tally counts bands and highest
dimensions under both scores, side by side. An outcome that describes the touches has its tally rows
in a section of their own, apart from the outcomes that describe the neuron's map.

Results stay per neuron × contact type. A count across them is a tally and says nothing about any
kind of neuron.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    SENTENCES_FILENAME,
    TALLY_FILENAME,
)
from analysis.touch_response_curves.curve_shapes import FLAT_SHAPE_NAME, FitStatus
from analysis.touch_response_curves.sentence_check import (
    SentenceMismatch,
    _raise_on_forbidden_terms,
    _raise_unless_equal,
    _raise_unless_rounds_to,
    _scored_bodies,
    _sentence_lines,
    _unscored_bodies,
    raise_unless_prediction_prints,
)
from analysis.touch_response_curves.tally import (
    BELOW_LOWEST_PREDICTION_TEXT,
    CURVE_SET_KEY,
    CURVE_SET_SECTION_TITLE,
    NO_OTHER_SHAPE_TEXT,
    SHAPE_NOUNS,
    TALLY_SECTION_TITLE,
    TRUE_MINUS,
    SentenceSettings,
    StrengthBands,
    build_tally,
    format_prediction,
    format_score,
    raise_unless_fits_match_summary,
    read_curve_summary,
)

TOUCH_DESCRIBING_TALLY_TITLE = "## Tally of outcomes that describe the touches"
_TRAINING_AVERAGE = "training_average"
_OVERALL_AVERAGE = "overall_average"
_SCORE_DEPENDENT_TALLY_COLUMNS_PREFIXES = ("n_highest_among_non_flat", "highest_among_non_flat_neurons", "band_", "wins_band_")

_SENTENCES_INTRODUCTION = (
    "# Touch response curves on groups of touches, map outcomes: sentences\n"
    "\n"
    "Generated from the tables, with no hand-edited numbers. Each group is one point: x is the "
    "group's median of the dimension and y its outcome value.\n"
    "\n"
    "- Range: 5th to 95th percentile of the dimension across the groups of that curve set.\n"
    "- Fits: R² of the named curve on the groups it was drawn from. Those groups overlap, so this "
    "says how close the curve passes to them and nothing about other groups.\n"
    "- Predicts: how well the curve predicts a hidden group, one group hidden at a time, each from a "
    "curve drawn only from groups sharing no touch with it. Two scores are printed, because they "
    "answer different questions.\n"
    "- Against the training average: is the curve better than guessing the average of the same groups "
    "it was drawn from? A flat curve scores 0%.\n"
    "- Against the overall average: is the curve better than guessing the average of all the groups, "
    "the hidden one and its neighbours included? A flat curve scores below 0%, because the groups left "
    "lack the hidden group's neighbours.\n"
    "- On simulated curves of known shape, the training-average score is nearer the truth. The "
    "overall-average score reads low, most with few groups. Those simulated values are means of "
    "touches, unlike real map outcomes.\n"
    "- A prediction below −100% prints as \"below −100%\", not as its number.\n"
    "- The shape is named as the simplest shape tied with the highest prediction. Neither average "
    "affects the name or the ties.\n"
    "- A flat sentence also gives the shape with the highest fit, that fit and that shape's two "
    "predictions, in the same order as the flat curve's.\n"
    "- Several shapes fit (N): N shapes are within one standard error of the difference to the "
    "highest. Overlap makes that margin too small.\n"
    "- Coverage area describes the touches: it says where the touches landed, not what the neuron "
    "did. Its tally rows stand in a section of their own, apart from the other outcomes.\n"
    "- Each curve uses one dimension alone. Correlated dimensions share credit.\n"
    "- Strength bands are descriptive, not verdicts. A count across neuron × contact types is a "
    "tally.\n"
)

_NUMBER = rf"[-{TRUE_MINUS}]?\d+(?:\.\d+)?"
_PREDICTION = rf"(?:{BELOW_LOWEST_PREDICTION_TEXT}|{_NUMBER})"
_OPENING = r"^- (?P<neuron>\S+) × (?P<contact>\S+): "
_TAIL = (
    r"(?:; (?P<math_name>[a-z]+))?"
    r"(?:; several shapes fit \((?P<n_tied>\d+)\))?"
    rf"(?:; few groups between (?P<gap_lower>{_NUMBER}) and (?P<gap_upper>{_NUMBER}) (?P<gap_unit>\S+): "
    r"(?P<gap_n>\d+) of (?P<gap_total>\d+) groups)?"
    r"\)\.$"
)
_NON_FLAT_SENTENCE = re.compile(
    _OPENING
    + rf"(?P<body>.+?) \(range (?P<lower>{_NUMBER})–(?P<upper>{_NUMBER}) (?P<unit>\S+), "
    + rf"fits (?P<fit>{_NUMBER})% of its own groups, "
    + rf"predicts (?P<training>{_PREDICTION})% against the training average and "
    + rf"(?P<overall>{_PREDICTION})% against the overall average, n = (?P<n>\d+) groups"
    + _TAIL
)
_FLAT_SENTENCE = re.compile(
    _OPENING
    + rf"(?P<body>.+?) \(predicts (?P<training>{_PREDICTION})% against the training average, "
    + rf"(?P<overall>{_PREDICTION})% against the overall average; "
    + rf"(?:(?P<closest_noun>an? [a-z ]+?) fits (?P<fit>{_NUMBER})% of its own groups and predicts "
    + rf"(?P<closest_training>{_PREDICTION})% and (?P<closest_overall>{_PREDICTION})% on the same two scores"
    + rf"|{NO_OTHER_SHAPE_TEXT}); "
    + rf"range (?P<lower>{_NUMBER})–(?P<upper>{_NUMBER}) (?P<unit>\S+), n = (?P<n>\d+) groups"
    + _TAIL
)
_UNSCORED_SENTENCE = re.compile(
    _OPENING + r"(?P<body>.+?) has no result: (?P<status>[a-z_]+) \((?P<reason>.*)\), n = (?P<n>\d+) groups\.$"
)


def flat_scores_clause(row: Mapping, decimals: int) -> str:
    """Return a flat sentence's words about its two scores and the closest curve tried.

    The closest curve's two predictions come without their names, in the same order, so that the
    sentence stays readable: the closest curve is the shape with the highest fit among those scored.
    """
    training = format_prediction(row["best_shape_prediction_training_average"], decimals)
    overall = format_prediction(row["best_shape_prediction_overall_average"], decimals)
    own = f"predicts {training}% against the training average, {overall}% against the overall average"
    if not isinstance(row["closest_shape"], str):
        return f"{own}; {NO_OTHER_SHAPE_TEXT}"
    noun = SHAPE_NOUNS[row["closest_shape"]]
    fit = format_score(100.0 * row["closest_shape_fitted_r2"], decimals)
    closest_training = format_prediction(row["closest_shape_prediction_training_average"], decimals)
    closest_overall = format_prediction(row["closest_shape_prediction_overall_average"], decimals)
    return (
        f"{own}; {noun} fits {fit}% of its own groups and predicts "
        f"{closest_training}% and {closest_overall}% on the same two scores"
    )


def sentence_for_group_curve_set(row: Mapping, settings: SentenceSettings) -> str:
    """Return the one sentence of one summary row."""
    outcome = settings.outcome_labels[row["outcome"]]
    dimension_label = settings.dimension_labels[row["dimension"]]
    opening = f"{row['neuron_id']} × {row['contact_type']}: "
    n_groups = int(row["n_groups"])
    if not row["is_scored"]:
        return (
            f"{opening}{outcome} against {dimension_label} has no result: "
            f"{row['status']} ({row['reason']}), n = {n_groups} groups."
        )
    phrase = settings.behaviour_phrases[row["words"]].format(dimension=dimension_label)
    unit = settings.dimension_units[row["dimension"]]
    range_decimals = settings.range_decimals[row["dimension"]]
    decimals = settings.strength_decimals
    lower = format_score(row["x_percentile_lower"], range_decimals)
    upper = format_score(row["x_percentile_upper"], range_decimals)
    if row["best_shape_is_flat"]:
        details = f"{flat_scores_clause(row, decimals)}; range {lower}–{upper} {unit}, n = {n_groups} groups"
    else:
        fit = format_score(100.0 * row["best_shape_fitted_r2"], decimals)
        training = format_prediction(row["best_shape_prediction_training_average"], decimals)
        overall = format_prediction(row["best_shape_prediction_overall_average"], decimals)
        details = (
            f"range {lower}–{upper} {unit}, fits {fit}% of its own groups, predicts {training}% against the "
            f"training average and {overall}% against the overall average, n = {n_groups} groups"
        )
    clauses = [details]
    if row["sigmoid_name_shown"]:
        clauses.append(settings.sigmoid_name_text)
    if row["n_tied_shapes"] > 1:
        clauses.append(f"several shapes fit ({int(row['n_tied_shapes'])})")
    if row["gap_mentioned"]:
        gap_lower = format_score(row["gap_lower_x"], range_decimals)
        gap_upper = format_score(row["gap_upper_x"], range_decimals)
        clauses.append(
            f"few groups between {gap_lower} and {gap_upper} {unit}: {int(row['gap_n_groups'])} of {n_groups} groups"
        )
    return f"{opening}{outcome} {phrase} ({'; '.join(clauses)})."


def _is_score_dependent(column: str) -> bool:
    return column.startswith(_SCORE_DEPENDENT_TALLY_COLUMNS_PREFIXES)


def build_group_tally(
    summary: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings, touch_describing_outcomes: tuple[str, ...]
) -> pd.DataFrame:
    """Return the tally with bands and highest-dimension counts under both scores, side by side."""
    tallies = {
        score: build_tally(summary.assign(best_shape_held_out_r2=summary[f"best_shape_prediction_{score}"]), bands, settings)
        for score in (_TRAINING_AVERAGE, _OVERALL_AVERAGE)
    }
    first = tallies[_TRAINING_AVERAGE]
    table = pd.DataFrame()
    for column in first.columns:
        if _is_score_dependent(column):
            for score, tally in tallies.items():
                table[f"{column}_{score}"] = tally[column]
        else:
            if not first[column].equals(tallies[_OVERALL_AVERAGE][column]):
                raise ValueError(f"Tally column {column} depends on the score, and is treated as if not")
            table[column] = first[column]
    table.insert(1, "describes_the_touches", table["outcome"].isin(touch_describing_outcomes))
    return table


def _bands_text(row: Mapping, bands: StrengthBands, score: str) -> str:
    return ", ".join(
        f"{label}: {int(row[f'wins_band_{column}_{score}'])}" for label, column in zip(bands.labels, bands.columns)
    )


def sentence_for_group_tally_row(row: Mapping, bands: StrengthBands, settings: SentenceSettings) -> str:
    """Return the one sentence of one tally row, with its counts under both scores."""
    n_sets = int(row["n_curve_sets"])
    return (
        f"{settings.outcome_labels[row['outcome']]} × {row['contact_type']} × "
        f"{settings.dimension_labels[row['dimension']]}: highest prediction among non-flat curves in "
        f"{int(row[f'n_highest_among_non_flat_{_TRAINING_AVERAGE}'])} of {n_sets} neuron × contact types against "
        f"the training average ({_bands_text(row, bands, _TRAINING_AVERAGE)}) and "
        f"{int(row[f'n_highest_among_non_flat_{_OVERALL_AVERAGE}'])} of {n_sets} against the overall average "
        f"({_bands_text(row, bands, _OVERALL_AVERAGE)}); named flat in {int(row['n_named_flat'])}; "
        f"all three dimensions flat in {int(row['n_all_three_flat'])}."
    )


def render_group_sentences(
    summary: pd.DataFrame, tally: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings
) -> str:
    """Return sentences.md: one sentence per curve set, then the tally, in two sections."""
    lines = [_SENTENCES_INTRODUCTION, CURVE_SET_SECTION_TITLE, ""]
    for row in summary.to_dict("records"):
        lines.append(f"- {sentence_for_group_curve_set(row, settings)}")
    lines.extend(["", TALLY_SECTION_TITLE, ""])
    for row in tally[~tally["describes_the_touches"]].to_dict("records"):
        lines.append(f"- {sentence_for_group_tally_row(row, bands, settings)}")
    lines.extend(["", TOUCH_DESCRIBING_TALLY_TITLE, ""])
    for row in tally[tally["describes_the_touches"]].to_dict("records"):
        lines.append(f"- {sentence_for_group_tally_row(row, bands, settings)}")
    return "\n".join(lines) + "\n"


def write_group_tally_and_sentences(
    output_dir: Path, bands: StrengthBands, settings: SentenceSettings, touch_describing_outcomes: tuple[str, ...]
) -> list[Path]:
    """Read the summary from the folder and write tally.csv and sentences.md beside it."""
    output_dir = Path(output_dir)
    summary = read_curve_summary(output_dir / CURVE_SUMMARY_FILENAME)
    tally = build_group_tally(summary, bands, settings, touch_describing_outcomes)
    tally_path = output_dir / TALLY_FILENAME
    tally.to_csv(tally_path, index=False, encoding="utf-8", lineterminator="\n")
    sentences_path = output_dir / SENTENCES_FILENAME
    with open(sentences_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_group_sentences(summary, tally, bands, settings))
    return [tally_path, sentences_path]


def _comparable_fits(fits: pd.DataFrame) -> dict[tuple, pd.DataFrame]:
    comparable = fits[fits["status"] == FitStatus.CONVERGED.value]
    return {key: group for key, group in comparable.groupby(CURVE_SET_KEY, sort=False)}


def _check_flat_scores(match: re.Match, comparable: pd.DataFrame, line: str) -> None:
    """Check a flat sentence's closest curve, worked out again from the fits."""
    others = comparable[comparable["shape"] != FLAT_SHAPE_NAME]
    if others.empty:
        _raise_unless_equal(match["closest_noun"], None, "closest curve with no other shape", line)
        return
    if match["closest_noun"] is None:
        raise SentenceMismatch(f"Flat sentence names no closest curve, fits hold {len(others)} shapes\n  {line}")
    highest_fit = others["fitted_r2"].max()
    closest = others[others["fitted_r2"] == highest_fit]
    noun = match["closest_noun"]
    allowed = {SHAPE_NOUNS[shape]: shape for shape in closest["shape"]}
    if noun not in allowed:
        raise SentenceMismatch(f"Closest curve: printed {noun!r}, fit table holds {sorted(allowed)}\n  {line}")
    row = closest[closest["shape"] == allowed[noun]].iloc[0]
    _raise_unless_rounds_to(match["fit"], 100.0 * highest_fit, "fit of the closest curve", line)
    raise_unless_prediction_prints(
        match["closest_training"], row["prediction_training_average"], "closest curve, training average", line
    )
    raise_unless_prediction_prints(
        match["closest_overall"], row["prediction_overall_average"], "closest curve, overall average", line
    )


def _check_common_tail(match: re.Match, row: Mapping, settings: SentenceSettings, line: str) -> None:
    dimension = row["dimension"]
    _raise_unless_equal(match["unit"], settings.dimension_units[dimension], "unit", line)
    _raise_unless_rounds_to(match["lower"], row["x_percentile_lower"], "range lower limit", line)
    _raise_unless_rounds_to(match["upper"], row["x_percentile_upper"], "range upper limit", line)
    _raise_unless_equal(int(match["n"]), int(row["n_groups"]), "n", line)
    _raise_unless_equal(match["math_name"] is not None, bool(row["sigmoid_name_shown"]), "math name shown", line)
    n_tied = int(row["n_tied_shapes"])
    _raise_unless_equal(match["n_tied"] is not None, n_tied > 1, "several shapes fit shown", line)
    if match["n_tied"] is not None:
        _raise_unless_equal(int(match["n_tied"]), n_tied, "tied shape count", line)
    _raise_unless_equal(match["gap_lower"] is not None, bool(row["gap_mentioned"]), "gap shown", line)
    if match["gap_lower"] is not None:
        _raise_unless_equal(match["gap_unit"], settings.dimension_units[dimension], "gap unit", line)
        _raise_unless_rounds_to(match["gap_lower"], row["gap_lower_x"], "gap lower limit", line)
        _raise_unless_rounds_to(match["gap_upper"], row["gap_upper_x"], "gap upper limit", line)
        _raise_unless_equal(int(match["gap_n"]), int(row["gap_n_groups"]), "gap groups", line)
        _raise_unless_equal(int(match["gap_total"]), int(row["n_groups"]), "gap total", line)


def _check_curve_set_lines(
    lines: list[str], summary: pd.DataFrame, fits: pd.DataFrame, settings: SentenceSettings
) -> None:
    rows_by_key = {tuple(row[column] for column in CURVE_SET_KEY): row for row in summary.to_dict("records")}
    comparable = _comparable_fits(fits)
    scored_bodies = _scored_bodies(settings)
    unscored_bodies = _unscored_bodies(settings)
    seen: set[tuple] = set()
    for line in lines:
        non_flat = _NON_FLAT_SENTENCE.match(line)
        flat = _FLAT_SENTENCE.match(line) if non_flat is None else None
        unscored = _UNSCORED_SENTENCE.match(line) if non_flat is None and flat is None else None
        match = non_flat or flat or unscored
        if match is None:
            raise SentenceMismatch(f"Sentence does not match the expected form:\n  {line}")
        if unscored is not None:
            if match["body"] not in unscored_bodies:
                raise SentenceMismatch(f"Unknown outcome or dimension:\n  {line}")
            outcome, dimension = unscored_bodies[match["body"]]
            words = None
        else:
            if match["body"] not in scored_bodies:
                raise SentenceMismatch(f"Unknown outcome or behaviour phrase:\n  {line}")
            outcome, words, dimension = scored_bodies[match["body"]]
        key = (match["neuron"], match["contact"], outcome, dimension)
        if key not in rows_by_key or key in seen:
            raise SentenceMismatch(f"No unique summary row for {key}:\n  {line}")
        seen.add(key)
        row = rows_by_key[key]
        if unscored is not None:
            _raise_unless_equal(bool(row["is_scored"]), False, "unscored sentence on a scored row", line)
            _raise_unless_equal(match["status"], row["status"], "status", line)
            _raise_unless_equal(match["reason"], row["reason"], "reason", line)
            _raise_unless_equal(int(match["n"]), int(row["n_groups"]), "n", line)
            continue
        _raise_unless_equal(bool(row["is_scored"]), True, "scored sentence on an unscored row", line)
        _raise_unless_equal(words, row["words"], "words", line)
        _raise_unless_equal(flat is not None, bool(row["best_shape_is_flat"]), "flat form", line)
        _check_common_tail(match, row, settings, line)
        raise_unless_prediction_prints(
            match["training"], row["best_shape_prediction_training_average"], "prediction, training average", line
        )
        raise_unless_prediction_prints(
            match["overall"], row["best_shape_prediction_overall_average"], "prediction, overall average", line
        )
        if flat is not None:
            _check_flat_scores(match, comparable[key], line)
        else:
            _raise_unless_rounds_to(match["fit"], 100.0 * row["best_shape_fitted_r2"], "fit", line)
    missing = sorted(set(rows_by_key) - seen)
    if missing:
        raise SentenceMismatch(f"{len(missing)} summary rows have no sentence, first: {missing[0]}")


def _tally_pattern(bands: StrengthBands) -> re.Pattern:
    def wins(prefix: str) -> str:
        return ", ".join(
            f"{re.escape(label)}: (?P<{prefix}_{column}>\\d+)" for label, column in zip(bands.labels, bands.columns)
        )

    return re.compile(
        r"^- (?P<outcome>.+?) × (?P<contact>\S+) × (?P<dimension>.+?): highest prediction among non-flat curves in "
        r"(?P<wins_training>\d+) of (?P<n_sets>\d+) neuron × contact types against the training average "
        rf"\({wins('training')}\) and (?P<wins_overall>\d+) of (?P<n_sets_overall>\d+) against the overall average "
        rf"\({wins('overall')}\); named flat in (?P<n_flat>\d+); all three dimensions flat in (?P<n_all_flat>\d+)\.$"
    )


def _check_tally_lines(lines: list[str], tally: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings) -> None:
    pattern = _tally_pattern(bands)
    outcome_keys = {label: key for key, label in settings.outcome_labels.items()}
    dimension_keys = {label: key for key, label in settings.dimension_labels.items()}
    rows_by_key = {(row["outcome"], row["contact_type"], row["dimension"]): row for row in tally.to_dict("records")}
    seen = set()
    for line in lines:
        match = pattern.match(line)
        if match is None:
            raise SentenceMismatch(f"Tally sentence does not match the expected form:\n  {line}")
        if match["outcome"] not in outcome_keys or match["dimension"] not in dimension_keys:
            raise SentenceMismatch(f"Unknown outcome or dimension:\n  {line}")
        key = (outcome_keys[match["outcome"]], match["contact"], dimension_keys[match["dimension"]])
        if key not in rows_by_key or key in seen:
            raise SentenceMismatch(f"Tally sentence without a unique row {key}:\n  {line}")
        seen.add(key)
        row = rows_by_key[key]
        _raise_unless_equal(int(match["n_sets"]), int(row["n_curve_sets"]), "curve sets", line)
        _raise_unless_equal(int(match["n_sets_overall"]), int(row["n_curve_sets"]), "curve sets", line)
        _raise_unless_equal(int(match["n_flat"]), int(row["n_named_flat"]), "named flat", line)
        _raise_unless_equal(int(match["n_all_flat"]), int(row["n_all_three_flat"]), "all three flat", line)
        for prefix, score in (("training", _TRAINING_AVERAGE), ("overall", _OVERALL_AVERAGE)):
            _raise_unless_equal(
                int(match[f"wins_{prefix}"]), int(row[f"n_highest_among_non_flat_{score}"]), f"wins, {score}", line
            )
            for column in bands.columns:
                _raise_unless_equal(
                    int(match[f"{prefix}_{column}"]), int(row[f"wins_band_{column}_{score}"]), f"band {column}, {score}", line
                )
    missing = sorted(set(rows_by_key) - seen)
    if missing:
        raise SentenceMismatch(f"{len(missing)} tally rows have no sentence, first: {missing[0]}")


def _raise_unless_tally_sections_are_apart(
    tally_lines: list[str], touch_lines: list[str], settings: SentenceSettings, touch_describing_outcomes: tuple[str, ...]
) -> None:
    labels = tuple(f"- {settings.outcome_labels[outcome]} × " for outcome in touch_describing_outcomes)
    for line in tally_lines:
        if labels and line.startswith(labels):
            raise SentenceMismatch(f"An outcome that describes the touches is mixed in with the others:\n  {line}")
    for line in touch_lines:
        if not (labels and line.startswith(labels)):
            raise SentenceMismatch(f"An outcome that does not describe the touches is in their section:\n  {line}")


def check_group_sentences_against_tables(
    output_dir: Path, bands: StrengthBands, settings: SentenceSettings, touch_describing_outcomes: tuple[str, ...]
) -> dict[str, int]:
    """Check sentences.md against the tables; return sentence counts, or raise on a mismatch."""
    output_dir = Path(output_dir)
    text = (output_dir / SENTENCES_FILENAME).read_text(encoding="utf-8")
    summary = read_curve_summary(output_dir / CURVE_SUMMARY_FILENAME)
    tally = pd.read_csv(output_dir / TALLY_FILENAME, encoding="utf-8")
    fits = pd.read_parquet(output_dir / CURVE_FITS_FILENAME)
    raise_unless_fits_match_summary(summary, fits)
    _raise_on_forbidden_terms(text, settings.forbidden_terms)
    if TOUCH_DESCRIBING_TALLY_TITLE not in text:
        raise SentenceMismatch("sentences.md lacks the section of outcomes that describe the touches")
    before_touch_section, touch_section = text.split(TOUCH_DESCRIBING_TALLY_TITLE, 1)
    curve_set_lines, tally_lines = _sentence_lines(before_touch_section)
    touch_lines = [line for line in touch_section.splitlines() if line.strip()]
    _raise_unless_tally_sections_are_apart(tally_lines, touch_lines, settings, touch_describing_outcomes)
    _check_curve_set_lines(curve_set_lines, summary, fits, settings)
    _check_tally_lines(tally_lines + touch_lines, tally, bands, settings)
    return {"curve_set_sentences": len(curve_set_lines), "tally_sentences": len(tally_lines) + len(touch_lines)}
