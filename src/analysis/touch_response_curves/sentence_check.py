"""Re-read every number of sentences.md from the tables and stop on the first mismatch.

The check does not call the sentence formatter. It parses the printed text, then compares
each number with the table's value: a rounded number must lie within half a unit of its
last printed digit, and a count must be exact. The sentence pattern matches the whole
line, so a number the pattern does not account for is itself a mismatch.

It reads only sentences.md, curve_summary.csv and tally.csv.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from analysis.touch_response_curves.curve_output_names import (
    CURVE_SUMMARY_FILENAME,
    SENTENCES_FILENAME,
    TALLY_FILENAME,
)
from analysis.touch_response_curves.tally import (
    CURVE_SET_SECTION_TITLE,
    TALLY_SECTION_TITLE,
    SentenceSettings,
    StrengthBands,
    read_curve_summary,
)

_NUMBER = r"-?\d+(?:\.\d+)?"
_OPENING = r"^- (?P<neuron>\S+) × (?P<contact>\S+): "
_SCORED_SENTENCE = re.compile(
    _OPENING
    + rf"(?P<body>.+?) \(range (?P<lower>{_NUMBER})–(?P<upper>{_NUMBER}) (?P<unit>\S+), "
    + rf"predicts (?P<strength>{_NUMBER})% on unseen touches, n = (?P<n>\d+)"
    + r"(?:; (?P<math_name>[a-z]+))?"
    + r"(?:; several shapes fit \((?P<n_tied>\d+)\))?"
    + rf"(?:; few touches between (?P<gap_lower>{_NUMBER}) and (?P<gap_upper>{_NUMBER}) (?P<gap_unit>\S+): "
    + r"(?P<gap_n>\d+) of (?P<gap_total>\d+))?"
    + r"\)\.$"
)
_UNSCORED_SENTENCE = re.compile(
    _OPENING + r"(?P<body>.+?) has no result: (?P<status>[a-z_]+) \((?P<reason>.*)\), n = (?P<n>\d+)\.$"
)


class SentenceMismatch(ValueError):
    """A sentence disagrees with the table it was generated from."""


def _raise_unless_rounds_to(printed: str, true_value: float, what: str, line: str) -> None:
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    half_unit = 0.5 * 10.0 ** (-decimals)
    # The small margin absorbs binary representation of a value lying exactly on a half.
    if abs(float(printed) - true_value) > half_unit * (1.0 + 1e-9):
        raise SentenceMismatch(f"{what}: printed {printed}, table holds {true_value}\n  {line}")


def _raise_unless_equal(printed: object, true_value: object, what: str, line: str) -> None:
    if printed != true_value:
        raise SentenceMismatch(f"{what}: printed {printed!r}, table holds {true_value!r}\n  {line}")


def _sentence_lines(text: str) -> tuple[list[str], list[str]]:
    if CURVE_SET_SECTION_TITLE not in text or TALLY_SECTION_TITLE not in text:
        raise SentenceMismatch("sentences.md lacks its section titles")
    _, after_first = text.split(CURVE_SET_SECTION_TITLE, 1)
    curve_set_part, tally_part = after_first.split(TALLY_SECTION_TITLE, 1)
    return (
        [line for line in curve_set_part.splitlines() if line.strip()],
        [line for line in tally_part.splitlines() if line.strip()],
    )


def _scored_bodies(settings: SentenceSettings) -> dict[str, tuple[str, str, str]]:
    """Map "<outcome> <phrase>" text to its (outcome, words, dimension)."""
    bodies: dict[str, tuple[str, str, str]] = {}
    for outcome, outcome_label in settings.outcome_labels.items():
        for dimension, dimension_label in settings.dimension_labels.items():
            for words, phrase in settings.behaviour_phrases.items():
                body = f"{outcome_label} {phrase.format(dimension=dimension_label)}"
                bodies[body] = (outcome, words, dimension)
    return bodies


def _unscored_bodies(settings: SentenceSettings) -> dict[str, tuple[str, str]]:
    return {
        f"{outcome_label} against {dimension_label}": (outcome, dimension)
        for outcome, outcome_label in settings.outcome_labels.items()
        for dimension, dimension_label in settings.dimension_labels.items()
    }


def _check_scored_sentence(match: re.Match, row: Mapping, settings: SentenceSettings, words: str, line: str) -> None:
    dimension = row["dimension"]
    _raise_unless_equal(row["is_scored"], True, "scored sentence on an unscored row", line)
    _raise_unless_equal(words, row["words"], "words", line)
    _raise_unless_equal(match["unit"], settings.dimension_units[dimension], "unit", line)
    _raise_unless_rounds_to(match["lower"], row["x_percentile_lower"], "range lower limit", line)
    _raise_unless_rounds_to(match["upper"], row["x_percentile_upper"], "range upper limit", line)
    _raise_unless_rounds_to(match["strength"], 100.0 * row["best_shape_held_out_r2"], "strength", line)
    _raise_unless_equal(int(match["n"]), int(row["n_touches"]), "n", line)

    _raise_unless_equal(
        match["math_name"] is not None, bool(row["sigmoid_name_shown"]), "math name shown", line
    )
    if match["math_name"] is not None:
        _raise_unless_equal(match["math_name"], settings.sigmoid_name_text, "math name", line)

    n_tied = int(row["n_tied_shapes"])
    _raise_unless_equal(match["n_tied"] is not None, n_tied > 1, "several shapes fit shown", line)
    if match["n_tied"] is not None:
        _raise_unless_equal(int(match["n_tied"]), n_tied, "tied shape count", line)

    _raise_unless_equal(match["gap_lower"] is not None, bool(row["gap_mentioned"]), "gap shown", line)
    if match["gap_lower"] is not None:
        _raise_unless_equal(match["gap_unit"], settings.dimension_units[dimension], "gap unit", line)
        _raise_unless_rounds_to(match["gap_lower"], row["gap_lower_x"], "gap lower limit", line)
        _raise_unless_rounds_to(match["gap_upper"], row["gap_upper_x"], "gap upper limit", line)
        _raise_unless_equal(int(match["gap_n"]), int(row["gap_n_touches"]), "gap touches", line)
        _raise_unless_equal(int(match["gap_total"]), int(row["n_touches"]), "gap total", line)


def _check_curve_set_sentences(lines: list[str], summary: pd.DataFrame, settings: SentenceSettings) -> None:
    rows_by_key = {
        (row["neuron_id"], row["contact_type"], row["outcome"], row["dimension"]): row
        for row in summary.to_dict("records")
    }
    scored_bodies = _scored_bodies(settings)
    unscored_bodies = _unscored_bodies(settings)
    seen: set[tuple[str, str, str, str]] = set()

    for line in lines:
        scored = _SCORED_SENTENCE.match(line)
        unscored = _UNSCORED_SENTENCE.match(line) if scored is None else None
        if scored is None and unscored is None:
            raise SentenceMismatch(f"Sentence does not match the expected form:\n  {line}")
        match = scored if scored is not None else unscored

        if scored is not None:
            if match["body"] not in scored_bodies:
                raise SentenceMismatch(f"Unknown outcome or behaviour phrase:\n  {line}")
            outcome, words, dimension = scored_bodies[match["body"]]
        else:
            if match["body"] not in unscored_bodies:
                raise SentenceMismatch(f"Unknown outcome or dimension:\n  {line}")
            outcome, dimension = unscored_bodies[match["body"]]

        key = (match["neuron"], match["contact"], outcome, dimension)
        if key not in rows_by_key:
            raise SentenceMismatch(f"No summary row for {key}:\n  {line}")
        if key in seen:
            raise SentenceMismatch(f"Second sentence for {key}:\n  {line}")
        seen.add(key)
        row = rows_by_key[key]

        if scored is not None:
            _check_scored_sentence(match, row, settings, words, line)
        else:
            _raise_unless_equal(row["is_scored"], False, "unscored sentence on a scored row", line)
            _raise_unless_equal(match["status"], row["status"], "status", line)
            _raise_unless_equal(match["reason"], row["reason"], "reason", line)
            _raise_unless_equal(int(match["n"]), int(row["n_touches"]), "n", line)

    missing = sorted(set(rows_by_key) - seen)
    if missing:
        raise SentenceMismatch(f"{len(missing)} summary rows have no sentence, first: {missing[0]}")


def _tally_sentence_pattern(bands: StrengthBands) -> re.Pattern:
    wins = ", ".join(
        f"{re.escape(label)}: (?P<wins_{column}>\\d+)" for label, column in zip(bands.labels, bands.columns)
    )
    return re.compile(
        r"^- (?P<outcome>.+?) × (?P<contact>\S+) × (?P<dimension>.+?): highest held-out R² among "
        r"non-flat curves in (?P<wins>\d+) of (?P<n_sets>\d+) neuron × contact types "
        rf"\({wins}\); named flat in (?P<n_flat>\d+); "
        r"all three dimensions flat in (?P<n_all_flat>\d+)\.$"
    )


def _check_tally_sentences(
    lines: list[str], tally: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings
) -> None:
    pattern = _tally_sentence_pattern(bands)
    outcome_keys = {label: key for key, label in settings.outcome_labels.items()}
    dimension_keys = {label: key for key, label in settings.dimension_labels.items()}
    rows_by_key = {
        (row["outcome"], row["contact_type"], row["dimension"]): row for row in tally.to_dict("records")
    }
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
        _raise_unless_equal(int(match["wins"]), int(row["n_highest_among_non_flat"]), "wins", line)
        _raise_unless_equal(int(match["n_sets"]), int(row["n_curve_sets"]), "curve sets", line)
        _raise_unless_equal(int(match["n_flat"]), int(row["n_named_flat"]), "named flat", line)
        _raise_unless_equal(int(match["n_all_flat"]), int(row["n_all_three_flat"]), "all three flat", line)
        for column in bands.columns:
            _raise_unless_equal(
                int(match[f"wins_{column}"]), int(row[f"wins_band_{column}"]), f"wins in band {column}", line
            )
    missing = sorted(set(rows_by_key) - seen)
    if missing:
        raise SentenceMismatch(f"{len(missing)} tally rows have no sentence, first: {missing[0]}")


def _raise_on_forbidden_terms(text: str, forbidden_terms: tuple[str, ...]) -> None:
    for term in forbidden_terms:
        found = re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE)
        if found is not None:
            raise SentenceMismatch(f"Forbidden term {term!r} in sentences: {text[max(0, found.start() - 40):found.end() + 40]!r}")


def check_sentences_against_tables(
    output_dir: Path, bands: StrengthBands, settings: SentenceSettings
) -> dict[str, int]:
    """Check sentences.md against the tables; return sentence counts, or raise on mismatch."""
    output_dir = Path(output_dir)
    text = (output_dir / SENTENCES_FILENAME).read_text(encoding="utf-8")
    summary = read_curve_summary(output_dir / CURVE_SUMMARY_FILENAME)
    tally = pd.read_csv(output_dir / TALLY_FILENAME, encoding="utf-8")

    _raise_on_forbidden_terms(text, settings.forbidden_terms)
    curve_set_lines, tally_lines = _sentence_lines(text)
    _check_curve_set_sentences(curve_set_lines, summary, settings)
    _check_tally_sentences(tally_lines, tally, bands, settings)
    return {"curve_set_sentences": len(curve_set_lines), "tally_sentences": len(tally_lines)}
