"""Tally and sentences, computed from the curve summary and fit tables.

Per curve set the sentence states the behaviour words, the range (5th to 95th percentile
of x), two scores, ``n``, and the coverage gap when the curve's largest change falls
inside it. The two scores (the researcher's decision of 2026-11-02) are the fit on the curve's own
touches and the held-out strength. The shape stays named by held-out strength alone.

A shape named flat has a fit of 0 by definition, so its sentence also states the closest
shape tried, that shape's fit and its own prediction, read from the fit table. Nothing else
in the sentences comes from that table. All that wording lives in ``closest_curve_clause``.

Sentences keep a shape word whatever the strength, because the printed strength is the
reader's guard (the researcher's decision 13). Strength bands are descriptive.

Results stay per neuron × contact type. A count across them is a tally and says nothing
about any kind of neuron.

This module must not know about fitting or raw touches.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    SENTENCES_FILENAME,
    TALLY_FILENAME,
)

# Section titles of sentences.md, shared with the sentence check.
CURVE_SET_SECTION_TITLE = "## One sentence per curve set"
TALLY_SECTION_TITLE = "## Tally per outcome × contact type × dimension"

CURVE_SET_KEY = ["neuron_id", "contact_type", "outcome", "dimension"]
_FLAT_SHAPE = "flat"

# The same float in curve_fits.parquet and, printed and read back, in curve_summary.csv.
_TABLES_AGREE_WITHIN = 1e-12

TRUE_MINUS = "−"
# How a flat sentence names its closest curve, shared with the sentence checks.
SHAPE_NOUNS = {
    "linear": "a straight line",
    "logarithmic": "a logarithmic curve",
    "quadratic": "a quadratic",
    "exponential": "an exponential",
    "sigmoid": "a sigmoid",
}
NO_OTHER_SHAPE_TEXT = "no other shape could be scored"
# A prediction under this share prints as "below −100%", never as its raw number.
LOWEST_PRINTED_PREDICTION = -1.0
BELOW_LOWEST_PREDICTION_TEXT = f"below {TRUE_MINUS}100"

_SENTENCES_INTRODUCTION = (
    "# Touch response curves: sentences\n"
    "\n"
    "Generated from the tables, with no hand-edited numbers.\n"
    "\n"
    "- Range: 5th to 95th percentile of the dimension in that curve set.\n"
    "- Fits: R² of the named curve on the same touches it was fitted to. It says how close "
    "the curve passes to those points, not whether it holds on other touches.\n"
    "- Predicts: held-out R² of the named curve, the simplest shape tied with the highest "
    "score, on touches the curve did not see. A low number means a weak curve, whatever "
    "its words say. The shape is named by this score, never by Fits.\n"
    "- Flat sentences: a flat curve fits 0% by definition, so the sentence gives its own "
    "prediction, then the shape with the highest fit on these touches, that fit, and that "
    "shape's own prediction.\n"
    "- A prediction below −100% prints as \"below −100%\", not as its number: at that point it is "
    "only far worse than the average.\n"
    "- Several shapes fit (N): N shapes are within one standard error of the highest "
    "Predicts score.\n"
    "- Each curve uses one dimension alone. Correlated dimensions share credit, so a "
    "dimension can look strong through another; see the rank correlations in the summary "
    "table.\n"
    "- Strength bands are descriptive, not verdicts. A count across neuron × contact types "
    "is a tally.\n"
)


@dataclass(frozen=True)
class StrengthBands:
    """Descriptive bands of held-out R²; ``edges`` are the upper edges of all but the last."""

    edges: tuple[float, ...]
    labels: tuple[str, ...]
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.edges) + 1 or len(self.columns) != len(self.labels):
            raise ValueError(
                f"Need one more label and column than edges: {self.edges}, {self.labels}, {self.columns}"
            )
        if list(self.edges) != sorted(set(self.edges)):
            raise ValueError(f"Band edges must increase strictly: {self.edges}")

    def index_of(self, strengths: np.ndarray) -> np.ndarray:
        """Return each strength's band. A value on an edge belongs to the band above it."""
        return np.searchsorted(np.asarray(self.edges), strengths, side="right")


@dataclass(frozen=True)
class SentenceSettings:
    """Words and number formats of the sentences."""

    outcome_labels: Mapping[str, str]
    dimension_labels: Mapping[str, str]
    dimension_units: Mapping[str, str]
    range_decimals: Mapping[str, int]
    strength_decimals: int
    behaviour_phrases: Mapping[str, str]
    sigmoid_name_text: str
    forbidden_terms: tuple[str, ...]


def _names_in_order(names: pd.Series) -> str:
    return ";".join(sorted(names))


def _count_words(words: pd.Series) -> str:
    counts = words.value_counts()
    return "; ".join(f"{word}: {counts[word]}" for word in sorted(counts.index))


def _highest_dimension_per_neuron_contact(summary: pd.DataFrame) -> pd.Series:
    """Return a mask of curve sets holding the highest held-out R² among non-flat curves.

    The comparison runs across the dimensions of one neuron × contact type × outcome. A
    dimension whose named curve is flat, or with no result, does not take part.
    """
    competing = summary["is_scored"] & ~summary["best_shape_is_flat"]
    strengths = summary["best_shape_held_out_r2"].where(competing)
    highest = strengths.groupby(
        [summary["outcome"], summary["neuron_id"], summary["contact_type"]]
    ).transform("max")
    return strengths.notna() & (strengths == highest)


def _neuron_contacts_with_all_dimensions_flat(summary: pd.DataFrame, n_dimensions: int) -> dict[tuple[str, str], list[str]]:
    """Return, per outcome and contact type, the neurons whose every dimension is named flat."""
    flat = summary[summary["is_scored"] & summary["best_shape_is_flat"]]
    n_flat = flat.groupby(["outcome", "contact_type", "neuron_id"]).size()
    result: dict[tuple[str, str], list[str]] = {}
    for (outcome, contact_type, neuron), count in n_flat.items():
        if count == n_dimensions:
            result.setdefault((outcome, contact_type), []).append(neuron)
    return result


def build_tally(summary: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings) -> pd.DataFrame:
    """Return one tally row per outcome × contact type × dimension, in the settings' order.

    Band counts cover every scored curve set of the row. The ``wins_`` band counts cover
    only those with the highest held-out R², so a win at 1.44% stays visible as weak.
    """
    is_highest = _highest_dimension_per_neuron_contact(summary)
    all_flat = _neuron_contacts_with_all_dimensions_flat(summary, len(settings.dimension_labels))
    contact_types = list(dict.fromkeys(summary["contact_type"]))

    rows = []
    for outcome in settings.outcome_labels:
        for contact_type in contact_types:
            for dimension in settings.dimension_labels:
                in_row = (
                    (summary["outcome"] == outcome)
                    & (summary["contact_type"] == contact_type)
                    & (summary["dimension"] == dimension)
                )
                group = summary[in_row]
                scored = group[group["is_scored"]]
                winners = group[is_highest[in_row]]
                flat_neurons = all_flat.get((outcome, contact_type), [])
                row = {
                    "outcome": outcome,
                    "contact_type": contact_type,
                    "dimension": dimension,
                    "n_curve_sets": len(group),
                    "n_scored": len(scored),
                    "n_not_scored": len(group) - len(scored),
                    "not_scored_neurons": _names_in_order(group.loc[~group["is_scored"], "neuron_id"]),
                    "n_named_flat": int(scored["best_shape_is_flat"].sum()),
                    "n_highest_among_non_flat": len(winners),
                    "highest_among_non_flat_neurons": _names_in_order(winners["neuron_id"]),
                    "n_all_three_flat": len(flat_neurons),
                    "all_three_flat_neurons": _names_in_order(pd.Series(flat_neurons, dtype=object)),
                    "behaviour_word_counts": _count_words(scored["words"]),
                }
                row.update(_band_counts(scored["best_shape_held_out_r2"], bands, prefix="band_"))
                row.update(_band_counts(winners["best_shape_held_out_r2"], bands, prefix="wins_band_"))
                rows.append(row)
    return pd.DataFrame(rows)


def _band_counts(strengths: pd.Series, bands: StrengthBands, prefix: str) -> dict[str, int]:
    indices = bands.index_of(strengths.to_numpy(dtype=float))
    return {
        f"{prefix}{column}": int(np.sum(indices == index))
        for index, column in enumerate(bands.columns)
    }


def _format_number(value: float, decimals: int) -> str:
    if not np.isfinite(value):
        raise ValueError(f"Cannot print {value} in a sentence")
    text = f"{value:.{decimals}f}"
    # A rounding to zero from below must not print as "-0.0".
    if float(text) == 0:
        return f"{0.0:.{decimals}f}"
    return text


def format_score(value: float, decimals: int) -> str:
    """Return a number with a true minus sign, never printing a negative zero."""
    return _format_number(value, decimals).replace("-", TRUE_MINUS)


def format_prediction(value: float, decimals: int) -> str:
    """Return a prediction as a number, or as "below −100" under that. The caller adds the % sign."""
    if value < LOWEST_PRINTED_PREDICTION:
        return BELOW_LOWEST_PREDICTION_TEXT
    return format_score(100.0 * value, decimals)


def closest_curve_clause(row: Mapping, decimals: int) -> str:
    """Return a flat firing sentence's words about its own score and the closest curve tried.

    The researcher's wording of 2026-11-02.
    """
    strength = format_prediction(row["best_shape_held_out_r2"], decimals)
    noun = SHAPE_NOUNS[row["closest_shape"]]
    fit = format_score(100.0 * row["closest_shape_fitted_r2"], decimals)
    prediction = format_prediction(row["closest_shape_held_out_r2"], decimals)
    return f"predicts {strength}%; {noun} fits {fit}% of its own touches and predicts {prediction}%"


def sentence_for_curve_set(row: Mapping, settings: SentenceSettings) -> str:
    """Return the one sentence of one summary row."""
    outcome = settings.outcome_labels[row["outcome"]]
    dimension_label = settings.dimension_labels[row["dimension"]]
    opening = f"{row['neuron_id']} × {row['contact_type']}: "
    if not row["is_scored"]:
        return (
            f"{opening}{outcome} against {dimension_label} has no result: "
            f"{row['status']} ({row['reason']}), n = {int(row['n_touches'])}."
        )

    phrase = settings.behaviour_phrases[row["words"]].format(dimension=dimension_label)
    unit = settings.dimension_units[row["dimension"]]
    decimals = settings.range_decimals[row["dimension"]]
    lower = _format_number(row["x_percentile_lower"], decimals)
    upper = _format_number(row["x_percentile_upper"], decimals)
    n_touches = int(row["n_touches"])
    if row["best_shape_is_flat"]:
        clauses = [
            closest_curve_clause(row, settings.strength_decimals),
            f"range {lower}–{upper} {unit}, n = {n_touches}",
        ]
    else:
        strength = format_prediction(row["best_shape_held_out_r2"], settings.strength_decimals)
        fit = _format_number(100.0 * row["best_shape_fitted_r2"], settings.strength_decimals)
        clauses = [
            f"range {lower}–{upper} {unit}, fits {fit}% of its own touches, "
            f"predicts {strength}% on unseen touches, n = {n_touches}"
        ]
    if row["sigmoid_name_shown"]:
        clauses.append(settings.sigmoid_name_text)
    if row["n_tied_shapes"] > 1:
        clauses.append(f"several shapes fit ({int(row['n_tied_shapes'])})")
    if row["gap_mentioned"]:
        gap_lower = _format_number(row["gap_lower_x"], decimals)
        gap_upper = _format_number(row["gap_upper_x"], decimals)
        clauses.append(
            f"few touches between {gap_lower} and {gap_upper} {unit}: "
            f"{int(row['gap_n_touches'])} of {int(row['n_touches'])}"
        )
    return f"{opening}{outcome} {phrase} ({'; '.join(clauses)})."


def sentence_for_tally_row(row: Mapping, bands: StrengthBands, settings: SentenceSettings) -> str:
    """Return the one sentence of one tally row."""
    wins_by_band = ", ".join(
        f"{label}: {int(row[f'wins_band_{column}'])}"
        for label, column in zip(bands.labels, bands.columns)
    )
    return (
        f"{settings.outcome_labels[row['outcome']]} × {row['contact_type']} × "
        f"{settings.dimension_labels[row['dimension']]}: highest held-out R² among non-flat "
        f"curves in {int(row['n_highest_among_non_flat'])} of {int(row['n_curve_sets'])} "
        f"neuron × contact types ({wins_by_band}); named flat in {int(row['n_named_flat'])}; "
        f"all three dimensions flat in {int(row['n_all_three_flat'])}."
    )


def _raise_unless_role_matches(
    summary: pd.DataFrame, fits: pd.DataFrame, role_column: str, shape_column: str, fit_column: str
) -> None:
    scored = summary.loc[summary["is_scored"], [*CURVE_SET_KEY, shape_column, fit_column]]
    holders = fits.loc[fits[role_column], [*CURVE_SET_KEY, "shape", "fitted_r2"]]
    merged = scored.merge(holders, on=CURVE_SET_KEY, how="outer", validate="one_to_one", indicator=True)
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} curve sets lack a matching {role_column} row between the summary and "
            f"the fits, first: {unmatched.iloc[0][CURVE_SET_KEY].tolist()}"
        )
    disagree = merged[
        (merged[shape_column] != merged["shape"])
        | ~((merged[fit_column] - merged["fitted_r2"]).abs() <= _TABLES_AGREE_WITHIN)
    ]
    if not disagree.empty:
        first = disagree.iloc[0]
        raise ValueError(
            f"The summary and the fits disagree on {shape_column}/{fit_column} in {len(disagree)} curve "
            f"sets, first: {first[CURVE_SET_KEY].tolist()}: summary {first[shape_column]} "
            f"{first[fit_column]}, fits {first['shape']} {first['fitted_r2']}"
        )


def raise_unless_fits_match_summary(summary: pd.DataFrame, fits: pd.DataFrame) -> None:
    """Raise unless both tables hold the same named and highest-scoring shape and fit.

    ``highest_fitted_r2`` is the fit of the shape with the highest held-out score. It is
    not the highest fit, and only the fit table can give that.
    """
    _raise_unless_role_matches(summary, fits, "is_named_shape", "best_shape", "best_shape_fitted_r2")
    _raise_unless_role_matches(
        summary, fits, "is_highest_scoring_shape", "highest_scoring_shape", "highest_fitted_r2"
    )


def with_closest_shape_of_flat_curves(summary: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    """Return the summary plus the closest shape, its fit and prediction, on curve sets named flat only.

    The closest shape has the highest R² on the fitted touches. A shape with no fit (it did
    not converge) takes no part. An exact tie goes to the simplest, the fit table's order.
    The columns stay in memory: curve_summary.csv does not hold them.
    """
    raise_unless_fits_match_summary(summary, fits)
    with_fit = fits[fits["fitted_r2"].notna()]
    closest = with_fit.loc[with_fit.groupby(CURVE_SET_KEY, sort=False)["fitted_r2"].idxmax()]
    closest = closest[[*CURVE_SET_KEY, "shape", "fitted_r2", "held_out_r2_mean"]].rename(
        columns={
            "shape": "closest_shape",
            "fitted_r2": "closest_shape_fitted_r2",
            "held_out_r2_mean": "closest_shape_held_out_r2",
        }
    )
    table = summary.merge(closest, on=CURVE_SET_KEY, how="left", validate="one_to_one")

    is_flat = table["best_shape_is_flat"]
    no_other_shape = table[is_flat & (table["closest_shape"].isna() | (table["closest_shape"] == _FLAT_SHAPE))]
    if not no_other_shape.empty:
        raise ValueError(
            f"{len(no_other_shape)} curve sets named flat have no other shape with a higher fit, "
            f"first: {no_other_shape.iloc[0][CURVE_SET_KEY].tolist()}"
        )
    table["closest_shape"] = table["closest_shape"].where(is_flat)
    table["closest_shape_fitted_r2"] = table["closest_shape_fitted_r2"].where(is_flat)
    table["closest_shape_held_out_r2"] = table["closest_shape_held_out_r2"].where(is_flat)
    return table


def render_sentences_markdown(
    summary: pd.DataFrame, tally: pd.DataFrame, bands: StrengthBands, settings: SentenceSettings
) -> str:
    """Return sentences.md: one sentence per curve set, then one per tally row.

    ``summary`` must come from ``with_closest_shape_of_flat_curves``.
    """
    lines = [_SENTENCES_INTRODUCTION, CURVE_SET_SECTION_TITLE, ""]
    for _, row in summary.iterrows():
        lines.append(f"- {sentence_for_curve_set(row.to_dict(), settings)}")
    lines.extend(["", TALLY_SECTION_TITLE, ""])
    for _, row in tally.iterrows():
        lines.append(f"- {sentence_for_tally_row(row.to_dict(), bands, settings)}")
    return "\n".join(lines) + "\n"


def write_tally_and_sentences(output_dir: Path, bands: StrengthBands, settings: SentenceSettings) -> list[Path]:
    """Read the summary and fit tables from the folder and write tally.csv and sentences.md beside them."""
    output_dir = Path(output_dir)
    summary = read_curve_summary(output_dir / CURVE_SUMMARY_FILENAME)
    fits = pd.read_parquet(output_dir / CURVE_FITS_FILENAME)
    sentence_table = with_closest_shape_of_flat_curves(summary, fits)
    tally = build_tally(summary, bands, settings)
    tally_path = output_dir / TALLY_FILENAME
    tally.to_csv(tally_path, index=False, encoding="utf-8", lineterminator="\n")
    sentences_path = output_dir / SENTENCES_FILENAME
    with open(sentences_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_sentences_markdown(sentence_table, tally, bands, settings))
    return [tally_path, sentences_path]


def read_curve_summary(path: Path) -> pd.DataFrame:
    """Read curve_summary.csv, keeping text columns as text, blank included."""
    return pd.read_csv(
        path,
        encoding="utf-8",
        keep_default_na=True,
        dtype={"reason": str, "tied_shapes": str, "words": str},
    ).assign(reason=lambda table: table["reason"].fillna(""))
