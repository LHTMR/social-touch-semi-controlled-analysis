"""Tables, denominators and shared vocabulary of the gallery prototypes.

Figures read tables only. Curves are drawn from the reported parameters through the shape
functions, with no fitting here. Loading asserts every denominator a figure relies on and
that the reported parameters reproduce the tables, so a figure cannot draw from a table
that disagrees with itself.

Results stay per neuron × contact type. A count across them is a tally.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.text import Text

from analysis.touch_response_curves.curve_config import CurvesConfig, parse_curves_config
from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    RUN_META_FILENAME,
    TALLY_FILENAME,
)
from analysis.touch_response_curves.curve_shapes import CURVE_SHAPES
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    ORDERED_LEVEL_FILLS,
    ORDERED_LEVEL_INKS,
    new_canvas,
    save_figure,
)
from analysis.touch_response_curves.run_curves import build_curve_set_tasks
from analysis.touch_response_curves.tally import _format_number, read_curve_summary
from analysis.touch_response_curves.touch_table import load_touch_table

N_NEURONS = 11
N_CONTACT_TYPES = 2
N_OUTCOMES = 7
N_DIMENSIONS = 3
N_SHAPES = 6
N_CURVE_SETS = N_NEURONS * N_CONTACT_TYPES * N_OUTCOMES * N_DIMENSIONS
N_TALLY_ROWS = N_OUTCOMES * N_CONTACT_TYPES * N_DIMENSIONS
N_NEURON_CONTACTS_PER_TALLY_ROW = N_NEURONS

# Word families group the behaviour words of curve_description.py by direction.
WORD_FAMILY_RISES = "rises"
WORD_FAMILY_FALLS = "falls"
WORD_FAMILY_PEAK = "peak"
WORD_FAMILY_VALLEY = "valley"
WORD_FAMILY_FLAT = "flat"
WORD_FAMILY_NO_CHANGE = "no change in range"
WORD_FAMILIES = (
    WORD_FAMILY_RISES,
    WORD_FAMILY_FALLS,
    WORD_FAMILY_PEAK,
    WORD_FAMILY_VALLEY,
    WORD_FAMILY_FLAT,
    WORD_FAMILY_NO_CHANGE,
)
WORD_FAMILY_COLORS: Mapping[str, str] = {
    WORD_FAMILY_RISES: CATEGORICAL_COLORS[0],
    WORD_FAMILY_FALLS: CATEGORICAL_COLORS[2],
    WORD_FAMILY_PEAK: CATEGORICAL_COLORS[4],
    WORD_FAMILY_VALLEY: CATEGORICAL_COLORS[3],
    WORD_FAMILY_FLAT: NEUTRAL_MID,
    WORD_FAMILY_NO_CHANGE: NEUTRAL_LIGHT,
}

# Named curves that are flat print 0.0%. They get their own level, so "flat" and "a shape
# word at low strength" stay two different things on every figure that draws levels.
LEVEL_FLAT = "flat"
UNDER_10_HATCH = "////"
FLAT_FILL = "#FFFFFF"
FLAT_EDGE = NEUTRAL_MID

STRENGTH_AXIS_LABEL = "predicts, on unseen touches (%)"

_CURVE_TOLERANCE = 1e-6


class DenominatorError(ValueError):
    """A table does not hold the counts every figure's denominator relies on."""


@dataclass(frozen=True)
class CurveSetView:
    """One curve set as a figure needs it: its summary row, named fit and touches."""

    summary: pd.Series
    named_fit: pd.Series
    all_fits: pd.DataFrame
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True, eq=False)
class GalleryTables:
    """The stage's tables, checked, plus the display order and labels of the run's config."""

    config: CurvesConfig
    summary: pd.DataFrame
    fits: pd.DataFrame
    tally: pd.DataFrame
    touches: Mapping[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]]
    neurons: tuple[str, ...]
    contact_types: tuple[str, ...]
    outcomes: tuple[str, ...]
    dimensions: tuple[str, ...]
    shapes: tuple[str, ...]

    @property
    def levels(self) -> tuple[str, ...]:
        """Strength levels in order: flat, then the configured bands."""
        return (LEVEL_FLAT, *self.config.bands.labels)

    def outcome_label(self, outcome: str) -> str:
        return self.config.sentences.outcome_labels[outcome]

    def dimension_label(self, dimension: str) -> str:
        return self.config.sentences.dimension_labels[dimension]

    def dimension_unit(self, dimension: str) -> str:
        return self.config.sentences.dimension_units[dimension]

    def dimension_axis_label(self, dimension: str) -> str:
        return f"{self.dimension_label(dimension)} ({self.dimension_unit(dimension)})"

    def view(self, neuron: str, contact_type: str, outcome: str, dimension: str) -> CurveSetView:
        """Return one curve set. A key outside the tables raises."""
        summary = _one_row_of(self.summary, neuron, contact_type, outcome, dimension)
        fits = self.fits[
            (self.fits["neuron_id"] == neuron)
            & (self.fits["contact_type"] == contact_type)
            & (self.fits["outcome"] == outcome)
            & (self.fits["dimension"] == dimension)
        ]
        named = fits[fits["is_named_shape"]]
        if len(named) != 1:
            raise DenominatorError(f"{neuron} {contact_type} {outcome} {dimension}: {len(named)} named shapes")
        x, y = self.touches[(neuron, contact_type, outcome, dimension)]
        return CurveSetView(summary, named.iloc[0], fits, x, y)

    def strength_percent(self, row: Mapping) -> float:
        return 100.0 * float(row["best_shape_held_out_r2"])

    def strength_text(self, row: Mapping) -> str:
        """Return the strength as the sentences print it, with its percent sign."""
        return _format_number(self.strength_percent(row), self.config.sentences.strength_decimals) + "%"

    def x_text(self, dimension: str, value: float) -> str:
        return _format_number(value, self.config.sentences.range_decimals[dimension])

    def level_of(self, row: Mapping) -> str:
        """Return a curve set's strength level: flat, or the band of its strength."""
        if row["best_shape_is_flat"]:
            return LEVEL_FLAT
        index = int(self.config.bands.index_of(np.array([row["best_shape_held_out_r2"]]))[0])
        return self.config.bands.labels[index]

    def level_fill(self, level: str) -> str:
        if level == LEVEL_FLAT:
            return FLAT_FILL
        return ORDERED_LEVEL_FILLS[self.config.bands.labels.index(level)]

    def level_ink(self, level: str) -> str:
        if level == LEVEL_FLAT:
            return ORDERED_LEVEL_INKS[0]
        return ORDERED_LEVEL_INKS[self.config.bands.labels.index(level)]

    def level_hatch(self, level: str) -> str | None:
        """The band under 10% carries a hatch, so it differs from every other band in greyscale too."""
        return UNDER_10_HATCH if level == self.config.bands.labels[0] else None

    def level_edge(self, level: str) -> str:
        return FLAT_EDGE if level in (LEVEL_FLAT, self.config.bands.labels[0]) else self.level_fill(level)

    def phrase(self, row: Mapping) -> str:
        """Return the sentence's behaviour phrase with the outcome, as printed in sentences.md."""
        settings = self.config.sentences
        behaviour = settings.behaviour_phrases[row["words"]].format(dimension=self.dimension_label(row["dimension"]))
        return f"{self.outcome_label(row['outcome'])} {behaviour}"

    def gap_text(self, row: Mapping) -> str:
        """Return the coverage gap in words, or say there is none. An unknown status raises."""
        if row["gap_status"] == "no_gap":
            return "no sparse stretch of touches"
        if row["gap_status"] != "gap_found":
            raise DenominatorError(f"Unknown gap status {row['gap_status']!r}")
        lower = self.x_text(row["dimension"], row["gap_lower_x"])
        upper = self.x_text(row["dimension"], row["gap_upper_x"])
        unit = self.dimension_unit(row["dimension"])
        return f"few touches {lower}–{upper} {unit}: {int(row['gap_n_touches'])} of {int(row['n_touches'])}"


def _one_row_of(table: pd.DataFrame, neuron: str, contact_type: str, outcome: str, dimension: str) -> pd.Series:
    rows = table[
        (table["neuron_id"] == neuron)
        & (table["contact_type"] == contact_type)
        & (table["outcome"] == outcome)
        & (table["dimension"] == dimension)
    ]
    if len(rows) != 1:
        raise DenominatorError(f"{neuron} {contact_type} {outcome} {dimension}: {len(rows)} rows, expected 1")
    return rows.iloc[0]


def word_family_of(words: str) -> str:
    """Return the direction family of a behaviour word. An unknown word raises."""
    if words == "flat":
        return WORD_FAMILY_FLAT
    if words == "peak":
        return WORD_FAMILY_PEAK
    if words == "valley":
        return WORD_FAMILY_VALLEY
    if words == "no change between the percentile limits":
        return WORD_FAMILY_NO_CHANGE
    if words.startswith("rises"):
        return WORD_FAMILY_RISES
    if words.startswith("falls"):
        return WORD_FAMILY_FALLS
    raise DenominatorError(f"Unknown behaviour word {words!r}")


def curve_values(fit_row: Mapping, x: np.ndarray) -> np.ndarray:
    """Return a reported curve at x, from its raw-unit parameters. A missing value raises."""
    shape = next((item for item in CURVE_SHAPES if item.name == fit_row["shape"]), None)
    if shape is None:
        raise DenominatorError(f"Unknown shape {fit_row['shape']!r}")
    parameters = [float(fit_row[f"parameter_{name}"]) for name in shape.parameter_names]
    if not np.all(np.isfinite(parameters)):
        raise DenominatorError(f"Shape {shape.name} has non-finite parameters {parameters}")
    with np.errstate(over="ignore", invalid="ignore"):
        return shape.raw_function(np.asarray(x, dtype=float), *parameters)


def _raise_unless(condition: bool, message: str) -> None:
    if not condition:
        raise DenominatorError(message)


def assert_summary_denominators(summary: pd.DataFrame, fits: pd.DataFrame) -> None:
    """Raise unless the summary and fits hold every curve set exactly once."""
    keys = ["neuron_id", "contact_type", "outcome", "dimension"]
    _raise_unless(len(summary) == N_CURVE_SETS, f"curve_summary has {len(summary)} rows, expected {N_CURVE_SETS}")
    _raise_unless(not summary.duplicated(keys).any(), "curve_summary repeats a curve set")
    per_contact = summary.groupby(["contact_type", "outcome", "dimension"])["neuron_id"].nunique()
    _raise_unless(
        len(per_contact) == N_TALLY_ROWS and (per_contact == N_NEURONS).all(),
        f"Expected {N_NEURONS} neuron × contact types per outcome × contact type × dimension, got {per_contact.to_dict()}",
    )
    expected_rows = N_CURVE_SETS * N_SHAPES
    _raise_unless(len(fits) == expected_rows, f"curve_fits has {len(fits)} rows, expected {expected_rows}")
    _raise_unless(
        int(fits["is_named_shape"].sum()) == N_CURVE_SETS,
        f"curve_fits names {int(fits['is_named_shape'].sum())} shapes, expected {N_CURVE_SETS}",
    )


def assert_tally_denominators(tally: pd.DataFrame, summary: pd.DataFrame, band_columns: tuple[str, ...]) -> None:
    """Raise unless the tally holds 11 neuron × contact types per row and agrees with the summary."""
    _raise_unless(len(tally) == N_TALLY_ROWS, f"tally has {len(tally)} rows, expected {N_TALLY_ROWS}")
    _raise_unless(
        (tally["n_curve_sets"] == N_NEURON_CONTACTS_PER_TALLY_ROW).all(),
        f"A tally row does not hold {N_NEURON_CONTACTS_PER_TALLY_ROW} neuron × contact types",
    )
    _raise_unless(
        int(tally["n_curve_sets"].sum()) == N_CURVE_SETS,
        f"tally counts {int(tally['n_curve_sets'].sum())} curve sets, expected {N_CURVE_SETS}",
    )
    band_total = tally[[f"band_{column}" for column in band_columns]].sum(axis=1)
    _raise_unless((band_total == tally["n_scored"]).all(), "Tally band counts do not sum to the scored curve sets")
    wins_total = tally[[f"wins_band_{column}" for column in band_columns]].sum(axis=1)
    _raise_unless(
        (wins_total == tally["n_highest_among_non_flat"]).all(),
        "Tally band counts of the highest curves do not sum to the highest count",
    )
    # Per outcome × contact type, one dimension is highest in each neuron × contact type,
    # unless all three of its dimensions are flat.
    per_row = tally.groupby(["outcome", "contact_type"]).agg(
        highest=("n_highest_among_non_flat", "sum"), all_flat=("n_all_three_flat", "first")
    )
    _raise_unless(
        ((per_row["highest"] + per_row["all_flat"]) == N_NEURON_CONTACTS_PER_TALLY_ROW).all(),
        f"Highest counts plus all-three-flat do not reach {N_NEURON_CONTACTS_PER_TALLY_ROW}: {per_row.to_dict()}",
    )
    # Flat curves score 0, so they all sit in the band under 10%.
    _raise_unless(
        (tally["band_" + band_columns[0]] >= tally["n_named_flat"]).all(),
        "A row has more flat curves than curves under the lowest band edge",
    )
    named_flat = int(summary["best_shape_is_flat"].sum())
    _raise_unless(
        int(tally["n_named_flat"].sum()) == named_flat,
        f"tally counts {int(tally['n_named_flat'].sum())} flat curve sets, summary {named_flat}",
    )


def assert_touches_and_curves_match_tables(
    summary: pd.DataFrame,
    fits: pd.DataFrame,
    touches: Mapping[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]],
) -> None:
    """Raise unless each curve set's touches and reported curve reproduce the summary.

    Three reads of the same result must agree: the count of touches, the R² on fitted
    touches, and the curve's total change between the percentile limits. No fit runs here.
    """
    named = fits[fits["is_named_shape"]].set_index(["neuron_id", "contact_type", "outcome", "dimension"])
    for _, row in summary.iterrows():
        key = (row["neuron_id"], row["contact_type"], row["outcome"], row["dimension"])
        x, y = touches[key]
        _raise_unless(x.size == row["n_touches"], f"{key}: {x.size} touches, summary says {row['n_touches']}")
        fit_row = named.loc[key]
        predicted = curve_values(fit_row, x)
        total_sum_of_squares = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - predicted) ** 2)) / total_sum_of_squares
        _raise_unless(
            abs(r2 - row["best_shape_fitted_r2"]) < _CURVE_TOLERANCE,
            f"{key}: drawn curve gives R² {r2}, summary says {row['best_shape_fitted_r2']}",
        )
        if not row["best_shape_is_flat"]:
            grid = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], 201)
            change = float(np.ptp(curve_values(fit_row, grid)))
            _raise_unless(
                abs(change - row["curve_total_change"]) < _CURVE_TOLERANCE * max(1.0, row["curve_total_change"]),
                f"{key}: drawn curve changes by {change}, summary says {row['curve_total_change']}",
            )



def load_gallery_tables(tables_dir: Path) -> GalleryTables:
    """Read and check the stage's tables. Any mismatch raises; nothing is repaired."""
    tables_dir = Path(tables_dir)
    with open(tables_dir / RUN_META_FILENAME, encoding="utf-8") as handle:
        meta = json.load(handle)
    config = parse_curves_config(meta["config"])
    _raise_unless(
        meta["input_sha256"] == config.expectation.sha256,
        f"run_meta hash {meta['input_sha256']} differs from its config {config.expectation.sha256}",
    )
    summary = read_curve_summary(tables_dir / CURVE_SUMMARY_FILENAME)
    fits = pd.read_parquet(tables_dir / CURVE_FITS_FILENAME)
    tally = pd.read_csv(tables_dir / TALLY_FILENAME, encoding="utf-8")
    assert_summary_denominators(summary, fits)
    assert_tally_denominators(tally, summary, config.bands.columns)

    table = load_touch_table(config.touch_table_path, config.expectation)
    touches = {
        (task.neuron_id, task.contact_type, task.outcome, task.dimension): (task.x, task.y)
        for task in build_curve_set_tasks(table, config.columns)
    }
    assert_touches_and_curves_match_tables(summary, fits, touches)
    return GalleryTables(
        config=config,
        summary=summary,
        fits=fits,
        tally=tally,
        touches=touches,
        neurons=tuple(sorted(summary["neuron_id"].unique())),
        contact_types=config.columns.contact_types,
        outcomes=tuple(item.key for item in config.columns.outcomes),
        dimensions=tuple(item.key for item in config.columns.dimensions),
        shapes=config.fit_settings.shape_names,
    )


def level_legend_handles(tables: GalleryTables) -> list[Patch]:
    """Return legend patches of the strength levels, in order, flat first."""
    return [
        Patch(
            facecolor=tables.level_fill(level),
            edgecolor=tables.level_edge(level),
            hatch=tables.level_hatch(level),
            linewidth=0.5,
            label=level,
        )
        for level in tables.levels
    ]


def raise_on_forbidden_terms(text: str, forbidden_terms: tuple[str, ...], where: str) -> None:
    """Raise if a forbidden term appears as a whole word in text a reader will see."""
    for term in forbidden_terms:
        if re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
            raise ValueError(f"Forbidden term {term!r} in {where}: {text!r}")


@dataclass(frozen=True, eq=False)
class Prototype:
    """One candidate figure and what proposals.md and index.html say about it."""

    id: str
    stem: str
    height_pt: float
    caption: str
    encoding: str
    keeps: str
    loses: str
    sparse_levels: str
    greyscale: str
    precedent: str
    draw: Callable[[Figure, GalleryTables], None]

    @property
    def file_name(self) -> str:
        return f"{self.id}_{self.stem}.png"


@dataclass(frozen=True, eq=False)
class RankedChoice:
    """A prototype's place in the advice, with its reason in plain words."""

    prototype_id: str
    reason: str


@dataclass(frozen=True, eq=False)
class Gallery:
    """One result's gallery: the claim, the prototypes and the ranked advice."""

    result_key: str
    folder_name: str
    title: str
    claim_check: str
    key_messages: Callable[[GalleryTables], list[str]]
    prototypes: tuple[Prototype, ...]
    ranking: tuple[RankedChoice, ...]
    cross_cutting_notes: tuple[str, ...]


def draw_prototype(prototype: Prototype, tables: GalleryTables, width_pt: float, stem_dir: Path, allow_overwrite: bool) -> Path:
    """Draw one prototype on its fixed canvas and write its PNG. A forbidden word raises."""
    figure = new_canvas(width_pt, prototype.height_pt)
    prototype.draw(figure, tables)
    for text in figure.findobj(Text):
        if text.get_visible():
            raise_on_forbidden_terms(text.get_text(), tables.config.sentences.forbidden_terms, prototype.id)
    paths = save_figure(
        figure,
        Path(stem_dir) / f"{prototype.id}_{prototype.stem}",
        width_pt,
        prototype.height_pt,
        ("png",),
        allow_overwrite,
    )
    return paths[0]
