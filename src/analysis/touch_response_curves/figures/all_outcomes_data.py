"""Tables and vocabulary of the figures that show all 13 outcomes at once.

The 7 firing outcomes have one point per touch and the 6 map outcomes one point per group. The map
tables hold 3 more, which ``EXCLUDED_MAP_OUTCOMES`` leaves out of every figure and page. Both
reach the figures as ``CurveRecord``, which holds the two printed scores: fit to its own points and
prediction on unseen points. Map outcomes have two prediction scores, and both are printed. Which one
sets colours and bands is the ``MapScore`` passed to ``load_all_outcomes``, so every figure comes in
one version per score.

Figures read tables only and fit nothing. Loading raises unless every drawn curve reproduces its
stored fit on the points it will be drawn over, and unless each map score recomputes from the
per-group table. Words come from the run's own settings and from ``closest_curve_clause``, so they
move with the sentences. Numbers come from the columns, never from a sentence file.

Results stay per neuron × contact type. A count across them is a tally.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text

from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    RUN_META_FILENAME,
)
from analysis.touch_response_curves.figures.common import curve_values
from analysis.touch_response_curves.group_output_names import HELD_OUT_PER_GROUP_FILENAME
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    NEUTRAL_INK,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    ORDERED_LEVEL_FILLS,
    ORDERED_LEVEL_INKS,
    POINTS_PER_INCH,
    RASTER_DPI,
    save_figure,
)
from analysis.touch_response_curves.group_sentences import flat_scores_clause
from analysis.touch_response_curves.tally import closest_curve_clause, format_prediction, format_score, read_curve_summary
from analysis.touch_response_curves.touch_table import sha256_of_file

PART_FIRING = "firing"
PART_MAP = "map"
POINT_WORD = {PART_FIRING: "touches", PART_MAP: "groups"}
ONE_POINT_WORD = {PART_FIRING: "touch", PART_MAP: "group"}



@dataclass(frozen=True)
class MapScore:
    """One way to score a map curve on hidden groups: where it is stored and what it compares with."""

    key: str
    summary_column: str
    fits_column: str
    closest_column: str
    words: str


MAP_SCORE_TRAINING_AVERAGE = MapScore(
    "training_average",
    "best_shape_prediction_training_average",
    "prediction_training_average",
    "closest_shape_prediction_training_average",
    "against the training average",
)
MAP_SCORE_OVERALL_AVERAGE = MapScore(
    "overall_average",
    "best_shape_prediction_overall_average",
    "prediction_overall_average",
    "closest_shape_prediction_overall_average",
    "against the overall average",
)
# One version of the figures per score. The researcher's decision of 2026-11-02: map outcomes show both.
MAP_SCORES: Mapping[str, MapScore] = {score.key: score for score in (MAP_SCORE_TRAINING_AVERAGE, MAP_SCORE_OVERALL_AVERAGE)}

from analysis.touch_response_curves.figures.figure_run_settings import SETTINGS  # noqa: E402

COVERAGE_OUTCOME = "coverage_mm2"
COVERAGE_MARK = "describes the touches"

# The researcher's decision of 2026-11-03: the figures ignore these. The result tables keep them, untouched.
EXCLUDED_MAP_OUTCOMES = ("foot_area_ratio_cm", "foot_dice_cm", "peak_dist_cm_mm")

N_FIRING_OUTCOMES = 7
N_TABLE_MAP_OUTCOMES = SETTINGS.n_table_map_outcomes
N_MAP_OUTCOMES = N_TABLE_MAP_OUTCOMES - (len(EXCLUDED_MAP_OUTCOMES) if SETTINGS.tables_hold_excluded_outcomes else 0)
N_OUTCOMES = N_FIRING_OUTCOMES + N_MAP_OUTCOMES
N_NEURON_CONTACT_TYPES = 22
N_DIMENSIONS = 3
N_FIRING_SETS = N_NEURON_CONTACT_TYPES * N_FIRING_OUTCOMES * N_DIMENSIONS
N_TABLE_MAP_SETS = N_NEURON_CONTACT_TYPES * N_TABLE_MAP_OUTCOMES * N_DIMENSIONS
N_MAP_SETS = N_NEURON_CONTACT_TYPES * N_MAP_OUTCOMES * N_DIMENSIONS
N_NOT_COMPUTABLE = SETTINGS.n_not_computable  # Current build: ST13-02's two mid-band firing outcomes, 3 dimensions, 2 contact types.

LEVEL_NOT_COMPUTABLE = "not computable"
LEVEL_FLAT = "flat"
LEVEL_BELOW_ZERO = "below 0"
# The configured "under 10%" holds no value below 0 here, because below 0 is a level of its own.
_LOWEST_BAND_CONFIG_LABEL = "under 10%"
LOWEST_BAND_LABEL = "0–10%"

BELOW_ZERO_FILL = CATEGORICAL_COLORS[0]
BELOW_ZERO_HATCH = "//////"
BELOW_ZERO_HATCH_COLOR = "#FFFFFF"
FLAT_FILL = "#FFFFFF"
NOT_COMPUTABLE_FILL = NEUTRAL_PALE

# The y-axis label of each outcome. A key missing here raises when the label is read.
OUTCOME_Y_LABELS: Mapping[str, str] = {
    "mean_core_firing": "Hz",
    "max_core_firing": "Hz",
    "mean_mid_band_firing": "Hz",
    "max_mid_band_firing": "Hz",
    "mean_outer_band_firing": "Hz",
    "max_outer_band_firing": "Hz",
    "max_raw_iff": "Hz",
    "area_core_mm2": "mm²",
    "area_mid_mm2": "mm²",
    "area_foot_mm2": "mm²",
    "foot_dice": "Dice",
    "peak_dist_mm": "mm",
    "coverage_mm2": "mm²",
}

_CURVE_TOLERANCE = 1e-6
_SCORE_TOLERANCE = 1e-9
_FLAT_SHAPE = "flat"
_FORBIDDEN_ON_ANY_FIGURE = ("leak", "leaks", "leakage", "cell", "cells")
_OVERLAP_MARGIN_PX = 1.0

CurveKey = tuple[str, str, str, str]


class AllOutcomesError(ValueError):
    """A table does not hold what a figure of all 13 outcomes relies on."""


def _raise_unless(condition: bool, message: str) -> None:
    if not condition:
        raise AllOutcomesError(message)


@dataclass(frozen=True, eq=False)
class CurveRecord:
    """One curve set as a figure needs it, on either kind of point."""

    part: str
    neuron: str
    contact_type: str
    outcome: str
    dimension: str
    is_computable: bool
    is_flat: bool
    n_points: int
    reason: str
    words: str | None
    fit: float | None
    prediction: float | None
    closest_shape: str | None
    closest_fit: float | None
    closest_prediction: float | None
    x_lower: float | None
    x_upper: float | None
    gap_status: str | None
    gap_lower: float | None
    gap_upper: float | None
    gap_n_points: int | None
    named_fit: Mapping | None
    summary_row: Mapping | None
    x: np.ndarray
    y: np.ndarray

    @property
    def key(self) -> CurveKey:
        return (self.neuron, self.contact_type, self.outcome, self.dimension)

    @property
    def point_word(self) -> str:
        return POINT_WORD[self.part]


@dataclass(frozen=True, eq=False)
class AllOutcomes:
    """All 858 curve sets the figures show, plus the display order and labels of the two runs."""

    records: Mapping[CurveKey, CurveRecord]
    map_score: MapScore
    neurons: tuple[str, ...]
    contact_types: tuple[str, ...]
    firing_outcomes: tuple[str, ...]
    map_outcomes: tuple[str, ...]
    dimensions: tuple[str, ...]
    outcome_labels: Mapping[str, str]
    dimension_labels: Mapping[str, str]
    dimension_units: Mapping[str, str]
    range_decimals: Mapping[str, int]
    strength_decimals: int
    behaviour_phrases: Mapping[str, str]
    band_edges: tuple[float, ...]
    band_labels: tuple[str, ...]

    @property
    def neuron_contact_types(self) -> tuple[tuple[str, str], ...]:
        return tuple((neuron, contact) for neuron in self.neurons for contact in self.contact_types)

    @property
    def levels(self) -> tuple[str, ...]:
        """All levels in order, from no result to the strongest band."""
        return (LEVEL_NOT_COMPUTABLE, LEVEL_FLAT, LEVEL_BELOW_ZERO, *self.band_labels)

    def of(self, neuron: str, contact_type: str, outcome: str, dimension: str) -> CurveRecord:
        return self.records[(neuron, contact_type, outcome, dimension)]

    def level_of(self, record: CurveRecord) -> str:
        """Return the level. Named flat stays flat whatever its score; the score is still printed."""
        if not record.is_computable:
            return LEVEL_NOT_COMPUTABLE
        if record.is_flat:
            return LEVEL_FLAT
        if record.prediction < 0:
            return LEVEL_BELOW_ZERO
        return self.band_labels[int(np.searchsorted(self.band_edges, record.prediction, side="right"))]

    def level_fill(self, level: str) -> str:
        if level == LEVEL_NOT_COMPUTABLE:
            return NOT_COMPUTABLE_FILL
        if level == LEVEL_FLAT:
            return FLAT_FILL
        if level == LEVEL_BELOW_ZERO:
            return BELOW_ZERO_FILL
        return ORDERED_LEVEL_FILLS[self.band_labels.index(level)]

    def level_ink(self, level: str) -> str:
        if level in (LEVEL_NOT_COMPUTABLE, LEVEL_FLAT, LEVEL_BELOW_ZERO):
            return NEUTRAL_INK
        return ORDERED_LEVEL_INKS[self.band_labels.index(level)]

    def level_edge(self, level: str) -> str:
        if level in (LEVEL_NOT_COMPUTABLE, LEVEL_FLAT, self.band_labels[0]):
            return NEUTRAL_MID
        if level == LEVEL_BELOW_ZERO:
            return BELOW_ZERO_HATCH_COLOR
        return self.level_fill(level)

    def level_hatch(self, level: str) -> str | None:
        """Below 0 carries a hatch, so it stays apart from the 10–25% fill in greyscale too."""
        return BELOW_ZERO_HATCH if level == LEVEL_BELOW_ZERO else None

    def outcome_label(self, outcome: str) -> str:
        return self.outcome_labels[outcome]

    def outcome_label_without_mark(self, outcome: str) -> str:
        return self.outcome_labels[outcome].replace(f" ({COVERAGE_MARK})", "")

    def dimension_axis_label(self, dimension: str) -> str:
        return f"{self.dimension_labels[dimension]} ({self.dimension_units[dimension]})"

    def percent(self, value: float) -> str:
        return format_score(100.0 * value, self.strength_decimals) + "%"

    def phrase(self, record: CurveRecord) -> str:
        return self.behaviour_phrases[record.words].format(dimension=self.dimension_labels[record.dimension])

    def predicts(self, value: float) -> str:
        """Return a prediction as the sentences print it, with "below −100%" under that."""
        return format_prediction(value, self.strength_decimals) + "%"

    @property
    def score_statement(self) -> str:
        return (
            f"Colours and bands of map outcomes use the prediction {self.map_score.words}. "
            "Firing outcomes have one prediction score, which sets theirs."
        )

    def below_zero_is_empty(self) -> bool:
        return not any(self.level_of(record) == LEVEL_BELOW_ZERO for record in self.records.values())

    def level_label(self, level: str) -> str:
        """Return a level's legend words, saying so when this score leaves the below-0 band empty."""
        if level == LEVEL_BELOW_ZERO and self.below_zero_is_empty():
            return f"{level} (none on this score)"
        return level

    def flat_clause(self, record: CurveRecord) -> str:
        """Return the flat wording of the sentences, from the same functions."""
        if record.part == PART_MAP:
            return flat_scores_clause(record.summary_row, self.strength_decimals)
        return closest_curve_clause(
            {
                "best_shape_held_out_r2": record.prediction,
                "closest_shape": record.closest_shape,
                "closest_shape_fitted_r2": record.closest_fit,
                "closest_shape_held_out_r2": record.closest_prediction,
            },
            self.strength_decimals,
        )

    def score_lines(self, record: CurveRecord, wrap_characters: int) -> list[str]:
        """Return the words and both scores of a computable curve set, one string per line."""
        if not record.is_computable:
            raise AllOutcomesError(f"{record.key} has no scores to print")
        if record.is_flat:
            return [self.phrase(record), *textwrap.wrap(self.flat_clause(record), wrap_characters)]
        fit_line = f"fits {self.percent(record.fit)} of its own {record.point_word}"
        if record.part == PART_MAP:
            training = self.predicts(record.summary_row[MAP_SCORE_TRAINING_AVERAGE.summary_column])
            overall = self.predicts(record.summary_row[MAP_SCORE_OVERALL_AVERAGE.summary_column])
            prediction = f"predicts {training} against the training average and {overall} against the overall average"
            return [self.phrase(record), fit_line, *textwrap.wrap(prediction, wrap_characters)]
        return [self.phrase(record), fit_line, f"predicts {self.predicts(record.prediction)} on unseen {record.point_word}"]

    def n_line(self, record: CurveRecord) -> str:
        return f"n = {record.n_points} {record.point_word}"

    def gap_line(self, record: CurveRecord) -> str:
        """Return the sparse stretch in words, or say there is none. An unknown status raises."""
        if record.gap_status == "no_gap":
            return f"no sparse stretch of {record.point_word}"
        _raise_unless(record.gap_status == "gap_found", f"{record.key}: unknown gap status {record.gap_status!r}")
        decimals = self.range_decimals[record.dimension]
        lower = format_score(record.gap_lower, decimals)
        upper = format_score(record.gap_upper, decimals)
        unit = self.dimension_units[record.dimension]
        return f"few {record.point_word} {lower}–{upper} {unit}: {record.gap_n_points} of {record.n_points}"

    def x_limits(self, record: CurveRecord) -> tuple[float, float]:
        span = record.x.max() - record.x.min()
        return max(0.0, record.x.min() - 0.03 * span), record.x.max() + 0.03 * span

    def y_limits(self, record: CurveRecord) -> tuple[float, float]:
        """Return limits holding every point and the whole curve, so no part of it is cut off."""
        grid = np.linspace(record.x.min(), record.x.max(), 400)
        curve = curve_values(record.named_fit, grid)
        low = min(0.0, float(np.min(curve)))
        high = max(1.05 * float(record.y.max()), float(np.max(curve)))
        _raise_unless(high > low, f"{record.key}: no vertical range to draw")
        return low, high

    def normalised_curve(self, record: CurveRecord, n_points: int = 30) -> tuple[np.ndarray, np.ndarray]:
        """Return the named curve between the percentile limits, scaled to 0–1 on both axes."""
        grid = np.linspace(record.x_lower, record.x_upper, n_points)
        values = curve_values(record.named_fit, grid)
        span = np.ptp(values)
        scaled = (values - values.min()) / span if span > 0 else np.full(values.shape, 0.5)
        return np.linspace(0.0, 1.0, n_points), scaled

    def flat_map_scores(self) -> np.ndarray:
        return np.array(
            [r.prediction for r in self.records.values() if r.part == PART_MAP and r.is_flat], dtype=float
        )

    def count_no_change(self) -> int:
        return sum(1 for r in self.records.values() if r.is_computable and r.words.startswith("no change"))


def _optional_float(value) -> float | None:
    return float(value) if pd.notna(value) else None


def _optional_int(value) -> int | None:
    return int(value) if pd.notna(value) else None


def _read_meta(tables_dir: Path) -> dict:
    with open(tables_dir / RUN_META_FILENAME, encoding="utf-8") as handle:
        return json.load(handle)


def _raise_unless_curve_reproduces_fit(
    key: CurveKey, fit_row: Mapping, x: np.ndarray, y: np.ndarray, summary_row: Mapping, grid_points: int
) -> None:
    """The drawn curve must give the stored R² on these points and the stored change on its range."""
    predicted = curve_values(fit_row, x)
    total = float(np.sum((y - y.mean()) ** 2))
    _raise_unless(total > 0, f"{key}: outcome has no spread")
    r2 = 1.0 - float(np.sum((y - predicted) ** 2)) / total
    _raise_unless(
        abs(r2 - summary_row["best_shape_fitted_r2"]) < _CURVE_TOLERANCE,
        f"{key}: drawn curve gives R² {r2}, table says {summary_row['best_shape_fitted_r2']}",
    )
    if not summary_row["best_shape_is_flat"]:
        grid = np.linspace(summary_row["x_percentile_lower"], summary_row["x_percentile_upper"], grid_points)
        change = float(np.ptp(curve_values(fit_row, grid)))
        _raise_unless(
            abs(change - summary_row["curve_total_change"]) < _CURVE_TOLERANCE * max(1.0, summary_row["curve_total_change"]),
            f"{key}: drawn curve changes by {change}, table says {summary_row['curve_total_change']}",
        )


def _closest_firing_shape(fits_of_set: pd.DataFrame) -> tuple[str | None, float | None, float | None]:
    """Return the shape with the highest fit among the non-flat shapes that have a prediction."""
    others = fits_of_set[
        (fits_of_set["shape"] != _FLAT_SHAPE) & fits_of_set["fitted_r2"].notna() & fits_of_set["held_out_r2_mean"].notna()
    ]
    if others.empty:
        return None, None, None
    best = others.loc[others["fitted_r2"].idxmax()]
    return str(best["shape"]), float(best["fitted_r2"]), float(best["held_out_r2_mean"])


def _read_hash_checked_csv(path: str, sha256: str) -> pd.DataFrame:
    found = sha256_of_file(Path(path))
    _raise_unless(found == sha256, f"{path}: SHA-256 {found}, the run read {sha256}")
    return pd.read_csv(path)


def _firing_points(config: Mapping) -> dict[CurveKey, tuple[np.ndarray, np.ndarray]]:
    """Return each curve set's touches, read as the firing run reads them: both values present, x above 0."""
    source = config["input"]
    touches = _read_hash_checked_csv(source["touch_table_path"], source["touch_table_sha256"])
    points = {}
    for (neuron, contact_type), unit in touches.groupby([source["neuron_column"], source["contact_type_column"]], sort=False):
        for outcome in config["outcomes"]:
            for dimension in config["dimensions"]:
                x_values = unit[dimension["columns"][contact_type]]
                y_values = unit[outcome["column"]]
                valid = y_values.notna() & x_values.notna() & (x_values > 0)
                points[(neuron, contact_type, outcome["key"], dimension["key"])] = (
                    x_values[valid].to_numpy(dtype=float),
                    y_values[valid].to_numpy(dtype=float),
                )
    return points


def _firing_records(tables_dir: Path, config: Mapping) -> dict[CurveKey, CurveRecord]:
    summary = read_curve_summary(tables_dir / CURVE_SUMMARY_FILENAME)
    fits = pd.read_parquet(tables_dir / CURVE_FITS_FILENAME)
    _raise_unless(len(summary) == N_FIRING_SETS, f"Firing summary has {len(summary)} rows, expected {N_FIRING_SETS}")
    n_not_computable = int((~summary["is_scored"]).sum())
    _raise_unless(n_not_computable == N_NOT_COMPUTABLE, f"{n_not_computable} firing sets have no result")
    points = _firing_points(config)
    key_columns = ["neuron_id", "contact_type", "outcome", "dimension"]
    fits_by_key = {key: frame for key, frame in fits.groupby(key_columns, sort=False)}
    grid_points = config["behaviour_words"]["grid_points"]
    records = {}
    for row in summary.to_dict("records"):
        key = tuple(row[column] for column in key_columns)
        x, y = points[key]
        _raise_unless(x.size == row["n_touches"], f"{key}: {x.size} touches, table says {row['n_touches']}")
        if not row["is_scored"]:
            _raise_unless(x.size == 0, f"{key}: no result, yet {x.size} touches")
            records[key] = _not_computable_record(PART_FIRING, key, row["reason"], x, y)
            continue
        fits_of_set = fits_by_key[key]
        named = fits_of_set[fits_of_set["is_named_shape"]]
        _raise_unless(len(named) == 1, f"{key}: {len(named)} named shapes")
        named_row = named.iloc[0].to_dict()
        _raise_unless_curve_reproduces_fit(key, named_row, x, y, row, grid_points)
        closest = _closest_firing_shape(fits_of_set) if row["best_shape_is_flat"] else (None, None, None)
        records[key] = CurveRecord(
            part=PART_FIRING,
            neuron=key[0],
            contact_type=key[1],
            outcome=key[2],
            dimension=key[3],
            is_computable=True,
            is_flat=bool(row["best_shape_is_flat"]),
            n_points=int(row["n_touches"]),
            reason="",
            words=row["words"],
            fit=float(row["best_shape_fitted_r2"]),
            prediction=float(row["best_shape_held_out_r2"]),
            closest_shape=closest[0],
            closest_fit=closest[1],
            closest_prediction=closest[2],
            x_lower=float(row["x_percentile_lower"]),
            x_upper=float(row["x_percentile_upper"]),
            gap_status=row["gap_status"],
            gap_lower=_optional_float(row["gap_lower_x"]),
            gap_upper=_optional_float(row["gap_upper_x"]),
            gap_n_points=_optional_int(row["gap_n_touches"]),
            named_fit=named_row,
            summary_row=None,
            x=x,
            y=y,
        )
    return records


def _not_computable_record(part: str, key: CurveKey, reason: str, x: np.ndarray, y: np.ndarray) -> CurveRecord:
    return CurveRecord(
        part=part,
        neuron=key[0],
        contact_type=key[1],
        outcome=key[2],
        dimension=key[3],
        is_computable=False,
        is_flat=False,
        n_points=int(x.size),
        reason=reason,
        words=None,
        fit=None,
        prediction=None,
        closest_shape=None,
        closest_fit=None,
        closest_prediction=None,
        x_lower=None,
        x_upper=None,
        gap_status=None,
        gap_lower=None,
        gap_upper=None,
        gap_n_points=None,
        named_fit=None,
        summary_row=None,
        x=x,
        y=y,
    )


def _raise_unless_map_scores_recompute(tables_dir: Path, summary: pd.DataFrame, fits: pd.DataFrame) -> None:
    """Raise unless every shape's two stored scores recompute from the per-group table.

    Both scores share the squared errors and differ in what they divide by: the groups' total
    variation around their overall average, or the summed errors of the training mean.
    """
    key_columns = ["neuron_id", "contact_type", "outcome", "dimension"]
    held_out = pd.read_parquet(
        tables_dir / HELD_OUT_PER_GROUP_FILENAME,
        columns=[*key_columns, "shape", "y", "squared_error", "baseline_squared_error"],
    )
    n_checked = 0
    summary_by_key = {tuple(row[c] for c in key_columns): row for row in summary.to_dict("records")}
    fits_by_key = {key: frame for key, frame in fits.groupby(key_columns, sort=False)}
    for key, frame in held_out.groupby(key_columns, sort=False):
        row = summary_by_key[key]
        flat = frame[frame["shape"] == _FLAT_SHAPE]
        _raise_unless(len(flat) == row["n_groups"], f"{key}: {len(flat)} flat rows, {row['n_groups']} groups")
        y = flat["y"].to_numpy(dtype=float)
        total_variation = float(np.sum((y - y.mean()) ** 2))
        _raise_unless(total_variation > 0, f"{key}: outcome has no spread")
        fits_of_set = fits_by_key[key]
        for shape, of_shape in frame.groupby("shape", sort=False):
            if not (of_shape["squared_error"].notna().all() and np.isfinite(of_shape["squared_error"]).all()):
                continue
            errors = float(of_shape["squared_error"].sum())
            recomputed = {
                MAP_SCORE_OVERALL_AVERAGE: 1.0 - errors / total_variation,
                MAP_SCORE_TRAINING_AVERAGE: 1.0 - errors / float(of_shape["baseline_squared_error"].sum()),
            }
            for score, value in recomputed.items():
                stored = fits_of_set.loc[fits_of_set["shape"] == shape, score.fits_column].iloc[0]
                _raise_unless(
                    pd.isna(stored) or abs(value - stored) < _SCORE_TOLERANCE,
                    f"{key} {shape}: per-group table gives {value}, {score.fits_column} holds {stored}",
                )
                if shape == row["best_shape"]:
                    _raise_unless(
                        abs(value - row[score.summary_column]) < _SCORE_TOLERANCE,
                        f"{key}: per-group table gives {value}, {score.summary_column} holds {row[score.summary_column]}",
                    )
        n_checked += 1
    _raise_unless(n_checked == N_TABLE_MAP_SETS, f"Per-group table holds {n_checked} curve sets")


def _map_records(tables_dir: Path, config: Mapping, map_score: MapScore) -> dict[CurveKey, CurveRecord]:
    summary = read_curve_summary(tables_dir / CURVE_SUMMARY_FILENAME)
    fits = pd.read_parquet(tables_dir / CURVE_FITS_FILENAME)
    _raise_unless(len(summary) == N_TABLE_MAP_SETS, f"Map summary has {len(summary)} rows, expected {N_TABLE_MAP_SETS}")
    if SETTINGS.tables_hold_excluded_outcomes:
        missing = sorted(set(EXCLUDED_MAP_OUTCOMES) - set(summary["outcome"]))
        _raise_unless(not missing, f"Excluded outcomes are not in the map summary: {missing}")
    _raise_unless(bool(summary["is_scored"].all()), "A map curve set has no result")
    source = config["input"]
    groups = _read_hash_checked_csv(source["groups_outcomes_path"], source["groups_outcomes_sha256"])
    _raise_unless_map_scores_recompute(tables_dir, summary, fits)
    key_columns = ["neuron_id", "contact_type", "outcome", "dimension"]
    fits_by_key = {key: frame for key, frame in fits.groupby(key_columns, sort=False)}
    x_columns = {dimension["key"]: dimension["column"] for dimension in config["dimensions"]}
    outcome_columns = {outcome["column"]: outcome["column"] for outcome in config["outcomes"]}
    grid_points = config["behaviour_words"]["grid_points"]
    units = {
        key: frame for key, frame in groups.groupby([source["neuron_column"], source["contact_type_column"]], sort=False)
    }
    records = {}
    for row in summary[~summary["outcome"].isin(EXCLUDED_MAP_OUTCOMES)].to_dict("records"):
        key = tuple(row[column] for column in key_columns)
        unit = units[(key[0], key[1])]
        values = unit[outcome_columns[key[2]]]
        has_value = values.notna().to_numpy()
        x = unit.loc[has_value, x_columns[key[3]]].to_numpy(dtype=float)
        y = values[has_value].to_numpy(dtype=float)
        _raise_unless(x.size == row["n_groups"], f"{key}: {x.size} groups, table says {row['n_groups']}")
        fits_of_set = fits_by_key[key]
        named = fits_of_set[fits_of_set["is_named_shape"]]
        _raise_unless(len(named) == 1, f"{key}: {len(named)} named shapes")
        named_row = named.iloc[0].to_dict()
        _raise_unless_curve_reproduces_fit(key, named_row, x, y, row, grid_points)
        is_flat = bool(row["best_shape_is_flat"])
        closest_shape = row["closest_shape"] if isinstance(row["closest_shape"], str) else None
        _raise_unless(not is_flat or closest_shape is not None, f"{key}: named flat with no closest curve")
        closest_prediction = None
        if closest_shape is not None:
            closest_prediction = float(fits_of_set.loc[fits_of_set["shape"] == closest_shape, map_score.fits_column].iloc[0])
            _raise_unless(
                abs(closest_prediction - row[map_score.closest_column]) < _SCORE_TOLERANCE * max(1.0, abs(closest_prediction)),
                f"{key}: fit table holds {closest_prediction}, {map_score.closest_column} holds {row[map_score.closest_column]}",
            )
        records[key] = CurveRecord(
            part=PART_MAP,
            neuron=key[0],
            contact_type=key[1],
            outcome=key[2],
            dimension=key[3],
            is_computable=True,
            is_flat=is_flat,
            n_points=int(row["n_groups"]),
            reason="",
            words=row["words"],
            fit=float(row["best_shape_fitted_r2"]),
            prediction=float(row[map_score.summary_column]),
            closest_shape=closest_shape,
            closest_fit=_optional_float(row["closest_shape_fitted_r2"]),
            closest_prediction=closest_prediction,
            x_lower=float(row["x_percentile_lower"]),
            x_upper=float(row["x_percentile_upper"]),
            gap_status=row["gap_status"],
            gap_lower=_optional_float(row["gap_lower_x"]),
            gap_upper=_optional_float(row["gap_upper_x"]),
            gap_n_points=_optional_int(row["gap_n_groups"]),
            named_fit=named_row,
            summary_row=row,
            x=x,
            y=y,
        )
    return records


def _labels_of_dimensions(config: Mapping) -> dict:
    """Return the run's dimension words, for the check that both runs use the same ones."""
    return {item["key"]: (item["label"], item["unit"], item["range_decimals"]) for item in config["dimensions"]}


def load_all_outcomes(firing_dir: Path, map_dir: Path, map_score: MapScore) -> AllOutcomes:
    """Read and check both runs, from the settings their run_meta recorded. A mismatch raises.

    The recorded settings are read as plain data, so a later key added to the config parsers
    does not reject a finished run's record.
    """
    firing_dir, map_dir = Path(firing_dir), Path(map_dir)
    firing_config = _read_meta(firing_dir)["config"]
    map_config = _read_meta(map_dir)["config"]
    firing_records = _firing_records(firing_dir, firing_config)
    map_records = _map_records(map_dir, map_config, map_score)
    records = {**firing_records, **map_records}
    _raise_unless(len(records) == N_FIRING_SETS + N_MAP_SETS, f"{len(records)} curve sets in all")

    _raise_unless(_labels_of_dimensions(firing_config) == _labels_of_dimensions(map_config), "The two runs word dimensions differently")
    first, second = firing_config["sentences"], map_config["sentences"]
    _raise_unless(first["behaviour_phrases"] == second["behaviour_phrases"], "The two runs word behaviour differently")
    _raise_unless(first["strength_decimals"] == second["strength_decimals"], "The two runs print different decimals")
    _raise_unless(firing_config["tally"] == map_config["tally"], "The two runs use different bands")
    contact_types = tuple(firing_config["expected"]["contact_types"])
    _raise_unless(contact_types == tuple(map_config["expected"]["contact_types"]), "The two runs order contact types differently")
    labels = tuple(firing_config["tally"]["strength_band_labels"])
    _raise_unless(labels[0] == _LOWEST_BAND_CONFIG_LABEL, f"Lowest band is labelled {labels[0]!r}")

    firing_outcomes = tuple(item["key"] for item in firing_config["outcomes"])
    map_outcomes = tuple(item["column"] for item in map_config["outcomes"] if item["column"] not in EXCLUDED_MAP_OUTCOMES)
    dimensions = firing_config["dimensions"]
    _raise_unless(len(firing_outcomes) == N_FIRING_OUTCOMES, f"{len(firing_outcomes)} firing outcomes")
    _raise_unless(len(map_outcomes) == N_MAP_OUTCOMES, f"{len(map_outcomes)} map outcomes")
    _raise_unless(map_outcomes[-1] == COVERAGE_OUTCOME, f"Last map outcome is {map_outcomes[-1]}")
    neurons = tuple(sorted({key[0] for key in records}))
    marked = [item["column"] for item in map_config["outcomes"] if COVERAGE_MARK in item["label"]]
    _raise_unless(marked == [COVERAGE_OUTCOME], f"Outcomes labelled {COVERAGE_MARK!r}: {marked}")
    data = AllOutcomes(
        records=records,
        map_score=map_score,
        neurons=neurons,
        contact_types=contact_types,
        firing_outcomes=firing_outcomes,
        map_outcomes=map_outcomes,
        dimensions=tuple(item["key"] for item in dimensions),
        outcome_labels={
            **{item["key"]: item["label"] for item in firing_config["outcomes"]},
            **{item["column"]: item["label"] for item in map_config["outcomes"]},
        },
        dimension_labels={item["key"]: item["label"] for item in dimensions},
        dimension_units={item["key"]: item["unit"] for item in dimensions},
        range_decimals={item["key"]: item["range_decimals"] for item in dimensions},
        strength_decimals=first["strength_decimals"],
        behaviour_phrases=first["behaviour_phrases"],
        band_edges=tuple(firing_config["tally"]["strength_band_edges"]),
        band_labels=(LOWEST_BAND_LABEL, *labels[1:]),
    )
    _raise_unless(len(data.neuron_contact_types) == N_NEURON_CONTACT_TYPES, "Not 22 neuron × contact types")
    below = [r.key for r in records.values() if r.part == PART_FIRING and r.is_computable and not r.is_flat and r.prediction < 0]
    _raise_unless(not below, f"Firing curves named non-flat predict below 0: {below[:3]}")
    return data


# --- Shared by the figure modules -----------------------------------------------------------------


def to_pixels(figure: Figure, x_pt: float, y_pt: float) -> tuple[float, float]:
    """Return PNG pixel column and row of a point given in points from the canvas's lower left."""
    height_pt = figure.get_size_inches()[1] * POINTS_PER_INCH
    scale = RASTER_DPI / POINTS_PER_INCH
    return x_pt * scale, (height_pt - y_pt) * scale


def _undrawn_axis_texts(figure: Figure) -> set[int]:
    """Return ids of axis texts that exist but are never drawn: axes turned off, ticks outside the view."""
    undrawn: set[int] = set()
    for ax in figure.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = min(limits), max(limits)
            for tick in axis.get_major_ticks():
                if not ax.axison or not low <= tick.get_loc() <= high:
                    undrawn.update((id(tick.label1), id(tick.label2)))
            if not ax.axison:
                undrawn.update((id(axis.label), id(axis.offsetText)))
    return undrawn


def overlapping_texts(figure: Figure) -> list[tuple[str, str]]:
    """Return pairs of visible non-empty texts whose boxes overlap by more than a rounding margin."""
    renderer = figure.canvas.get_renderer()
    undrawn = _undrawn_axis_texts(figure)
    artists = [
        text for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip() and id(text) not in undrawn
    ]
    if not artists:
        return []
    boxes = np.array([text.get_window_extent(renderer).extents for text in artists])
    margin = _OVERLAP_MARGIN_PX
    pairs = []
    for index in range(len(artists) - 1):
        hits = np.where(
            (boxes[index + 1 :, 0] < boxes[index, 2] - margin)
            & (boxes[index + 1 :, 2] > boxes[index, 0] + margin)
            & (boxes[index + 1 :, 1] < boxes[index, 3] - margin)
            & (boxes[index + 1 :, 3] > boxes[index, 1] + margin)
        )[0]
        pairs.extend((artists[index].get_text(), artists[index + 1 + hit].get_text()) for hit in hits)
    return pairs


def raise_on_forbidden_text(figure: Figure, where: str) -> None:
    for text in figure.findobj(Text):
        content = text.get_text()
        if text.get_visible() and content:
            for term in _FORBIDDEN_ON_ANY_FIGURE:
                if re.search(rf"\b{re.escape(term)}\b", content, flags=re.IGNORECASE):
                    raise AllOutcomesError(f"Forbidden term {term!r} in {where}: {content!r}")


def visible_texts(figure: Figure) -> list[str]:
    return [t.get_text() for t in figure.findobj(Text) if t.get_visible() and t.get_text().strip()]


def save_checked(figure: Figure, stem_path: Path, width_pt: float, height_pt: float, allow_overwrite: bool) -> Path:
    """Write the PNG through the house writer, or raise on overlapping or forbidden text."""
    figure.canvas.draw()
    raise_on_forbidden_text(figure, str(stem_path))
    pairs = overlapping_texts(figure)
    if pairs:
        raise AllOutcomesError(f"{stem_path.name}: {len(pairs)} overlapping texts, first {pairs[:4]}")
    return save_figure(figure, stem_path, width_pt, height_pt, ("png",), allow_overwrite)[0]


def write_manifest(path: Path, content: object) -> None:
    """Write what a figure actually drew, for the claim check to read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(content, handle, ensure_ascii=False)
