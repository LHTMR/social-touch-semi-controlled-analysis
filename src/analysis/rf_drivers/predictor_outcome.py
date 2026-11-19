"""Predictor x outcome layer: what the RF descriptors can, and cannot, be related to.

Built from tables the earlier stages wrote; no map is recomputed.

* :func:`across_neuron_rows`: one row per outcome descriptor x across-neuron
  predictor (neuron type, site, participant, skin curvature under the RF) x
  cell (contactor x gesture subset). A continuous predictor gets Kendall's tau
  as an interval over the completions of the lower bounds
  (:mod:`analysis.rf_drivers.censored_association`); a categorical one gets its
  levels listed with their censor marks and the relation of their ranges. No
  test is run: with 11 neurons and type, site and participant entangled, the
  rows describe.
* :func:`within_neuron_contrasts` and :func:`within_neuron_rows`: the paired
  difference of every outcome between two cells of one neuron (tap against
  stroke, two contactors, two directions, two instructed speeds), with the
  censoring logic of a difference and the surrogate-null status of each side,
  and across neurons the count of signs.
* :func:`confounding_tables`: type x site x participant, and for each pair of
  them whether one varies while the other is held fixed.
* :func:`summary_markdown`: one plain-word line per row, written from the rows.

Every row carries a verdict from :class:`Verdict`; a number that cannot be given
is NaN with the reason in the status column beside it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from analysis.rf_drivers.censored_association import (
    AttainablePKind, DifferenceKind, RangeRelation, Sign, TauStatus, kendall_tau_interval, level_summary,
    paired_difference, range_relation, sign_count_tail, smallest_attainable_p_two_groups,
)
from analysis.rf_drivers.describe import PRIMARY_VARIANT, SETTLED_STATISTIC, CellStatus, speed_label
from analysis.rf_drivers.descriptors import CensorKind

#: Canonical location of this stage's settings (``src/analysis/rf_drivers/`` -> root).
DEFAULT_SETTINGS_PATH: Path = Path(__file__).resolve().parents[3] / "configs" / "rf_driver_predictor_outcome.yaml"

INTERIOR_OK = "ok"
CURVATURE_QUANTITIES: tuple[str, ...] = ("k1", "k2", "mean", "gaussian", "curvedness")
CONTRAST_FAMILIES: tuple[str, ...] = ("gesture", "direction", "speed", "contactor")
#: Family, in the cell table, of the cells each contrast compares.
_CONTRAST_CELL_FAMILY = {"gesture": "gesture", "direction": "direction", "speed": "speed", "contactor": "gesture"}
NOT_APPLICABLE = "not_applicable"
NONE_LISTED = "none"


class Verdict(str, Enum):
    """What a row supports."""

    DESCRIBE_ONLY = "describe_only"
    BOUNDED_ASSOCIATION = "bounded_association"
    TOO_FEW_PLAIN = "not_estimable_too_few_plain"
    CONFOUNDED = "not_estimable_confounded"
    WITHIN_NEURON = "within_neuron_contrast_available"


class PredictorKind(str, Enum):
    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    WITHIN_NEURON = "within_neuron"


class StatisticKind(str, Enum):
    TAU_INTERVAL = "kendall_tau_interval"
    LEVEL_RANGES = "level_ranges"
    SIGN_COUNT = "within_neuron_sign_count"


class SmallestPKind(str, Enum):
    """How the smallest attainable two-sided p of a row was obtained (the first four are tau's)."""

    EXACT_NO_TIES = AttainablePKind.EXACT_NO_TIES.value
    EXACT_ENUMERATED_TIES = AttainablePKind.EXACT_ENUMERATED_TIES.value
    LOWER_BOUND_TIES = AttainablePKind.LOWER_BOUND_TIES.value
    NO_PLAIN_TAU = AttainablePKind.NOT_APPLICABLE.value
    ONE_LEVEL_AGAINST_REST = "one_level_against_the_rest_rank_permutation_on_plain_values"
    NO_SPLIT = "not_applicable_no_level_splits_the_plain_values"
    UNANIMOUS_SIGN_COUNT = "unanimous_sign_count"
    NO_SIGNED_DIFFERENCE = "not_applicable_no_signed_difference"


class SurrogateSide(str, Enum):
    """Where one side of a contrast stands against the primary null of the stage ``80_stationarity_null``.

    The criterion is the equal-tailed rank p of that stage against 0.05; which
    null it is (and so what a small p means) is the ``null_name`` beside it.
    """

    OUTSIDE = "rank_p_le_05"
    INSIDE = "rank_p_above_05"
    NO_DESCRIPTOR = "descriptor_not_in_the_null_stage"
    NO_CELL = "cell_not_in_the_null_stage"
    NOT_RUN = "null_not_run_for_this_cell"
    SIDE_NOT_DESCRIBED = "side_has_no_described_cell"


# ------------------------------------------------------------------ settings
def _mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}.")
    return value


def _exact_keys(mapping: Mapping, expected: Sequence[str], where: str) -> None:
    missing, unknown = sorted(set(expected) - set(mapping)), sorted(set(mapping) - set(expected))
    if missing:
        raise ValueError(f"{where} is missing key(s) {missing}.")
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}.")


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string, got {value!r}.")
    return value


def _text_list(value: object, where: str) -> tuple[str, ...]:
    if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence) or len(value) == 0:
        raise ValueError(f"{where} must be a non-empty list of strings, got {value!r}.")
    out = tuple(_text(item, f"{where}[{i}]") for i, item in enumerate(value))
    if len(set(out)) != len(out):
        raise ValueError(f"{where} repeats an entry: {out}.")
    return out


def _label_map(value: object, where: str) -> dict[str, str]:
    mapping = _mapping(value, where)
    if len(mapping) == 0:
        raise ValueError(f"{where} is empty.")
    return {_text(key, f"{where} key"): _text(label, f"{where}.{key}") for key, label in mapping.items()}


def _count(value: object, where: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where} must be an integer of at least {minimum}, got {value!r}.")
    return int(value)


@dataclass(frozen=True)
class PredictorOutcomeSettings:
    """Settings of the predictor x outcome stage (``configs/rf_driver_predictor_outcome.yaml``)."""

    outcomes: Mapping[str, str]                    # descriptor -> plain words
    main_outcomes: tuple[str, ...]
    across_neuron_contactors: tuple[str, ...]
    across_neuron_subsets: tuple[str, ...]
    subset_words: Mapping[str, str]                # subset -> plain words
    categorical_predictors: Mapping[str, str]      # neuron-table column -> plain words
    curvature_quantities: Mapping[str, str]        # k1 / k2 / mean / gaussian / curvedness -> plain words
    figure_curvature_quantity: str
    contrast_gesture: tuple[str, str]
    contrast_direction: tuple[str, str]
    contrast_speed_levels_cm_s: tuple[float, ...]
    contrast_contactors: tuple[str, ...]
    contrast_contactor_subsets: tuple[str, ...]
    min_plain_values: int
    min_signed_contrasts: int
    min_level_size_for_separation: int
    max_censored_for_exact_interval: int
    max_enumeration_n: int

    _KEYS = ("outcomes", "main_outcomes", "across_neuron_contactors", "across_neuron_subsets", "subset_words",
             "categorical_predictors", "curvature_quantities", "figure_curvature_quantity", "contrasts",
             "min_plain_values", "min_signed_contrasts", "min_level_size_for_separation",
             "max_censored_for_exact_interval", "max_enumeration_n")
    _CONTRAST_KEYS = ("gesture", "direction", "speed_levels_cm_s", "contactors", "contactor_subsets")

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "PredictorOutcomeSettings":
        mapping = _mapping(mapping, where)
        _exact_keys(mapping, cls._KEYS, where)
        outcomes = _label_map(mapping["outcomes"], f"{where}.outcomes")
        main = _text_list(mapping["main_outcomes"], f"{where}.main_outcomes")
        unknown = sorted(set(main) - set(outcomes))
        if unknown:
            raise ValueError(f"{where}.main_outcomes names outcome(s) absent from outcomes: {unknown}.")
        subsets = _text_list(mapping["across_neuron_subsets"], f"{where}.across_neuron_subsets")
        quantities = _label_map(mapping["curvature_quantities"], f"{where}.curvature_quantities")
        unknown = sorted(set(quantities) - set(CURVATURE_QUANTITIES))
        if unknown:
            raise ValueError(f"{where}.curvature_quantities: unknown {unknown}; expected from {CURVATURE_QUANTITIES}.")
        figure_quantity = _text(mapping["figure_curvature_quantity"], f"{where}.figure_curvature_quantity")
        if figure_quantity not in quantities:
            raise ValueError(f"{where}.figure_curvature_quantity {figure_quantity!r} is not in curvature_quantities.")
        contrasts = _mapping(mapping["contrasts"], f"{where}.contrasts")
        _exact_keys(contrasts, cls._CONTRAST_KEYS, f"{where}.contrasts")
        pairs = {}
        for key in ("gesture", "direction"):
            pair = _text_list(contrasts[key], f"{where}.contrasts.{key}")
            if len(pair) != 2:
                raise ValueError(f"{where}.contrasts.{key} must name two subsets, got {pair}.")
            pairs[key] = pair
        raw_speeds = contrasts["speed_levels_cm_s"]
        if isinstance(raw_speeds, (str, Mapping)) or not isinstance(raw_speeds, Sequence) or len(raw_speeds) < 2:
            raise ValueError(f"{where}.contrasts.speed_levels_cm_s must list at least two speeds, got {raw_speeds!r}.")
        speeds = []
        for value in raw_speeds:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{where}.contrasts.speed_levels_cm_s holds {value!r}; expected positive numbers.")
            speeds.append(float(value))
        if sorted(set(speeds)) != speeds:
            raise ValueError(f"{where}.contrasts.speed_levels_cm_s must ascend without repeats, got {speeds}.")
        contrast_subsets = _text_list(contrasts["contactor_subsets"], f"{where}.contrasts.contactor_subsets")
        words = _label_map(mapping["subset_words"], f"{where}.subset_words")
        speed_subsets = [f"stroke_speed_{speed_label(v)}" for v in speeds]
        needed = set(subsets) | set(contrast_subsets) | set(pairs["gesture"]) | set(pairs["direction"])
        _exact_keys(words, sorted(needed | set(speed_subsets)), f"{where}.subset_words")
        return cls(
            outcomes=outcomes, main_outcomes=main,
            across_neuron_contactors=_text_list(mapping["across_neuron_contactors"], f"{where}.across_neuron_contactors"),
            across_neuron_subsets=subsets, subset_words=words,
            categorical_predictors=_label_map(mapping["categorical_predictors"], f"{where}.categorical_predictors"),
            curvature_quantities=quantities, figure_curvature_quantity=figure_quantity,
            contrast_gesture=pairs["gesture"], contrast_direction=pairs["direction"],
            contrast_speed_levels_cm_s=tuple(speeds),
            contrast_contactors=_text_list(contrasts["contactors"], f"{where}.contrasts.contactors"),
            contrast_contactor_subsets=contrast_subsets,
            min_plain_values=_count(mapping["min_plain_values"], f"{where}.min_plain_values", 2),
            min_signed_contrasts=_count(mapping["min_signed_contrasts"], f"{where}.min_signed_contrasts", 1),
            min_level_size_for_separation=_count(
                mapping["min_level_size_for_separation"], f"{where}.min_level_size_for_separation", 1),
            max_censored_for_exact_interval=_count(
                mapping["max_censored_for_exact_interval"], f"{where}.max_censored_for_exact_interval", 1),
            max_enumeration_n=_count(mapping["max_enumeration_n"], f"{where}.max_enumeration_n", 2))


def load_settings(path: Path) -> PredictorOutcomeSettings:
    """Read the stage's settings (YAML, ruamel round-trip); every key is required, an unknown key raises."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Predictor x outcome settings not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = YAML(typ="rt").load(handle)
    return PredictorOutcomeSettings.from_mapping(raw, str(path))


# ------------------------------------------------------------------ inputs
def require_columns(table: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{what} has no column(s) {missing}; the predictor x outcome layer needs them.")


@dataclass(frozen=True)
class Predictor:
    name: str
    label: str
    kind: PredictorKind
    unit: str
    is_primary: bool
    values: Mapping[str, object]      # session id -> level (categorical) or number, NaN when there is none


def radius_tag(radius_mm: float) -> str:
    return f"r{radius_mm:g}"


def curvature_predictor_name(quantity: str, radius_mm: float) -> str:
    tag = radius_tag(radius_mm)
    return {"k1": f"rf_k1_median_{tag}", "k2": f"rf_k2_median_{tag}", "curvedness": f"rf_curvedness_median_{tag}",
            "mean": f"rf_mean_curv_of_medians_{tag}", "gaussian": f"rf_gauss_curv_of_medians_{tag}"}[quantity]


def build_predictors(neurons: pd.DataFrame, settings: PredictorOutcomeSettings, *, primary_radius_mm: float,
                     sensitivity_radii_mm: Sequence[float]) -> list[Predictor]:
    """Across-neuron predictors read from the neuron table.

    Curvature is the median over the RF region's interior of each principal
    curvature (``rf_k1_median_r<radius>``, ``rf_k2_median_r<radius>``) and of
    the curvedness. Mean and Gaussian curvature are ``(k1 + k2) / 2`` and
    ``k1 x k2`` **of those medians** (the table holds no median of the
    per-vertex mean or Gaussian curvature). A neuron whose interior status is
    not ``ok`` has no curvature value at that radius.
    """
    require_columns(neurons, ["session_id", "unit_name", *settings.categorical_predictors], "The neuron table")
    if neurons["session_id"].duplicated().any():
        raise ValueError("The neuron table repeats a session.")
    sessions = neurons["session_id"].tolist()
    predictors = []
    for column, label in settings.categorical_predictors.items():
        if neurons[column].isna().any():
            raise ValueError(f"The neuron table has a neuron without a value in {column!r}.")
        predictors.append(Predictor(column, label, PredictorKind.CATEGORICAL, "-", True,
                                    dict(zip(sessions, neurons[column].astype(str)))))
    for radius in (primary_radius_mm, *sensitivity_radii_mm):
        tag = radius_tag(radius)
        columns = [f"rf_interior_status_{tag}", f"rf_k1_median_{tag}", f"rf_k2_median_{tag}",
                   f"rf_curvedness_median_{tag}"]
        require_columns(neurons, columns, "The neuron table")
        ok = (neurons[columns[0]] == INTERIOR_OK).to_numpy()
        k1, k2, curvedness = (neurons[column].to_numpy(dtype=float) for column in columns[1:])
        if not (np.isfinite(k1[ok]).all() and np.isfinite(k2[ok]).all() and np.isfinite(curvedness[ok]).all()):
            raise ValueError(f"The neuron table has an interior status 'ok' at {radius:g} mm without a curvature value.")
        derived = {"k1": (k1, "1/mm"), "k2": (k2, "1/mm"), "mean": ((k1 + k2) / 2.0, "1/mm"),
                   "gaussian": (k1 * k2, "1/mm2"), "curvedness": (curvedness, "1/mm")}
        for quantity, label in settings.curvature_quantities.items():
            values, unit = derived[quantity]
            values = np.where(ok, values, np.nan)
            predictors.append(Predictor(
                curvature_predictor_name(quantity, radius), f"{label} under the RF ({radius:g} mm fit)",
                PredictorKind.CONTINUOUS, unit, radius == primary_radius_mm, dict(zip(sessions, values))))
    return predictors


@dataclass(frozen=True)
class CellValues:
    """Outcome values of every described cell: (session, contactor, subset) -> descriptor -> (value, kind, reason)."""

    values: Mapping[tuple[str, str, str], Mapping[str, tuple[float, str, str]]]
    status: Mapping[tuple[str, str, str], str]          # every cell of the cell table
    family: Mapping[tuple[str, str], str]               # (contactor, subset) -> cell family
    units: Mapping[str, str]                            # descriptor -> unit

    def described(self, session_id: str, contactor: str, subset: str) -> bool:
        return self.status.get((session_id, contactor, subset)) == CellStatus.OK.value

    def get(self, session_id: str, contactor: str, subset: str, descriptor: str) -> Optional[tuple[float, str, str]]:
        """``(value, kind, reason)`` of a described cell, None when the cell is not described."""
        if not self.described(session_id, contactor, subset):
            return None
        return self.values[(session_id, contactor, subset)][descriptor]


def load_cell_values(cells: pd.DataFrame, descriptors: pd.DataFrame, outcomes: Sequence[str]) -> CellValues:
    """Outcome values of the primary variant of the settled estimator, checked for completeness."""
    require_columns(cells, ["session_id", "contactor", "subset", "family", "cell_status"], "The cell table")
    require_columns(descriptors, ["session_id", "contactor", "subset", "variant", "statistic", "descriptor", "unit",
                                  "neural_value", "neural_censor_kind", "neural_reason"], "The descriptor table")
    if cells.duplicated(["session_id", "contactor", "subset"]).any():
        raise ValueError("The cell table repeats a (session, contactor, subset).")
    known_status = {status.value for status in CellStatus}
    unknown = sorted(set(cells["cell_status"]) - known_status)
    if unknown:
        raise ValueError(f"The cell table holds unknown cell status(es) {unknown}.")
    status = {(r.session_id, r.contactor, r.subset): r.cell_status for r in cells.itertuples()}
    family = {}
    for row in cells.itertuples():
        if family.setdefault((row.contactor, row.subset), row.family) != row.family:
            raise ValueError(f"Cell ({row.contactor!r}, {row.subset!r}) belongs to two families in the cell table.")
    rows = descriptors[(descriptors["variant"] == PRIMARY_VARIANT) & (descriptors["statistic"] == SETTLED_STATISTIC)
                       & descriptors["descriptor"].isin(list(outcomes))]
    absent = sorted(set(outcomes) - set(rows["descriptor"]))
    if absent:
        raise ValueError(f"The descriptor table holds no primary row of outcome(s) {absent}.")
    if rows.duplicated(["session_id", "contactor", "subset", "descriptor"]).any():
        raise ValueError("The descriptor table repeats a (session, contactor, subset, descriptor) of the primary variant.")
    if rows["neural_censor_kind"].isna().any():
        without = sorted(set(rows.loc[rows["neural_censor_kind"].isna(), "descriptor"]))
        raise ValueError(f"Outcome(s) {without} carry no censoring kind in the descriptor table.")
    kinds = {kind.value for kind in CensorKind}
    unknown = sorted(set(rows["neural_censor_kind"]) - kinds)
    if unknown:
        raise ValueError(f"The descriptor table holds unknown censoring kind(s) {unknown}.")
    usable = rows["neural_censor_kind"].isin([CensorKind.NONE.value, CensorKind.RIGHT.value])
    if not np.isfinite(rows.loc[usable, "neural_value"].to_numpy(dtype=float)).all():
        raise ValueError("The descriptor table holds a plain value or a lower bound that is not a finite number.")
    units = {}
    for descriptor, group in rows.groupby("descriptor"):
        found = sorted(set(group["unit"]))
        if len(found) != 1:
            raise ValueError(f"Outcome {descriptor!r} has unit(s) {found} in the descriptor table; expected one.")
        units[descriptor] = found[0]
    values: dict[tuple[str, str, str], dict[str, tuple[float, str, str]]] = {}
    for row in rows.itertuples():
        values.setdefault((row.session_id, row.contactor, row.subset), {})[row.descriptor] = (
            float(row.neural_value), row.neural_censor_kind, str(row.neural_reason))
    for key, cell_status in status.items():
        if cell_status != CellStatus.OK.value:
            continue
        absent = sorted(set(outcomes) - set(values.get(key, {})))
        if absent:
            raise ValueError(f"Described cell {key} has no primary row of outcome(s) {absent}.")
    orphans = sorted(key for key in values if status.get(key) != CellStatus.OK.value)
    if orphans:
        raise ValueError(f"The descriptor table describes cell(s) the cell table does not mark 'ok': {orphans[:3]}.")
    return CellValues(values=values, status=status, family=family, units=units)


# ------------------------------------------------------------------ formatting shared by tables and summary
def format_value(value: float, kind: str) -> str:
    """A value with its censor mark: ``516``, ``>=459``, ``indeterminate``, ``undefined``."""
    if kind == CensorKind.NONE.value:
        return f"{value:.3g}"
    if kind == CensorKind.RIGHT.value:
        return f">={value:.3g}"
    if kind in (CensorKind.INDETERMINATE.value, CensorKind.UNDEFINED.value):
        return kind
    raise ValueError(f"Unknown censoring kind {kind!r}.")


def _counts(kinds: Sequence[str]) -> dict:
    return dict(n_plain=sum(kind == CensorKind.NONE.value for kind in kinds),
                n_lower_bound=sum(kind == CensorKind.RIGHT.value for kind in kinds),
                n_indeterminate=sum(kind == CensorKind.INDETERMINATE.value for kind in kinds),
                n_undefined=sum(kind == CensorKind.UNDEFINED.value for kind in kinds))


#: Columns that belong to one statistic kind; a row of another kind holds NaN / "not_applicable" there.
_EMPTY_STATISTICS = dict(
    n_predictor_missing=0,
    n_tau_interval=0, tau_min=math.nan, tau_max=math.nan, tau_interval_status=NOT_APPLICABLE,
    tau_interval_kind=NOT_APPLICABLE, n_tau_plain=0, tau_plain=math.nan, tau_plain_status=NOT_APPLICABLE,
    n_levels=0, n_levels_with_values=0, level_listing=NOT_APPLICABLE, n_level_pairs=0, n_pairs_separated=0,
    n_pairs_overlap=0, n_pairs_undetermined=0, separated_pairs=NOT_APPLICABLE, inseparable_from=NOT_APPLICABLE,
    level_a=NOT_APPLICABLE, level_b=NOT_APPLICABLE, held_fixed=NOT_APPLICABLE, n_pairs_described=0, n_side_not_described=0,
    n_difference_plain=0, n_difference_lower_bound=0, n_difference_upper_bound=0, n_difference_two_lower_bounds=0,
    n_positive=0, n_negative=0, n_zero=0, n_sign_unknown=0, sign_tail_two_sided=math.nan,
    null_name=NOT_APPLICABLE, n_sides_with_null_p=0, n_sides_rank_p_le_05=0,
)
TAU_INTERVAL_KIND = "exact_extremes_over_tie_free_completions_of_the_lower_bounds"


# ------------------------------------------------------------------ confounding
def _varies_within(frame: pd.DataFrame, predictor: str, other: str) -> list[str]:
    """Levels of *other* inside which *predictor* takes at least two values."""
    return sorted(str(level) for level, group in frame.groupby(other) if group[predictor].nunique() >= 2)


def confounding_tables(neurons: pd.DataFrame, predictors: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(cross-tabulation, pair table)`` of the categorical predictors.

    The cross-tabulation has one row per observed combination of levels. The
    pair table has one row per ordered pair (predictor, other): how many levels
    of the predictor occur at a single level of the other, and inside which
    levels of the other the predictor varies. A predictor is *separable* from
    the other when it varies inside at least one level of the other: only there
    can two of its levels be compared with the other held fixed.
    """
    predictors = list(predictors)
    require_columns(neurons, ["unit_name", *predictors], "The neuron table")
    if len(predictors) < 2:
        raise ValueError("The confounding tables need at least two categorical predictors.")
    crosstab = (neurons.groupby(predictors)["unit_name"]
                .agg(n_neurons="count", units=lambda names: ", ".join(sorted(names))).reset_index())
    rows = []
    for predictor, other in itertools.permutations(predictors, 2):
        per_level = neurons.groupby(predictor)[other].agg(lambda values: sorted(set(values)))
        single = {str(level): others[0] for level, others in per_level.items() if len(others) == 1}
        strata = _varies_within(neurons, predictor, other)
        rows.append(dict(
            predictor=predictor, other=other, n_neurons=len(neurons), n_levels=int(neurons[predictor].nunique()),
            n_levels_of_other=int(neurons[other].nunique()),
            n_levels_at_a_single_level_of_other=len(single),
            levels_at_a_single_level_of_other="; ".join(f"{a} only at {b}" for a, b in single.items()) or NONE_LISTED,
            n_levels_of_other_where_predictor_varies=len(strata),
            levels_of_other_where_predictor_varies="; ".join(strata) or NONE_LISTED,
            separable=bool(strata)))
    return crosstab, pd.DataFrame(rows)


# ------------------------------------------------------------------ across neurons
def _continuous_statistics(predictor: Predictor, sessions: Sequence[str], values: np.ndarray, kinds: Sequence[str],
                           settings: PredictorOutcomeSettings) -> dict:
    x = np.array([predictor.values[session] for session in sessions], dtype=float)
    result = kendall_tau_interval(x, values, kinds, max_censored=settings.max_censored_for_exact_interval,
                                  max_enumeration_n=settings.max_enumeration_n)
    usable = np.isin(np.array(kinds, dtype=object), [CensorKind.NONE.value, CensorKind.RIGHT.value]) & ~np.isnan(x)
    n_right_in_interval = int((np.array(kinds, dtype=object)[usable] == CensorKind.RIGHT.value).sum())
    sign_known = result.interval_status is TauStatus.OK and (result.tau_min > 0 or result.tau_max < 0)
    if result.n_interval < settings.min_plain_values:
        verdict = Verdict.TOO_FEW_PLAIN
    elif sign_known and n_right_in_interval > 0:
        verdict = Verdict.BOUNDED_ASSOCIATION
    elif result.n_tau_plain < settings.min_plain_values:
        verdict = Verdict.TOO_FEW_PLAIN
    else:
        verdict = Verdict.DESCRIBE_ONLY
    return dict(
        statistic_kind=StatisticKind.TAU_INTERVAL.value, n_predictor_missing=result.n_predictor_missing,
        n_tau_interval=result.n_interval, tau_min=result.tau_min, tau_max=result.tau_max,
        tau_interval_status=result.interval_status.value, tau_interval_kind=TAU_INTERVAL_KIND,
        n_tau_plain=result.n_tau_plain, tau_plain=result.tau_plain, tau_plain_status=result.plain_status.value,
        smallest_attainable_p=result.smallest_p, smallest_attainable_p_kind=result.smallest_p_kind.value,
        verdict=verdict.value)


def _categorical_statistics(predictor: Predictor, others: Sequence[Predictor], sessions: Sequence[str],
                            values: np.ndarray, kinds: Sequence[str], settings: PredictorOutcomeSettings
                            ) -> tuple[dict, list[dict]]:
    levels = np.array([predictor.values[session] for session in sessions], dtype=object)
    kinds_array = np.array(kinds, dtype=object)
    summaries, level_rows, listing = {}, [], []
    for level in sorted(set(levels)):
        mine = levels == level
        summary = level_summary(values[mine], kinds_array[mine])
        summaries[level] = summary
        marks = ", ".join(format_value(v, k) for v, k in zip(values[mine], kinds_array[mine]))
        listing.append(f"{level}: {marks}")
        level_rows.append(dict(
            level=level, n_neurons=int(mine.sum()), n_plain=summary.n_plain, n_lower_bound=summary.n_right,
            n_indeterminate=summary.n_indeterminate, n_undefined=summary.n_undefined, values=marks,
            smallest_true_value_at_least=summary.min_low, smallest_true_value_at_most=summary.min_high,
            largest_true_value_at_least=summary.max_low, largest_true_value_at_most=summary.max_high,
            range_status="ok" if summary.n_usable else RangeRelation.NO_VALUES.value))
    relations = {(a, b): range_relation(summaries[a], summaries[b]) for a, b in itertools.combinations(summaries, 2)}
    compared = {pair: relation for pair, relation in relations.items() if relation is not RangeRelation.NO_VALUES}
    separated = []
    supported_separation = False
    for (a, b), relation in compared.items():
        if relation not in (RangeRelation.A_BELOW_B, RangeRelation.B_BELOW_A):
            continue
        low, high = (a, b) if relation is RangeRelation.A_BELOW_B else (b, a)
        separated.append(f"{low} < {high}")
        both_sized = min(summaries[a].n_usable, summaries[b].n_usable) >= settings.min_level_size_for_separation
        supported_separation |= both_sized and (summaries[a].n_right + summaries[b].n_right) > 0
    usable = np.isin(kinds_array, [CensorKind.NONE.value, CensorKind.RIGHT.value])
    frame = pd.DataFrame({predictor.name: levels[usable]})
    inseparable = []
    for other in others:
        frame[other.name] = [other.values[session] for session, keep in zip(sessions, usable) if keep]
        if not _varies_within(frame, predictor.name, other.name):
            inseparable.append(other.name)
    plain = kinds_array == CensorKind.NONE.value
    n_plain = int(plain.sum())
    splits = [smallest_attainable_p_two_groups(k, n_plain - k)
              for k in (int((plain & (levels == level)).sum()) for level in summaries) if 0 < k < n_plain]
    if n_plain < settings.min_plain_values:
        verdict = Verdict.TOO_FEW_PLAIN
    elif inseparable:
        verdict = Verdict.CONFOUNDED
    elif supported_separation:
        verdict = Verdict.BOUNDED_ASSOCIATION
    else:
        verdict = Verdict.DESCRIBE_ONLY
    statistics = dict(
        statistic_kind=StatisticKind.LEVEL_RANGES.value, n_levels=len(summaries),
        n_levels_with_values=sum(summary.n_usable > 0 for summary in summaries.values()),
        level_listing=" | ".join(listing) or NONE_LISTED, n_level_pairs=len(compared),
        n_pairs_separated=len(separated),
        n_pairs_overlap=sum(relation is RangeRelation.OVERLAP for relation in compared.values()),
        n_pairs_undetermined=sum(relation is RangeRelation.UNKNOWN for relation in compared.values()),
        separated_pairs="; ".join(separated) or NONE_LISTED, inseparable_from="; ".join(inseparable) or NONE_LISTED,
        smallest_attainable_p=min(splits) if splits else math.nan,
        smallest_attainable_p_kind=(SmallestPKind.ONE_LEVEL_AGAINST_REST if splits else SmallestPKind.NO_SPLIT).value,
        verdict=verdict.value)
    return statistics, level_rows


def across_neuron_rows(neurons: pd.DataFrame, cell_values: CellValues, predictors: Sequence[Predictor],
                       settings: PredictorOutcomeSettings) -> tuple[list[dict], list[dict], list[dict]]:
    """``(table rows, level rows, neuron value rows)`` of the across-neuron predictors.

    Counts (``n_plain`` ...) are over the neurons whose cell is described;
    ``n_cell_not_described`` gives the others. A neuron without a predictor
    value is counted in ``n_predictor_missing`` when its outcome is usable.
    """
    sessions_all = neurons["session_id"].tolist()
    names = dict(zip(neurons["session_id"], neurons["unit_name"]))
    categorical = [p for p in predictors if p.kind is PredictorKind.CATEGORICAL]
    table, level_table, value_table = [], [], []
    for contactor, subset in itertools.product(settings.across_neuron_contactors, settings.across_neuron_subsets):
        if (contactor, subset) not in cell_values.family:
            raise ValueError(f"No cell ({contactor!r}, {subset!r}) in the cell table; the settings name it.")
        sessions = [s for s in sessions_all if cell_values.described(s, contactor, subset)]
        for outcome, outcome_label in settings.outcomes.items():
            triples = [cell_values.get(s, contactor, subset, outcome) for s in sessions]
            values = np.array([t[0] for t in triples], dtype=float)
            kinds = [t[1] for t in triples]
            for session, (value, kind, reason) in zip(sessions, triples):
                value_table.append(dict(
                    session_id=session, unit_name=names[session], contactor=contactor, subset=subset,
                    outcome=outcome, unit=cell_values.units[outcome], value=value, censor_kind=kind, reason=reason,
                    **{p.name: p.values[session] for p in predictors}))
            base = dict(
                outcome=outcome, outcome_label=outcome_label, unit=cell_values.units[outcome],
                is_main_outcome=outcome in settings.main_outcomes,
                cell_family=cell_values.family[(contactor, subset)], contactor=contactor, subset=subset,
                n_neurons=len(sessions_all), n_cell_not_described=len(sessions_all) - len(sessions),
                **_counts(kinds))
            for predictor in predictors:
                head = dict(predictor=predictor.name, predictor_label=predictor.label,
                            predictor_kind=predictor.kind.value, predictor_unit=predictor.unit,
                            is_primary_predictor=predictor.is_primary)
                if predictor.kind is PredictorKind.CONTINUOUS:
                    statistics = _continuous_statistics(predictor, sessions, values, kinds, settings)
                else:
                    statistics, level_rows = _categorical_statistics(
                        predictor, [p for p in categorical if p is not predictor], sessions, values, kinds, settings)
                    level_table += [dict(outcome=outcome, predictor=predictor.name, contactor=contactor,
                                         subset=subset, unit=cell_values.units[outcome], **row)
                                    for row in level_rows]
                table.append({**head, **base, **_EMPTY_STATISTICS, **statistics})
    return table, level_table, value_table


# ------------------------------------------------------------------ within neurons
@dataclass(frozen=True)
class Contrast:
    """Two cells of one neuron; the difference is ``b - a``."""

    family: str
    cell_a: tuple[str, str]          # (contactor, subset)
    cell_b: tuple[str, str]
    level_a: str
    level_b: str
    held_fixed: str                  # what both cells share, in words


def contrast_definitions(settings: PredictorOutcomeSettings) -> list[Contrast]:
    words = settings.subset_words
    out = []
    for contactor in settings.contrast_contactors:
        a, b = settings.contrast_gesture
        out.append(Contrast("gesture", (contactor, a), (contactor, b), words[a], words[b], f"contactor {contactor}"))
        a, b = settings.contrast_direction
        out.append(Contrast("direction", (contactor, a), (contactor, b), words[a], words[b],
                            f"contactor {contactor}"))
        for slow, fast in itertools.combinations(settings.contrast_speed_levels_cm_s, 2):
            a, b = f"stroke_speed_{speed_label(slow)}", f"stroke_speed_{speed_label(fast)}"
            out.append(Contrast("speed", (contactor, a), (contactor, b), words[a], words[b], f"contactor {contactor}"))
    for subset in settings.contrast_contactor_subsets:
        for first, second in itertools.combinations(settings.contrast_contactors, 2):
            out.append(Contrast("contactor", (first, subset), (second, subset), first, second, words[subset]))
    return out


@dataclass(frozen=True)
class SurrogateTable:
    """Primary-domain results of the null stage for the neural descriptors."""

    null_name: str                  # what the primary domain is a null of (``null_validity`` of the stage)
    rows: Mapping[tuple[str, str, str, str], tuple[bool, float]]   # ... -> (rank p above 0.05, rank p)
    cell_status: Mapping[tuple[str, str, str], str]
    descriptors: frozenset

    def side(self, session_id: str, contactor: str, subset: str, descriptor: str, described: bool
             ) -> tuple[SurrogateSide, float]:
        """Status of one side and its rank p (NaN unless the surrogate holds the descriptor of that cell)."""
        if not described:
            return SurrogateSide.SIDE_NOT_DESCRIBED, math.nan
        key = (session_id, contactor, subset)
        if key not in self.cell_status:
            return SurrogateSide.NO_CELL, math.nan
        if self.cell_status[key] != "ok":
            return SurrogateSide.NOT_RUN, math.nan
        if descriptor not in self.descriptors:
            return SurrogateSide.NO_DESCRIPTOR, math.nan
        if (*key, descriptor) not in self.rows:
            raise ValueError(f"The surrogate table marks cell {key} 'ok' but holds no neural row of {descriptor!r}.")
        above, p_rank = self.rows[(*key, descriptor)]
        return (SurrogateSide.INSIDE if above else SurrogateSide.OUTSIDE), p_rank


def load_surrogate_table(null: pd.DataFrame, cells: pd.DataFrame) -> SurrogateTable:
    """The primary shift domain's rows of quantity ``neural_value`` (the descriptor itself, not its ratio)."""
    require_columns(null, ["session_id", "contactor", "subset", "descriptor", "quantity", "is_primary_domain",
                           "null_validity", "rank_p_above_05", "p_rank"], "The surrogate table")
    require_columns(cells, ["session_id", "contactor", "subset", "is_primary_domain", "surrogate_status"],
                    "The surrogate cell table")
    for table, what in ((null, "surrogate table"), (cells, "surrogate cell table")):
        if table["is_primary_domain"].dtype != bool:
            raise ValueError(f"is_primary_domain of the {what} is not boolean.")
    read = null.loc[null["quantity"] == "neural_value", "rank_p_above_05"]
    if not read.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("rank_p_above_05 of the surrogate table is not boolean.")
    primary_cells = cells[cells["is_primary_domain"]]
    if primary_cells.duplicated(["session_id", "contactor", "subset"]).any():
        raise ValueError("The surrogate cell table repeats a primary-domain cell.")
    primary = null[null["is_primary_domain"] & (null["quantity"] == "neural_value")]
    if primary.empty:
        raise ValueError("The surrogate table holds no primary-domain row of quantity 'neural_value'.")
    if primary.duplicated(["session_id", "contactor", "subset", "descriptor"]).any():
        raise ValueError("The surrogate table repeats a primary-domain neural row.")
    if primary["p_rank"].isna().any():
        raise ValueError("The surrogate table holds a primary-domain neural row without a rank p.")
    if (primary["rank_p_above_05"].astype(bool) != (primary["p_rank"] > 0.05)).any():
        raise ValueError("rank_p_above_05 of the surrogate table disagrees with its rank p.")
    names = sorted(set(primary["null_validity"]))
    if len(names) != 1:
        raise ValueError(f"The primary-domain rows of the surrogate table name {len(names)} nulls: {names}.")
    return SurrogateTable(
        null_name=names[0],
        rows={(r.session_id, r.contactor, r.subset, r.descriptor): (bool(r.rank_p_above_05), float(r.p_rank))
              for r in primary.itertuples()},
        cell_status={(r.session_id, r.contactor, r.subset): r.surrogate_status for r in primary_cells.itertuples()},
        descriptors=frozenset(primary["descriptor"]))


def within_neuron_contrasts(neurons: pd.DataFrame, cell_values: CellValues, surrogate: SurrogateTable,
                            settings: PredictorOutcomeSettings) -> pd.DataFrame:
    """One row per neuron x contrast x outcome: both sides, ``b - a`` with its kind, the certain sign.

    These comparisons are inside one neuron, hence free of the differences
    between neurons (type, site, participant); they are not free of what the
    two cells differ in besides the named factor (number of touches, trials).
    """
    require_columns(neurons, ["session_id", "unit_name", "unit_type", "site", "participant"], "The neuron table")
    rows = []
    for contrast in contrast_definitions(settings):
        for neuron in neurons.itertuples():
            session = neuron.session_id
            described_a = cell_values.described(session, *contrast.cell_a)
            described_b = cell_values.described(session, *contrast.cell_b)
            for outcome in settings.outcomes:
                a = cell_values.get(session, *contrast.cell_a, outcome)
                b = cell_values.get(session, *contrast.cell_b, outcome)
                difference, kind, sign = paired_difference(
                    None if a is None else a[0], None if a is None else a[1],
                    None if b is None else b[0], None if b is None else b[1])
                surrogate_a, p_a = surrogate.side(session, *contrast.cell_a, outcome, described_a)
                surrogate_b, p_b = surrogate.side(session, *contrast.cell_b, outcome, described_b)
                rows.append(dict(
                    session_id=session, unit_name=neuron.unit_name, unit_type=neuron.unit_type, site=neuron.site,
                    participant=neuron.participant, contrast_family=contrast.family, held_fixed=contrast.held_fixed,
                    level_a=contrast.level_a, level_b=contrast.level_b,
                    contactor_a=contrast.cell_a[0], subset_a=contrast.cell_a[1],
                    contactor_b=contrast.cell_b[0], subset_b=contrast.cell_b[1],
                    cell_status_a=cell_values.status.get((session, *contrast.cell_a), "no_touch_of_this_cell"),
                    cell_status_b=cell_values.status.get((session, *contrast.cell_b), "no_touch_of_this_cell"),
                    outcome=outcome, unit=cell_values.units[outcome],
                    value_a=math.nan if a is None else a[0], censor_a="cell_not_described" if a is None else a[1],
                    value_b=math.nan if b is None else b[0], censor_b="cell_not_described" if b is None else b[1],
                    difference_b_minus_a=difference, difference_kind=kind.value, sign=sign.value,
                    null_name=surrogate.null_name,
                    null_side_a=surrogate_a.value, null_p_rank_a=p_a,
                    null_side_b=surrogate_b.value, null_p_rank_b=p_b))
    return pd.DataFrame(rows)


_CONTRAST_KEYS = ["contrast_family", "held_fixed", "level_a", "level_b", "contactor_a", "subset_a", "contactor_b",
                  "subset_b", "outcome"]


def within_neuron_rows(contrasts: pd.DataFrame, settings: PredictorOutcomeSettings) -> list[dict]:
    """Table rows of the within-neuron contrasts: counts of difference kinds and of signs across neurons.

    In these rows ``n_plain`` counts plain differences, ``n_lower_bound`` the
    differences bounded on one side, ``n_indeterminate`` those left
    indeterminate (two lower bounds, or an indeterminate side) and
    ``n_undefined`` those with an undefined side; ``n_cell_not_described`` the
    neurons lacking one of the two cells. The binomial tail of the sign count
    is a description: it treats neurons as independent, which they are not.
    """
    require_columns(contrasts, [*_CONTRAST_KEYS, "unit", "difference_kind", "sign", "null_name", "null_side_a",
                                "null_side_b"],
                    "The within-neuron contrast table")
    rows = []
    with_surrogate = (SurrogateSide.INSIDE.value, SurrogateSide.OUTSIDE.value)
    for key, group in contrasts.groupby(_CONTRAST_KEYS, sort=False):
        family, held_fixed, level_a, level_b, contactor_a, subset_a, contactor_b, subset_b, outcome = key
        kinds = group["difference_kind"].value_counts()

        def count(kind: DifferenceKind) -> int:
            return int(kinds.get(kind.value, 0))

        described = group[group["difference_kind"] != DifferenceKind.SIDE_NOT_DESCRIBED.value]
        signs = described["sign"].value_counts()
        n_positive, n_negative = int(signs.get(Sign.POSITIVE.value, 0)), int(signs.get(Sign.NEGATIVE.value, 0))
        if n_positive + n_negative:
            tail, smallest = sign_count_tail(n_positive, n_negative)
            p_kind = SmallestPKind.UNANIMOUS_SIGN_COUNT
        else:
            tail, smallest, p_kind = math.nan, math.nan, SmallestPKind.NO_SIGNED_DIFFERENCE
        sides = pd.concat([described["null_side_a"], described["null_side_b"]])
        null_names = sorted(set(group["null_name"]))
        if len(null_names) != 1:
            raise ValueError(f"The contrasts of one row name {len(null_names)} nulls: {null_names}.")
        verdict = (Verdict.WITHIN_NEURON if n_positive + n_negative >= settings.min_signed_contrasts
                   else Verdict.TOO_FEW_PLAIN)
        same_contactor = contactor_a == contactor_b
        rows.append({
            **dict(predictor=family, predictor_label=f"{level_b} minus {level_a}",
                   predictor_kind=PredictorKind.WITHIN_NEURON.value, predictor_unit="-", is_primary_predictor=True,
                   outcome=outcome, outcome_label=settings.outcomes[outcome], unit=group["unit"].iloc[0],
                   is_main_outcome=outcome in settings.main_outcomes, cell_family=_CONTRAST_CELL_FAMILY[family],
                   contactor=contactor_a if same_contactor else f"{contactor_a} vs {contactor_b}",
                   subset=subset_a if subset_a == subset_b else f"{subset_a} vs {subset_b}",
                   n_neurons=len(group), n_cell_not_described=count(DifferenceKind.SIDE_NOT_DESCRIBED),
                   n_plain=count(DifferenceKind.PLAIN),
                   n_lower_bound=count(DifferenceKind.LOWER_BOUND) + count(DifferenceKind.UPPER_BOUND),
                   n_indeterminate=count(DifferenceKind.TWO_LOWER_BOUNDS) + count(DifferenceKind.SIDE_INDETERMINATE),
                   n_undefined=count(DifferenceKind.SIDE_UNDEFINED)),
            **_EMPTY_STATISTICS,
            **dict(statistic_kind=StatisticKind.SIGN_COUNT.value, level_a=level_a, level_b=level_b,
                   held_fixed=held_fixed, n_pairs_described=len(described),
                   n_side_not_described=count(DifferenceKind.SIDE_NOT_DESCRIBED),
                   n_difference_plain=count(DifferenceKind.PLAIN),
                   n_difference_lower_bound=count(DifferenceKind.LOWER_BOUND),
                   n_difference_upper_bound=count(DifferenceKind.UPPER_BOUND),
                   n_difference_two_lower_bounds=count(DifferenceKind.TWO_LOWER_BOUNDS),
                   n_positive=n_positive, n_negative=n_negative, n_zero=int(signs.get(Sign.ZERO.value, 0)),
                   n_sign_unknown=int(signs.get(Sign.UNKNOWN.value, 0)), sign_tail_two_sided=tail,
                   null_name=null_names[0], n_sides_with_null_p=int(sides.isin(with_surrogate).sum()),
                   n_sides_rank_p_le_05=int((sides == SurrogateSide.OUTSIDE.value).sum()),
                   smallest_attainable_p=smallest, smallest_attainable_p_kind=p_kind.value, verdict=verdict.value)})
    return rows


def predictor_outcome_table(across: Sequence[dict], within: Sequence[dict]) -> pd.DataFrame:
    """The tidy table: across-neuron rows then within-neuron rows, one set of columns."""
    table = pd.DataFrame([*across, *within])
    verdicts = {verdict.value for verdict in Verdict}
    unknown = sorted(set(table["verdict"]) - verdicts)
    if unknown:
        raise AssertionError(f"Verdict(s) outside the closed set: {unknown}.")
    if table.duplicated(["outcome", "predictor", "predictor_label", "contactor", "subset"]).any():
        raise AssertionError("The predictor x outcome table repeats a row.")
    return table


# ------------------------------------------------------------------ summary in plain words
_VERDICT_WORDS = {
    Verdict.DESCRIBE_ONLY.value: "describe only",
    Verdict.BOUNDED_ASSOCIATION.value: "bounded association (the sign in this sample is the same whatever the true values behind the lower bounds; not a test)",
    Verdict.TOO_FEW_PLAIN.value: "not estimable, too few plain values",
    Verdict.CONFOUNDED.value: "not estimable, confounded",
    Verdict.WITHIN_NEURON.value: "within-neuron contrast available",
}


def _plural(n: int, singular: str, plural: Optional[str] = None) -> str:
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"


def _p_text(p: float) -> str:
    return f"{p:.3g}"


def summary_line(row: Mapping) -> str:
    """One line in plain words for one row of the predictor x outcome table; uses the row and nothing else."""
    kind = row["predictor_kind"]
    cell = f"{row['contactor']}, {row['subset']}"
    if kind == PredictorKind.WITHIN_NEURON.value:
        head = f"{row['outcome_label']}, {row['predictor_label']} ({row['held_fixed']}; cells: {cell})"
        parts = [f"both cells in {_plural(int(row['n_pairs_described']), 'neuron')} of {int(row['n_neurons'])}",
                 f"difference plain in {int(row['n_difference_plain'])}, "
                 f"bounded on one side in {int(row['n_difference_lower_bound']) + int(row['n_difference_upper_bound'])}, "
                 f"indeterminate in {int(row['n_indeterminate'])} "
                 f"(of which {int(row['n_difference_two_lower_bounds'])} are two lower bounds), "
                 f"undefined in {int(row['n_undefined'])}",
                 f"sign certain in {int(row['n_positive']) + int(row['n_negative'])}: "
                 f"{int(row['n_positive'])} positive, {int(row['n_negative'])} negative"
                 f" ({int(row['n_zero'])} zero, {int(row['n_sign_unknown'])} unknown)"]
        if row["smallest_attainable_p_kind"] == SmallestPKind.UNANIMOUS_SIGN_COUNT.value:
            parts.append(f"two-sided binomial tail of that count {_p_text(row['sign_tail_two_sided'])} "
                         f"(descriptive; smallest attainable with this many signs {_p_text(row['smallest_attainable_p'])})")
        else:
            parts.append("no sign count")
        parts.append(f"{int(row['n_sides_rank_p_le_05'])} of {int(row['n_sides_with_null_p'])} sides with a rank p "
                     f"under the {row['null_name'].replace('_', ' ')} null have p <= 0.05 (the others p > 0.05)")
    else:
        head = f"{row['outcome_label']} vs {row['predictor_label']} ({cell})"
        counts = (f"{_plural(int(row['n_plain']), 'plain value')}, {_plural(int(row['n_lower_bound']), 'lower bound')}, "
                  f"{int(row['n_indeterminate'])} indeterminate, {int(row['n_undefined'])} undefined")
        if int(row["n_cell_not_described"]):
            counts += f", {_plural(int(row['n_cell_not_described']), 'neuron')} without this cell"
        parts = [counts]
        if kind == PredictorKind.CONTINUOUS.value:
            if int(row["n_predictor_missing"]):
                parts.append(f"{_plural(int(row['n_predictor_missing']), 'neuron')} with a usable value but no "
                             f"predictor value left out")
            if row["tau_interval_status"] == TauStatus.OK.value:
                if row["tau_min"] == row["tau_max"]:
                    parts.append(f"rank association (Kendall tau) {row['tau_min']:+.2f} on "
                                 f"{int(row['n_tau_interval'])} values, none of them a lower bound")
                else:
                    parts.append(f"rank association (Kendall tau) between {row['tau_min']:+.2f} and "
                                 f"{row['tau_max']:+.2f} on {int(row['n_tau_interval'])} values, depending on the "
                                 f"unknown true values behind the lower bounds")
            else:
                parts.append(f"no rank association over the usable values ({row['tau_interval_status']})")
            if row["tau_plain_status"] == TauStatus.OK.value:
                parts.append(f"on the {int(row['n_tau_plain'])} plain values alone tau = {row['tau_plain']:+.2f}; "
                             f"smallest two-sided permutation p attainable with them "
                             f"{_p_text(row['smallest_attainable_p'])} ({row['smallest_attainable_p_kind']})")
            else:
                parts.append(f"no tau on the plain values alone ({row['tau_plain_status']})")
        elif kind == PredictorKind.CATEGORICAL.value:
            parts.append(f"by level: {row['level_listing']}")
            parts.append(f"of {_plural(int(row['n_level_pairs']), 'pair')} of levels with values, "
                         f"{int(row['n_pairs_separated'])} have separated ranges ({row['separated_pairs']}), "
                         f"{int(row['n_pairs_overlap'])} overlap, {int(row['n_pairs_undetermined'])} depend on the "
                         f"unknown true values")
            parts.append(f"cannot be separated from: {row['inseparable_from']}")
            if row["smallest_attainable_p_kind"] == SmallestPKind.ONE_LEVEL_AGAINST_REST.value:
                parts.append(f"no test; the smallest two-sided p one level against the rest could reach on the "
                             f"plain values is {_p_text(row['smallest_attainable_p'])}")
            else:
                parts.append("no test; no level splits the plain values")
        else:
            raise ValueError(f"Unknown predictor kind {kind!r}.")
    if row["verdict"] not in _VERDICT_WORDS:
        raise ValueError(f"Unknown verdict {row['verdict']!r}.")
    return f"{head}: " + "; ".join(parts) + f"; {_VERDICT_WORDS[row['verdict']]}."


_HOW_TO_READ = """\
## How to read

- A *plain value* is a descriptor the map supports. A *lower bound* is a size cut by the edge of the coverage or of
  the scan: the true value is at or above the number. *Indeterminate* values can be off either way and *undefined*
  ones do not exist; both are counted and enter no statistic.
- For a curvature predictor the rank association is Kendall's tau-b. Where lower bounds are present it is given as
  the interval of every value tau can take when each lower bound is replaced by a true value at or above it (no tie
  created). The two ends are attained: the interval is exact, not an outer bound.
- "Smallest attainable p" is what the number of values allows, whatever the data are. No p-value of the data is
  reported: with 11 neurons from 4 participants and type, site and participant entangled, the across-neuron rows
  describe.
- Verdicts. *bounded association*: lower bounds are present and the direction is the same for every completion
  (tau interval on one side of zero, or two levels with separated ranges). *not estimable, too few plain values*:
  fewer plain values than the configured minimum. *not estimable, confounded*: among the neurons with a usable
  value the predictor never varies while another categorical predictor is held fixed. *within-neuron contrast
  available*: enough neurons give the sign of a paired difference between two of their own cells. *describe only*:
  none of the above.
- Within-neuron lines: the difference is the second level minus the first. A lower bound minus a plain value is a
  lower bound of the difference, a plain value minus a lower bound an upper bound; two lower bounds leave it
  indeterminate. The binomial tail treats neurons as independent, which they are not.
- "Sides with a rank p under the ... null": each side of a contrast is one cell of one neuron; its descriptor is
  ranked among the surrogates of the named null of the stage `80_stationarity_null` (equal-tailed two-sided rank p,
  criterion p <= 0.05). The within-touch stationarity null is not a test of spatial tuning: a neuron without any
  spatial tuning whose firing follows the depth of the press departs from it (see `null_calibration.csv` and the
  column `depth_following_validation` written by that stage).
"""


def summary_markdown(table: pd.DataFrame, *, title_cell: tuple[str, str]) -> str:
    """``predictor_outcome_summary.md``: every row of *table* as one line, the main outcomes of *title_cell* first."""
    require_columns(table, ["verdict", "predictor_kind", "is_main_outcome", "is_primary_predictor", "contactor",
                            "subset", "predictor", "outcome"], "The predictor x outcome table")
    lines = ["# Predictor x outcome summary", "",
             "Written by the stage `predictor_outcome` from `predictor_outcome_table.csv`; one line per row of that "
             "table. Do not edit.", "", _HOW_TO_READ,
             "## Verdicts", ""]
    for verdict, count in table["verdict"].value_counts().sort_index().items():
        lines.append(f"- {_VERDICT_WORDS[verdict]}: {_plural(int(count), 'row')}")
    contactor, subset = title_cell
    headline = table[table["is_main_outcome"] & table["is_primary_predictor"]
                     & (((table["predictor_kind"] != PredictorKind.WITHIN_NEURON.value)
                         & (table["contactor"] == contactor) & (table["subset"] == subset))
                        | ((table["predictor_kind"] == PredictorKind.WITHIN_NEURON.value)
                           & (table["predictor"] == "gesture") & (table["contactor"] == contactor)))]
    lines += ["", f"## Headline: main outcomes, contactor {contactor}, subset {subset}; tap against stroke", ""]
    lines += [f"- {summary_line(row)}" for row in headline.to_dict("records")]
    for kind, title in ((PredictorKind.CONTINUOUS.value, "All rows: skin curvature under the RF"),
                        (PredictorKind.CATEGORICAL.value, "All rows: neuron type, site, participant"),
                        (PredictorKind.WITHIN_NEURON.value, "All rows: within-neuron contrasts")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {summary_line(row)}" for row in table[table["predictor_kind"] == kind].to_dict("records")]
    return "\n".join(lines) + "\n"
