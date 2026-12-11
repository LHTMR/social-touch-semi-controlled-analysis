"""Read configs/touch_response_curves.yaml into the settings each module takes.

Every key is required and an unknown key raises, because no module holds a default. Call
this from entry points only. The other modules receive plain settings objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from analysis.touch_response_curves.curve_description import BehaviourThresholds, CoverageSettings
from analysis.touch_response_curves.curve_scoring import SplitSettings
from analysis.touch_response_curves.curve_shapes import SolverSettings
from analysis.touch_response_curves.retired_velocity import raise_if_retired_velocity
from analysis.touch_response_curves.run_curves import (
    ComputeSettings,
    CurveFitSettings,
    CurveTableColumns,
    DimensionColumns,
    OutcomeColumn,
)
from analysis.touch_response_curves.tally import SentenceSettings, StrengthBands
from analysis.touch_response_curves.touch_table import TouchTableExpectation, XColumnExpectation


@dataclass(frozen=True)
class CurvesConfig:
    """The parsed config, as the settings objects of each module."""

    touch_table_path: Path
    no_contact_touches_path: Path
    expectation: TouchTableExpectation
    columns: CurveTableColumns
    fit_settings: CurveFitSettings
    compute: ComputeSettings
    bands: StrengthBands
    sentences: SentenceSettings
    as_plain_data: Mapping[str, Any]


def _to_plain_data(value: Any) -> Any:
    """Turn ruamel's round-trip containers and scalars into builtin types."""
    if isinstance(value, Mapping):
        return {str(key): _to_plain_data(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_to_plain_data(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        return str(value)
    raise ValueError(f"Unexpected config value of type {type(value)}: {value!r}")


def _section(parent: Mapping, name: str, keys: tuple[str, ...]) -> Mapping:
    """Return ``parent[name]``, raising unless it holds exactly the given keys."""
    if name not in parent:
        raise ValueError(f"Config is missing section {name!r}; present: {sorted(parent)}")
    section = parent[name]
    _raise_unless_exact_keys(section, keys, name)
    return section


def _raise_unless_exact_keys(section: Mapping, keys: tuple[str, ...], name: str) -> None:
    if not isinstance(section, Mapping):
        raise ValueError(f"Config {name!r} must be a mapping, got {section!r}")
    missing = sorted(set(keys) - set(section))
    unknown = sorted(set(section) - set(keys))
    if missing or unknown:
        raise ValueError(f"Config {name!r}: missing keys {missing}, unknown keys {unknown}")


_TOP_LEVEL_KEYS = (
    "input",
    "expected",
    "outcomes",
    "dimensions",
    "shapes",
    "splits",
    "seed",
    "solver",
    "behaviour_words",
    "sigmoid_name",
    "coverage",
    "compute",
    "tally",
    "sentences",
)
_OUTCOME_KEYS = ("key", "column", "label", "expected_blank")
_DIMENSION_KEYS = (
    "key",
    "label",
    "unit",
    "range_decimals",
    "columns",
    "expected_blank",
    "expected_non_positive",
)


def parse_curves_config(raw: Mapping) -> CurvesConfig:
    """Return the settings of a plain-data config, or raise on a missing or unknown key."""
    raise_if_retired_velocity(raw, "touch response curves config")
    _raise_unless_exact_keys(raw, _TOP_LEVEL_KEYS, "top level")
    source = _section(
        raw,
        "input",
        (
            "touch_table_path",
            "touch_table_sha256",
            "no_contact_touches_path",
            "touch_id_column",
            "neuron_column",
            "contact_type_column",
        ),
    )
    expected = _section(
        raw, "expected", ("n_touches", "n_neurons", "contact_types", "n_no_contact_touches", "n_curve_sets")
    )
    contact_types = tuple(expected["contact_types"])

    for outcome in raw["outcomes"]:
        _raise_unless_exact_keys(outcome, _OUTCOME_KEYS, f"outcome {outcome.get('key')}")
    for dimension in raw["dimensions"]:
        _raise_unless_exact_keys(dimension, _DIMENSION_KEYS, f"dimension {dimension.get('key')}")
        for per_contact_type in ("columns", "expected_blank", "expected_non_positive"):
            _raise_unless_exact_keys(
                dimension[per_contact_type], contact_types, f"dimension {dimension['key']} {per_contact_type}"
            )

    expectation = TouchTableExpectation(
        sha256=source["touch_table_sha256"],
        n_touches=expected["n_touches"],
        n_neurons=expected["n_neurons"],
        contact_types=contact_types,
        touch_id_column=source["touch_id_column"],
        neuron_column=source["neuron_column"],
        contact_type_column=source["contact_type_column"],
        blank_counts_per_outcome={item["column"]: item["expected_blank"] for item in raw["outcomes"]},
        x_columns=tuple(
            XColumnExpectation(
                contact_type=contact_type,
                column=dimension["columns"][contact_type],
                n_blank=dimension["expected_blank"][contact_type],
                n_non_positive=dimension["expected_non_positive"][contact_type],
            )
            for dimension in raw["dimensions"]
            for contact_type in contact_types
        ),
        n_no_contact_touches=expected["n_no_contact_touches"],
    )
    columns = CurveTableColumns(
        touch_id=source["touch_id_column"],
        neuron=source["neuron_column"],
        contact_type=source["contact_type_column"],
        outcomes=tuple(OutcomeColumn(item["key"], item["column"]) for item in raw["outcomes"]),
        dimensions=tuple(
            DimensionColumns(item["key"], item["unit"], dict(item["columns"])) for item in raw["dimensions"]
        ),
        contact_types=contact_types,
        n_curve_sets=expected["n_curve_sets"],
    )

    splits = _section(raw, "splits", ("n_folds", "n_repeats"))
    solver = _section(raw, "solver", ("max_evaluations", "relative_tolerance"))
    words = _section(
        raw,
        "behaviour_words",
        ("interior_extreme_share", "quiet_quarter_share", "lower_percentile", "upper_percentile", "grid_points"),
    )
    sigmoid_name = _section(raw, "sigmoid_name", ("transition_half_widths",))
    coverage = _section(
        raw, "coverage", ("lower_percentile", "upper_percentile", "n_bins", "sparse_share", "points_per_bin")
    )
    fit_settings = CurveFitSettings(
        shape_names=tuple(raw["shapes"]),
        splits=SplitSettings(splits["n_folds"], splits["n_repeats"]),
        solver=SolverSettings(solver["max_evaluations"], solver["relative_tolerance"]),
        seed=raw["seed"],
        thresholds=BehaviourThresholds(**words),
        coverage=CoverageSettings(
            lower_percentile=coverage["lower_percentile"],
            upper_percentile=coverage["upper_percentile"],
            n_bins=coverage["n_bins"],
            sparse_share=coverage["sparse_share"],
        ),
        coverage_points_per_bin=coverage["points_per_bin"],
        sigmoid_transition_half_widths=sigmoid_name["transition_half_widths"],
    )

    compute = _section(raw, "compute", ("n_workers", "idle_priority", "blas_threads_per_worker"))
    tally = _section(raw, "tally", ("strength_band_edges", "strength_band_labels", "strength_band_columns"))
    sentences = _section(
        raw,
        "sentences",
        ("strength_decimals", "behaviour_phrases", "sigmoid_name_text", "forbidden_terms"),
    )
    return CurvesConfig(
        touch_table_path=Path(source["touch_table_path"]),
        no_contact_touches_path=Path(source["no_contact_touches_path"]),
        expectation=expectation,
        columns=columns,
        fit_settings=fit_settings,
        compute=ComputeSettings(**compute),
        bands=StrengthBands(
            edges=tuple(tally["strength_band_edges"]),
            labels=tuple(tally["strength_band_labels"]),
            columns=tuple(tally["strength_band_columns"]),
        ),
        sentences=SentenceSettings(
            outcome_labels={item["key"]: item["label"] for item in raw["outcomes"]},
            dimension_labels={item["key"]: item["label"] for item in raw["dimensions"]},
            dimension_units={item["key"]: item["unit"] for item in raw["dimensions"]},
            range_decimals={item["key"]: item["range_decimals"] for item in raw["dimensions"]},
            strength_decimals=sentences["strength_decimals"],
            behaviour_phrases=dict(sentences["behaviour_phrases"]),
            sigmoid_name_text=sentences["sigmoid_name_text"],
            forbidden_terms=tuple(sentences["forbidden_terms"]),
        ),
        as_plain_data=raw,
    )


def read_curves_config_file(path: Path) -> CurvesConfig:
    """Read and parse the YAML config. Entry points only."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Touch response curves config not found: {path}")
    return parse_curves_config(_to_plain_data(YAML(typ="rt").load(path.read_text(encoding="utf-8"))))
