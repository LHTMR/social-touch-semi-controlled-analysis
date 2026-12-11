"""Read configs/touch_response_group_curves.yaml into the settings each module takes.

Every key is required and an unknown key raises, because no module holds a default. Call this
from entry points only. The other modules receive plain settings objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from analysis.touch_response_curves.curve_config import (
    _raise_unless_exact_keys,
    _section,
    _to_plain_data,
)
from analysis.touch_response_curves.curve_description import BehaviourThresholds, CoverageSettings
from analysis.touch_response_curves.curve_shapes import SolverSettings
from analysis.touch_response_curves.group_simulation import SimulationSettings, SimulationStopRule
from analysis.touch_response_curves.group_table import GroupTableExpectation, TouchColumns
from analysis.touch_response_curves.retired_velocity import raise_if_retired_velocity
from analysis.touch_response_curves.run_curves import ComputeSettings
from analysis.touch_response_curves.run_group_curves import (
    GroupCurveColumns,
    GroupDimension,
    GroupFitSettings,
    GroupOutcome,
)
from analysis.touch_response_curves.tally import SentenceSettings, StrengthBands


@dataclass(frozen=True)
class GroupCurvesConfig:
    """The parsed config, as the settings objects of each module."""

    groups_outcomes_path: Path
    groups_run_meta_path: Path
    groups_checks_path: Path
    touch_table_path: Path
    touch_table_sha256: str
    expectation: GroupTableExpectation
    touch_columns: TouchColumns
    columns: GroupCurveColumns
    fit_settings: GroupFitSettings
    compute: ComputeSettings
    bands: StrengthBands
    sentences: SentenceSettings
    simulation: SimulationSettings
    touch_describing_outcomes: tuple[str, ...]
    as_plain_data: Mapping[str, Any]


_TOP_LEVEL_KEYS = (
    "input",
    "expected",
    "outcomes",
    "dimensions",
    "shapes",
    "solver",
    "behaviour_words",
    "sigmoid_name",
    "coverage",
    "compute",
    "tally",
    "sentences",
    "simulation",
)
_OUTCOME_KEYS = ("column", "label", "expected_blank", "value_uses_all_touch_reference", "describes_the_touches")
_DIMENSION_KEYS = ("key", "label", "unit", "range_decimals", "column", "touch_columns")


def parse_group_curves_config(raw: Mapping) -> GroupCurvesConfig:
    """Return the settings of a plain-data config, or raise on a missing or unknown key."""
    raise_if_retired_velocity(raw, "group curves config")
    _raise_unless_exact_keys(raw, _TOP_LEVEL_KEYS, "top level")
    source = _section(
        raw,
        "input",
        (
            "groups_outcomes_path",
            "groups_outcomes_sha256",
            "groups_run_meta_path",
            "groups_checks_path",
            "touch_table_path",
            "touch_table_sha256",
            "group_key_column",
            "neuron_column",
            "contact_type_column",
            "members_column",
            "n_touches_column",
            "outcome_status_prefix",
            "touch_neuron_column",
            "touch_contact_type_column",
            "touch_number_column",
        ),
    )
    expected = _section(raw, "expected", ("n_groups", "n_neurons", "contact_types", "n_curve_sets"))
    contact_types = tuple(expected["contact_types"])
    for outcome in raw["outcomes"]:
        _raise_unless_exact_keys(outcome, _OUTCOME_KEYS, f"outcome {outcome.get('column')}")
    for dimension in raw["dimensions"]:
        _raise_unless_exact_keys(dimension, _DIMENSION_KEYS, f"dimension {dimension.get('key')}")
        _raise_unless_exact_keys(dimension["touch_columns"], contact_types, f"dimension {dimension['key']} touch columns")

    expectation = GroupTableExpectation(
        sha256=source["groups_outcomes_sha256"],
        n_groups=expected["n_groups"],
        n_neurons=expected["n_neurons"],
        contact_types=contact_types,
        group_key_column=source["group_key_column"],
        neuron_column=source["neuron_column"],
        contact_type_column=source["contact_type_column"],
        members_column=source["members_column"],
        n_touches_column=source["n_touches_column"],
        outcome_status_prefix=source["outcome_status_prefix"],
        blank_counts_per_outcome={item["column"]: item["expected_blank"] for item in raw["outcomes"]},
        x_columns=tuple(item["column"] for item in raw["dimensions"]),
    )
    touch_columns = TouchColumns(
        neuron=source["touch_neuron_column"],
        contact_type=source["touch_contact_type_column"],
        touch=source["touch_number_column"],
        x_by_contact_type={item["column"]: dict(item["touch_columns"]) for item in raw["dimensions"]},
    )
    columns = GroupCurveColumns(
        outcomes=tuple(GroupOutcome(item["column"], item["column"]) for item in raw["outcomes"]),
        dimensions=tuple(GroupDimension(item["key"], item["column"], item["unit"]) for item in raw["dimensions"]),
        n_curve_sets=expected["n_curve_sets"],
    )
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
    fit_settings = GroupFitSettings(
        shape_names=tuple(raw["shapes"]),
        solver=SolverSettings(solver["max_evaluations"], solver["relative_tolerance"]),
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
        raw, "sentences", ("strength_decimals", "behaviour_phrases", "sigmoid_name_text", "forbidden_terms")
    )
    simulation = _section(
        raw,
        "simulation",
        (
            "units",
            "seed",
            "n_noise_runs",
            "n_shape_runs",
            "signal_shares",
            "dimensions_per_run",
            "exponential_exponent_span",
            "sigmoid_width_as_share_of_central_range",
            "stop_if_noise_median_top_score_above",
            "stop_if_noise_flat_named_share_below",
        ),
    )
    return GroupCurvesConfig(
        groups_outcomes_path=Path(source["groups_outcomes_path"]),
        groups_run_meta_path=Path(source["groups_run_meta_path"]),
        groups_checks_path=Path(source["groups_checks_path"]),
        touch_table_path=Path(source["touch_table_path"]),
        touch_table_sha256=source["touch_table_sha256"],
        expectation=expectation,
        touch_columns=touch_columns,
        columns=columns,
        fit_settings=fit_settings,
        compute=ComputeSettings(**compute),
        bands=StrengthBands(
            edges=tuple(tally["strength_band_edges"]),
            labels=tuple(tally["strength_band_labels"]),
            columns=tuple(tally["strength_band_columns"]),
        ),
        sentences=SentenceSettings(
            outcome_labels={item["column"]: item["label"] for item in raw["outcomes"]},
            dimension_labels={item["key"]: item["label"] for item in raw["dimensions"]},
            dimension_units={item["key"]: item["unit"] for item in raw["dimensions"]},
            range_decimals={item["key"]: item["range_decimals"] for item in raw["dimensions"]},
            strength_decimals=sentences["strength_decimals"],
            behaviour_phrases=dict(sentences["behaviour_phrases"]),
            sigmoid_name_text=sentences["sigmoid_name_text"],
            forbidden_terms=tuple(sentences["forbidden_terms"]),
        ),
        simulation=SimulationSettings(
            units=tuple((item["neuron"], item["contact_type"]) for item in simulation["units"]),
            seed=simulation["seed"],
            n_noise_runs=simulation["n_noise_runs"],
            n_shape_runs=simulation["n_shape_runs"],
            signal_shares=tuple(simulation["signal_shares"]),
            dimensions_per_run=simulation["dimensions_per_run"],
            exponential_exponent_span=simulation["exponential_exponent_span"],
            sigmoid_width_as_share_of_central_range=simulation["sigmoid_width_as_share_of_central_range"],
            stop_rule=SimulationStopRule(
                noise_median_top_score_above=simulation["stop_if_noise_median_top_score_above"],
                noise_flat_named_share_below=simulation["stop_if_noise_flat_named_share_below"],
            ),
        ),
        touch_describing_outcomes=tuple(item["column"] for item in raw["outcomes"] if item["describes_the_touches"]),
        as_plain_data=raw,
    )


def read_group_curves_config_file(path: Path) -> GroupCurvesConfig:
    """Read and parse the YAML config. Entry points only."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Group curves config not found: {path}")
    return parse_group_curves_config(_to_plain_data(YAML(typ="rt").load(path.read_text(encoding="utf-8"))))
