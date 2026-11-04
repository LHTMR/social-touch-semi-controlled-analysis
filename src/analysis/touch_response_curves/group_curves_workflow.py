"""Run the map-outcome stage: input → fits → naming → tally → sentences → sentence check.

Unlike the firing stage there is no idempotency here: the output folder must not exist, because
nothing may overwrite an earlier result. The naming step can be run again on a finished folder
with no refit. Simulation units are also built here, from the same validated tables.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.touch_response_curves.group_curve_config import GroupCurvesConfig
from analysis.touch_response_curves.group_output_names import ALL_OUTPUT_FILENAMES, CURVE_FITS_FILENAME
from analysis.touch_response_curves.group_sentences import (
    check_group_sentences_against_tables,
    write_group_tally_and_sentences,
)
from analysis.touch_response_curves.group_simulation import SimulationUnit
from analysis.touch_response_curves.group_table import (
    load_group_table,
    load_touches_of_groups,
    members_of_groups,
    overlap_matrix,
    raise_unless_groups_match_touches,
    values_of_members,
)
from analysis.touch_response_curves.run_group_curves import (
    build_group_curve_set_tasks,
    excluded_groups_table,
    fit_all_group_curve_sets,
    fit_stage_tables,
    name_curve_sets,
    name_from_stored_fit_tables,
    update_run_meta_after_naming,
    write_excluded_groups,
    write_fit_stage_tables,
    write_named_tables,
    write_run_meta,
)
from analysis.touch_response_curves.touch_table import sha256_of_file


def load_validated_inputs(config: GroupCurvesConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the group and touch tables, hash checked and consistent with each other."""
    groups = load_group_table(config.groups_outcomes_path, config.expectation)
    touches = load_touches_of_groups(config.touch_table_path, config.touch_table_sha256, config.touch_columns)
    raise_unless_groups_match_touches(groups, touches, config.expectation, config.touch_columns)
    return groups, touches


def read_input_records(config: GroupCurvesConfig) -> dict[str, Any]:
    """Return what the input's own run_meta.json and checks.json say, raising if they disagree with it."""
    with open(config.groups_checks_path, encoding="utf-8") as handle:
        checks = json.load(handle)
    with open(config.groups_run_meta_path, encoding="utf-8") as handle:
        run_meta = json.load(handle)
    if checks["rows"] != config.expectation.n_groups or not checks["keys_unique"]:
        raise ValueError(f"{config.groups_checks_path}: {checks['rows']} rows, unique {checks['keys_unique']}")
    if checks["group_members_not_valid"] != 0 or checks["invalid_in_a_group"] != 0:
        raise ValueError(f"{config.groups_checks_path}: a group holds touches that are not valid")
    return {
        "checks_sha256": sha256_of_file(config.groups_checks_path),
        "run_meta_sha256": sha256_of_file(config.groups_run_meta_path),
        "checks": checks,
        "method": run_meta["method"],
        "reference_definition": run_meta["reference"]["definition"],
        "modules_same_as_validation": run_meta["modules_same_as_validation"],
        "date": run_meta["date"],
    }


def simulation_units(config: GroupCurvesConfig, groups: pd.DataFrame, touches: pd.DataFrame) -> list[list[SimulationUnit]]:
    """Return, per configured neuron × contact type and per dimension, its real groups and touches."""
    expectation = config.expectation
    units = []
    for neuron, contact_type in config.simulation.units:
        unit_rows = groups[
            (groups[expectation.neuron_column] == neuron) & (groups[expectation.contact_type_column] == contact_type)
        ]
        if unit_rows.empty:
            raise ValueError(f"No groups for simulation unit {neuron} {contact_type}")
        members = members_of_groups(unit_rows, expectation)
        touch_numbers = sorted({touch for group in members for touch in group})
        position = {touch: index for index, touch in enumerate(touch_numbers)}
        membership = np.zeros((len(members), len(touch_numbers)))
        for index, group in enumerate(members):
            membership[index, [position[touch] for touch in group]] = 1.0
        overlap = overlap_matrix(members)
        per_dimension = []
        for dimension in config.columns.dimensions:
            touch_column = config.touch_columns.x_by_contact_type[dimension.column][contact_type]
            per_dimension.append(
                SimulationUnit(
                    neuron=neuron,
                    contact_type=contact_type,
                    dimension=dimension.key,
                    touch_x=values_of_members(touches, neuron, contact_type, tuple(touch_numbers), touch_column),
                    group_x=unit_rows[dimension.column].to_numpy(dtype=float),
                    membership=membership,
                    overlap=overlap,
                )
            )
        units.append(per_dimension)
    return units


def run_group_curves_stage(config: GroupCurvesConfig, output_dir: Path) -> list[Path]:
    """Run the whole stage into a new folder and return the paths of its outputs."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output folder already exists: {output_dir}")
    groups, _ = load_validated_inputs(config)
    records = read_input_records(config)
    hashes = {
        "groups_outcomes": config.expectation.sha256,
        "touch_table": config.touch_table_sha256,
    }
    tasks = build_group_curve_set_tasks(groups, config.expectation, config.columns)
    curve_sets, shape_rows, per_group = fit_all_group_curve_sets(tasks, config.fit_settings, config.compute)
    set_table, shape_table, error_table = fit_stage_tables(curve_sets, shape_rows, per_group)

    # The folder appears only once every fit is done. Its fit-step tables go first, so a failure
    # in the naming step costs no refit.
    output_dir.mkdir(parents=True)
    write_fit_stage_tables(output_dir, set_table, shape_table, error_table)
    write_excluded_groups(output_dir, excluded_groups_table(groups, config.expectation, config.columns))
    summary, fits = name_curve_sets(set_table, shape_table, error_table)
    write_named_tables(output_dir, summary, fits)
    write_run_meta(output_dir, summary, fits, hashes, records, len(groups), config.as_plain_data)
    write_group_tally_and_sentences(output_dir, config.bands, config.sentences, config.touch_describing_outcomes)
    counts = check_group_sentences_against_tables(
        output_dir, config.bands, config.sentences, config.touch_describing_outcomes
    )
    print(f"[group curves] Sentence check passed: {counts}", flush=True)
    return [output_dir / name for name in ALL_OUTPUT_FILENAMES]


def rename_from_stored_errors(config: GroupCurvesConfig, output_dir: Path) -> Mapping[str, Any]:
    """Run the naming step again on a finished folder and rewrite the tables that hang on it.

    Nothing is fitted. Raises if the stored per-group errors change.
    """
    output_dir = Path(output_dir)
    stored = output_dir / "held_out_per_group.parquet"
    hash_before = sha256_of_file(stored)
    summary, fits = name_from_stored_fit_tables(output_dir)
    write_named_tables(output_dir, summary, fits)
    update_run_meta_after_naming(output_dir, summary, fits, config.as_plain_data)
    write_group_tally_and_sentences(output_dir, config.bands, config.sentences, config.touch_describing_outcomes)
    counts = check_group_sentences_against_tables(
        output_dir, config.bands, config.sentences, config.touch_describing_outcomes
    )
    hash_after = sha256_of_file(stored)
    if hash_after != hash_before:
        raise RuntimeError(f"{stored} changed during naming: {hash_before} to {hash_after}")
    return {"held_out_per_group_sha256": hash_after, "curve_fits_sha256": sha256_of_file(output_dir / CURVE_FITS_FILENAME), **counts}
