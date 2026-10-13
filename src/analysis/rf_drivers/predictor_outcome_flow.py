"""Stage ``predictor_outcome``: the predictor x outcome layer written to ``90_predictor_outcome``.

Reads tables the stages ``descriptive``, ``neurons`` and ``surrogate`` wrote
under the output folder (nothing else, and no experimental data), and writes
only into ``<output_analysed_dir>/90_predictor_outcome``:

* ``predictor_outcome_table.csv``: one row per outcome x predictor x cell;
* ``predictor_outcome_levels.csv``: the levels behind every categorical row;
* ``within_neuron_contrasts.csv``: one row per neuron x contrast x outcome;
* ``neuron_outcome_values.csv``: the values behind the across-neuron rows;
* ``confounding_crosstab.csv`` and ``confounding_pairs.csv``;
* ``predictor_outcome_summary.md``: one plain-word line per row of the table;
* ``figures/``: PNG and PDF, drawn off-screen;
* ``run_manifest.json``: commit, config, settings and the hash of every input.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis.rf_drivers.config import RFDriverConfig
from analysis.rf_drivers.flows import (
    DESCRIPTIVE_CELLS_TABLE, DESCRIPTIVE_DIRNAME, DESCRIPTIVE_TABLE, MANIFEST_FILENAME, NEURON_DIRNAME, NEURON_TABLE,
    SURROGATE_CELLS_TABLE, SURROGATE_DIRNAME, SURROGATE_TABLE, write_manifest,
)
from analysis.rf_drivers.predictor_outcome import (
    PredictorKind, across_neuron_rows, build_predictors, confounding_tables, curvature_predictor_name,
    load_cell_values, load_settings, load_surrogate_table, predictor_outcome_table, summary_markdown,
    within_neuron_contrasts, within_neuron_rows,
)

logger = logging.getLogger(__name__)

PREDICTOR_OUTCOME_DIRNAME = "90_predictor_outcome"
PREDICTOR_OUTCOME_TABLE = "predictor_outcome_table.csv"
PREDICTOR_OUTCOME_LEVELS_TABLE = "predictor_outcome_levels.csv"
WITHIN_NEURON_TABLE = "within_neuron_contrasts.csv"
NEURON_VALUES_TABLE = "neuron_outcome_values.csv"
CONFOUNDING_CROSSTAB_TABLE = "confounding_crosstab.csv"
CONFOUNDING_PAIRS_TABLE = "confounding_pairs.csv"
PREDICTOR_OUTCOME_SUMMARY = "predictor_outcome_summary.md"
PREDICTOR_OUTCOME_FIGURES_DIRNAME = "figures"
_FILES = (PREDICTOR_OUTCOME_TABLE, PREDICTOR_OUTCOME_LEVELS_TABLE, WITHIN_NEURON_TABLE, NEURON_VALUES_TABLE,
          CONFOUNDING_CROSSTAB_TABLE, CONFOUNDING_PAIRS_TABLE, PREDICTOR_OUTCOME_SUMMARY, MANIFEST_FILENAME)


def _required_table(path: Path, stage: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run the stage {stage!r} first.")
    return pd.read_csv(path, low_memory=False)


def _file_stem(text: str) -> str:
    return text.replace(" ", "-").replace(".", "p")


def run_predictor_outcome(config: RFDriverConfig, settings_path: Path, *, overwrite: bool) -> list[Path]:
    """Write the predictor x outcome tables, summary and figures; return the files written.

    Raises when an input table is absent (naming the stage that writes it),
    when a table lacks a needed column, when the neuron table does not hold
    exactly the configured sessions, or when an output file exists and
    ``overwrite`` is false.
    """
    # Imported here: drawing is not needed to build the tables, and pyplot is slow to import.
    from analysis.rf_drivers.figures import save_figure
    from analysis.rf_drivers.predictor_outcome_figures import confounding_figure, outcome_figure

    settings_path = Path(settings_path)
    settings = load_settings(settings_path)
    if not config.data_root.is_dir():
        raise FileNotFoundError(f"data_root does not exist: {config.data_root}")
    descriptive = config.output_dir(DESCRIPTIVE_DIRNAME)
    inputs = {
        "cells": (descriptive / DESCRIPTIVE_CELLS_TABLE, "descriptive"),
        "descriptors": (descriptive / DESCRIPTIVE_TABLE, "descriptive"),
        "neurons": (config.output_dir(NEURON_DIRNAME) / NEURON_TABLE, "neurons"),
        "stationarity": (config.output_dir(SURROGATE_DIRNAME) / SURROGATE_TABLE, "stationarity"),
        "surrogate_cells": (config.output_dir(SURROGATE_DIRNAME) / SURROGATE_CELLS_TABLE, "stationarity"),
    }
    tables = {name: _required_table(path, stage) for name, (path, stage) in inputs.items()}
    neurons = tables["neurons"]
    if "session_id" not in neurons.columns:
        raise ValueError("The neuron table has no column ['session_id']; the predictor x outcome layer needs it.")
    if set(neurons["session_id"]) != set(config.session_ids):
        raise ValueError(f"The neuron table holds sessions {sorted(neurons['session_id'])}, the config "
                         f"{sorted(config.session_ids)}.")
    folder = config.output_dir(PREDICTOR_OUTCOME_DIRNAME)
    figure_folder = folder / PREDICTOR_OUTCOME_FIGURES_DIRNAME
    existing = [str(folder / name) for name in _FILES if (folder / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output file(s) already exist and overwrite is False: {existing}")

    primary_radius = config.curvature.primary_radius_mm
    predictors = build_predictors(neurons, settings, primary_radius_mm=primary_radius,
                                  sensitivity_radii_mm=config.curvature.sensitivity_radii_mm)
    cell_values = load_cell_values(tables["cells"], tables["descriptors"], list(settings.outcomes))
    surrogate = load_surrogate_table(tables["stationarity"], tables["surrogate_cells"])
    across, levels, values = across_neuron_rows(neurons, cell_values, predictors, settings)
    contrasts = within_neuron_contrasts(neurons, cell_values, surrogate, settings)
    table = predictor_outcome_table(across, within_neuron_rows(contrasts, settings))
    crosstab, pairs = confounding_tables(neurons, list(settings.categorical_predictors))
    layer = config.descriptive_maps
    title_cell = (layer.table_contactor, layer.table_subset)
    summary = summary_markdown(table, title_cell=title_cell)

    folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(exist_ok=True)
    written: list[Path] = []
    for name, frame in ((PREDICTOR_OUTCOME_TABLE, table), (PREDICTOR_OUTCOME_LEVELS_TABLE, pd.DataFrame(levels)),
                        (WITHIN_NEURON_TABLE, contrasts), (NEURON_VALUES_TABLE, pd.DataFrame(values)),
                        (CONFOUNDING_CROSSTAB_TABLE, crosstab), (CONFOUNDING_PAIRS_TABLE, pairs)):
        frame.to_csv(folder / name, index=False)
        written.append(folder / name)
    (folder / PREDICTOR_OUTCOME_SUMMARY).write_text(summary, encoding="utf-8")
    written.append(folder / PREDICTOR_OUTCOME_SUMMARY)
    logger.info("[RF drivers] predictor x outcome: %d rows, %d contrast rows.", len(table), len(contrasts))

    # The figures colour by type and mark by site whether or not the settings list them as predictors.
    value_frame = pd.DataFrame(values).drop(columns=["unit_type", "site"], errors="ignore").merge(
        neurons[["session_id", "unit_type", "site"]], on="session_id", how="left", validate="many_to_one")
    quantity = settings.figure_curvature_quantity
    curvature_column = curvature_predictor_name(quantity, primary_radius)
    curvature_label = next(p.label for p in predictors if p.name == curvature_column)
    words = settings.subset_words
    gesture_a, gesture_b = settings.contrast_gesture
    for outcome in settings.main_outcomes:
        mine = value_frame[(value_frame["outcome"] == outcome) & (value_frame["contactor"] == title_cell[0])
                           & (value_frame["subset"] == title_cell[1])]
        gesture = contrasts[(contrasts["outcome"] == outcome) & (contrasts["contrast_family"] == "gesture")
                            & (contrasts["contactor_a"] == title_cell[0])]
        figure = outcome_figure(
            mine, gesture, outcome_label=settings.outcomes[outcome], unit=cell_values.units[outcome],
            curvature_column=curvature_column, curvature_label=curvature_label,
            cell_words=f"{words[title_cell[1]]}, contactor {title_cell[0]}",
            gesture_words=(words[gesture_a], words[gesture_b]), contrast_cell_words=f"contactor {title_cell[0]}")
        written += save_figure(figure, figure_folder, f"outcome_{_file_stem(outcome)}", overwrite=overwrite)
    figure = confounding_figure(neurons, settings.categorical_predictors)
    written += save_figure(figure, figure_folder, "confounding_type_site_participant", overwrite=overwrite)

    continuous = table[table["predictor_kind"] == PredictorKind.CONTINUOUS.value]
    written.append(write_manifest(
        folder, config,
        {"tables": [path for path, _ in inputs.values()], "settings": [settings_path]},
        {"stage": PREDICTOR_OUTCOME_DIRNAME, "settings": repr(settings), "n_table_rows": int(len(table)),
         "n_contrast_rows": int(len(contrasts)),
         "verdict_counts": {str(k): int(v) for k, v in table["verdict"].value_counts().items()},
         "tau_interval_status_counts": {str(k): int(v) for k, v in
                                        continuous["tau_interval_status"].value_counts().items()}}))
    return written
