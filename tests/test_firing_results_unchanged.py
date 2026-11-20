"""The firing results must stay byte-identical now that the map-outcome stage sits beside them.

Three levels, cheapest first:

- the delivered tables' hashes;
- a refit of a sample of curve sets, compared exactly with the delivered tables, importing the new
  modules first so that an import side effect would show;
- a full refit into a temporary folder compared byte by byte. It takes minutes on 8 workers, so it
  runs only with RUN_FULL_FIRING_RERUN=1.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Imported before the firing path on purpose: importing them must change nothing it does.
import analysis.touch_response_curves.group_curves_workflow  # noqa: F401
import analysis.touch_response_curves.group_sentences  # noqa: F401
import analysis.touch_response_curves.group_simulation  # noqa: F401
from analysis.touch_response_curves.curve_config import read_curves_config_file
from analysis.touch_response_curves.curves_workflow import run_touch_response_curves_stage
from analysis.touch_response_curves.run_curves import _fit_curve_set, build_curve_set_tasks
from analysis.touch_response_curves.touch_table import load_touch_table, sha256_of_file

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRING_CONFIG = REPO_ROOT / "configs" / "touch_response_curves.yaml"
DELIVERED = Path(
    ""
    "4_analysed - backup - 2026-11-04/4_cross/10_touch_response_curves_valid"
)
DELIVERED_SHA256 = {
    "curve_fits.parquet": "2e61b1a4a12bafad0115bebcc9a445a009f75f2d3b1a22ebbf87155d0d2daba8",
    "curve_summary.csv": "f285056e67024b4bf397eb89a823e3f0e5b9a65fd65ffe244d8096d709475653",
    "excluded_touches.csv": "026ebd6d0bf956b0de3bb1e3acd1e730d818a4ba560428de4ce82cff9a317bbf",
    "run_meta.json": "1118605c8489ffc503af505067d1ffc94746acc4f522582f73732388fb774569",
    "sentences.md": "7baee200e654037c5c654318547f82976ce38d424b7a0e9927a925e7fc52c90b",
    "tally.csv": "c5cdc3eac11fa46605f97bf60d30334e7aff317b4b06124cab26a65215731a92",
}
REFITTED_NEURONS_AND_CONTACTS = (("ST16-02", "tap"), ("ST16-05", "tap"))


@pytest.fixture(autouse=True)
def delivered_run_must_exist():
    if not DELIVERED.is_dir():
        raise FileNotFoundError(f"Delivered run not found: {DELIVERED}")


@pytest.mark.parametrize("name", list(DELIVERED_SHA256))
def test_delivered_firing_tables_are_byte_identical(name):
    assert sha256_of_file(DELIVERED / name) == DELIVERED_SHA256[name]


def test_refit_of_a_sample_matches_the_delivered_tables_exactly():
    config = read_curves_config_file(FIRING_CONFIG)
    table = load_touch_table(config.touch_table_path, config.expectation)
    tasks = build_curve_set_tasks(table, config.columns)
    delivered_fits = pd.read_parquet(DELIVERED / "curve_fits.parquet")
    chosen = [
        task
        for task in tasks
        if (task.neuron_id, task.contact_type) in REFITTED_NEURONS_AND_CONTACTS
        and task.outcome == "mean_core_firing"
        and 0 < task.x.size < 40
    ]
    assert chosen, "The sample must hold curve sets"
    for task in chosen:
        summary, rows = _fit_curve_set(task, config.fit_settings)
        for row in rows:
            match = delivered_fits[
                (delivered_fits["neuron_id"] == task.neuron_id)
                & (delivered_fits["contact_type"] == task.contact_type)
                & (delivered_fits["outcome"] == task.outcome)
                & (delivered_fits["dimension"] == task.dimension)
                & (delivered_fits["shape"] == row["shape"])
            ]
            assert len(match) == 1
            stored = match.iloc[0]
            assert row["status"] == stored["status"]
            assert row["is_named_shape"] == stored["is_named_shape"]
            for column in ("fitted_r2", "held_out_r2_mean", "held_out_r2_standard_error"):
                value = row[column]
                if value is None:
                    assert np.isnan(stored[column])
                else:
                    assert value == stored[column], f"{task.neuron_id} {task.dimension} {row['shape']} {column}"


@pytest.mark.skipif(os.environ.get("RUN_FULL_FIRING_RERUN") != "1", reason="Takes minutes: set RUN_FULL_FIRING_RERUN=1")
def test_full_refit_is_byte_identical_to_the_delivered_tables(tmp_path):
    config = read_curves_config_file(FIRING_CONFIG)
    config = replace(config, compute=replace(config.compute, n_workers=8))
    output_dir = tmp_path / "firing_rerun"
    run_touch_response_curves_stage(config, output_dir, force_processing=False)
    for name in ("curve_fits.parquet", "curve_summary.csv", "excluded_touches.csv", "sentences.md", "tally.csv"):
        assert sha256_of_file(output_dir / name) == DELIVERED_SHA256[name], name
