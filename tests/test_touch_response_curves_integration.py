"""A small simulated table through input → fits → summary → tally → sentences → check."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves.curve_config import parse_curves_config, read_curves_config_file
from analysis.touch_response_curves.curves_workflow import run_touch_response_curves_stage
from analysis.touch_response_curves.sentence_check import (
    SentenceMismatch,
    check_sentences_against_tables,
)
from analysis.touch_response_curves.touch_table import sha256_of_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "configs" / "touch_response_curves.yaml"
N_FEW_TOUCHES = 3


def simulated_table() -> pd.DataFrame:
    """Two neurons × tap and stroke. N1 stroke firing rises steeply with speed."""
    rng = np.random.default_rng(7)
    rows = []
    for neuron in ("N1", "N2"):
        for contact_type in ("tap", "stroke"):
            for index in range(60):
                speed = float(rng.uniform(5, 200))
                depth = float(rng.uniform(0.5, 6))
                area = float(rng.uniform(20, 900))
                signal = 0.5 * speed if (neuron, contact_type) == ("N1", "stroke") else 0.0
                firing = float(max(0.0, 40 + signal + rng.normal(0, 4)))
                rows.append(
                    {
                        "touch_id": f"{neuron}_{contact_type}_{index}",
                        "neuron_id": neuron,
                        "contact_type": contact_type,
                        "approach": speed,
                        "tangential": speed,
                        "depth": depth,
                        "area": area,
                        "firing": firing,
                        "sparse_firing": firing,
                    }
                )
    table = pd.DataFrame(rows)
    # One tap at or below 0 speed, and one blank speed.
    table.loc[0, "approach"] = -3.0
    table.loc[1, "approach"] = np.nan
    # N2 tap keeps only a few touches for the sparse outcome: too few for 5 folds.
    keep_sparse = (table.neuron_id == "N2") & (table.contact_type == "tap") & (
        table.touch_id.str.split("_").str[-1].astype(int) < N_FEW_TOUCHES
    )
    is_n2_tap = (table.neuron_id == "N2") & (table.contact_type == "tap")
    table.loc[is_n2_tap & ~keep_sparse, "sparse_firing"] = np.nan
    return table


def raw_config(table_path: Path, no_contact_path: Path, n_workers: int = 1) -> dict:
    return {
        "input": {
            "touch_table_path": str(table_path),
            "touch_table_sha256": sha256_of_file(table_path),
            "no_contact_touches_path": str(no_contact_path),
            "touch_id_column": "touch_id",
            "neuron_column": "neuron_id",
            "contact_type_column": "contact_type",
        },
        "expected": {
            "n_touches": 240,
            "n_neurons": 2,
            "contact_types": ["tap", "stroke"],
            "n_no_contact_touches": 1,
            "n_curve_sets": 2 * 2 * 2 * 3,
        },
        "outcomes": [
            {"key": "firing", "column": "firing", "label": "mean firing", "expected_blank": 0},
            {"key": "sparse", "column": "sparse_firing", "label": "sparse firing", "expected_blank": 57},
        ],
        "dimensions": [
            {
                "key": "velocity",
                "label": "velocity",
                "unit": "mm/s",
                "range_decimals": 0,
                "columns": {"tap": "approach", "stroke": "tangential"},
                "expected_blank": {"tap": 1, "stroke": 0},
                "expected_non_positive": {"tap": 1, "stroke": 0},
            },
            {
                "key": "depth",
                "label": "depth",
                "unit": "mm",
                "range_decimals": 2,
                "columns": {"tap": "depth", "stroke": "depth"},
                "expected_blank": {"tap": 0, "stroke": 0},
                "expected_non_positive": {"tap": 0, "stroke": 0},
            },
            {
                "key": "area",
                "label": "area",
                "unit": "mm²",
                "range_decimals": 1,
                "columns": {"tap": "area", "stroke": "area"},
                "expected_blank": {"tap": 0, "stroke": 0},
                "expected_non_positive": {"tap": 0, "stroke": 0},
            },
        ],
        "shapes": ["flat", "linear", "logarithmic", "quadratic", "exponential", "sigmoid"],
        "splits": {"n_folds": 5, "n_repeats": 3},
        "seed": 11,
        "solver": {"max_evaluations": 1000, "relative_tolerance": 1e-6},
        "behaviour_words": {
            "interior_extreme_share": 0.25,
            "quiet_quarter_share": 0.10,
            "lower_percentile": 5.0,
            "upper_percentile": 95.0,
            "grid_points": 101,
        },
        "sigmoid_name": {"transition_half_widths": 2.0},
        "coverage": {
            "lower_percentile": 1.0,
            "upper_percentile": 99.0,
            "n_bins": 10,
            "sparse_share": 0.02,
            "points_per_bin": 10,
        },
        "compute": {"n_workers": n_workers, "idle_priority": True, "blas_threads_per_worker": 1},
        "tally": {
            "strength_band_edges": [0.10, 0.25, 0.50],
            "strength_band_labels": ["under 10%", "10–25%", "25–50%", "over 50%"],
            "strength_band_columns": ["under_10", "from_10_to_25", "from_25_to_50", "over_50"],
        },
        "sentences": {
            "strength_decimals": 1,
            "behaviour_phrases": read_curves_config_file(SHIPPED_CONFIG).sentences.behaviour_phrases,
            "sigmoid_name_text": "sigmoidal",
            "forbidden_terms": ["cell", "cells", "neuron type", "neuron types"],
        },
    }


@pytest.fixture(scope="module")
def input_files(tmp_path_factory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("input")
    table_path = folder / "touches.csv"
    simulated_table().to_csv(table_path, index=False)
    no_contact_path = folder / "no_contact.csv"
    pd.DataFrame(
        {
            "touch_id": ["N1_tap_999"],
            "neuron_id": ["N1"],
            "contact_type": ["tap"],
            "reason": ["no contact detected"],
        }
    ).to_csv(no_contact_path, index=False)
    return table_path, no_contact_path


@pytest.fixture(scope="module")
def run_folder(input_files, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("run") / "outputs"
    config = parse_curves_config(raw_config(*input_files))
    run_touch_response_curves_stage(config, folder, force_processing=False)
    return folder


def config_of(input_files, **changes):
    return parse_curves_config(raw_config(*input_files, **changes))


def test_every_curve_set_has_a_summary_row_and_six_fit_rows(run_folder):
    summary = pd.read_csv(run_folder / "curve_summary.csv")
    fits = pd.read_parquet(run_folder / "curve_fits.parquet")
    assert len(summary) == 24
    assert len(fits) == 24 * 6
    assert summary["status"].notna().all()
    assert fits["status"].notna().all()


def test_known_signal_is_found_with_its_words_and_strength(run_folder):
    summary = pd.read_csv(run_folder / "curve_summary.csv")
    row = summary[
        (summary.neuron_id == "N1")
        & (summary.contact_type == "stroke")
        & (summary.outcome == "firing")
        & (summary.dimension == "velocity")
    ].iloc[0]
    assert row.status == "scored"
    assert row.best_shape_held_out_r2 > 0.9
    assert row.words.startswith("rises")
    assert row.n_touches == 60


def test_touches_at_or_below_zero_leave_velocity_curves_only(run_folder):
    summary = pd.read_csv(run_folder / "curve_summary.csv")
    tap = summary[(summary.neuron_id == "N1") & (summary.contact_type == "tap") & (summary.outcome == "firing")]
    n_by_dimension = dict(zip(tap.dimension, tap.n_touches))
    assert n_by_dimension == {"velocity": 58, "depth": 60, "area": 60}
    velocity = tap[tap.dimension == "velocity"].iloc[0]
    assert velocity.n_no_x_value == 1
    assert velocity.n_x_not_positive == 1


def test_too_few_touches_is_a_recorded_status_with_a_reason_and_a_sentence(run_folder):
    summary = pd.read_csv(run_folder / "curve_summary.csv")
    row = summary[
        (summary.neuron_id == "N2")
        & (summary.contact_type == "tap")
        & (summary.outcome == "sparse")
        & (summary.dimension == "depth")
    ].iloc[0]
    assert row.status == "too_few_touches_for_folds"
    assert row.reason == f"{N_FEW_TOUCHES} touches cannot fill 5 folds"
    sentences = (run_folder / "sentences.md").read_text(encoding="utf-8")
    assert (
        f"N2 × tap: sparse firing against depth has no result: too_few_touches_for_folds "
        f"({N_FEW_TOUCHES} touches cannot fill 5 folds), n = {N_FEW_TOUCHES}." in sentences
    )


def test_excluded_touches_are_listed_with_their_scope(run_folder):
    excluded = pd.read_csv(run_folder / "excluded_touches.csv")
    assert set(excluded["left_out_of"]) == {"all curves", "velocity curves"}
    assert excluded.loc[excluded.left_out_of == "all curves", "touch_id"].tolist() == ["N1_tap_999"]
    velocity = excluded[excluded.left_out_of == "velocity curves"]
    assert sorted(velocity["touch_id"]) == ["N1_tap_0", "N1_tap_1"]


def test_tally_has_one_row_per_outcome_contact_type_and_dimension(run_folder):
    tally = pd.read_csv(run_folder / "tally.csv")
    assert len(tally) == 2 * 2 * 3
    assert (tally["n_curve_sets"] == 2).all()
    band_columns = [name for name in tally.columns if name.startswith("band_")]
    assert (tally[band_columns].sum(axis=1) == tally["n_scored"]).all()


def test_run_meta_records_hash_seed_config_and_versions(run_folder, input_files):
    meta = json.loads((run_folder / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["input_sha256"] == sha256_of_file(input_files[0])
    assert meta["seed"] == 11
    assert meta["config"]["splits"]["n_repeats"] == 3
    assert {"numpy", "scipy", "pandas", "pyarrow", "python"} <= set(meta["library_versions"])
    assert meta["n_curve_sets"] == 24
    assert "timestamp" in meta


def test_sentence_check_passes_on_a_generated_run(run_folder, input_files):
    config = config_of(input_files)
    counts = check_sentences_against_tables(run_folder, config.bands, config.sentences)
    assert counts == {"curve_set_sentences": 24, "tally_sentences": 12}


def copy_of_outputs(run_folder: Path, tmp_path: Path) -> Path:
    for name in ("sentences.md", "curve_summary.csv", "tally.csv"):
        (tmp_path / name).write_bytes((run_folder / name).read_bytes())
    return tmp_path


def altered_first(pattern: str, replace, text: str) -> str:
    altered, count = re.subn(pattern, replace, text, count=1)
    assert count == 1, pattern
    return altered


@pytest.mark.parametrize(
    "pattern, replacement",
    [
        (r"predicts (\d+)\.(\d)%", lambda m: f"predicts {int(m[1]) + 3}.{m[2]}%"),
        (r"range (\d+)–", lambda m: f"range {int(m[1]) + 2}–"),
        (r"–(\d+) mm/s", lambda m: f"–{int(m[1]) + 2} mm/s"),
        (r"n = (\d+)\)", lambda m: f"n = {int(m[1]) + 1})"),
    ],
    ids=["strength", "range_lower", "range_upper", "n"],
)
def test_sentence_check_catches_a_deliberately_altered_number(run_folder, input_files, tmp_path, pattern, replacement):
    folder = copy_of_outputs(run_folder, tmp_path)
    path = folder / "sentences.md"
    path.write_text(altered_first(pattern, replacement, path.read_text(encoding="utf-8")), encoding="utf-8")
    config = config_of(input_files)
    with pytest.raises(SentenceMismatch):
        check_sentences_against_tables(folder, config.bands, config.sentences)


def test_sentence_check_catches_an_altered_table_value(run_folder, input_files, tmp_path):
    folder = copy_of_outputs(run_folder, tmp_path)
    summary = pd.read_csv(folder / "curve_summary.csv")
    summary.loc[summary.is_scored, "best_shape_held_out_r2"] += 0.05
    summary.to_csv(folder / "curve_summary.csv", index=False)
    config = config_of(input_files)
    with pytest.raises(SentenceMismatch, match="strength"):
        check_sentences_against_tables(folder, config.bands, config.sentences)


def test_sentence_check_catches_a_changed_word(run_folder, input_files, tmp_path):
    folder = copy_of_outputs(run_folder, tmp_path)
    path = folder / "sentences.md"
    text = path.read_text(encoding="utf-8")
    assert "is flat across" in text
    path.write_text(text.replace("is flat across", "rises steadily with", 1), encoding="utf-8")
    config = config_of(input_files)
    with pytest.raises(SentenceMismatch, match="words"):
        check_sentences_against_tables(folder, config.bands, config.sentences)


def test_sentence_check_catches_a_missing_sentence(run_folder, input_files, tmp_path):
    folder = copy_of_outputs(run_folder, tmp_path)
    path = folder / "sentences.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    first_sentence = next(index for index, line in enumerate(lines) if line.startswith("- N1 "))
    del lines[first_sentence]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = config_of(input_files)
    with pytest.raises(SentenceMismatch, match="no sentence"):
        check_sentences_against_tables(folder, config.bands, config.sentences)


def test_sentence_check_stops_on_a_forbidden_term(run_folder, input_files, tmp_path):
    folder = copy_of_outputs(run_folder, tmp_path)
    path = folder / "sentences.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nThis cell fires.\n", encoding="utf-8")
    config = config_of(input_files)
    with pytest.raises(SentenceMismatch, match="Forbidden"):
        check_sentences_against_tables(folder, config.bands, config.sentences)


def test_second_run_keeps_current_outputs_untouched(run_folder, input_files):
    before = (run_folder / "run_meta.json").read_bytes()
    run_touch_response_curves_stage(config_of(input_files), run_folder, force_processing=False)
    assert (run_folder / "run_meta.json").read_bytes() == before


def test_existing_outputs_from_another_config_raise_unless_forced(input_files, tmp_path):
    folder = tmp_path / "outputs"
    folder.mkdir()
    (folder / "curve_summary.csv").write_text("left over", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_touch_response_curves_stage(config_of(input_files), folder, force_processing=False)


def test_tables_are_identical_across_runs_and_worker_counts(run_folder, input_files, tmp_path):
    folder = tmp_path / "outputs"
    run_touch_response_curves_stage(config_of(input_files, n_workers=2), folder, force_processing=False)
    for name in ("curve_fits.parquet", "curve_summary.csv", "tally.csv", "sentences.md", "excluded_touches.csv"):
        assert (folder / name).read_bytes() == (run_folder / name).read_bytes(), name


def test_altered_input_raises_before_any_fit(input_files, tmp_path):
    raw = raw_config(*input_files)
    raw["input"]["touch_table_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        run_touch_response_curves_stage(parse_curves_config(raw), tmp_path / "outputs", force_processing=False)
    assert not (tmp_path / "outputs").exists()


def test_config_raises_on_a_missing_and_an_unknown_key(input_files):
    raw = raw_config(*input_files)
    missing = copy.deepcopy(raw)
    del missing["splits"]["n_folds"]
    with pytest.raises(ValueError, match="n_folds"):
        parse_curves_config(missing)
    unknown = copy.deepcopy(raw)
    unknown["compute"]["extra"] = 1
    with pytest.raises(ValueError, match="extra"):
        parse_curves_config(unknown)


def test_shipped_config_declares_the_planned_analysis():
    config = read_curves_config_file(SHIPPED_CONFIG)
    assert config.expectation.n_touches == 7156
    assert config.columns.n_curve_sets == 462
    assert len(config.columns.outcomes) == 7
    assert [dimension.key for dimension in config.columns.dimensions] == ["velocity", "depth", "area"]
    assert len(config.fit_settings.shape_names) == 6
    assert config.fit_settings.solver.max_evaluations == 1000
    assert config.fit_settings.solver.relative_tolerance == 1e-6
    assert config.compute.n_workers <= 12
    assert config.compute.idle_priority is True
    assert config.compute.blas_threads_per_worker == 1
