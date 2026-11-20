"""A small simulated group table through input → fits → naming → tally → sentences → check."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.touch_response_curves.curve_config import _to_plain_data
from analysis.touch_response_curves.group_curve_config import parse_group_curves_config, read_group_curves_config_file
from analysis.touch_response_curves.group_curves_workflow import (
    load_validated_inputs,
    rename_from_stored_errors,
    run_group_curves_stage,
)
from analysis.touch_response_curves.group_sentences import (
    check_group_sentences_against_tables,
)
from analysis.touch_response_curves.group_sentences import flat_scores_clause
from analysis.touch_response_curves.tally import format_score
from analysis.touch_response_curves.group_table import load_group_table
from analysis.touch_response_curves.run_group_curves import name_from_stored_fit_tables
from analysis.touch_response_curves.sentence_check import SentenceMismatch
from analysis.touch_response_curves.touch_table import sha256_of_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "configs" / "touch_response_group_curves.yaml"
FIRING_CONFIG = REPO_ROOT / "configs" / "touch_response_curves.yaml"
TEST_OUTCOMES = ("area_core_mm2", "foot_dice_cm", "coverage_mm2")


def _read_yaml(path: Path) -> dict:
    return _to_plain_data(YAML(typ="rt").load(path.read_text(encoding="utf-8")))


def _write_group_inputs(folder: Path) -> tuple[dict, pd.DataFrame]:
    """Two neurons × tap and stroke, with sliding windows of touches as groups."""
    rng = np.random.default_rng(11)
    touch_rows = []
    group_rows = []
    for neuron in ("N1", "N2"):
        for contact_type in ("tap", "stroke"):
            n_touches = 90
            velocity = np.sort(rng.uniform(5, 200, n_touches))
            depth = rng.uniform(0.5, 6, n_touches)
            area = rng.uniform(20, 900, n_touches)
            for touch in range(n_touches):
                touch_rows.append(
                    {
                        "neuron_id": neuron,
                        "contact_type": contact_type,
                        "touch": touch,
                        "tap_approach_w100": velocity[touch] if contact_type == "tap" else np.nan,
                        "stroke_tangential": velocity[touch] if contact_type == "stroke" else np.nan,
                        "touch_depth": depth[touch],
                        "touch_area": area[touch],
                    }
                )
            for index, first in enumerate(range(0, n_touches - 9, 4)):
                members = list(range(first, first + 10))
                median_velocity = float(np.median(velocity[members]))
                is_blank = neuron == "N1" and contact_type == "tap" and index == 3
                rises = (neuron, contact_type) == ("N1", "stroke")
                group_rows.append(
                    {
                        "group_key": f"{neuron}_{contact_type}_{index}",
                        "session_id": neuron,
                        "gesture": contact_type,
                        "n_touches": len(members),
                        "median_velocity_new": median_velocity,
                        "median_depth": float(np.median(depth[members])),
                        "median_area": float(np.median(area[members])),
                        "status": "partial" if is_blank else "ok",
                        "reason": "cm_failed: no overlap" if is_blank else "",
                        "area_core_mm2": 3.0 if neuron == "N2" and contact_type == "tap" else float(10 + rng.normal(0, 1)),
                        "foot_dice_cm": np.nan
                        if is_blank
                        else float(0.2 + (0.003 * median_velocity if rises else 0.0) + rng.normal(0, 0.01)),
                        "coverage_mm2": float(1000 + 4 * median_velocity + rng.normal(0, 30)),
                        "status__area_core_mm2": "ok",
                        "status__foot_dice_cm": "cm_no_coverage_overlap" if is_blank else "ok",
                        "status__coverage_mm2": "ok",
                        "members": " ".join(str(member) for member in members),
                    }
                )
    groups = pd.DataFrame(group_rows)
    groups_path = folder / "groups_outcomes.csv"
    groups.to_csv(groups_path, index=False)
    touches_path = folder / "touches.csv"
    pd.DataFrame(touch_rows).to_csv(touches_path, index=False)
    checks_path = folder / "checks.json"
    checks_path.write_text(
        json.dumps({"rows": len(groups), "keys_unique": True, "group_members_not_valid": 0, "invalid_in_a_group": 0}),
        encoding="utf-8",
    )
    meta_path = folder / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {"date": "test", "method": {}, "reference": {"definition": "test"}, "modules_same_as_validation": True}
        ),
        encoding="utf-8",
    )
    raw = _read_yaml(SHIPPED_CONFIG)
    raw["input"].update(
        groups_outcomes_path=str(groups_path),
        groups_outcomes_sha256=sha256_of_file(groups_path),
        groups_run_meta_path=str(meta_path),
        groups_checks_path=str(checks_path),
        touch_table_path=str(touches_path),
        touch_table_sha256=sha256_of_file(touches_path),
    )
    raw["expected"].update(n_groups=len(groups), n_neurons=2, n_curve_sets=2 * 2 * len(TEST_OUTCOMES) * 3)
    raw["outcomes"] = [item for item in raw["outcomes"] if item["column"] in TEST_OUTCOMES]
    for item in raw["outcomes"]:
        item["expected_blank"] = int(groups[item["column"]].isna().sum())
    raw["compute"].update(n_workers=2)
    return raw, groups


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("group_run")
    raw, groups = _write_group_inputs(folder)
    config = parse_group_curves_config(raw)
    output_dir = folder / "out"
    run_group_curves_stage(config, output_dir)
    return config, output_dir, raw, groups, folder


def test_shipped_config_parses_and_shares_the_firing_settings():
    shipped = _read_yaml(SHIPPED_CONFIG)
    firing = _read_yaml(FIRING_CONFIG)
    read_group_curves_config_file(SHIPPED_CONFIG)
    assert shipped["shapes"] == firing["shapes"]
    assert shipped["solver"] == firing["solver"]
    assert shipped["behaviour_words"] == firing["behaviour_words"]
    assert shipped["sigmoid_name"] == firing["sigmoid_name"]
    assert shipped["coverage"] == firing["coverage"]
    assert shipped["tally"] == firing["tally"]
    assert shipped["sentences"]["behaviour_phrases"] == firing["sentences"]["behaviour_phrases"]
    assert set(firing["sentences"]["forbidden_terms"]) < set(shipped["sentences"]["forbidden_terms"])
    assert shipped["compute"]["n_workers"] <= 10
    assert shipped["compute"]["idle_priority"] is True


def test_unknown_config_key_raises(finished_run):
    _, _, raw, _, _ = finished_run
    bad = copy.deepcopy(raw)
    bad["simulation"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        parse_group_curves_config(bad)


def test_stage_writes_every_table_and_the_sentence_check_passes(finished_run):
    config, output_dir, _, _, _ = finished_run
    for name in (
        "curve_fits.parquet",
        "curve_summary.csv",
        "tally.csv",
        "sentences.md",
        "excluded_groups.csv",
        "run_meta.json",
        "held_out_per_group.parquet",
        "group_size_relation.csv",
    ):
        assert (output_dir / name).is_file(), name
    counts = check_group_sentences_against_tables(
        output_dir, config.bands, config.sentences, config.touch_describing_outcomes
    )
    assert counts == {"curve_set_sentences": 36, "tally_sentences": 18}


def test_stage_raises_if_the_folder_exists(finished_run):
    config, output_dir, _, _, _ = finished_run
    with pytest.raises(FileExistsError):
        run_group_curves_stage(config, output_dir)


def test_held_out_file_has_one_row_per_shape_and_hidden_group(finished_run):
    _, output_dir, _, _, _ = finished_run
    errors = pd.read_parquet(output_dir / "held_out_per_group.parquet")
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    scored = summary[summary["status"] == "scored"]
    assert len(errors) == 6 * scored["n_groups"].sum()
    assert errors.groupby(["neuron_id", "contact_type", "outcome", "dimension", "group_key"]).size().eq(6).all()
    assert (errors["n_training_groups"] < scored["n_groups"].max()).all()


def test_naming_step_reproduces_the_tables_from_the_stored_errors_alone(finished_run):
    _, output_dir, _, _, _ = finished_run
    summary, fits = name_from_stored_fit_tables(output_dir)
    stored_fits = pd.read_parquet(output_dir / "curve_fits.parquet")
    pd.testing.assert_frame_equal(fits.reset_index(drop=True), stored_fits.reset_index(drop=True))
    assert list(summary["best_shape"].fillna("")) == list(
        pd.read_csv(output_dir / "curve_summary.csv")["best_shape"].fillna("")
    )


def test_rename_rewrites_identical_tables_with_no_refit(finished_run):
    config, output_dir, _, _, _ = finished_run
    sentences_before = (output_dir / "sentences.md").read_bytes()
    summary_before = (output_dir / "curve_summary.csv").read_bytes()
    result = rename_from_stored_errors(config, output_dir)
    assert (output_dir / "sentences.md").read_bytes() == sentences_before
    assert (output_dir / "curve_summary.csv").read_bytes() == summary_before
    assert result["curve_set_sentences"] == 36


def test_zero_blank_and_constant_outcomes_take_their_rules(finished_run):
    _, output_dir, _, groups, _ = finished_run
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    constant = summary[
        (summary["neuron_id"] == "N2") & (summary["contact_type"] == "tap") & (summary["outcome"] == "area_core_mm2")
    ]
    assert (constant["status"] == "outcome_has_no_variation").all()
    assert not constant["is_scored"].any()
    blank = summary[
        (summary["neuron_id"] == "N1") & (summary["contact_type"] == "tap") & (summary["outcome"] == "foot_dice_cm")
    ]
    assert (blank["n_no_outcome_value"] == 1).all()
    n_unit = len(groups[(groups["session_id"] == "N1") & (groups["gesture"] == "tap")])
    assert (blank["n_groups"] == n_unit - 1).all()
    excluded = pd.read_csv(output_dir / "excluded_groups.csv")
    assert len(excluded) == 1
    assert excluded.iloc[0]["left_out_of"] == "foot_dice_cm curves"
    assert excluded.iloc[0]["status"] == "cm_no_coverage_overlap"


def test_rising_relation_is_found_and_stated_in_groups(finished_run):
    _, output_dir, _, _, _ = finished_run
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    line = next(
        line
        for line in text.splitlines()
        if line.startswith("- N1 × stroke: foot Dice, coverage-matched rises") and "velocity" in line
    )
    assert re.search(r"n = \d+ groups", line)
    assert "of its own groups" in line and "against the overall average" in line


def test_flat_sentences_use_the_one_function_and_negative_numbers_print_a_true_minus(finished_run):
    _, output_dir, _, _, _ = finished_run
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    flat = summary[summary["is_scored"] & summary["best_shape_is_flat"]]
    assert not flat.empty, "The simulated table must hold a curve set named flat"
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    assert sum(" is flat across " in line and "on the same two scores" in line for line in text.splitlines()) == len(flat)


def test_both_scores_are_kept_and_reworked_by_hand(finished_run):
    _, output_dir, _, _, _ = finished_run
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    errors = pd.read_parquet(output_dir / "held_out_per_group.parquet")
    scored = summary[summary["is_scored"]]
    assert (scored["baseline_over_total_variation"] > 0).all()
    old_error_share = 1.0 - scored["best_shape_prediction_training_average"]
    new_error_share = 1.0 - scored["best_shape_prediction_overall_average"]
    assert np.allclose(old_error_share * scored["baseline_over_total_variation"], new_error_share)
    row = scored.iloc[0]
    of_named = errors[
        (errors["neuron_id"] == row["neuron_id"])
        & (errors["contact_type"] == row["contact_type"])
        & (errors["outcome"] == row["outcome"])
        & (errors["dimension"] == row["dimension"])
        & (errors["shape"] == row["best_shape"])
    ]
    by_hand = 1.0 - of_named["squared_error"].sum() / ((of_named["y"] - of_named["y"].mean()) ** 2).sum()
    assert row["best_shape_prediction_overall_average"] == pytest.approx(by_hand, abs=1e-12)
    by_hand = 1.0 - of_named["squared_error"].sum() / of_named["baseline_squared_error"].sum()
    assert row["best_shape_prediction_training_average"] == pytest.approx(by_hand, abs=1e-12)


def test_a_flat_curve_scores_one_minus_the_denominator_ratio_on_the_overall_average(finished_run):
    _, output_dir, _, _, _ = finished_run
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    flat = summary[summary["is_scored"] & summary["best_shape_is_flat"]]
    assert np.allclose(flat["best_shape_prediction_overall_average"], 1.0 - flat["baseline_over_total_variation"])
    assert np.allclose(flat["best_shape_prediction_training_average"], 0.0)


def test_coverage_is_labelled_and_stated_apart_in_the_tally(finished_run):
    _, output_dir, _, _, _ = finished_run
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    assert "coverage area (describes the touches) " in text
    in_tally, in_touch_section = text.split("## Tally of outcomes that describe the touches")
    assert "coverage area" not in in_tally.split("## Tally per outcome × contact type × dimension")[1]
    assert in_touch_section.count("coverage area (describes the touches) × ") == 6
    tally = pd.read_csv(output_dir / "tally.csv")
    assert tally.loc[tally["outcome"] == "coverage_mm2", "describes_the_touches"].all()
    assert not tally.loc[tally["outcome"] != "coverage_mm2", "describes_the_touches"].any()


def test_tally_has_both_scores_side_by_side_and_naming_ignores_them(finished_run):
    _, output_dir, _, _, _ = finished_run
    tally = pd.read_csv(output_dir / "tally.csv")
    summary = pd.read_csv(output_dir / "curve_summary.csv")
    for score in ("training_average", "overall_average"):
        assert f"n_highest_among_non_flat_{score}" in tally.columns
        assert f"band_under_10_{score}" in tally.columns
        assert f"wins_band_over_50_{score}" in tally.columns
        band_columns = [column for column in tally.columns if column.startswith("band_") and column.endswith(score)]
        assert tally[band_columns].to_numpy().sum() == summary["is_scored"].sum()
    assert "best_shape_held_out_r2" not in summary.columns
    assert "n_highest_among_non_flat" not in tally.columns


def test_sentences_name_both_scores(finished_run):
    _, output_dir, _, _, _ = finished_run
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("- N1 × stroke: foot Dice, coverage-matched rises"))
    assert re.search(r"predicts −?[\d.]+% against the training average and −?[\d.]+% against the overall average", line)


def test_closest_curve_clause_is_the_candidate_wording():
    row = {
        "best_shape_prediction_training_average": 0.0,
        "best_shape_prediction_overall_average": -0.113,
        "closest_shape": "quadratic",
        "closest_shape_fitted_r2": 0.823,
        "closest_shape_prediction_training_average": -0.397,
        "closest_shape_prediction_overall_average": -1.4,
    }
    assert flat_scores_clause(row, 1) == (
        "predicts 0.0% against the training average, −11.3% against the overall average; a quadratic fits "
        "82.3% of its own groups and predicts −39.7% and below −100% on the same two scores"
    )


def test_format_score_never_prints_a_negative_zero():
    assert format_score(-0.0001, 1) == "0.0"
    assert format_score(-1.25, 1) == "−1.2"


@pytest.mark.parametrize(
    "from_text,to_text",
    [("n = ", "n = 9"), ("predicts ", "predicts 9"), ("fits ", "fits 9"), ("training average and ", "training average and 9")],
)
def test_sentence_check_stops_on_a_tampered_number(finished_run, tmp_path, from_text, to_text):
    config, output_dir, _, _, _ = finished_run
    copied = tmp_path / "copy"
    copied.mkdir()
    for name in ("curve_fits.parquet", "curve_summary.csv", "tally.csv"):
        (copied / name).write_bytes((output_dir / name).read_bytes())
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    start = text.index("## One sentence per curve set")
    position = next(
        match.start() for match in re.finditer(re.escape(from_text), text[start:]) if text[start + match.start() + len(from_text)].isdigit()
    )
    tampered = text[: start + position] + to_text + text[start + position + len(from_text) :]
    (copied / "sentences.md").write_text(tampered, encoding="utf-8")
    with pytest.raises(SentenceMismatch):
        check_group_sentences_against_tables(copied, config.bands, config.sentences, config.touch_describing_outcomes)


def test_sentence_check_stops_on_a_forbidden_word(finished_run, tmp_path):
    config, output_dir, _, _, _ = finished_run
    copied = tmp_path / "copy"
    copied.mkdir()
    for name in ("curve_fits.parquet", "curve_summary.csv", "tally.csv"):
        (copied / name).write_bytes((output_dir / name).read_bytes())
    text = (output_dir / "sentences.md").read_text(encoding="utf-8")
    (copied / "sentences.md").write_text(text.replace("Generated", "The leak is generated"), encoding="utf-8")
    with pytest.raises(SentenceMismatch, match="leak"):
        check_group_sentences_against_tables(copied, config.bands, config.sentences, config.touch_describing_outcomes)


def _table_expectation_with(raw: dict, **changes) -> object:
    bad = copy.deepcopy(raw)
    bad["input"].update(changes)
    return parse_group_curves_config(bad)


def test_group_table_raises_on_wrong_hash(finished_run):
    _, _, raw, _, _ = finished_run
    config = _table_expectation_with(raw, groups_outcomes_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        load_group_table(config.groups_outcomes_path, config.expectation)


def _rewrite(raw: dict, groups: pd.DataFrame, path: Path) -> object:
    groups.to_csv(path, index=False)
    changed = copy.deepcopy(raw)
    changed["input"].update(groups_outcomes_path=str(path), groups_outcomes_sha256=sha256_of_file(path))
    return parse_group_curves_config(changed)


def test_group_table_raises_on_a_blank_with_status_ok(finished_run, tmp_path):
    _, _, raw, groups, _ = finished_run
    bad = groups.copy()
    bad.loc[0, "coverage_mm2"] = np.nan
    changed = copy.deepcopy(raw)
    for item in changed["outcomes"]:
        if item["column"] == "coverage_mm2":
            item["expected_blank"] = 1
    config = _rewrite(changed, bad, tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="disagrees with its status"):
        load_group_table(config.groups_outcomes_path, config.expectation)


def test_group_table_raises_when_a_member_count_disagrees(finished_run, tmp_path):
    _, _, raw, groups, _ = finished_run
    bad = groups.copy()
    bad.loc[0, "n_touches"] = 3
    config = _rewrite(raw, bad, tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="disagrees with the member lists"):
        load_group_table(config.groups_outcomes_path, config.expectation)


def test_inputs_raise_when_a_median_does_not_recompute(finished_run, tmp_path):
    _, _, raw, groups, _ = finished_run
    bad = groups.copy()
    bad.loc[0, "median_depth"] = bad.loc[0, "median_depth"] * 1.01
    config = _rewrite(raw, bad, tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="its members give"):
        load_validated_inputs(config)
