"""Tally and sentence wording, from hand-built summary rows only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves.tally import (
    SentenceSettings,
    StrengthBands,
    build_tally,
    sentence_for_curve_set,
)

BANDS = StrengthBands(
    edges=(0.10, 0.25, 0.50),
    labels=("under 10%", "10–25%", "25–50%", "over 50%"),
    columns=("under_10", "from_10_to_25", "from_25_to_50", "over_50"),
)
SETTINGS = SentenceSettings(
    outcome_labels={"mean_core": "mean core firing"},
    dimension_labels={"velocity": "velocity", "depth": "depth", "area": "area"},
    dimension_units={"velocity": "mm/s", "depth": "mm", "area": "mm²"},
    range_decimals={"velocity": 0, "depth": 2, "area": 1},
    strength_decimals=1,
    behaviour_phrases={
        "flat": "is flat across {dimension}",
        "rises, then levels off": "rises with {dimension}, then levels off",
        "rises steadily": "rises steadily with {dimension}",
    },
    sigmoid_name_text="sigmoidal",
    forbidden_terms=("cell",),
)


def summary_row(neuron, dimension, r2, words="rises steadily", flat=False, scored=True, contact="stroke"):
    return {
        "neuron_id": neuron,
        "contact_type": contact,
        "outcome": "mean_core",
        "dimension": dimension,
        "status": "scored" if scored else "too_few_touches_for_folds",
        "reason": "" if scored else "3 touches cannot fill 5 folds",
        "is_scored": scored,
        "best_shape_is_flat": flat,
        "best_shape_held_out_r2": r2 if scored else np.nan,
        "words": words if scored else np.nan,
        "n_touches": 100 if scored else 3,
        "x_percentile_lower": 19.4,
        "x_percentile_upper": 173.2,
        "n_tied_shapes": 1,
        "sigmoid_name_shown": False,
        "gap_mentioned": False,
        "gap_lower_x": np.nan,
        "gap_upper_x": np.nan,
        "gap_n_touches": np.nan,
    }


def tally_of(rows) -> pd.DataFrame:
    return build_tally(pd.DataFrame(rows), BANDS, SETTINGS)


def row_of(tally, dimension, contact="stroke"):
    return tally[(tally.dimension == dimension) & (tally.contact_type == contact)].iloc[0]


def test_highest_dimension_counts_among_non_flat_curves_only():
    tally = tally_of(
        [
            # Depth wins N1. Velocity is named flat and does not compete, whatever its number.
            summary_row("N1", "velocity", 0.9, words="flat", flat=True),
            summary_row("N1", "depth", 0.3),
            summary_row("N1", "area", 0.2),
            # Velocity wins N2.
            summary_row("N2", "velocity", 0.6),
            summary_row("N2", "depth", 0.1),
            summary_row("N2", "area", 0.2),
        ]
    )
    assert row_of(tally, "depth").n_highest_among_non_flat == 1
    assert row_of(tally, "depth").highest_among_non_flat_neurons == "N1"
    assert row_of(tally, "velocity").highest_among_non_flat_neurons == "N2"
    assert row_of(tally, "area").n_highest_among_non_flat == 0


def test_weak_win_stays_visible_in_the_wins_band():
    tally = tally_of(
        [
            summary_row("N1", "velocity", 0.0144),
            summary_row("N1", "depth", 0.0, words="flat", flat=True),
            summary_row("N1", "area", 0.0, words="flat", flat=True),
        ]
    )
    velocity = row_of(tally, "velocity")
    assert velocity.n_highest_among_non_flat == 1
    assert velocity.wins_band_under_10 == 1
    assert velocity.wins_band_over_50 == 0


def test_all_three_flat_is_listed_on_every_dimension_row():
    tally = tally_of(
        [
            summary_row("N1", "velocity", 0.0, words="flat", flat=True),
            summary_row("N1", "depth", 0.0, words="flat", flat=True),
            summary_row("N1", "area", 0.0, words="flat", flat=True),
            summary_row("N2", "velocity", 0.0, words="flat", flat=True),
            summary_row("N2", "depth", 0.2),
            summary_row("N2", "area", 0.0, words="flat", flat=True),
        ]
    )
    for dimension in ("velocity", "depth", "area"):
        assert row_of(tally, dimension).n_all_three_flat == 1
        assert row_of(tally, dimension).all_three_flat_neurons == "N1"
    assert row_of(tally, "velocity").n_named_flat == 2


def test_a_dimension_with_no_result_is_not_counted_as_flat():
    tally = tally_of(
        [
            summary_row("N1", "velocity", 0.0, scored=False),
            summary_row("N1", "depth", 0.0, words="flat", flat=True),
            summary_row("N1", "area", 0.0, words="flat", flat=True),
        ]
    )
    velocity = row_of(tally, "velocity")
    assert velocity.n_all_three_flat == 0
    assert velocity.n_not_scored == 1
    assert velocity.not_scored_neurons == "N1"
    assert velocity.band_under_10 == 0


@pytest.mark.parametrize(
    "strength, column",
    [
        (-0.01, "band_under_10"),
        (0.0999, "band_under_10"),
        (0.10, "band_from_10_to_25"),
        (0.2499, "band_from_10_to_25"),
        (0.25, "band_from_25_to_50"),
        (0.50, "band_over_50"),
        (0.91, "band_over_50"),
    ],
)
def test_strength_band_limits(strength, column):
    tally = tally_of([summary_row("N1", "velocity", strength)])
    row = row_of(tally, "velocity")
    bands = [f"band_{name}" for name in BANDS.columns]
    assert row[column] == 1
    assert sum(row[name] for name in bands) == 1


def test_contact_types_are_tallied_apart():
    tally = tally_of(
        [
            summary_row("N1", "velocity", 0.6, contact="stroke"),
            summary_row("N1", "velocity", 0.05, contact="tap"),
        ]
    )
    assert row_of(tally, "velocity", "stroke").band_over_50 == 1
    assert row_of(tally, "velocity", "tap").band_under_10 == 1
    assert len(tally) == 6


def test_bands_must_have_one_more_label_than_edges():
    with pytest.raises(ValueError, match="one more label"):
        StrengthBands((0.1,), ("a",), ("a",))


def test_plain_sentence_states_words_range_strength_and_n():
    row = summary_row("ST14-01", "velocity", 0.623, words="rises, then levels off")
    assert sentence_for_curve_set(row, SETTINGS) == (
        "ST14-01 × stroke: mean core firing rises with velocity, then levels off "
        "(range 19–173 mm/s, predicts 62.3% on unseen touches, n = 100)."
    )


def test_flat_sentence_rounding_to_zero_never_prints_a_minus_sign():
    row = summary_row("N1", "depth", -1e-16, words="flat", flat=True)
    assert "predicts 0.0% on unseen touches" in sentence_for_curve_set(row, SETTINGS)


def test_weak_curve_keeps_its_shape_word_and_prints_its_strength():
    row = summary_row("N1", "velocity", 0.0144)
    sentence = sentence_for_curve_set(row, SETTINGS)
    assert "rises steadily with velocity" in sentence
    assert "predicts 1.4%" in sentence


def test_sentence_shows_tied_count_gap_and_math_name_only_when_flagged():
    row = {
        **summary_row("N1", "velocity", 0.3),
        "n_tied_shapes": 3,
        "sigmoid_name_shown": True,
        "gap_mentioned": True,
        "gap_lower_x": 25.2,
        "gap_upper_x": 100.4,
        "gap_n_touches": 4,
    }
    assert sentence_for_curve_set(row, SETTINGS).endswith(
        "n = 100; sigmoidal; several shapes fit (3); few touches between 25 and 100 mm/s: 4 of 100)."
    )


def test_tied_list_never_names_a_shape_in_the_sentence():
    row = {**summary_row("N1", "velocity", 0.3), "n_tied_shapes": 2}
    assert "sigmoid" not in sentence_for_curve_set(row, SETTINGS)


def test_sentence_for_a_curve_set_with_no_result_gives_its_status_and_reason():
    row = summary_row("N1", "velocity", 0.0, scored=False)
    assert sentence_for_curve_set(row, SETTINGS) == (
        "N1 × stroke: mean core firing against velocity has no result: "
        "too_few_touches_for_folds (3 touches cannot fill 5 folds), n = 3."
    )


def test_unknown_behaviour_word_raises():
    row = summary_row("N1", "velocity", 0.3, words="wobbles")
    with pytest.raises(KeyError):
        sentence_for_curve_set(row, SETTINGS)
