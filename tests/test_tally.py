"""Tally and sentence wording, from hand-built summary and fit rows only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves.tally import (
    SentenceSettings,
    StrengthBands,
    build_tally,
    raise_unless_fits_match_summary,
    sentence_for_curve_set,
    with_closest_shape_of_flat_curves,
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
        "best_shape_fitted_r2": (0.0 if flat else r2 + 0.05) if scored else np.nan,
        "closest_shape": "quadratic" if flat else np.nan,
        "closest_shape_fitted_r2": 0.823 if flat else np.nan,
        "closest_shape_held_out_r2": -0.397 if flat else np.nan,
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
        "(range 19–173 mm/s, fits 67.3% of its own touches, predicts 62.3% on unseen touches, n = 100)."
    )


def test_flat_sentence_states_the_closest_shape_its_fit_and_its_prediction():
    row = summary_row("ST16-02", "area", 0.0, words="flat", flat=True, contact="tap")
    assert sentence_for_curve_set(row, SETTINGS) == (
        "ST16-02 × tap: mean core firing is flat across area (predicts 0.0%; a quadratic fits 82.3% of its "
        "own touches and predicts −39.7%; range 19.4–173.2 mm², n = 100)."
    )


def test_a_non_flat_sentence_never_names_a_closest_shape():
    row = {**summary_row("N1", "velocity", 0.3), "closest_shape": "sigmoid", "closest_shape_fitted_r2": 0.9}
    sentence = sentence_for_curve_set(row, SETTINGS)
    assert "sigmoid" not in sentence and "and predicts" not in sentence
    assert "fits 35.0% of its own touches" in sentence


def test_a_prediction_below_minus_100_never_prints_its_number():
    row = {**summary_row("N1", "depth", 0.0, words="flat", flat=True, contact="tap"), "closest_shape_held_out_r2": -1.246}
    sentence = sentence_for_curve_set(row, SETTINGS)
    assert "and predicts below −100%;" in sentence and "124.6" not in sentence
    at_limit = {**row, "closest_shape_held_out_r2": -1.0}
    assert "and predicts −100.0%;" in sentence_for_curve_set(at_limit, SETTINGS)


def test_a_flat_sentence_without_its_closest_fit_raises():
    row = {**summary_row("N1", "depth", 0.0, words="flat", flat=True), "closest_shape_fitted_r2": np.nan}
    with pytest.raises(ValueError, match="Cannot print"):
        sentence_for_curve_set(row, SETTINGS)


def test_a_sentence_without_a_fit_raises():
    row = {**summary_row("N1", "velocity", 0.3), "best_shape_fitted_r2": np.nan}
    with pytest.raises(ValueError, match="Cannot print"):
        sentence_for_curve_set(row, SETTINGS)


def fit_rows(neuron, fit_by_shape, named, highest):
    return [
        {
            "neuron_id": neuron,
            "contact_type": "tap",
            "outcome": "mean_core",
            "dimension": "area",
            "shape": shape,
            "fitted_r2": fit,
            "held_out_r2_mean": fit - 0.1,
            "is_named_shape": shape == named,
            "is_highest_scoring_shape": shape == highest,
        }
        for shape, fit in fit_by_shape.items()
    ]


def table_row(neuron, named, highest, fit_by_shape):
    return {
        "neuron_id": neuron,
        "contact_type": "tap",
        "outcome": "mean_core",
        "dimension": "area",
        "is_scored": True,
        "best_shape": named,
        "best_shape_is_flat": named == "flat",
        "best_shape_fitted_r2": fit_by_shape[named],
        "highest_scoring_shape": highest,
        "highest_fitted_r2": fit_by_shape[highest],
    }


FLAT_NAMED_FITS = {"flat": 0.0, "linear": 0.001, "quadratic": 0.82, "exponential": 0.38, "sigmoid": np.nan}
LINEAR_NAMED_FITS = {"flat": 0.0, "linear": 0.5, "quadratic": 0.6}


def two_curve_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame(
        [table_row("N1", "flat", "flat", FLAT_NAMED_FITS), table_row("N2", "linear", "linear", LINEAR_NAMED_FITS)]
    )
    fits = pd.DataFrame(
        fit_rows("N1", FLAT_NAMED_FITS, "flat", "flat") + fit_rows("N2", LINEAR_NAMED_FITS, "linear", "linear")
    )
    return summary, fits


def test_closest_shape_is_the_highest_fit_and_stays_blank_unless_flat():
    table = with_closest_shape_of_flat_curves(*two_curve_sets())
    assert table.loc[0, "closest_shape"] == "quadratic"
    assert table.loc[0, "closest_shape_fitted_r2"] == 0.82
    assert table.loc[0, "closest_shape_held_out_r2"] == pytest.approx(0.72)
    assert pd.isna(table.loc[1, "closest_shape"])
    assert pd.isna(table.loc[1, "closest_shape_fitted_r2"])


def test_closest_shape_is_not_the_shape_with_the_highest_held_out_score():
    # The summary's highest-scoring shape is flat here, with a fit of 0.
    summary, fits = two_curve_sets()
    assert summary.loc[0, "highest_fitted_r2"] == 0.0
    assert with_closest_shape_of_flat_curves(summary, fits).loc[0, "closest_shape_fitted_r2"] == 0.82


def test_a_flat_curve_set_with_no_other_shape_raises():
    fit_by_shape = {"flat": 0.0, "linear": np.nan}
    summary = pd.DataFrame([table_row("N1", "flat", "flat", fit_by_shape)])
    fits = pd.DataFrame(fit_rows("N1", fit_by_shape, "flat", "flat"))
    with pytest.raises(ValueError, match="no other shape"):
        with_closest_shape_of_flat_curves(summary, fits)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("best_shape_fitted_r2", 0.51, "best_shape_fitted_r2"),
        ("highest_fitted_r2", 0.51, "highest_fitted_r2"),
        ("best_shape", "quadratic", "best_shape"),
    ],
)
def test_summary_and_fits_that_disagree_raise(column, value, message):
    summary, fits = two_curve_sets()
    summary.loc[1, column] = value
    with pytest.raises(ValueError, match=message):
        raise_unless_fits_match_summary(summary, fits)


def test_a_curve_set_missing_from_the_fits_raises():
    summary, fits = two_curve_sets()
    with pytest.raises(ValueError, match="lack a matching"):
        raise_unless_fits_match_summary(summary, fits[fits.neuron_id == "N1"])


def test_flat_sentence_rounding_to_zero_never_prints_a_minus_sign():
    row = summary_row("N1", "depth", -1e-16, words="flat", flat=True)
    assert "(predicts 0.0%; " in sentence_for_curve_set(row, SETTINGS)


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
