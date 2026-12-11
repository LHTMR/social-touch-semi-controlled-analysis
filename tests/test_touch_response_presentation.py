"""The figure writer's refusals and the gallery denominators, on hand-built tables only."""

from __future__ import annotations

from matplotlib.image import imread
import pandas as pd
import pytest

from analysis.touch_response_curves.figures.common import (
    DenominatorError,
    N_CURVE_SETS,
    N_NEURONS,
    N_SHAPES,
    assert_summary_denominators,
    assert_tally_denominators,
    raise_on_forbidden_terms,
)
from analysis.touch_response_curves.presentation import new_canvas, save_figure

WIDTH_PT = 456.0
HEIGHT_PT = 144.0
BAND_COLUMNS = ("under_10", "from_10_to_25", "from_25_to_50", "over_50")
CONTACT_TYPES = ("tap", "stroke")
OUTCOMES = tuple(f"outcome{index}" for index in range(7))
DIMENSIONS = ("velocity", "depth", "area")
NEURONS = tuple(f"ST{index:02d}" for index in range(N_NEURONS))


def _save(figure, tmp_path, allow_overwrite=False):
    return save_figure(figure, tmp_path / "figure", WIDTH_PT, HEIGHT_PT, ("png",), allow_overwrite)


def test_save_figure_writes_exactly_the_stated_canvas(tmp_path):
    figure = new_canvas(WIDTH_PT, HEIGHT_PT)
    figure.add_subplot().plot([0, 1], [0, 1])
    path = _save(figure, tmp_path)[0]
    height_px, width_px = imread(path).shape[:2]
    assert (width_px, height_px) == (1900, 600)


def test_save_figure_refuses_a_canvas_of_another_size(tmp_path):
    with pytest.raises(ValueError, match="Canvas"):
        save_figure(new_canvas(WIDTH_PT, HEIGHT_PT), tmp_path / "figure", WIDTH_PT, 200.0, ("png",), False)


def test_save_figure_refuses_to_overwrite_unless_allowed(tmp_path):
    _save(new_canvas(WIDTH_PT, HEIGHT_PT), tmp_path)
    with pytest.raises(FileExistsError):
        _save(new_canvas(WIDTH_PT, HEIGHT_PT), tmp_path)
    _save(new_canvas(WIDTH_PT, HEIGHT_PT), tmp_path, allow_overwrite=True)


def test_save_figure_refuses_transparency(tmp_path):
    figure = new_canvas(WIDTH_PT, HEIGHT_PT)
    figure.add_subplot().plot([0, 1], [0, 1], alpha=0.5)
    with pytest.raises(ValueError, match="Transparency"):
        _save(figure, tmp_path)


def test_save_figure_refuses_a_transparent_collection_colour(tmp_path):
    figure = new_canvas(WIDTH_PT, HEIGHT_PT)
    figure.add_subplot().scatter([0, 1], [0, 1], c=[(1.0, 0.0, 0.0, 0.5)] * 2)
    with pytest.raises(ValueError, match="Transparency"):
        _save(figure, tmp_path)


def test_save_figure_refuses_text_past_the_canvas(tmp_path):
    figure = new_canvas(WIDTH_PT, HEIGHT_PT)
    figure.text(0.98, 0.5, "a text far too long to fit on what is left of this canvas")
    with pytest.raises(ValueError, match="passes the canvas"):
        _save(figure, tmp_path)


def test_save_figure_refuses_an_internal_name(tmp_path):
    figure = new_canvas(WIDTH_PT, HEIGHT_PT)
    figure.text(0.1, 0.5, "best_shape")
    with pytest.raises(ValueError, match="internal name"):
        _save(figure, tmp_path)


def test_save_figure_refuses_an_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="Formats"):
        save_figure(new_canvas(WIDTH_PT, HEIGHT_PT), tmp_path / "figure", WIDTH_PT, HEIGHT_PT, ("pdf",), False)


def _summary() -> pd.DataFrame:
    rows = [
        {"neuron_id": neuron, "contact_type": contact, "outcome": outcome, "dimension": dimension, "best_shape_is_flat": False}
        for neuron in NEURONS
        for contact in CONTACT_TYPES
        for outcome in OUTCOMES
        for dimension in DIMENSIONS
    ]
    return pd.DataFrame(rows)


def _fits(summary: pd.DataFrame) -> pd.DataFrame:
    fits = pd.concat([summary[["neuron_id", "contact_type", "outcome", "dimension"]]] * N_SHAPES, ignore_index=True)
    fits["is_named_shape"] = [index < N_CURVE_SETS for index in range(len(fits))]
    return fits


def _tally() -> pd.DataFrame:
    rows = []
    for outcome in OUTCOMES:
        for contact in CONTACT_TYPES:
            for index, dimension in enumerate(DIMENSIONS):
                # One dimension of the three is highest in all 11 neuron × contact types.
                highest = N_NEURONS if index == 0 else 0
                row = {
                    "outcome": outcome,
                    "contact_type": contact,
                    "dimension": dimension,
                    "n_curve_sets": N_NEURONS,
                    "n_scored": N_NEURONS,
                    "n_named_flat": 0,
                    "n_highest_among_non_flat": highest,
                    "n_all_three_flat": 0,
                }
                for column in BAND_COLUMNS:
                    row[f"band_{column}"] = N_NEURONS if column == BAND_COLUMNS[0] else 0
                    row[f"wins_band_{column}"] = highest if column == BAND_COLUMNS[1] else 0
                rows.append(row)
    return pd.DataFrame(rows)


def test_correct_summary_and_tally_pass():
    summary = _summary()
    assert_summary_denominators(summary, _fits(summary))
    assert_tally_denominators(_tally(), summary, BAND_COLUMNS)


def test_a_missing_curve_set_raises():
    summary = _summary()
    with pytest.raises(DenominatorError, match="curve_summary"):
        assert_summary_denominators(summary.iloc[:-1], _fits(summary))


def test_a_repeated_curve_set_raises():
    summary = _summary()
    repeated = summary.copy()
    repeated.iloc[1, repeated.columns.get_loc("dimension")] = repeated.iloc[0]["dimension"]
    with pytest.raises(DenominatorError, match="repeats"):
        assert_summary_denominators(repeated, _fits(summary))


def test_a_missing_fit_row_raises():
    summary = _summary()
    with pytest.raises(DenominatorError, match="curve_fits"):
        assert_summary_denominators(summary, _fits(summary).iloc[:-1])


def test_a_tally_row_without_11_raises():
    tally = _tally()
    tally.loc[0, "n_curve_sets"] = N_NEURONS - 1
    with pytest.raises(DenominatorError, match="neuron × contact types"):
        assert_tally_denominators(tally, _summary(), BAND_COLUMNS)


def test_tally_bands_that_do_not_sum_raise():
    tally = _tally()
    tally.loc[0, "band_under_10"] = N_NEURONS - 1
    with pytest.raises(DenominatorError, match="band counts"):
        assert_tally_denominators(tally, _summary(), BAND_COLUMNS)


def test_highest_counts_that_do_not_reach_11_raise():
    tally = _tally()
    tally.loc[0, ["n_highest_among_non_flat", "wins_band_from_10_to_25"]] = N_NEURONS - 1
    with pytest.raises(DenominatorError, match="do not reach"):
        assert_tally_denominators(tally, _summary(), BAND_COLUMNS)


@pytest.mark.parametrize("text", ["one cell here", "Cells are drawn", "this neuron type", "neuron types"])
def test_forbidden_terms_raise_in_any_case(text):
    with pytest.raises(ValueError, match="Forbidden"):
        raise_on_forbidden_terms(text, ("cell", "cells", "neuron type", "neuron types"), "test")


def test_allowed_words_containing_a_forbidden_term_pass():
    raise_on_forbidden_terms("cellular excellent neuron × contact type", ("cell", "cells", "neuron type"), "test")
