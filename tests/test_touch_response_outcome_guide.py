"""The selector page's made-up outcome guide: its names, its numbers and the page-only rebuild's refusals."""

from __future__ import annotations

import re
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from analysis.touch_response_curves.figures import all_outcomes_build, outcome_guide
from analysis.touch_response_curves.figures.all_outcomes_data import EXCLUDED_MAP_OUTCOMES, N_MAP_SETS, N_OUTCOMES
from analysis.touch_response_curves.figures.all_outcomes_result_a import Section
from analysis.touch_response_curves.figures.all_outcomes_result_b import overprinted_numbers, rows_by_category
from analysis.touch_response_curves.figures.neuron_categories import NO_CATEGORY, SOURCES_DISAGREE, categories_in_order, compare_sources
from analysis.touch_response_curves.gui.group_data import LEVELS
from analysis.touch_response_curves.gui.group_drawing import ColourScale, Panel, _panel_map

LABELS = {
    "mean_core_firing": "mean core firing",
    "max_core_firing": "max core firing",
    "mean_mid_band_firing": "mean mid-band firing",
    "max_mid_band_firing": "max mid-band firing",
    "mean_outer_band_firing": "mean outer-band firing",
    "max_outer_band_firing": "max outer-band firing",
    "max_raw_iff": "max raw IFF",
    "area_core_mm2": "core area",
    "area_mid_mm2": "mid area",
    "area_foot_mm2": "foot area",
    "foot_dice": "foot Dice",
    "peak_dist_mm": "peak shift",
    "coverage_mm2": "coverage area (describes the touches)",
}
FIRING = tuple(list(LABELS)[:7])
MAP = tuple(list(LABELS)[7:12])
SECTIONS = (
    Section("Per touch", FIRING, 3),
    Section("Per group", MAP, 3),
    Section("Coverage", ("coverage_mm2",), 3, is_coverage=True),
)


def _build(sections=SECTIONS) -> str:
    return outcome_guide.build_guide_markup(sections, LABELS.__getitem__)


def test_one_arrow_per_outcome_with_the_printed_name() -> None:
    markup = _build()
    arrows = re.findall(r'class="guide-arrow" data-outcome="([^"]+)"', markup)
    assert sorted(arrows) == sorted(LABELS.values())
    assert outcome_guide.GUIDE_TAG in markup


def test_guide_is_open_when_the_page_loads() -> None:
    aside = re.search(r'<aside id="outcome-guide"[^>]*>', _build()).group(0)
    assert "hidden" not in aside
    assert 'aria-expanded="true"' in outcome_guide.GUIDE_BUTTON
    assert ">Hide outcome guide<" in outcome_guide.GUIDE_BUTTON


def test_worked_numbers_follow_from_the_stated_values() -> None:
    markup = _build()
    for worked in (
        "(78 + 84) ÷ 2 = 81 Hz",
        "(54 + 62) ÷ 2 = 58 Hz",
        "(30 + 38) ÷ 2 = 34 Hz",
        "2 × 270 ÷ (300 + 400) = 0.77",
        "√(12² + 5²) = 13 mm",
        "2800 × 0.25 mm² = 700 mm²",
    ):
        assert worked in markup


def test_a_missing_outcome_raises() -> None:
    short = (Section("Per touch", FIRING[:-1], 3), SECTIONS[1], SECTIONS[2])
    with pytest.raises(outcome_guide.OutcomeGuideError, match="guide explains"):
        _build(short)


@pytest.mark.parametrize(
    "name, wrong",
    [
        ("_FOOT_OVERLAP_REFERENCE_MM2", 200.0),
        ("_REFERENCE_FOOT_CENTRE", (9.0, 0.0)),
        ("_COVERAGE_SQUARES", 2000),
        ("_REFERENCE_PEAK", (4.0, 1.0)),
        ("_TOUCH_FRAME_IFF_HZ", (0.0, 10.0, 0.0)),
    ],
)
def test_an_inconsistent_mock_raises(monkeypatch: pytest.MonkeyPatch, name: str, wrong: object) -> None:
    monkeypatch.setattr(outcome_guide, name, wrong)
    with pytest.raises(outcome_guide.OutcomeGuideError):
        _build()


def test_the_ignored_outcomes_are_named_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    markup = _build()
    assert "coverage-matched" not in markup.lower()
    assert "coverage area" in markup
    assert len(re.findall(r'class="guide-arrow"', markup)) == 13
    assert len(re.findall(r"<dt>", markup)) == 13
    monkeypatch.setattr(outcome_guide, "_INTRO", "A coverage-matched reference foot.")
    with pytest.raises(outcome_guide.OutcomeGuideError, match="still says"):
        _build()


def test_the_exclusion_list_holds_the_three_ignored_outcomes() -> None:
    assert set(EXCLUDED_MAP_OUTCOMES) == {"foot_area_ratio_cm", "foot_dice_cm", "peak_dist_cm_mm"}
    assert N_OUTCOMES == 13 and N_MAP_SETS == 396
    assert not set(EXCLUDED_MAP_OUTCOMES) & set(LABELS)


def test_a_forbidden_word_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(outcome_guide, "_INTRO", "One value per cell.")
    with pytest.raises(outcome_guide.OutcomeGuideError, match="Forbidden word"):
        _build()


def _square_mask() -> np.ndarray:
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    return mask


def test_the_copied_line_style_is_what_the_viewer_draws() -> None:
    """Draw with the viewer's own functions. This fails if its widths, outline, peak or no-data grey change."""
    u_mm = np.arange(12, dtype=float)
    masks = {level: _square_mask() for level in LEVELS}
    geo = SimpleNamespace(u_mm=u_mm, v_mm=u_mm, extent_mm=(0.0, 11.0, 0.0, 11.0))
    record = SimpleNamespace(
        map=np.ones((12, 12)), valid=_square_mask() | np.eye(12, dtype=bool), status="ok", masks=masks,
        invalid=np.zeros((12, 12), dtype=bool), peaks=[(5, 5)], error="",
    )
    style = outcome_guide._read_viewer_style()
    colours = {"core": style.core, "mid": style.mid, "foot": style.foot}
    figure = Figure()
    ax, cax = figure.subplots(1, 2)
    _panel_map(figure, ax, cax, Panel("group", record=record), geo, ColourScale("fixed", style.scale_hz, "Hz"), style.colormap_name, colours, None)

    perimeters = [line for line in ax.lines if str(line.get_gid()).startswith("perimeter:")]
    assert {line.get_gid() for line in perimeters} == {f"perimeter:{level}" for level in LEVELS}
    for line in perimeters:
        level = line.get_gid().split(":")[1]
        assert to_hex(line.get_color()) == to_hex(colours[level])
        assert line.get_linewidth() == outcome_guide.RECORD_PERIMETER_WIDTH_PT
        assert line.get_linestyle() == "-"
        outline = line.get_path_effects()[0]
        assert outline._gc["linewidth"] == outcome_guide.RECORD_PERIMETER_WIDTH_PT + outcome_guide.PERIMETER_OUTLINE_EXTRA_PT
        assert outline._gc["foreground"] == outcome_guide.PERIMETER_OUTLINE_COLOUR
    peak = next(line for line in ax.lines if line.get_marker() == "+")
    assert peak.get_color() == outcome_guide.PEAK_COLOUR
    assert to_hex(ax.get_facecolor()) == to_hex(outcome_guide.NO_DATA_GREY_LEVEL)
    assert ax.images[0].get_cmap().name == style.colormap_name
    assert to_hex(ax.collections[-1].get_edgecolor()[0]) == to_hex(outcome_guide.NO_DATA_EDGE_LEVEL)



def test_each_number_has_its_colour_map_colour_and_stays_readable() -> None:
    markup = _build()
    style = outcome_guide._read_viewer_style()
    colour_map = matplotlib.colormaps[style.colormap_name]
    low, high = style.scale_hz
    squares = re.findall(r'class="guide-value-square" data-hz="(\d+)"[^>]*? fill="(#[0-9a-f]{6})"', markup)
    assert sorted(int(hz) for hz, _ in squares) == [30, 38, 54, 62, 78, 84]
    for hz, fill in squares:
        assert fill == to_hex(colour_map((float(hz) - low) / (high - low)))
        ink = outcome_guide._readable_ink(fill)
        assert outcome_guide._contrast(ink, fill) >= 4.5
    for hz, fill in re.findall(r'class="guide-heat" data-hz="([\d.]+)"[^>]*? fill="(#[0-9a-f]{6})"', markup):
        assert fill == to_hex(colour_map((float(hz) - low) / (high - low)))


def test_every_number_on_the_firing_map_feeds_an_outcome() -> None:
    style = outcome_guide._read_viewer_style()
    label_of = LABELS.__getitem__
    firing_svg = outcome_guide._global_svg(outcome_guide._build_shapes(), label_of, style)
    meanings = outcome_guide._meanings()
    outcome_guide._raise_unless_firing_numbers_explained(firing_svg, meanings)
    extra = firing_svg + '<rect class="guide-value-square" data-hz="31"/>'
    with pytest.raises(outcome_guide.OutcomeGuideError, match="no mean's sum uses it"):
        outcome_guide._raise_unless_firing_numbers_explained(extra, meanings)


def test_each_region_shows_two_values_and_no_bracket() -> None:
    style = outcome_guide._read_viewer_style()
    firing_svg = outcome_guide._global_svg(outcome_guide._build_shapes(), LABELS.__getitem__, style)
    assert firing_svg.count('class="guide-value-square"') == 6
    assert "bracket" not in _build().lower()


def test_firing_arrows_end_on_their_numbers() -> None:
    regions = outcome_guide._firing_layout(outcome_guide._GLOBAL_VIEW, outcome_guide._build_shapes())
    assert [region.name for region in regions] == ["outer", "mid", "core"]
    for region in regions:
        assert region.low.touches(region.mean_tip) and region.high.touches(region.mean_tip)
        assert region.high.touches(region.max_tip)
        assert not region.low.touches(region.max_tip)
        assert region.high.value > region.low.value
        for start, tip in ((region.mean_start, region.mean_tip), (region.max_start, region.max_tip)):
            for corner in outcome_guide._arrow_head_corners(start, tip):
                assert not region.low.number_is_under(corner)
                assert not region.high.number_is_under(corner)


def test_squares_that_do_not_meet_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(outcome_guide._FIRING_ROWS_MM, "core", -3.2)
    with pytest.raises(outcome_guide.OutcomeGuideError, match="do not share an edge"):
        _build()


def test_an_arrow_over_a_number_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(outcome_guide._FIRING_LABEL_Y, "core", (200.0, 342.0))
    with pytest.raises(outcome_guide.OutcomeGuideError, match="covers a printed number"):
        _build()


def test_a_third_value_in_a_region_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(outcome_guide, "_TOUCH_CORE_HZ", (30.0, 44.0, 40.0))
    with pytest.raises(outcome_guide.OutcomeGuideError, match="expected two values"):
        _build()


def test_each_square_shows_what_the_map_holds_at_its_spot() -> None:
    shapes = outcome_guide._build_shapes()
    outcome_guide._global_svg(shapes, LABELS.__getitem__, outcome_guide._read_viewer_style())
    assert abs(outcome_guide._field_value(shapes, outcome_guide._GROUP_PEAK) - outcome_guide._MAP_PEAK_HZ) < 0.5
    on_core = outcome_guide._at_angle(shapes.core, 180.0)
    just_inside = (on_core[0] + 0.05, on_core[1])
    assert abs(outcome_guide._field_value(shapes, just_inside) - outcome_guide._MAP_CORE_LEVEL_HZ) < 1.0


@pytest.mark.parametrize("name, values", [("_TOUCH_CORE_HZ", (40.0, 44.0)), ("_TOUCH_OUTER_HZ", (50.0, 60.0))])
def test_a_value_outside_its_regions_levels_raises(monkeypatch: pytest.MonkeyPatch, name: str, values: tuple) -> None:
    monkeypatch.setattr(outcome_guide, name, values)
    with pytest.raises(outcome_guide.OutcomeGuideError, match="region|does not cross"):
        _build()


def test_a_value_beyond_the_colour_scale_raises() -> None:
    with pytest.raises(outcome_guide.OutcomeGuideError, match="outside the colour scale"):
        outcome_guide._read_viewer_style().colour(1000.0)


@pytest.mark.parametrize("extra", ["A", "pages-only", "--redraw"])
def test_the_page_only_rebuild_takes_no_other_argument(extra: str) -> None:
    with pytest.raises(ValueError, match="takes no other argument"):
        all_outcomes_build.main(["top-page-only", extra])


def test_names_printed_on_top_of_each_other_are_named() -> None:
    assert overprinted_numbers([(0.0, 0.0), (1.0, 1.0), (20.0, 20.0)]) == [0, 1]
    assert overprinted_numbers([(0.0, 0.0), (20.0, 0.0), (0.0, 5.0)]) == []


@pytest.mark.parametrize(
    "table, sessions, expected",
    [("SAI", ("SAI", "SAI"), "SAI"), ("SAI", ("SAII",), SOURCES_DISAGREE), (None, ("SAI",), NO_CATEGORY), ("SAI", (), NO_CATEGORY)],
)
def test_two_sources_are_compared_not_guessed(table: str | None, sessions: tuple, expected: str) -> None:
    assert compare_sources(table, sessions) == expected


def test_a_category_with_no_colour_raises() -> None:
    with pytest.raises(ValueError, match="no colour"):
        categories_in_order({"ST13-01": "invented"})


def test_rows_follow_the_category_order_with_a_gap_between() -> None:
    categories = {"ST2": "CT", "ST1": "SAII", "ST4": "SAI", "ST3": "SAI"}
    rows, n_rows = rows_by_category(list(categories), categories, "tap")
    assert [key[0] for key in sorted(rows, key=rows.get)] == ["ST3", "ST4", "ST1", "ST2"]
    assert rows[("ST4", "tap")] == 1.0
    assert rows[("ST1", "tap")] > 2.0
    assert rows[("ST2", "tap")] > rows[("ST1", "tap")] + 1.0
    assert n_rows == rows[("ST2", "tap")] + 1.0
