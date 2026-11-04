"""Result A for all 13 outcomes: scatter, histograms on both axes, curve, words and sparse band.

One PNG per neuron × contact type holds 13 outcomes × 3 dimensions, firing and map parts apart, and
the same panels appear on shorter pages per outcome family. A panel's square shows its prediction
level. A set with no result keeps its place and says "not computable". Each drawing also returns
what it drew, for the claim check.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from analysis.touch_response_curves.figures.all_outcomes_data import (
    COVERAGE_MARK,
    COVERAGE_OUTCOME,
    N_OUTCOMES,
    LEVEL_BELOW_ZERO,
    LEVEL_FLAT,
    LEVEL_NOT_COMPUTABLE,
    OUTCOME_Y_LABELS,
    AllOutcomes,
    CurveRecord,
    save_checked,
    to_pixels,
    visible_texts,
    write_manifest,
)
from analysis.touch_response_curves.figures.common import curve_values
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    HIGHLIGHT_PALE,
    NEUTRAL_INK,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    axes_at_points,
    new_canvas,
    text_at_points,
)

WIDTH_PT = 456.0

_LEFT_PT = 29.0
_COLUMN_PITCH_PT = 150.0
_MAIN_WIDTH_PT = 96.0
_MAIN_HEIGHT_PT = 74.0
_SIDE_WIDTH_PT = 20.0
_TOP_HEIGHT_PT = 15.0
_SIDE_GAP_PT = 2.0
_CHIP_PT = 12.0

_WORD_FONT_PT = 5.7
_WORD_LINE_PT = 6.7
_WORD_WRAP_CHARACTERS = 47
_REASON_WRAP_CHARACTERS = 34
_N_WORD_LINES_FIRING = 3
_N_WORD_LINES_MAP = 6  # A map panel prints both prediction scores by name.
_FOOT_FONT_PT = 5.4
_FOOT_LINE_PT = 6.5
_TICK_FONT_PT = 5.5
_LABEL_FONT_PT = 6.0

_ROW_TITLE_PT = 10.0
_BELOW_MAIN_PT = 29.0  # Tick labels, axis label and the two foot lines.
_ROW_GAP_PT = 6.0


def _row_height(n_word_lines: int) -> float:
    return (
        _ROW_TITLE_PT + n_word_lines * _WORD_LINE_PT + 2.0 + _TOP_HEIGHT_PT + _SIDE_GAP_PT + _MAIN_HEIGHT_PT
        + _BELOW_MAIN_PT + _ROW_GAP_PT
    )


_BANNER_PT = 14.0
_SECTION_GAP_PT = 8.0
_TOP_BLOCK_PT = 82.0
_BOTTOM_MARGIN_PT = 4.0
_FRAME_BELOW_PT = 3.0

_CURVE_COLOR = CATEGORICAL_COLORS[3]
_POINT_COLOR = NEUTRAL_LIGHT
_POINT_SIZE = 2.0
_N_HISTOGRAM_BINS = 24
_MANIFEST_CURVE_STEP = 37


@dataclass(frozen=True)
class Section:
    """A run of outcomes on one kind of point, under one banner."""

    banner: str
    outcomes: tuple[str, ...]
    n_word_lines: int
    is_coverage: bool = False


@dataclass(frozen=True)
class PageSpec:
    """One page: a short name for the file and selector, its words, and which sections it holds."""

    stem: str
    title: str
    sections: tuple[Section, ...]


def _firing_banner() -> str:
    return "Per touch: firing outcomes. Each point is one touch."


def _map_banner() -> str:
    return "Per group: map outcomes. Each point is one group of similar touches; neighbouring groups share touches."


def _coverage_banner() -> str:
    return f"Per group, {COVERAGE_MARK}: how much skin the group's touches reached."


def all_sections(data: AllOutcomes) -> tuple[Section, ...]:
    return (
        Section(_firing_banner(), data.firing_outcomes, _N_WORD_LINES_FIRING),
        Section(_map_banner(), tuple(item for item in data.map_outcomes if item != COVERAGE_OUTCOME), _N_WORD_LINES_MAP),
        Section(_coverage_banner(), (COVERAGE_OUTCOME,), _N_WORD_LINES_MAP, is_coverage=True),
    )


def page_specs(data: AllOutcomes) -> tuple[PageSpec, ...]:
    """Return the pages per outcome family, each outcome on exactly one page. A renamed outcome raises."""
    pages = (
        PageSpec("firing_core", "core firing", (Section(_firing_banner(), ("mean_core_firing", "max_core_firing"), _N_WORD_LINES_FIRING),)),
        PageSpec("firing_mid_band", "mid-band firing", (Section(_firing_banner(), ("mean_mid_band_firing", "max_mid_band_firing"), _N_WORD_LINES_FIRING),)),
        PageSpec(
            "firing_outer_band_raw",
            "outer-band firing and max raw IFF",
            (Section(_firing_banner(), ("mean_outer_band_firing", "max_outer_band_firing", "max_raw_iff"), _N_WORD_LINES_FIRING),),
        ),
        PageSpec("map_areas", "map areas", (Section(_map_banner(), ("area_core_mm2", "area_mid_mm2", "area_foot_mm2"), _N_WORD_LINES_MAP),)),
        PageSpec(
            "map_dice_peak_coverage",
            "foot Dice, peak shift and coverage area",
            (
                Section(_map_banner(), ("foot_dice", "peak_dist_mm"), _N_WORD_LINES_MAP),
                Section(_coverage_banner(), (COVERAGE_OUTCOME,), _N_WORD_LINES_MAP, is_coverage=True),
            ),
        ),
    )
    listed = [outcome for page in pages for section in page.sections for outcome in section.outcomes]
    expected = [*data.firing_outcomes, *data.map_outcomes]
    if sorted(listed) != sorted(expected):
        raise ValueError(f"Pages list {sorted(listed)}, the runs hold {sorted(expected)}")
    return pages


def _height_of(sections: Sequence[Section]) -> float:
    """Return the canvas height, rounded up to a whole multiple of 6 pt, which is a whole 25 px."""
    rows = sum(len(section.outcomes) * _row_height(section.n_word_lines) for section in sections)
    needed = _TOP_BLOCK_PT + rows + len(sections) * (_BANNER_PT + _SECTION_GAP_PT) + _BOTTOM_MARGIN_PT
    return math.ceil(needed / 6.0) * 6.0


def _chip(figure: Figure, data: AllOutcomes, level: str, left: float, bottom: float, size: float = _CHIP_PT) -> list[float]:
    """Draw one level's square and return its pixel box as left, top, right, bottom."""
    ax = axes_at_points(figure, left, bottom, size, size)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.add_patch(
        Rectangle((0, 0), 1, 1, facecolor=data.level_fill(level), edgecolor=data.level_edge(level),
                  hatch=data.level_hatch(level), linewidth=0.4, clip_on=False)
    )
    if level == LEVEL_NOT_COMPUTABLE:
        ax.plot([0, 1], [0, 1], color=NEUTRAL_MID, linewidth=0.5)
        ax.plot([0, 1], [1, 0], color=NEUTRAL_MID, linewidth=0.5)
    elif level == LEVEL_FLAT:
        ax.plot([0.15, 0.85], [0.5, 0.5], color=NEUTRAL_INK, linewidth=0.6)
    x0, y0 = to_pixels(figure, left, bottom + size)
    x1, y1 = to_pixels(figure, left + size, bottom)
    return [x0, y0, x1, y1]


def _draw_computable_panel(figure: Figure, data: AllOutcomes, record: CurveRecord, left: float, bottom: float) -> dict:
    ax = axes_at_points(figure, left, bottom, _MAIN_WIDTH_PT, _MAIN_HEIGHT_PT)
    x_limits = data.x_limits(record)
    y_limits = data.y_limits(record)
    gap = None
    if record.gap_status == "gap_found":
        gap = [record.gap_lower, record.gap_upper]
        ax.axvspan(*gap, facecolor=HIGHLIGHT_PALE, edgecolor="none", zorder=0)
    ax.scatter(record.x, record.y, s=_POINT_SIZE, c=_POINT_COLOR, linewidths=0, zorder=2)
    full = np.linspace(record.x.min(), record.x.max(), 400)
    inside = np.linspace(record.x_lower, record.x_upper, 300)
    full_values = curve_values(record.named_fit, full)
    inside_values = curve_values(record.named_fit, inside)
    ax.plot(full, full_values, color=_CURVE_COLOR, linewidth=0.5, zorder=3)
    ax.plot(inside, inside_values, color=_CURVE_COLOR, linewidth=1.3, zorder=4)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=_TICK_FONT_PT, length=2.0, pad=1.2)
    ax.set_xlabel(data.dimension_axis_label(record.dimension), fontsize=_LABEL_FONT_PT, labelpad=0.8)
    ax.set_ylabel(OUTCOME_Y_LABELS[record.outcome], fontsize=_LABEL_FONT_PT, labelpad=1.0)

    top = axes_at_points(figure, left, bottom + _MAIN_HEIGHT_PT + _SIDE_GAP_PT, _MAIN_WIDTH_PT, _TOP_HEIGHT_PT)
    top_counts, _, _ = top.hist(record.x, bins=_N_HISTOGRAM_BINS, range=x_limits, color=NEUTRAL_MID)
    top.set_xlim(*x_limits)
    top.set_axis_off()

    right = axes_at_points(figure, left + _MAIN_WIDTH_PT + _SIDE_GAP_PT, bottom, _SIDE_WIDTH_PT, _MAIN_HEIGHT_PT)
    right_counts, _, _ = right.hist(record.y, bins=_N_HISTOGRAM_BINS, range=y_limits, orientation="horizontal", color=NEUTRAL_MID)
    right.set_ylim(*y_limits)
    right.set_axis_off()
    low, high = float(inside_values.min()), float(inside_values.max())
    marker_x = right.get_xlim()[1]
    if high > low:
        right.vlines(marker_x, low, high, color=_CURVE_COLOR, linewidth=1.6, clip_on=False, zorder=4)
    else:
        right.plot(marker_x, low, marker="D", markersize=2.0, color=_CURVE_COLOR, clip_on=False, zorder=4)

    return {
        "n_scatter": int(ax.collections[0].get_offsets().shape[0]),
        "scatter_sum_x": float(np.sum(ax.collections[0].get_offsets()[:, 0])),
        "scatter_sum_y": float(np.sum(ax.collections[0].get_offsets()[:, 1])),
        "curve_x": full[::_MANIFEST_CURVE_STEP].tolist(),
        "curve_y": full_values[::_MANIFEST_CURVE_STEP].tolist(),
        "gap": gap,
        "top_hist_total": float(np.sum(top_counts)),
        "right_hist_total": float(np.sum(right_counts)),
        "x_limits": list(x_limits),
        "y_limits": list(y_limits),
    }


def _draw_not_computable_panel(figure: Figure, data: AllOutcomes, record: CurveRecord, left: float, bottom: float) -> dict:
    ax = axes_at_points(figure, left, bottom, _MAIN_WIDTH_PT, _MAIN_HEIGHT_PT)
    ax.set_facecolor(NEUTRAL_PALE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([0, 1], [0, 1], color=NEUTRAL_MID, linewidth=0.5, zorder=1)
    ax.plot([0, 1], [1, 0], color=NEUTRAL_MID, linewidth=0.5, zorder=1)
    ax.text(
        0.5, 0.5, f"{LEVEL_NOT_COMPUTABLE}:\nmid band is empty", ha="center", va="center", fontsize=_WORD_FONT_PT,
        fontweight="bold", zorder=2, bbox={"facecolor": NEUTRAL_PALE, "edgecolor": "none", "pad": 1.5},
    )
    ax.set_xlabel(data.dimension_axis_label(record.dimension), fontsize=_LABEL_FONT_PT, labelpad=0.8)
    ax.set_ylabel(OUTCOME_Y_LABELS[record.outcome], fontsize=_LABEL_FONT_PT, labelpad=1.0)
    return {"n_scatter": 0}


def _draw_panel(figure: Figure, data: AllOutcomes, record: CurveRecord, left: float, bottom: float, n_word_lines: int) -> dict:
    """Draw one curve set whose main axes have this lower left corner; return what it drew."""
    level = data.level_of(record)
    if record.is_computable:
        drawn = _draw_computable_panel(figure, data, record, left, bottom)
        lines = data.score_lines(record, _WORD_WRAP_CHARACTERS)
        foot = [data.n_line(record), data.gap_line(record)]
    else:
        drawn = _draw_not_computable_panel(figure, data, record, left, bottom)
        reason = record.reason.split(": ", 1)[1]
        lines = ["no result", *textwrap.wrap(reason, _REASON_WRAP_CHARACTERS)]
        foot = [data.n_line(record), f"no {record.point_word} to look for a sparse stretch"]
    if len(lines) > n_word_lines:
        raise ValueError(f"{record.key}: {len(lines)} lines of words, the panel holds {n_word_lines}: {lines}")

    header_top = bottom + _MAIN_HEIGHT_PT + _SIDE_GAP_PT + _TOP_HEIGHT_PT + 2.0 + n_word_lines * _WORD_LINE_PT
    for index, line in enumerate(lines):
        text_at_points(figure, left, header_top - (index + 1) * _WORD_LINE_PT, line, fontsize=_WORD_FONT_PT, va="bottom")
    for index, line in enumerate(foot):
        text_at_points(
            figure, left, bottom - 16.0 - (index + 1) * _FOOT_LINE_PT, line, fontsize=_FOOT_FONT_PT, va="bottom",
        )
    chip_box = _chip(
        figure, data, level, left + _MAIN_WIDTH_PT + _SIDE_GAP_PT + 2.0, bottom + _MAIN_HEIGHT_PT + _SIDE_GAP_PT + 1.5,
    )
    return {
        "neuron": record.neuron,
        "contact_type": record.contact_type,
        "outcome": record.outcome,
        "dimension": record.dimension,
        "lines": lines,
        "foot": foot,
        "chip_box": chip_box,
        **drawn,
    }


def _draw_top_block(figure: Figure, data: AllOutcomes, neuron: str, contact_type: str, height: float, subtitle: str) -> None:
    y = height - 11.0
    text_at_points(figure, 4.0, y, f"{neuron} × {contact_type}", fontsize=9.0, fontweight="bold", va="bottom")
    text_at_points(figure, 92.0, y + 0.8, subtitle, fontsize=6.5, va="bottom")
    notes = (
        "Thick curve: 5th to 95th percentile of the dimension. Thin curve: the rest of its range. Pale band: sparse stretch of points. "
        "Bar at the right of a panel:",
        "how far the thick curve moves. Grey bars: how the points spread along each axis. Fits: how closely the curve passes the points "
        "it was drawn from.",
        "Predicts: how well it guesses points it never saw, compared with their average; the square in each panel's corner shows this "
        "score. Below 0: worse than the average.",
        "Strengths per touch and per group are not directly comparable: averaging removes noise. A named-flat curve is drawn flat "
        "and its closest curve is stated.",
        "Map outcomes print two predictions. Against the training average: compared with the average of the groups the curve was drawn from.",
        "Against the overall average: compared with the average of all groups, the hidden one and its neighbours included.",
        data.score_statement,
    )
    for index, note in enumerate(notes):
        text_at_points(figure, 4.0, y - 8.0 - index * 7.2, note, fontsize=5.5, va="bottom")
    legend_y = y - 8.0 - len(notes) * 7.2 - 4.5
    x = 4.0
    text_at_points(figure, x, legend_y + 0.6, "Square:", fontsize=5.8, va="bottom")
    x += 22.0
    for level in data.levels:
        _chip(figure, data, level, x, legend_y, 7.0)
        text = text_at_points(figure, x + 9.0, legend_y + 0.6, data.level_label(level), fontsize=5.8, va="bottom")
        x += 9.0 + text.get_window_extent(figure.canvas.get_renderer()).width * 72.0 / figure.dpi + 8.0


def _draw_sections(figure: Figure, data: AllOutcomes, neuron: str, contact_type: str, sections: Sequence[Section], top: float) -> list[dict]:
    panels = []
    cursor = top
    for section in sections:
        cursor -= _BANNER_PT
        background = HIGHLIGHT_PALE if section.is_coverage else NEUTRAL_PALE
        banner = axes_at_points(figure, 0.0, cursor + 2.0, WIDTH_PT, _BANNER_PT - 3.0)
        banner.set_axis_off()
        banner.set_xlim(0, 1)
        banner.set_ylim(0, 1)
        banner.add_patch(Rectangle((0, 0), 1, 1, facecolor=background, edgecolor="none"))
        text_at_points(figure, 4.0, cursor + 4.6, section.banner, fontsize=6.6, fontweight="bold", va="bottom")
        for outcome in section.outcomes:
            title_bottom = cursor - _ROW_TITLE_PT + 1.5
            title = data.outcome_label(outcome)
            text_at_points(figure, 4.0, title_bottom, title, fontsize=6.8, fontweight="bold", va="bottom")
            bottom = (
                cursor - _ROW_TITLE_PT - section.n_word_lines * _WORD_LINE_PT - 2.0 - _TOP_HEIGHT_PT - _SIDE_GAP_PT - _MAIN_HEIGHT_PT
            )
            for index, dimension in enumerate(data.dimensions):
                record = data.of(neuron, contact_type, outcome, dimension)
                panels.append(_draw_panel(figure, data, record, _LEFT_PT + index * _COLUMN_PITCH_PT, bottom, section.n_word_lines))
            if section.is_coverage:
                frame_bottom = bottom - _BELOW_MAIN_PT - _FRAME_BELOW_PT
                frame = axes_at_points(figure, 1.0, frame_bottom, WIDTH_PT - 2.0, cursor - frame_bottom)
                frame.set_axis_off()
                frame.set_xlim(0, 1)
                frame.set_ylim(0, 1)
                frame.patch.set_visible(False)
                frame.add_patch(Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=CATEGORICAL_COLORS[0], linewidth=0.8, linestyle=(0, (3, 2))))
            cursor -= _row_height(section.n_word_lines)
        cursor -= _SECTION_GAP_PT
    return panels


def draw_sections_figure(
    data: AllOutcomes, neuron: str, contact_type: str, sections: Sequence[Section], subtitle: str, stem_path: Path,
    manifest_path: Path, allow_overwrite: bool,
) -> Path:
    """Draw and save one PNG of these sections, with its record of what was drawn."""
    height = _height_of(sections)
    figure = new_canvas(WIDTH_PT, height)
    figure.canvas.get_renderer()
    _draw_top_block(figure, data, neuron, contact_type, height, subtitle)
    panels = _draw_sections(figure, data, neuron, contact_type, sections, height - _TOP_BLOCK_PT)
    path = save_checked(figure, stem_path, WIDTH_PT, height, allow_overwrite)
    write_manifest(
        manifest_path,
        {
            "figure": str(path), "map_score": data.map_score.key, "neuron": neuron, "contact_type": contact_type,
            "panels": panels, "texts": visible_texts(figure),
        },
    )
    return path


def grid_stem(neuron: str, contact_type: str) -> str:
    return f"P15_{neuron}_{contact_type}_all_{N_OUTCOMES}_outcomes"


def page_stem(neuron: str, contact_type: str, index: int, page: PageSpec) -> str:
    return f"P15_{neuron}_{contact_type}_page{index}_{page.stem}"


def draw_neuron_contact(data: AllOutcomes, neuron: str, contact_type: str, folder: Path, manifest_folder: Path, allow_overwrite: bool, what: str) -> list[Path]:
    """Draw the grid, the pages or both of one neuron × contact type, as ``what`` says."""
    if what not in ("grid", "pages", "both"):
        raise ValueError(f"Unknown part {what!r}")
    paths = []
    if what in ("grid", "both"):
        stem = grid_stem(neuron, contact_type)
        paths.append(
            draw_sections_figure(
                data, neuron, contact_type, all_sections(data), f"{N_OUTCOMES} outcomes × 3 dimensions", folder / stem,
                manifest_folder / f"{stem}.json", allow_overwrite,
            )
        )
    if what in ("pages", "both"):
        pages = page_specs(data)
        for index, page in enumerate(pages, start=1):
            stem = page_stem(neuron, contact_type, index, page)
            paths.append(
                draw_sections_figure(
                    data, neuron, contact_type, page.sections, f"page {index} of {len(pages)}: {page.title}",
                    folder / "pages" / stem, manifest_folder / f"{stem}.json", allow_overwrite,
                )
            )
    return paths


__all__ = ["LEVEL_BELOW_ZERO", "draw_neuron_contact", "grid_stem", "page_specs", "page_stem"]
