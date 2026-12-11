"""Result B for all 13 outcomes: real-curve squares, word icons and the triangle of shares.

48 columns do not fit one journal width, so the per-touch and per-group parts sit on separate rows,
and coverage stands detached beside the other 8 map outcomes. Each design comes in two layouts. A
curve set with no result keeps its place, crossed out. Each drawing returns what it drew, for the
claim check.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from analysis.touch_response_curves.figures.all_outcomes_data import (
    BELOW_ZERO_FILL,
    COVERAGE_MARK,
    COVERAGE_OUTCOME,
    LEVEL_BELOW_ZERO,
    LEVEL_FLAT,
    LEVEL_NOT_COMPUTABLE,
    OUTCOME_Y_LABELS,
    PART_FIRING,
    PART_MAP,
    AllOutcomes,
    CurveRecord,
    overlapping_texts,
    raise_on_forbidden_text,
    save_checked,
    visible_texts,
    write_manifest,
)
from analysis.touch_response_curves.figures.neuron_categories import categories_in_order, categories_of, category_colour, short_name
from analysis.touch_response_curves.figures.outcome_guide import _readable_ink
from analysis.touch_response_curves.figures.result_b_protos import _WORD_ICONS, _ternary_point
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    HIGHLIGHT_PALE,
    NEUTRAL_INK,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    axes_at_points,
    new_canvas,
    save_figure,
    text_at_points,
)

WIDTH_PT = 456.0

_GRID_LEFT_PT = 46.0
_SQUARE_PT = 12.9
_OUTCOME_GAP = 0.45
_COVERAGE_GAP = 1.3
_CONTACT_GAP_ROWS = 0.8
_BANNER_PT = 12.0
_HEAD_PT = 42.0
_PART_GAP_PT = 8.0
_LEGEND_LEFT_PT = 362.0
_FOOT_LINE_PT = 7.2
_COVERAGE_FRAME_COLOR = CATEGORICAL_COLORS[0]

_NOT_COMPUTABLE_KEY = f"{LEVEL_NOT_COMPUTABLE}:\nmid band empty"
_FIRING_BANNER = "Per touch: firing outcomes"
_MAP_BANNER = "Per group: map outcomes"
_NOT_COMPARABLE = "Strengths per touch and per group are not directly comparable: averaging removes noise."

# Line weights by level, in the order of the original icon figure, with below 0 added.
_LEVEL_WIDTHS = {LEVEL_FLAT: 0.5, LEVEL_BELOW_ZERO: 0.7}
_BAND_WIDTHS = (0.5, 0.8, 1.2, 1.7)
_FLAT_DASH = (0, (1, 1.5))
_BELOW_ZERO_DASH = (0, (2.2, 1.2))

_TRIANGLE_HEIGHT_RATIO = math.sqrt(3) / 2


def _snap(height_pt: float) -> float:
    """Round a canvas height up to a whole multiple of 6 pt, which is a whole 25 px."""
    return math.ceil(height_pt / 6.0) * 6.0


def _wrapped_outcome(data: AllOutcomes, outcome: str) -> str:
    label = data.outcome_label(outcome)
    for old, new in (
        (" firing", "\nfiring"),
        ("max raw IFF", "max raw\nIFF"),
        (f" ({COVERAGE_MARK})", "\n(describes\nthe touches)"),
    ):
        label = label.replace(old, new)
    return label


def _pixel_box(figure: Figure, ax, x0: float, y0: float, x1: float, y1: float) -> list[float]:
    """Return a data-coordinate box as PNG pixel left, top, right and bottom."""
    height = figure.bbox.height
    (a, b), (c, d) = ax.transData.transform([(x0, y0), (x1, y1)])
    return [float(min(a, c)), float(height - max(b, d)), float(max(a, c)), float(height - min(b, d))]


def _column_positions(data: AllOutcomes, outcomes: Sequence[str]) -> tuple[dict, dict, float]:
    """Return x per outcome × dimension, the x span per outcome, and the total width in squares."""
    positions = {}
    spans = {}
    cursor = 0.0
    for index, outcome in enumerate(outcomes):
        if outcome == COVERAGE_OUTCOME:
            cursor += _COVERAGE_GAP - _OUTCOME_GAP
        start = cursor
        for dimension in data.dimensions:
            positions[(outcome, dimension)] = cursor
            cursor += 1.0
        spans[outcome] = (start, cursor)
        if index < len(outcomes) - 1:
            cursor += _OUTCOME_GAP
    return positions, spans, cursor


def _row_positions(data: AllOutcomes, contact_types: Sequence[str]) -> tuple[dict, float]:
    positions = {}
    cursor = 0.0
    for index, contact_type in enumerate(contact_types):
        for neuron in data.neurons:
            positions[(neuron, contact_type)] = cursor
            cursor += 1.0
        if index < len(contact_types) - 1:
            cursor += _CONTACT_GAP_ROWS
    return positions, cursor


def _part_height(data: AllOutcomes, contact_types: Sequence[str]) -> float:
    _, n_rows = _row_positions(data, contact_types)
    return _BANNER_PT + _HEAD_PT + n_rows * _SQUARE_PT


def _draw_part(
    figure: Figure,
    data: AllOutcomes,
    banner: str,
    outcomes: Sequence[str],
    contact_types: Sequence[str],
    top_pt: float,
    draw_cell: Callable,
) -> tuple[list[dict], float]:
    """Draw one part's banner, heads and squares below ``top_pt``; return the cells and its bottom."""
    positions, spans, n_columns = _column_positions(data, outcomes)
    rows, n_rows = _row_positions(data, contact_types)
    height = n_rows * _SQUARE_PT
    bottom = top_pt - _BANNER_PT - _HEAD_PT - height

    strip = axes_at_points(figure, 0.0, top_pt - _BANNER_PT + 1.5, WIDTH_PT, _BANNER_PT - 3.0)
    strip.set_axis_off()
    strip.set_xlim(0, 1)
    strip.set_ylim(0, 1)
    strip.add_patch(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none"))
    text_at_points(figure, 4.0, top_pt - _BANNER_PT + 3.6, banner, fontsize=6.4, fontweight="bold", va="bottom")

    ax = axes_at_points(figure, _GRID_LEFT_PT, bottom, n_columns * _SQUARE_PT, height)
    ax.set_xlim(0, n_columns)
    ax.set_ylim(n_rows, 0)
    ax.set_axis_off()

    for (neuron, contact_type), y in rows.items():
        ax.text(-0.25, y + 0.5, neuron, ha="right", va="center", fontsize=5.6)
    for contact_type in contact_types:
        ys = [y for (_, item), y in rows.items() if item == contact_type]
        ax.text(-3.3, (min(ys) + max(ys) + 1) / 2, contact_type, rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold")

    for outcome in outcomes:
        start, end = spans[outcome]
        label = _wrapped_outcome(data, outcome)
        if outcome == COVERAGE_OUTCOME:
            ax.add_patch(
                Rectangle((start - 0.14, -3.32), end - start + 0.28, n_rows + 3.42, facecolor="none", edgecolor=_COVERAGE_FRAME_COLOR,
                          linewidth=0.8, linestyle=(0, (3, 2)), clip_on=False, zorder=1)
            )
            ax.add_patch(
                Rectangle((start - 0.14, -3.32), end - start + 0.28, 1.9, facecolor=HIGHLIGHT_PALE, edgecolor="none", clip_on=False, zorder=0)
            )
        ax.text((start + end) / 2, -1.65, label, ha="center", va="bottom", fontsize=5.0, linespacing=1.02)
        for dimension in data.dimensions:
            x = positions[(outcome, dimension)]
            ax.text(x + 0.5, -0.12, data.dimension_labels[dimension], rotation=90, ha="center", va="bottom", fontsize=4.6)

    cells = []
    for contact_type in contact_types:
        for neuron in data.neurons:
            y = rows[(neuron, contact_type)]
            for outcome in outcomes:
                for dimension in data.dimensions:
                    record = data.of(neuron, contact_type, outcome, dimension)
                    drawn = draw_cell(figure, ax, data, record, positions[(outcome, dimension)], y)
                    cells.append(
                        {"neuron": neuron, "contact_type": contact_type, "outcome": outcome, "dimension": dimension, **drawn}
                    )
    return cells, bottom


def _cross(ax, x: float, y: float, color: str = NEUTRAL_MID) -> None:
    ax.plot([x + 0.14, x + 0.86], [y + 0.14, y + 0.86], color=color, linewidth=0.5)
    ax.plot([x + 0.14, x + 0.86], [y + 0.86, y + 0.14], color=color, linewidth=0.5)


def _draw_curve_square(figure: Figure, ax, data: AllOutcomes, record: CurveRecord, x: float, y: float) -> dict:
    level = data.level_of(record)
    ax.add_patch(
        Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=data.level_fill(level), edgecolor=data.level_edge(level),
                  hatch=data.level_hatch(level), linewidth=0.3)
    )
    box = _pixel_box(figure, ax, x + 0.04, y + 0.04, x + 0.96, y + 0.96)
    if level == LEVEL_NOT_COMPUTABLE:
        _cross(ax, x, y)
        return {"box": box, "curve_x": None, "curve_y": None}
    px, py = data.normalised_curve(record)
    ax.plot(x + 0.14 + 0.72 * px, y + 0.82 - 0.64 * py, color=data.level_ink(level), linewidth=0.7, solid_capstyle="butt")
    return {"box": box, "curve_x": px.tolist(), "curve_y": py.tolist()}


def _line_style_of(data: AllOutcomes, level: str) -> dict:
    """Return colour, width and dash of an icon. Weight follows the prediction's band."""
    if level == LEVEL_FLAT:
        return {"color": NEUTRAL_LIGHT, "linewidth": _LEVEL_WIDTHS[LEVEL_FLAT], "linestyle": _FLAT_DASH}
    if level == LEVEL_BELOW_ZERO:
        return {"color": BELOW_ZERO_FILL, "linewidth": _LEVEL_WIDTHS[LEVEL_BELOW_ZERO], "linestyle": _BELOW_ZERO_DASH}
    index = data.band_labels.index(level)
    color = NEUTRAL_LIGHT if index == 0 else data.level_fill(level)
    return {"color": color, "linewidth": _BAND_WIDTHS[index], "linestyle": "-"}


def _draw_word_icon(figure: Figure, ax, data: AllOutcomes, record: CurveRecord, x: float, y: float) -> dict:
    level = data.level_of(record)
    box = _pixel_box(figure, ax, x + 0.04, y + 0.04, x + 0.96, y + 0.96)
    if level == LEVEL_NOT_COMPUTABLE:
        _cross(ax, x, y)
        return {"box": box, "icon": None, "line_color": None, "line_width": None}
    points = np.array(_WORD_ICONS[record.words])
    style = _line_style_of(data, level)
    ax.plot(x + 0.12 + 0.76 * points[:, 0], y + 0.85 - 0.7 * points[:, 1], solid_capstyle="round", **style)
    return {"box": box, "icon": record.words, "line_color": style["color"], "line_width": style["linewidth"]}


def _square_legend_handles(data: AllOutcomes) -> list:
    handles = []
    for level in data.levels:
        if level == LEVEL_NOT_COMPUTABLE:
            handles.append(Rectangle((0, 0), 1, 1, facecolor=data.level_fill(level), edgecolor=NEUTRAL_MID, linewidth=0.4, hatch="xxx", label=_NOT_COMPUTABLE_KEY))
            continue
        handles.append(
            Rectangle((0, 0), 1, 1, facecolor=data.level_fill(level), edgecolor=data.level_edge(level), hatch=data.level_hatch(level),
                      linewidth=0.4, label=data.level_label(level).replace(" (", "\n("))
        )
    return handles


def _line_legend_handles(data: AllOutcomes) -> list:
    handles = [Line2D([], [], color=NEUTRAL_MID, linewidth=0.5, marker="x", markersize=3.5, linestyle="", label=_NOT_COMPUTABLE_KEY)]
    for level in data.levels[1:]:
        handles.append(Line2D([], [], label=data.level_label(level).replace(" (", "\n("), **_line_style_of(data, level)))
    return handles


def _legend_beside(figure: Figure, handles: list, top_pt: float) -> None:
    """Put the legend in the free space to the right of the shorter per-touch part."""
    width, height = figure.get_size_inches() * 72.0
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(_LEGEND_LEFT_PT / width, top_pt / height),
        ncol=1,
        title="predicts, on unseen points",
        title_fontsize=5.8,
        fontsize=5.6,
        handlelength=1.8,
        handleheight=0.9,
        labelspacing=0.45,
        handletextpad=0.5,
        borderaxespad=0,
        borderpad=0,
        alignment="left",
    )


def _foot_notes(figure: Figure, lines: Sequence[str], y_top_pt: float) -> None:
    for index, line in enumerate(lines):
        text_at_points(figure, 4.0, y_top_pt - (index + 1) * _FOOT_LINE_PT, line, fontsize=5.5, va="bottom")


def _flat_range_text(data: AllOutcomes) -> str:
    scores = data.flat_map_scores()
    lowest, highest = data.percent(float(scores.min())), data.percent(float(scores.max()))
    if lowest == highest:
        return f"A named-flat curve stays flat: per touch and per group it scores {lowest} on this score."
    return f"A named-flat curve stays flat whatever its score: per touch it scores 0.0%, per group from {lowest} to {highest} {data.map_score.words}."


def _square_notes(data: AllOutcomes, kind: str) -> list[str]:
    if kind == "curves":
        first = (
            "Each square: the named curve between the 5th and 95th percentile of the dimension, scaled to fill the square, so heights "
            "do not compare between squares."
        )
        second = (
            f"Fill: how well it predicts unseen points. Line at mid-height on a grey square: no change between those percentiles "
            f"({data.count_no_change()} curve sets)."
        )
    elif kind == "icons":
        first = "Each icon: the words of the named curve, not the curve itself. Line weight and colour: how well it predicts unseen points."
        second = "Dashed orange: predicts below 0, worse than the average of the points. Dotted: named flat."
    else:
        raise ValueError(f"Unknown note kind {kind!r}")
    return [data.score_statement, first, second, _flat_range_text(data), _NOT_COMPARABLE]


def _draw_word_key(figure: Figure, bottom_pt: float) -> None:
    key = axes_at_points(figure, _GRID_LEFT_PT, bottom_pt, 400.0, 28.0)
    key.set_xlim(0, 5)
    key.set_ylim(2, 0)
    key.set_axis_off()
    for index, (word, points) in enumerate(_WORD_ICONS.items()):
        points = np.array(points)
        column, line = index % 5, index // 5
        key.plot(column + 0.03 + 0.14 * points[:, 0], line + 0.75 - 0.5 * points[:, 1], color=NEUTRAL_INK, linewidth=0.8)
        name = "no change in the range" if word.startswith("no change") else word.replace(", then ", ",\nthen ")
        key.text(column + 0.2, line + 0.5, name, va="center", fontsize=5.0, linespacing=1.05)


_WORD_KEY_PT = 32.0


def draw_grid_figure(
    data: AllOutcomes, design: str, contact_types: Sequence[str], stem_path: Path, manifest_path: Path, allow_overwrite: bool
) -> Path:
    """Draw P02 (``curves``) or P04 (``icons``) on one page, for these contact types."""
    if design == "curves":
        draw_cell, handles, key_pt = _draw_curve_square, _square_legend_handles(data), 0.0
    elif design == "icons":
        draw_cell, handles, key_pt = _draw_word_icon, _line_legend_handles(data), _WORD_KEY_PT
    else:
        raise ValueError(f"Unknown design {design!r}")
    notes = _square_notes(data, design)
    title_pt = 0.0 if len(contact_types) > 1 else 13.0
    part = _part_height(data, contact_types)
    height = _snap(title_pt + 2 * part + _PART_GAP_PT + key_pt + len(notes) * _FOOT_LINE_PT + 8.0)
    figure = new_canvas(WIDTH_PT, height)
    top = height - 2.0
    if title_pt:
        text_at_points(figure, 4.0, top - 10.0, contact_types[0], fontsize=9.0, fontweight="bold", va="bottom")
        top -= title_pt
    cells_firing, bottom_firing = _draw_part(figure, data, _FIRING_BANNER, data.firing_outcomes, contact_types, top, draw_cell)
    _legend_beside(figure, handles, top - _BANNER_PT - 8.0)
    cells_map, bottom_map = _draw_part(figure, data, _MAP_BANNER, data.map_outcomes, contact_types, bottom_firing - _PART_GAP_PT, draw_cell)
    if key_pt:
        _draw_word_key(figure, bottom_map - key_pt - 1.0)
    _foot_notes(figure, notes, bottom_map - key_pt - 1.0)
    path = save_checked(figure, stem_path, WIDTH_PT, height, allow_overwrite)
    write_manifest(
        manifest_path,
        {
            "figure": str(path), "map_score": data.map_score.key, "design": design, "contact_types": list(contact_types),
            "cells": [*cells_firing, *cells_map], "texts": visible_texts(figure),
        },
    )
    return path


# --- The triangle of shares ------------------------------------------------------------------------


def shares_of(data: AllOutcomes, records: Sequence[CurveRecord]) -> np.ndarray:
    """Return the three strengths that enter the shares: below 0 and named flat both count as 0."""
    return np.array([0.0 if record.is_flat else max(record.prediction, 0.0) for record in records], dtype=float)


def _draw_triangle(
    figure: Figure, data: AllOutcomes, outcomes: Sequence[str], contact_type: str, left: float, bottom: float, side: float,
    size_scale: float, show_corner_words: bool,
) -> dict:
    """Draw one triangle of these outcomes; return its points and counts."""
    height = side * _TRIANGLE_HEIGHT_RATIO
    ax = axes_at_points(figure, left, bottom, side, height)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, _TRIANGLE_HEIGHT_RATIO)
    ax.set_axis_off()
    ax.add_patch(Polygon([(0, 0), (1, 0), (0.5, _TRIANGLE_HEIGHT_RATIO)], closed=True, facecolor="#FFFFFF", edgecolor=NEUTRAL_MID, linewidth=0.6))
    if show_corner_words:
        ax.annotate(data.dimension_labels[data.dimensions[0]], xy=(0.5, _TRIANGLE_HEIGHT_RATIO), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.0)
        ax.annotate(data.dimension_labels[data.dimensions[1]], xy=(0, 0), xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", fontsize=6.0)
        ax.annotate(data.dimension_labels[data.dimensions[2]], xy=(1, 0), xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", fontsize=6.0)
    points = []
    n_all_zero = n_not_computable = n_below_zero = n_flat = 0
    for neuron in data.neurons:
        for outcome in outcomes:
            records = [data.of(neuron, contact_type, outcome, dimension) for dimension in data.dimensions]
            computable = [record.is_computable for record in records]
            if not any(computable):
                n_not_computable += 1
                continue
            if not all(computable):
                raise ValueError(f"{neuron} {contact_type} {outcome}: only some dimensions have a result")
            n_flat += sum(record.is_flat for record in records)
            n_below_zero += sum(data.level_of(record) == LEVEL_BELOW_ZERO for record in records)
            strengths = shares_of(data, records)
            if strengths.sum() <= 0:
                n_all_zero += 1
                continue
            x, y = _ternary_point(strengths / strengths.sum())
            highest = float(strengths.max())
            band = data.band_labels[int(np.searchsorted(data.band_edges, highest, side="right"))]
            area = size_scale * (1.0 + 13.0 * highest)
            if band == data.band_labels[0]:
                ax.scatter(x, y, s=area, facecolors="#FFFFFF", edgecolors=NEUTRAL_MID, linewidths=0.5, zorder=2, clip_on=False)
            else:
                ax.scatter(x, y, s=area, c=data.level_fill(band), linewidths=0.2, edgecolors="#FFFFFF", zorder=3, clip_on=False)
            points.append(
                {"neuron": neuron, "contact_type": contact_type, "outcome": outcome, "x": float(x), "y": float(y), "band": band}
            )
    return {
        "points": points,
        "outcomes": list(outcomes),
        "contact_type": contact_type,
        "n_drawn": len(points),
        "n_all_zero": n_all_zero,
        "n_not_computable": n_not_computable,
        "n_below_zero": n_below_zero,
        "n_flat": n_flat,
    }


def _triangle_legend(figure: Figure, data: AllOutcomes, x_pt: float, y_pt: float) -> None:
    labels = data.band_labels
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4, markerfacecolor="#FFFFFF", markeredgecolor=NEUTRAL_MID, label=labels[0])]
    handles.extend(Line2D([], [], marker="o", linestyle="", markersize=4, color=data.level_fill(label), label=label) for label in labels[1:])
    width, height = figure.get_size_inches() * 72.0
    figure.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(x_pt / width, y_pt / height), ncol=4, handlelength=1.0, columnspacing=1.2,
        handletextpad=0.4, borderaxespad=0, borderpad=0, title="strongest of the three dimensions (also sets the size)", title_fontsize=5.8,
        fontsize=5.6, alignment="left",
    )


def _share_notes(data: AllOutcomes) -> tuple[str, ...]:
    return (
        data.score_statement,
        "Each point: one neuron × contact type on one outcome. Position: each dimension's share of the three predictions on unseen points.",
        "A prediction below 0 and a named-flat curve both count as 0 before the shares are taken, so a point at a corner has one dimension above 0.",
        "Left out: all three dimensions count as 0, so no share exists. Not computable: the mid band is empty. Depth, velocity and area stay three separate dimensions.",
        _NOT_COMPARABLE,
    )


def _write_triangle_counts(figure: Figure, info: dict, left: float, y_top: float, font: float, line: float) -> list[str]:
    """Write a triangle's counts under it, and return the lines."""
    lines = [f"{info['n_drawn']} drawn, {info['n_all_zero']} left out"]
    if info["n_not_computable"]:
        lines.append(f"{info['n_not_computable']} not computable")
    lines.append(f"counted as 0: {info['n_below_zero']} below 0, {info['n_flat']} flat")
    for index, text in enumerate(lines):
        text_at_points(figure, left, y_top - (index + 1) * line, text, fontsize=font, va="bottom")
    return lines


def draw_triangles_by_part(data: AllOutcomes, stem_path: Path, manifest_path: Path, allow_overwrite: bool) -> Path:
    """Variant 1: tap and stroke as columns; per touch, per group and coverage as rows."""
    side, row_gap = 160.0, 40.0
    triangle_height = side * _TRIANGLE_HEIGHT_RATIO
    rows = (
        (_FIRING_BANNER, data.firing_outcomes, NEUTRAL_PALE),
        (f"{_MAP_BANNER}, without coverage area", tuple(item for item in data.map_outcomes if item != COVERAGE_OUTCOME), NEUTRAL_PALE),
        (f"Per group, {COVERAGE_MARK}: {data.outcome_label_without_mark(COVERAGE_OUTCOME)}", (COVERAGE_OUTCOME,), HIGHLIGHT_PALE),
    )
    row_height = _BANNER_PT + triangle_height + row_gap + 14.0
    notes = _share_notes(data)
    height = _snap(len(rows) * row_height + len(notes) * _FOOT_LINE_PT + 34.0)
    figure = new_canvas(WIDTH_PT, height)
    triangles = []
    cursor = height - 2.0
    for banner, outcomes, background in rows:
        strip = axes_at_points(figure, 0.0, cursor - _BANNER_PT + 1.5, WIDTH_PT, _BANNER_PT - 3.0)
        strip.set_axis_off()
        strip.set_xlim(0, 1)
        strip.set_ylim(0, 1)
        strip.add_patch(Rectangle((0, 0), 1, 1, facecolor=background, edgecolor="none"))
        text_at_points(figure, 4.0, cursor - _BANNER_PT + 3.6, banner, fontsize=6.4, fontweight="bold", va="bottom")
        bottom = cursor - _BANNER_PT - 14.0 - triangle_height
        for index, contact_type in enumerate(data.contact_types):
            left = 44.0 + index * (side + 48.0)
            text_at_points(figure, left - 40.0, bottom + triangle_height - 1.0, contact_type, fontsize=7.0, fontweight="bold", va="top")
            info = _draw_triangle(figure, data, outcomes, contact_type, left, bottom, side, 3.0, True)
            info["lines"] = _write_triangle_counts(figure, info, left, bottom - 9.0, 5.6, 7.0)
            triangles.append(info)
        cursor -= row_height
    _triangle_legend(figure, data, 44.0, cursor - 20.0)
    for index, note in enumerate(notes):
        text_at_points(figure, 4.0, cursor - 26.0 - (index + 1) * _FOOT_LINE_PT, note, fontsize=5.5, va="bottom")
    path = save_checked(figure, stem_path, WIDTH_PT, height, allow_overwrite)
    write_manifest(
        manifest_path,
        {"figure": str(path), "map_score": data.map_score.key, "design": "triangles", "triangles": triangles, "texts": visible_texts(figure)},
    )
    return path


def draw_triangles_per_outcome(data: AllOutcomes, stem_path: Path, manifest_path: Path, allow_overwrite: bool) -> Path:
    """Variant 2: one small triangle per outcome × contact type, 26 in all, each with its 11 points."""
    n_columns = 9
    left_margin, pitch, side = 25.0, 47.4, 39.5
    triangle_height = side * _TRIANGLE_HEIGHT_RATIO
    row_height = 21.0 + triangle_height + 18.0
    parts = ((_FIRING_BANNER, data.firing_outcomes), (_MAP_BANNER, data.map_outcomes))
    notes = _share_notes(data)
    height = _snap(len(parts) * (_BANNER_PT + len(data.contact_types) * row_height + 3.0) + 22.0 + len(notes) * _FOOT_LINE_PT + 8.0)
    figure = new_canvas(WIDTH_PT, height)
    triangles = []
    cursor = height - 2.0
    for part_index, (banner, outcomes) in enumerate(parts):
        strip = axes_at_points(figure, 0.0, cursor - _BANNER_PT + 1.5, WIDTH_PT, _BANNER_PT - 3.0)
        strip.set_axis_off()
        strip.set_xlim(0, 1)
        strip.set_ylim(0, 1)
        strip.add_patch(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none"))
        text_at_points(figure, 4.0, cursor - _BANNER_PT + 3.6, banner, fontsize=6.4, fontweight="bold", va="bottom")
        cursor -= _BANNER_PT
        for contact_type in data.contact_types:
            bottom = cursor - 21.0 - triangle_height
            text_at_points(figure, 3.0, bottom + triangle_height / 2, contact_type, fontsize=6.6, fontweight="bold", va="center", rotation=90)
            for column, outcome in enumerate(outcomes):
                left = left_margin + column * pitch
                if outcome == COVERAGE_OUTCOME:
                    frame = axes_at_points(figure, left - 3.5, bottom - 17.5, side + 7.0, row_height - 2.0)
                    frame.set_axis_off()
                    frame.set_xlim(0, 1)
                    frame.set_ylim(0, 1)
                    frame.add_patch(Rectangle((0, 0), 1, 1, facecolor=HIGHLIGHT_PALE, edgecolor=CATEGORICAL_COLORS[0], linewidth=0.6, linestyle=(0, (3, 2))))
                    label = textwrap.fill(data.outcome_label(outcome), 15)
                else:
                    label = textwrap.fill(data.outcome_label(outcome), 17)
                text_at_points(figure, left, bottom + triangle_height + 2.0, label, fontsize=4.8, va="bottom", linespacing=1.02)
                info = _draw_triangle(figure, data, (outcome,), contact_type, left, bottom, side, 0.75, False)
                lines = [f"{info['n_drawn']} of 11 drawn"]
                if info["n_all_zero"]:
                    lines.append(f"{info['n_all_zero']} left out")
                if info["n_not_computable"]:
                    lines.append(f"{info['n_not_computable']} not computable")
                for index, text in enumerate(lines):
                    text_at_points(figure, left, bottom - 2.0 - (index + 1) * 5.6, text, fontsize=4.8, va="bottom")
                info["lines"] = lines
                triangles.append(info)
            if part_index == 0 and contact_type == data.contact_types[0]:
                key_left = left_margin + 7 * pitch + 14.0
                key = _draw_triangle_key(figure, data, key_left, bottom, side + 16.0)
                triangles.append(key)
            cursor -= row_height
        cursor -= 3.0
    _triangle_legend(figure, data, 25.0, cursor - 20.0)
    for index, note in enumerate(notes):
        text_at_points(figure, 4.0, cursor - 22.0 - (index + 1) * _FOOT_LINE_PT, note, fontsize=5.5, va="bottom")
    path = save_checked(figure, stem_path, WIDTH_PT, height, allow_overwrite)
    write_manifest(
        manifest_path,
        {
            "figure": str(path), "map_score": data.map_score.key, "design": "triangles",
            "triangles": [item for item in triangles if "points" in item], "texts": visible_texts(figure),
        },
    )
    return path


def _draw_triangle_key(figure: Figure, data: AllOutcomes, left: float, bottom: float, side: float) -> dict:
    """Draw an empty triangle naming its corners, in the free space beside the per-touch part."""
    height = side * _TRIANGLE_HEIGHT_RATIO
    ax = axes_at_points(figure, left, bottom, side, height)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, _TRIANGLE_HEIGHT_RATIO)
    ax.set_axis_off()
    ax.add_patch(Polygon([(0, 0), (1, 0), (0.5, _TRIANGLE_HEIGHT_RATIO)], closed=True, facecolor="#FFFFFF", edgecolor=NEUTRAL_MID, linewidth=0.6))
    ax.annotate(data.dimension_labels[data.dimensions[0]], xy=(0.5, _TRIANGLE_HEIGHT_RATIO), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.6)
    ax.annotate(data.dimension_labels[data.dimensions[1]], xy=(0, 0), xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", fontsize=5.6)
    ax.annotate(data.dimension_labels[data.dimensions[2]], xy=(1, 0), xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", fontsize=5.6)
    return {"key": True}


__all__ = [
    "PART_FIRING",
    "PART_MAP",
    "draw_grid_figure",
    "draw_triangles_by_part",
    "draw_triangles_per_outcome",
    "shares_of",
]


# --- P02 v3: the stacked squares with one named triangle per outcome × contact type -----------------

_V3_LEFT_PT = 38.0
_V3_SQUARE_PT = 17.0
_V3_NAME_FONT = 3.1
_V3_LABEL_FONT = 4.9
_V3_COUNT_FONT = 4.2
_V3_COUNT_LINE_PT = 5.0
_V3_COUNT_CHARACTERS = 27
_V3_N_COUNT_LINES = 7
_V3_TRIANGLE_TOP_GAP_PT = 8.0
_V3_TRIANGLE_FOOT_PT = 6.0
_V3_LEGEND_PT = 44.0
_V3_FOOT_LEGEND_PT = 20.0
_V3_BLOCK_GAP_PT = 6.0
_V3_CATEGORY_GAP_ROWS = 0.4
# Two names closer than this, side to side and up and down, print over each other and cannot be read.
_V3_OVERPRINT_DX_PT = 7.6
_V3_OVERPRINT_DY_PT = 2.6
# The transposed grid: neurons across, outcome × dimension down, each triangle at the end of its three rows.
_T_LEFT_PT = 72.0
_T_SQUARE_PT = 21.0
_T_HEAD_PT = 40.0
_T_TRIANGLE_SIDE_PT = 56.6
_T_TRIANGLE_GAP_PT = 6.0


# Top word and the word under it, per outcome. A top word spans every outcome next to it that shares it.
_V3_HEADERS = {
    "mean_core_firing": ("core", "mean Hz"),
    "max_core_firing": ("core", "max Hz"),
    "mean_mid_band_firing": ("mid band", "mean Hz"),
    "max_mid_band_firing": ("mid band", "max Hz"),
    "mean_outer_band_firing": ("outer band", "mean Hz"),
    "max_outer_band_firing": ("outer band", "max Hz"),
    "max_raw_iff": ("max raw IFF", "Hz"),
    "area_core_mm2": ("area", "core mm²"),
    "area_mid_mm2": ("area", "mid mm²"),
    "area_foot_mm2": ("area", "foot mm²"),
    "foot_dice": ("foot Dice", "0 to 1"),
    "peak_dist_mm": ("peak shift", "mm"),
    COVERAGE_OUTCOME: ("coverage area", f"mm², {COVERAGE_MARK}"),
}
_POINT_NAME = re.compile(r"\d+-\d+")
_V3_TOP_FONT = 7.4
_V3_SUB_FONT = 5.4


def _raise_unless_headers_match_units(outcomes: Sequence[str]) -> None:
    """Raise if a header's unit is not the unit the figures print for that outcome."""
    for outcome in outcomes:
        unit = OUTCOME_Y_LABELS[outcome]
        if unit != "Dice" and unit not in _V3_HEADERS[outcome][1]:
            raise ValueError(f"{outcome}: header {_V3_HEADERS[outcome]} does not state its unit {unit}")


def _top_word_groups(outcomes: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Return runs of neighbouring outcomes that share a top word."""
    groups: list[tuple[str, list[str]]] = []
    for outcome in outcomes:
        word = _V3_HEADERS[outcome][0]
        if groups and groups[-1][0] == word:
            groups[-1][1].append(outcome)
        else:
            groups.append((word, [outcome]))
    return groups


def overprinted_numbers(centres_pt: Sequence[tuple[float, float]]) -> list[int]:
    """Return the positions of names printed nearly on top of another name, so unreadable there."""
    hidden = set()
    for first, (x_a, y_a) in enumerate(centres_pt):
        for second, (x_b, y_b) in enumerate(centres_pt[first + 1 :], start=first + 1):
            if abs(x_a - x_b) < _V3_OVERPRINT_DX_PT and abs(y_a - y_b) < _V3_OVERPRINT_DY_PT:
                hidden.update((first, second))
    return sorted(hidden)


def _numbered_triangle(
    figure: Figure, data: AllOutcomes, outcome: str, contact_type: str, left: float, bottom: float, side: float, counts_x: float, counts_top: float
) -> dict:
    """Draw one outcome's triangle with each neuron's short name at its point; return points, counts and lines."""
    height = side * _TRIANGLE_HEIGHT_RATIO
    ax = axes_at_points(figure, left, bottom, side, height)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, _TRIANGLE_HEIGHT_RATIO)
    ax.set_axis_off()
    ax.add_patch(Polygon([(0, 0), (1, 0), (0.5, _TRIANGLE_HEIGHT_RATIO)], closed=True, facecolor="#FFFFFF", edgecolor=NEUTRAL_MID, linewidth=0.6))
    velocity, depth, area_word = (data.dimension_labels[item] for item in data.dimensions)
    ax.annotate(velocity, xy=(0.5, _TRIANGLE_HEIGHT_RATIO), xytext=(0, 3.4), textcoords="offset points", ha="center", va="bottom", fontsize=4.0)
    ax.annotate(depth, xy=(0, 0), xytext=(0, -3.6), textcoords="offset points", ha="left", va="top", fontsize=4.0)
    ax.annotate(area_word, xy=(1, 0), xytext=(0, -3.6), textcoords="offset points", ha="right", va="top", fontsize=4.0)
    points, left_out, not_computable = [], [], []
    n_below_zero = n_flat = 0
    for neuron in data.neurons:
        name = short_name(neuron)
        records = [data.of(neuron, contact_type, outcome, dimension) for dimension in data.dimensions]
        computable = [record.is_computable for record in records]
        if not any(computable):
            not_computable.append(name)
            continue
        if not all(computable):
            raise ValueError(f"{neuron} {contact_type} {outcome}: only some dimensions have a result")
        n_flat += sum(record.is_flat for record in records)
        n_below_zero += sum(data.level_of(record) == LEVEL_BELOW_ZERO for record in records)
        strengths = shares_of(data, records)
        if strengths.sum() <= 0:
            left_out.append(name)
            continue
        x, y = _ternary_point(strengths / strengths.sum())
        highest = float(strengths.max())
        band = data.band_labels[int(np.searchsorted(data.band_edges, highest, side="right"))]
        points.append(
            {"neuron": neuron, "name": name, "contact_type": contact_type, "outcome": outcome, "x": float(x), "y": float(y), "band": band, "highest": highest}
        )
    # Discs first, biggest underneath, then every name above every disc, so no disc hides a name.
    for point in sorted(points, key=lambda item: -item["highest"]):
        size = 58.0 + 58.0 * point["highest"]
        if point["band"] == data.band_labels[0]:
            ax.scatter(point["x"], point["y"], s=size, facecolors="#FFFFFF", edgecolors=NEUTRAL_MID, linewidths=0.5, zorder=3, clip_on=False)
        else:
            ax.scatter(point["x"], point["y"], s=size, c=data.level_fill(point["band"]), linewidths=0.3, edgecolors="#FFFFFF", zorder=3, clip_on=False)
    for point in points:
        ax.text(point["x"], point["y"], point["name"], ha="center", va="center_baseline", fontsize=_V3_NAME_FONT, color=data.level_ink(point["band"]), zorder=4, clip_on=False)
    hidden = overprinted_numbers([(point["x"] * side, point["y"] * side) for point in points])
    lines = [f"{len(points)} of 11 drawn"]
    if left_out:
        lines.extend(textwrap.wrap(f"{len(left_out)} left out: {', '.join(left_out)}", _V3_COUNT_CHARACTERS))
    if not_computable:
        lines.extend(textwrap.wrap(f"{len(not_computable)} not computable: {', '.join(not_computable)}", _V3_COUNT_CHARACTERS))
    if hidden:
        lines.extend(textwrap.wrap(f"overlap: {', '.join(points[index]['name'] for index in hidden)}", _V3_COUNT_CHARACTERS))
    if len(lines) > _V3_N_COUNT_LINES:
        raise ValueError(f"{contact_type} {outcome}: {len(lines)} count lines, room for {_V3_N_COUNT_LINES}")
    for index, text in enumerate(lines):
        text_at_points(figure, counts_x, counts_top - (index + 1) * _V3_COUNT_LINE_PT, text, fontsize=_V3_COUNT_FONT, va="bottom")
    return {
        "points": [{name: value for name, value in point.items() if name != "highest"} for point in points],
        "outcomes": [outcome],
        "contact_type": contact_type,
        "n_drawn": len(points),
        "n_all_zero": len(left_out),
        "n_not_computable": len(not_computable),
        "n_below_zero": n_below_zero,
        "n_flat": n_flat,
        "hidden_names": [points[index]["name"] for index in hidden],
        "lines": lines,
    }


def _neuron_chip(ax, data: AllOutcomes, neuron: str, categories: dict[str, str], box: tuple[float, float, float, float], rotation: int) -> None:
    """Draw a neuron's name and category on the category's colour, so the words carry it without the colour."""
    colour = category_colour(categories[neuron])
    left, top, width, height = box
    ax.add_patch(Rectangle((left, top), width, height, facecolor=colour, edgecolor="none", clip_on=False, zorder=1))
    ax.text(left + width / 2, top + height / 2, f"{neuron} {categories[neuron]}", rotation=rotation, ha="center", va="center", fontsize=_V3_LABEL_FONT, color=_readable_ink(colour), clip_on=False, zorder=2)


def _v3_banner(figure: Figure, banner: str, top_pt: float) -> None:
    strip = axes_at_points(figure, 0.0, top_pt - _BANNER_PT + 1.5, WIDTH_PT, _BANNER_PT - 3.0)
    strip.set_axis_off()
    strip.set_xlim(0, 1)
    strip.set_ylim(0, 1)
    strip.add_patch(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none"))
    text_at_points(figure, 4.0, top_pt - _BANNER_PT + 3.6, banner, fontsize=6.4, fontweight="bold", va="bottom")


def rows_by_category(neurons: Sequence[str], categories: dict[str, str], contact_type: str) -> tuple[dict, float]:
    """Return each neuron's row, categories in the project's order and names sorted within, with a gap between."""
    positions = {}
    cursor = 0.0
    for index, (category, _) in enumerate(categories_in_order(categories)):
        if index:
            cursor += _V3_CATEGORY_GAP_ROWS
        for neuron in sorted(item for item in neurons if categories[item] == category):
            positions[(neuron, contact_type)] = cursor
            cursor += 1.0
    if len(positions) != len(neurons):
        raise ValueError(f"{len(positions)} rows for {len(neurons)} neurons")
    return positions, cursor


def _stacked_rows(data: AllOutcomes, contact_type: str, by_category: bool) -> tuple[dict, float]:
    if by_category:
        return rows_by_category(data.neurons, categories_of(data.neurons), contact_type)
    return _row_positions(data, (contact_type,))


def _v3_block_pt(data: AllOutcomes, by_category: bool) -> float:
    side = 3.0 * _V3_SQUARE_PT
    n_rows = _stacked_rows(data, data.contact_types[0], by_category)[1]
    return (
        _HEAD_PT + n_rows * _V3_SQUARE_PT + _V3_TRIANGLE_TOP_GAP_PT + side * _TRIANGLE_HEIGHT_RATIO
        + _V3_TRIANGLE_FOOT_PT + _V3_N_COUNT_LINES * _V3_COUNT_LINE_PT
    )


def _draw_stacked_block(figure: Figure, data: AllOutcomes, outcomes: Sequence[str], contact_type: str, top_pt: float, by_category: bool = False) -> tuple[list[dict], list[dict], float]:
    """Draw one contact type's heads and squares, neurons down, with each outcome's triangle under its columns."""
    positions, spans, n_columns = _column_positions(data, outcomes)
    rows, n_rows = _stacked_rows(data, contact_type, by_category)
    side = 3.0 * _V3_SQUARE_PT
    triangle_height = side * _TRIANGLE_HEIGHT_RATIO
    below_pt = _V3_TRIANGLE_TOP_GAP_PT + triangle_height + _V3_TRIANGLE_FOOT_PT + _V3_N_COUNT_LINES * _V3_COUNT_LINE_PT
    grid_bottom = top_pt - _HEAD_PT - n_rows * _V3_SQUARE_PT
    text_at_points(figure, 4.0, top_pt - 12.0, contact_type, fontsize=8.0, fontweight="bold", va="bottom")
    ax = axes_at_points(figure, _V3_LEFT_PT, grid_bottom, n_columns * _V3_SQUARE_PT, n_rows * _V3_SQUARE_PT)
    ax.set_xlim(0, n_columns)
    ax.set_ylim(n_rows, 0)
    ax.set_axis_off()
    categories = categories_of(data.neurons)
    chip_width = (_V3_LEFT_PT - 1.5) / _V3_SQUARE_PT
    for neuron in data.neurons:
        _neuron_chip(ax, data, neuron, categories, (-chip_width - 0.04, rows[(neuron, contact_type)] + 0.08, chip_width, 0.84), 0)
    _raise_unless_headers_match_units(outcomes)
    for outcome in outcomes:
        start, end = spans[outcome]
        if outcome == COVERAGE_OUTCOME:
            ax.add_patch(
                Rectangle((start - 0.14, -2.5), end - start + 0.28, n_rows + 2.5 + below_pt / _V3_SQUARE_PT, facecolor="none", edgecolor=_COVERAGE_FRAME_COLOR,
                          linewidth=0.8, linestyle=(0, (3, 2)), clip_on=False, zorder=1)
            )
            ax.add_patch(Rectangle((start - 0.14, -2.5), end - start + 0.28, 1.42, facecolor=HIGHLIGHT_PALE, edgecolor="none", clip_on=False, zorder=0))
            ax.text((start + end) / 2, -1.12, textwrap.fill(_V3_HEADERS[outcome][1], 16), ha="center", va="bottom", fontsize=4.6, linespacing=1.02)
        else:
            ax.plot([start + 0.06, end - 0.06], [-1.06, -1.06], color=NEUTRAL_MID, linewidth=0.6, clip_on=False)
            ax.text((start + end) / 2, -1.1, _V3_HEADERS[outcome][1], ha="center", va="bottom", fontsize=_V3_SUB_FONT)
        for dimension in data.dimensions:
            ax.text(positions[(outcome, dimension)] + 0.5, -0.1, data.dimension_labels[dimension], rotation=90, ha="center", va="bottom", fontsize=4.4)
    for word, members in _top_word_groups(outcomes):
        start, end = spans[members[0]][0], spans[members[-1]][1]
        if members[0] == COVERAGE_OUTCOME:
            ax.text((start + end) / 2, -1.8, word, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            continue
        ax.plot([start + 0.06, end - 0.06], [-1.62, -1.62], color=NEUTRAL_INK, linewidth=0.9, clip_on=False)
        ax.text((start + end) / 2, -1.68, word, ha="center", va="bottom", fontsize=_V3_TOP_FONT, fontweight="bold")
    cells = []
    for neuron in data.neurons:
        for outcome in outcomes:
            for dimension in data.dimensions:
                record = data.of(neuron, contact_type, outcome, dimension)
                drawn = _draw_curve_square(figure, ax, data, record, positions[(outcome, dimension)], rows[(neuron, contact_type)])
                cells.append({"neuron": neuron, "contact_type": contact_type, "outcome": outcome, "dimension": dimension, **drawn})
    triangle_bottom = grid_bottom - _V3_TRIANGLE_TOP_GAP_PT - triangle_height
    triangles = []
    for outcome in outcomes:
        left = _V3_LEFT_PT + spans[outcome][0] * _V3_SQUARE_PT
        triangles.append(_numbered_triangle(figure, data, outcome, contact_type, left, triangle_bottom, side, left, triangle_bottom - _V3_TRIANGLE_FOOT_PT))
    return cells, triangles, grid_bottom - below_pt


def _transposed_block_pt(data: AllOutcomes, outcomes: Sequence[str]) -> float:
    return _T_HEAD_PT + _column_positions(data, outcomes)[2] * _T_SQUARE_PT


def _draw_transposed_block(figure: Figure, data: AllOutcomes, outcomes: Sequence[str], contact_type: str, top_pt: float) -> tuple[list[dict], list[dict], float]:
    """Draw one contact type's squares, neurons across and outcome × dimension down, each triangle at the end of its rows."""
    positions, spans, n_rows = _column_positions(data, outcomes)
    columns = {neuron: float(index) for index, neuron in enumerate(data.neurons)}
    n_columns = len(data.neurons)
    grid_top = top_pt - _T_HEAD_PT
    grid_bottom = grid_top - n_rows * _T_SQUARE_PT
    text_at_points(figure, 4.0, top_pt - 12.0, contact_type, fontsize=8.0, fontweight="bold", va="bottom")
    ax = axes_at_points(figure, _T_LEFT_PT, grid_bottom, n_columns * _T_SQUARE_PT, n_rows * _T_SQUARE_PT)
    ax.set_xlim(0, n_columns)
    ax.set_ylim(n_rows, 0)
    ax.set_axis_off()
    categories = categories_of(data.neurons)
    chip_height = 36.0 / _T_SQUARE_PT
    for neuron in data.neurons:
        _neuron_chip(ax, data, neuron, categories, (columns[neuron] + 0.1, -chip_height - 0.06, 0.8, chip_height), 90)
    def x_at(x_pt: float) -> float:
        return (x_pt - _T_LEFT_PT) / _T_SQUARE_PT

    _raise_unless_headers_match_units(outcomes)
    for outcome in outcomes:
        start, end = spans[outcome]
        if outcome == COVERAGE_OUTCOME:
            ax.add_patch(
                Rectangle((x_at(2.0), start - 0.1), (WIDTH_PT - 4.0) / _T_SQUARE_PT, end - start + 0.2, facecolor="none", edgecolor=_COVERAGE_FRAME_COLOR,
                          linewidth=0.8, linestyle=(0, (3, 2)), clip_on=False, zorder=1)
            )
            ax.add_patch(Rectangle((x_at(2.0), start - 0.1), 48.0 / _T_SQUARE_PT, end - start + 0.2, facecolor=HIGHLIGHT_PALE, edgecolor="none", clip_on=False, zorder=0))
            ax.text(x_at(16.0), (start + end) / 2, textwrap.fill(_V3_HEADERS[outcome][1], 12), ha="left", va="center", fontsize=4.6, linespacing=1.02)
        else:
            ax.plot([x_at(49.0), x_at(49.0)], [start + 0.06, end - 0.06], color=NEUTRAL_MID, linewidth=0.6, clip_on=False)
            ax.text(x_at(47.5), (start + end) / 2, _V3_HEADERS[outcome][1], ha="right", va="center", fontsize=_V3_SUB_FONT)
        for dimension in data.dimensions:
            ax.text(-0.12, positions[(outcome, dimension)] + 0.5, data.dimension_labels[dimension], ha="right", va="center", fontsize=4.4)
    for word, members in _top_word_groups(outcomes):
        start, end = spans[members[0]][0], spans[members[-1]][1]
        if members[0] != COVERAGE_OUTCOME:
            ax.plot([x_at(14.0), x_at(14.0)], [start + 0.06, end - 0.06], color=NEUTRAL_INK, linewidth=0.9, clip_on=False)
        ax.text(x_at(8.5), (start + end) / 2, word, rotation=90, ha="center", va="center", fontsize=6.6 if members[0] == COVERAGE_OUTCOME else _V3_TOP_FONT, fontweight="bold")
    cells = []
    for neuron in data.neurons:
        for outcome in outcomes:
            for dimension in data.dimensions:
                record = data.of(neuron, contact_type, outcome, dimension)
                drawn = _draw_curve_square(figure, ax, data, record, columns[neuron], positions[(outcome, dimension)])
                cells.append({"neuron": neuron, "contact_type": contact_type, "outcome": outcome, "dimension": dimension, **drawn})
    triangles = []
    triangle_left = _T_LEFT_PT + n_columns * _T_SQUARE_PT + _T_TRIANGLE_GAP_PT
    for outcome in outcomes:
        start, end = spans[outcome]
        rows_top = grid_top - start * _T_SQUARE_PT
        triangle_bottom = grid_top - end * _T_SQUARE_PT + 8.0
        triangles.append(
            _numbered_triangle(figure, data, outcome, contact_type, triangle_left, triangle_bottom, _T_TRIANGLE_SIDE_PT, triangle_left + _T_TRIANGLE_SIDE_PT + 3.0, rows_top - 4.0)
        )
    return cells, triangles, grid_bottom


def _raise_unless_shares_match_p11(data: AllOutcomes, triangles: Sequence[dict]) -> None:
    """Draw P11 v2's own triangles on a throwaway canvas, and raise unless every point and count agrees."""
    canvas = new_canvas(WIDTH_PT, 100.0)
    for triangle in triangles:
        outcome, contact_type = triangle["outcomes"][0], triangle["contact_type"]
        p11 = _draw_triangle(canvas, data, (outcome,), contact_type, 0.0, 0.0, 40.0, 0.75, False)
        for name in ("n_drawn", "n_all_zero", "n_not_computable", "n_below_zero", "n_flat"):
            if p11[name] != triangle[name]:
                raise ValueError(f"{contact_type} {outcome}: {name} is {triangle[name]} here and {p11[name]} on P11")
        ours = {point["neuron"]: (point["x"], point["y"], point["band"]) for point in triangle["points"]}
        theirs = {point["neuron"]: (point["x"], point["y"], point["band"]) for point in p11["points"]}
        if ours != theirs:
            raise ValueError(f"{contact_type} {outcome}: points differ from P11")


def _save_allowing_numbers_on_numbers(figure: Figure, stem_path: Path, width_pt: float, height_pt: float, allow_overwrite: bool) -> Path:
    """Write the PNG. Only point names may overlap each other; any other overlapping text raises."""
    figure.canvas.draw()
    raise_on_forbidden_text(figure, str(stem_path))
    other = [pair for pair in overlapping_texts(figure) if not (_POINT_NAME.fullmatch(pair[0]) and _POINT_NAME.fullmatch(pair[1]))]
    if other:
        raise ValueError(f"{stem_path.name}: {len(other)} overlapping texts, first {other[:4]}")
    return save_figure(figure, stem_path, width_pt, height_pt, ("png",), allow_overwrite)[0]


def _v3_notes(data: AllOutcomes, transposed: bool) -> tuple[str, ...]:
    _, first, second, flat, comparable = _square_notes(data, "curves")
    notes = (
        data.score_statement,
        first,
        second,
        "Headers: a top word and the word under it name one outcome: core over mean Hz is mean core firing in Result A and the guide.",
        "Each triangle: one point per neuron, named without its leading ST. Position: each dimension's share of the three predictions on unseen points.",
        "A prediction below 0 and a named-flat curve both count as 0 before the shares are taken. Left out: all three count as 0, so no share exists. Overlap: names printed on each other.",
        flat,
        comparable,
    )
    if transposed:
        return ("Only the grid is turned: inside each square the curve keeps its dimension across and its outcome up, as in the other figures.", *notes)
    return notes


def draw_curves_with_triangles(
    data: AllOutcomes, transposed: bool, stem_path: Path, manifest_path: Path, allow_overwrite: bool, by_category: bool = False
) -> Path:
    """Draw P02 v3: tap and stroke on one page, with a named triangle per outcome × contact type.

    ``transposed`` turns the grid only, neurons across and outcome × dimension down. ``by_category`` orders
    the stacked rows by neuron category, with a small space between categories.
    """
    if transposed and by_category:
        raise ValueError("The rows by category exist on the stacked grid only")
    notes = _v3_notes(data, transposed)
    n_contacts = len(data.contact_types)
    if transposed:
        firing_pt = _transposed_block_pt(data, data.firing_outcomes)
        map_pt = _transposed_block_pt(data, data.map_outcomes)
        draw_block = _draw_transposed_block
    else:
        firing_pt = map_pt = _v3_block_pt(data, by_category)

        def draw_block(figure_, data_, outcomes_, contact_type_, top_):
            return _draw_stacked_block(figure_, data_, outcomes_, contact_type_, top_, by_category)
    parts_pt = 2 * _BANNER_PT + n_contacts * (firing_pt + map_pt + 2 * _V3_BLOCK_GAP_PT) + 2 * _PART_GAP_PT
    height = _snap(_V3_LEGEND_PT + parts_pt + _V3_FOOT_LEGEND_PT + len(notes) * _FOOT_LINE_PT + 12.0)
    figure = new_canvas(WIDTH_PT, height)
    top = height - 2.0
    width_pt, height_pt = figure.get_size_inches() * 72.0
    figure.legend(
        handles=_square_legend_handles(data), loc="upper left", bbox_to_anchor=(4.0 / width_pt, top / height_pt), ncol=7, title="square fill: predicts, on unseen points",
        title_fontsize=5.4, fontsize=5.0, handlelength=1.6, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, borderpad=0, alignment="left",
    )
    category_handles = [
        Patch(facecolor=category_colour(category), edgecolor="none", label=f"{category} ({count})")
        for category, count in categories_in_order(categories_of(data.neurons))
    ]
    figure.legend(
        handles=category_handles, loc="upper left", bbox_to_anchor=(4.0 / width_pt, (top - 23.0) / height_pt), ncol=len(category_handles), title="neuron's category (number of neurons)",
        title_fontsize=5.4, fontsize=5.0, handlelength=1.6, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, borderpad=0, alignment="left",
    )
    top -= _V3_LEGEND_PT
    cells, triangles = [], []
    for banner, outcomes in ((_FIRING_BANNER, data.firing_outcomes), (_MAP_BANNER, data.map_outcomes)):
        _v3_banner(figure, banner, top)
        top -= _BANNER_PT
        for contact_type in data.contact_types:
            block_cells, block_triangles, top = draw_block(figure, data, outcomes, contact_type, top)
            cells.extend(block_cells)
            triangles.extend(block_triangles)
            top -= _V3_BLOCK_GAP_PT
        top -= _PART_GAP_PT
    _raise_unless_shares_match_p11(data, triangles)
    _triangle_legend(figure, data, _V3_LEFT_PT, top - _V3_FOOT_LEGEND_PT + 2.0)
    _foot_notes(figure, notes, top - _V3_FOOT_LEGEND_PT)
    path = _save_allowing_numbers_on_numbers(figure, stem_path, WIDTH_PT, height, allow_overwrite)
    write_manifest(
        manifest_path,
        {
            "figure": str(path), "map_score": data.map_score.key, "design": "curves", "contact_types": list(data.contact_types),
            "cells": cells, "triangles": triangles, "texts": visible_texts(figure),
        },
    )
    return path
