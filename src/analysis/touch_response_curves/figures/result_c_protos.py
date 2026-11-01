"""Result C prototypes: the tally per outcome and contact type.

A tally row counts 11 neuron × contact types. "Highest" means the dimension with the
highest strength among the non-flat curves of that neuron × contact type × outcome; it is
no verdict, so its strength bands are always drawn beside it. Common.py asserts the
denominators; each prototype draws only from tally rows and the summary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge

from analysis.touch_response_curves.figures.common import (
    LEVEL_FLAT,
    N_NEURON_CONTACTS_PER_TALLY_ROW,
    STRENGTH_AXIS_LABEL,
    WORD_FAMILIES,
    WORD_FAMILY_COLORS,
    WORD_FAMILY_FLAT,
    WORD_FAMILY_NO_CHANGE,
    WORD_FAMILY_RISES,
    Gallery,
    GalleryTables,
    Prototype,
    RankedChoice,
    level_legend_handles,
    word_family_of,
)
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    NEUTRAL_INK,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    axes_at_points,
    text_at_points,
)

_N = N_NEURON_CONTACTS_PER_TALLY_ROW
_LEFT_LABEL_PT = 96.0
_ROW_PT = 12.0
_OUTCOME_GAP_PT = 5.0
_COLUMN_GAP_PT = 10.0
_RIGHT_MARGIN_PT = 4.0


def _tally_row(tables: GalleryTables, outcome: str, contact_type: str, dimension: str) -> pd.Series:
    rows = tables.tally[
        (tables.tally["outcome"] == outcome)
        & (tables.tally["contact_type"] == contact_type)
        & (tables.tally["dimension"] == dimension)
    ]
    if len(rows) != 1:
        raise ValueError(f"{outcome} {contact_type} {dimension}: {len(rows)} tally rows")
    return rows.iloc[0]


def _level_counts(tables: GalleryTables, row: pd.Series) -> dict[str, int]:
    """Return curve sets per level of one tally row: flat apart from the band under 10%. Must sum to 11."""
    bands = tables.config.bands
    counts = {LEVEL_FLAT: int(row["n_named_flat"])}
    for index, (label, column) in enumerate(zip(bands.labels, bands.columns)):
        counts[label] = int(row[f"band_{column}"]) - (counts[LEVEL_FLAT] if index == 0 else 0)
    if sum(counts.values()) != _N:
        raise ValueError(f"Level counts {counts} do not sum to {_N}")
    return counts


def _highest_counts(tables: GalleryTables, row: pd.Series) -> dict[str, int]:
    """Return the curve sets with the highest strength per band, and check them against the row."""
    bands = tables.config.bands
    counts = {label: int(row[f"wins_band_{column}"]) for label, column in zip(bands.labels, bands.columns)}
    if sum(counts.values()) != int(row["n_highest_among_non_flat"]):
        raise ValueError(f"Highest counts {counts} differ from {row['n_highest_among_non_flat']}")
    return counts


def _row_positions(tables: GalleryTables, top_pt: float) -> list[tuple[str, str, float]]:
    """Return outcome, contact type and the lower edge in points of each of the 14 rows."""
    positions = []
    y = top_pt
    for outcome in tables.outcomes:
        for contact_type in tables.contact_types:
            y -= _ROW_PT
            positions.append((outcome, contact_type, y))
        y -= _OUTCOME_GAP_PT
    return positions


def _row_labels(figure: Figure, tables: GalleryTables, positions: list[tuple[str, str, float]], left_pt: float = _LEFT_LABEL_PT) -> None:
    for outcome, contact_type, y in positions:
        text_at_points(figure, left_pt - 3.0, y + _ROW_PT / 2, contact_type, ha="right", va="center", fontsize=5.8)
        if contact_type == tables.contact_types[0]:
            text_at_points(figure, 3.0, y, tables.outcome_label(outcome), ha="left", va="center", fontsize=6.0, fontweight="bold")


def _column_axes(figure: Figure, n_columns: int, top_pt: float, height_pt: float, left_pt: float = _LEFT_LABEL_PT):
    width_pt = figure.get_size_inches()[0] * 72.0 - left_pt - _RIGHT_MARGIN_PT
    column_pt = (width_pt - (n_columns - 1) * _COLUMN_GAP_PT) / n_columns
    axes = []
    for index in range(n_columns):
        ax = axes_at_points(figure, left_pt + index * (column_pt + _COLUMN_GAP_PT), top_pt - height_pt, column_pt, height_pt)
        ax.set_ylim(top_pt - height_pt, top_pt)
        ax.set_axis_off()
        axes.append(ax)
    return axes, column_pt


def _stack_in_points(ax, tables: GalleryTables, y: float, counts: dict[str, int], step: float, show_numbers: bool = True, start: float = 0.0) -> float:
    """Draw counts as a stacked bar; returns where it ends."""
    x = start
    for level, count in counts.items():
        if count == 0:
            continue
        ax.add_patch(Rectangle((x, y + 1.0), step * count, _ROW_PT - 2.0, facecolor=tables.level_fill(level),
                               edgecolor=tables.level_edge(level), hatch=tables.level_hatch(level), linewidth=0.3))
        if show_numbers:
            text = ax.text(x + step * count / 2, y + _ROW_PT / 2, str(count), ha="center", va="center", fontsize=5.2, color=tables.level_ink(level))
            if tables.level_hatch(level):
                text.set_bbox(dict(boxstyle="square,pad=0.08", facecolor=tables.level_fill(level), edgecolor="none"))
        x += step * count
    return x


def _legend_bottom(figure: Figure, handles: list, y_pt: float = 3.0, x_pt: float = _LEFT_LABEL_PT, **kwargs) -> None:
    width, height = figure.get_size_inches() * 72.0
    options = dict(handlelength=1.4, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, borderpad=0, ncol=len(handles))
    options.update(kwargs)
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(x_pt / width, y_pt / height), **options)


def _dimension_headers(tables: GalleryTables, axes, column_pt: float, top_pt: float, suffix: str = "") -> None:
    for ax, dimension in zip(axes, tables.dimensions):
        ax.set_xlim(0, column_pt)
        ax.text(column_pt / 2, top_pt + 2.0, f"{tables.dimension_label(dimension)}{suffix}", ha="center", va="bottom", fontweight="bold", clip_on=False)


def draw_stacked_all_levels(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    step = column_pt / _N
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            _stack_in_points(ax, tables, y, _level_counts(tables, _tally_row(tables, outcome, contact_type, dimension)), step)
    _legend_bottom(figure, level_legend_handles(tables))


def draw_highest_with_bands(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    step = column_pt / _N
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            ax.add_patch(Rectangle((0, y + 1.0), column_pt, _ROW_PT - 2.0, facecolor=NEUTRAL_PALE, edgecolor="none"))
            _stack_in_points(ax, tables, y, _highest_counts(tables, _tally_row(tables, outcome, contact_type, dimension)), step)
    handles = level_legend_handles(tables)[1:]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="another dimension, or all flat"))
    _legend_bottom(figure, handles)


def _curve_sets_of_row(tables: GalleryTables, outcome: str, contact_type: str, dimension: str) -> pd.DataFrame:
    summary = tables.summary
    rows = summary[(summary["outcome"] == outcome) & (summary["contact_type"] == contact_type) & (summary["dimension"] == dimension)]
    if len(rows) != _N:
        raise ValueError(f"{outcome} {contact_type} {dimension}: {len(rows)} curve sets, expected {_N}")
    return rows


def _highest_neurons(row: pd.Series) -> set[str]:
    text = row["highest_among_non_flat_neurons"]
    return set(text.split(";")) if isinstance(text, str) else set()


def draw_unit_dots(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    step = column_pt / _N
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            rows = _curve_sets_of_row(tables, outcome, contact_type, dimension).sort_values("best_shape_held_out_r2", ascending=False)
            highest = _highest_neurons(_tally_row(tables, outcome, contact_type, dimension))
            for index, (_, row) in enumerate(rows.iterrows()):
                level = tables.level_of(row)
                is_highest = row["neuron_id"] in highest
                ax.scatter(
                    (index + 0.5) * step, y + _ROW_PT / 2, s=21, c=tables.level_fill(level), hatch=tables.level_hatch(level),
                    edgecolors=NEUTRAL_INK if is_highest else tables.level_edge(level), linewidths=0.9 if is_highest else 0.3, zorder=2,
                )
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor=tables.level_fill(level), markeredgecolor=tables.level_edge(level),
               markeredgewidth=0.4, label=level)
        for level in tables.levels
    ]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor="#FFFFFF", markeredgecolor=NEUTRAL_INK, markeredgewidth=0.9,
                          label="black ring: highest of the three dimensions"))
    _legend_bottom(figure, handles, x_pt=20.0)


def draw_count_with_inner_bar(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    text_width = 26.0
    step = (column_pt - text_width) / _N
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            row = _tally_row(tables, outcome, contact_type, dimension)
            ax.text(text_width - 3.0, y + _ROW_PT / 2, f"{int(row['n_highest_among_non_flat'])} of {_N}", ha="right", va="center", fontsize=6.0, fontweight="bold")
            ax.add_patch(Rectangle((text_width, y + 3.5), step * _N, _ROW_PT - 7.0, facecolor=NEUTRAL_PALE, edgecolor="none"))
            x = text_width
            for level, count in _highest_counts(tables, row).items():
                if count:
                    ax.add_patch(Rectangle((x, y + 3.5), step * count, _ROW_PT - 7.0, facecolor=tables.level_fill(level), hatch=tables.level_hatch(level),
                                           edgecolor=tables.level_edge(level), linewidth=0.3))
                    x += step * count
    handles = level_legend_handles(tables)[1:]
    _legend_bottom(figure, handles, title="its strength", alignment="left")


def draw_diverging(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    step = column_pt / (2 * _N * 0.8)
    middle = column_pt * 0.42
    under_10 = tables.config.bands.labels[0]
    for ax in axes:
        ax.axvline(middle, color=NEUTRAL_INK, linewidth=0.5, zorder=3)
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            counts = _level_counts(tables, _tally_row(tables, outcome, contact_type, dimension))
            left_counts = {under_10: counts[under_10], LEVEL_FLAT: counts[LEVEL_FLAT]}
            right_counts = {label: counts[label] for label in tables.config.bands.labels[1:]}
            x = middle
            for level, count in left_counts.items():
                if count:
                    x -= step * count
                    ax.add_patch(Rectangle((x, y + 1.0), step * count, _ROW_PT - 2.0, facecolor=tables.level_fill(level), hatch=tables.level_hatch(level),
                                           edgecolor=tables.level_edge(level), linewidth=0.3))
            _stack_in_points(ax, tables, y, right_counts, step, show_numbers=False, start=middle)
    _legend_bottom(figure, level_legend_handles(tables), title="left of the line: flat or under 10%; right: 10% or more", alignment="left")


def draw_butterfly(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 26.0
    row_step = 15.0
    left_label = 62.0
    n_columns = 3
    width_pt = figure.get_size_inches()[0] * 72.0 - left_label - _RIGHT_MARGIN_PT
    column_pt = (width_pt - (n_columns - 1) * _COLUMN_GAP_PT) / n_columns
    half = column_pt / 2
    step = (half - 1.0) / _N
    height = row_step * len(tables.outcomes)
    for column, dimension in enumerate(tables.dimensions):
        ax = axes_at_points(figure, left_label + column * (column_pt + _COLUMN_GAP_PT), top - height, column_pt, height)
        ax.set_xlim(-half, half)
        ax.set_ylim(height, 0)
        ax.set_axis_off()
        ax.axvline(0, color=NEUTRAL_INK, linewidth=0.5, zorder=3)
        ax.text(0, -12, tables.dimension_label(dimension), ha="center", va="bottom", fontweight="bold")
        ax.text(-half / 2, -2, tables.contact_types[0], ha="center", va="bottom", fontsize=5.8)
        ax.text(half / 2, -2, tables.contact_types[1], ha="center", va="bottom", fontsize=5.8)
        for index, outcome in enumerate(tables.outcomes):
            y = index * row_step + 2.0
            for contact_type, direction in zip(tables.contact_types, (-1, 1)):
                counts = _level_counts(tables, _tally_row(tables, outcome, contact_type, dimension))
                x = 0.0
                for level in reversed(tables.levels):
                    count = counts[level]
                    if count:
                        ax.add_patch(Rectangle((x if direction > 0 else x - step * count, y), step * count, row_step - 4.0,
                                               facecolor=tables.level_fill(level), hatch=tables.level_hatch(level), edgecolor=tables.level_edge(level), linewidth=0.3))
                        x += direction * step * count
    for index, outcome in enumerate(tables.outcomes):
        text_at_points(figure, 3.0, top - (index + 0.5) * row_step, tables.outcome_label(outcome), va="center", fontsize=5.8)
    _legend_bottom(figure, level_legend_handles(tables), x_pt=left_label)


def draw_mosaics(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 18.0
    left = 72.0
    row_h = 30.0
    gap_y = 6.0
    column_w = (figure.get_size_inches()[0] * 72.0 - left - 8.0 - 12.0) / 2
    bands = tables.config.bands
    for outcome_index, outcome in enumerate(tables.outcomes):
        y_bottom = top - (outcome_index + 1) * row_h - outcome_index * gap_y
        text_at_points(figure, 3.0, y_bottom + row_h / 2, tables.outcome_label(outcome), va="center", fontsize=5.8)
        for contact_index, contact_type in enumerate(tables.contact_types):
            ax = axes_at_points(figure, left + contact_index * (column_w + 12.0), y_bottom, column_w, row_h)
            ax.set_xlim(0, _N)
            ax.set_ylim(0, 1)
            ax.set_axis_off()
            x = 0.0
            for dimension in tables.dimensions:
                row = _tally_row(tables, outcome, contact_type, dimension)
                width = int(row["n_highest_among_non_flat"])
                if width == 0:
                    continue
                counts = _highest_counts(tables, row)
                y = 0.0
                for label in bands.labels:
                    share = counts[label] / width
                    if share > 0:
                        ax.add_patch(Rectangle((x, y), width, share, facecolor=tables.level_fill(label), hatch=tables.level_hatch(label),
                                               edgecolor="#FFFFFF", linewidth=0.5))
                        y += share
                ax.text(x + width / 2, 0.5, f"{tables.dimension_label(dimension)[0].upper()}\n{width}", ha="center", va="center", fontsize=5.2, linespacing=0.95, color=NEUTRAL_INK,
                        bbox=dict(boxstyle="square,pad=0.1", facecolor="#FFFFFF", edgecolor="none"))
                x += width
            if x < _N:
                ax.add_patch(Rectangle((x, 0), _N - x, 1, facecolor=NEUTRAL_PALE, edgecolor="#FFFFFF", linewidth=0.5))
                ax.text(x + (_N - x) / 2, 0.5, "all flat", ha="center", va="center", fontsize=5.0, rotation=90)
            if outcome_index == 0:
                ax.text(_N / 2, 1.06, contact_type, ha="center", va="bottom", fontweight="bold", clip_on=False)
    handles = level_legend_handles(tables)[1:]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="all three flat"))
    _legend_bottom(figure, handles, x_pt=left, title="V velocity, D depth, A area, with count of 11. Width: count. Height: its strength", alignment="left")


def draw_words_per_row(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _dimension_headers(tables, axes, column_pt, top)
    _row_labels(figure, tables, positions)
    step = column_pt / _N
    under_10 = tables.config.bands.labels[0]
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            rows = _curve_sets_of_row(tables, outcome, contact_type, dimension)
            rows = rows.assign(_family=[word_family_of(words) for words in rows["words"]])
            rows = rows.assign(_order=[WORD_FAMILIES.index(family) for family in rows["_family"]]).sort_values(["_order", "best_shape_held_out_r2"], ascending=[True, False])
            x = 0.0
            for _, row in rows.iterrows():
                level = tables.level_of(row)
                color = WORD_FAMILY_COLORS[row["_family"]]
                weak = level in (under_10, LEVEL_FLAT)
                ax.add_patch(Rectangle((x + 0.6, y + 1.0), step - 1.2, _ROW_PT - 2.0, facecolor="#FFFFFF" if weak else color, edgecolor=color, linewidth=0.6))
                x += step
    handles = [Rectangle((0, 0), 1, 1, facecolor=WORD_FAMILY_COLORS[family], edgecolor=WORD_FAMILY_COLORS[family], label=family)
               for family in WORD_FAMILIES if family not in (WORD_FAMILY_FLAT, WORD_FAMILY_NO_CHANGE)]
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#FFFFFF", edgecolor=WORD_FAMILY_COLORS[WORD_FAMILY_RISES], linewidth=0.6, label="hollow: under 10%"))
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#FFFFFF", edgecolor=WORD_FAMILY_COLORS[WORD_FAMILY_FLAT], linewidth=0.6, label="grey hollow: flat"))
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#FFFFFF", edgecolor=WORD_FAMILY_COLORS[WORD_FAMILY_NO_CHANGE], linewidth=0.6, label="pale hollow: no change in range"))
    _legend_bottom(figure, handles, x_pt=20.0)


def draw_pies(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 28.0
    left = 72.0
    n_columns = len(tables.contact_types) * len(tables.dimensions)
    cell_w = (figure.get_size_inches()[0] * 72.0 - left - 4.0) / n_columns
    row_h = 40.0
    height = row_h * len(tables.outcomes)
    ax = axes_at_points(figure, left, top - height, cell_w * n_columns, height)
    ax.set_xlim(0, cell_w * n_columns)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    radius = min(cell_w, row_h) * 0.42
    column = 0
    for contact_type in tables.contact_types:
        for dimension in tables.dimensions:
            center_x = (column + 0.5) * cell_w
            ax.text(center_x, -2.0, tables.dimension_label(dimension), ha="center", va="bottom", fontsize=5.8)
            if dimension == tables.dimensions[1]:
                ax.text(center_x, -11.0, contact_type, ha="center", va="bottom", fontweight="bold", clip_on=False)
            for row_index, outcome in enumerate(tables.outcomes):
                row = _tally_row(tables, outcome, contact_type, dimension)
                counts = _level_counts(tables, row)
                angle = 90.0
                for level, count in counts.items():
                    if count == 0:
                        continue
                    sweep = 360.0 * count / _N
                    ax.add_patch(Wedge(
                        (center_x, (row_index + 0.5) * row_h), radius, -(angle), -(angle - sweep),
                        facecolor=tables.level_fill(level), edgecolor=tables.level_edge(level) if level != LEVEL_FLAT else NEUTRAL_MID,
                        hatch=tables.level_hatch(level), linewidth=0.3,
                    ))
                    angle -= sweep
            column += 1
    for row_index, outcome in enumerate(tables.outcomes):
        text_at_points(figure, 3.0, top - (row_index + 0.5) * row_h, tables.outcome_label(outcome), va="center", fontsize=5.8)
    _legend_bottom(figure, level_legend_handles(tables), x_pt=left, title="clockwise from the top, 11 neuron × contact types per pie", alignment="left")


def draw_highest_dimension_grid(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    top = figure.get_size_inches()[1] * 72.0 - 18.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    left = _LEFT_LABEL_PT
    width = figure.get_size_inches()[0] * 72.0 - left - _RIGHT_MARGIN_PT
    column_pt = width / len(tables.neurons)
    ax = axes_at_points(figure, left, top - height, width, height)
    ax.set_xlim(0, width)
    ax.set_ylim(top - height, top)
    ax.set_axis_off()
    _row_labels(figure, tables, positions)
    drawn = {}
    for index, neuron in enumerate(tables.neurons):
        ax.text((index + 0.5) * column_pt, top + 2.0, neuron, ha="center", va="bottom", fontsize=5.8)
    for outcome, contact_type, y in positions:
        for index, neuron in enumerate(tables.neurons):
            rows = summary[(summary["outcome"] == outcome) & (summary["contact_type"] == contact_type) & (summary["neuron_id"] == neuron)]
            competing = rows[~rows["best_shape_is_flat"]]
            x = index * column_pt
            if competing.empty:
                ax.add_patch(Rectangle((x + 0.5, y + 0.5), column_pt - 1, _ROW_PT - 1, facecolor="#FFFFFF", edgecolor=NEUTRAL_MID, linewidth=0.3))
                ax.text(x + column_pt / 2, y + _ROW_PT / 2, "all flat", ha="center", va="center", fontsize=5.0)
                drawn[(outcome, contact_type, "flat")] = drawn.get((outcome, contact_type, "flat"), 0) + 1
                continue
            best = competing.sort_values("best_shape_held_out_r2").iloc[-1]
            level = tables.level_of(best)
            ax.add_patch(Rectangle((x + 0.5, y + 0.5), column_pt - 1, _ROW_PT - 1, facecolor=tables.level_fill(level), hatch=tables.level_hatch(level),
                                   edgecolor=tables.level_edge(level), linewidth=0.3))
            text = ax.text(x + column_pt / 2, y + _ROW_PT / 2, f"{tables.dimension_label(best['dimension'])[0].upper()} {tables.strength_text(best)}",
                           ha="center", va="center", fontsize=5.2, color=tables.level_ink(level))
            if tables.level_hatch(level):
                text.set_bbox(dict(boxstyle="square,pad=0.08", facecolor=tables.level_fill(level), edgecolor="none"))
            key = (outcome, contact_type, best["dimension"])
            drawn[key] = drawn.get(key, 0) + 1
    # This grid recomputes "highest" from the summary, so it must match the tally.
    for _, row in tables.tally.iterrows():
        count = drawn.get((row["outcome"], row["contact_type"], row["dimension"]), 0)
        if count != row["n_highest_among_non_flat"]:
            raise ValueError(f"Grid has {count} for {row['outcome']} {row['contact_type']} {row['dimension']}, tally {row['n_highest_among_non_flat']}")
    _legend_bottom(figure, level_legend_handles(tables)[1:], x_pt=left, title="V velocity, D depth, A area: the dimension with the highest strength, and that strength", alignment="left")


def draw_how_many_reach(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 18.0
    left, panel_h, gap_x, gap_y = 40.0, 48.0, 22.0, 9.0
    panel_w = (figure.get_size_inches()[0] * 72.0 - left - 8.0 - gap_x) / 2
    colors = dict(zip(tables.dimensions, (CATEGORICAL_COLORS[3], CATEGORICAL_COLORS[2], CATEGORICAL_COLORS[0])))
    styles = dict(zip(tables.dimensions, ("-", (0, (3, 1.2)), (0, (1, 1)))))
    edges = 100.0 * np.array(tables.config.bands.edges)
    for row_index, outcome in enumerate(tables.outcomes):
        for column_index, contact_type in enumerate(tables.contact_types):
            bottom = top - (row_index + 1) * panel_h - row_index * gap_y
            ax = axes_at_points(figure, left + column_index * (panel_w + gap_x), bottom, panel_w, panel_h)
            ax.axvspan(0, edges[0], facecolor=NEUTRAL_PALE, edgecolor="none", zorder=0)
            for edge in edges[1:]:
                ax.axvline(edge, color=NEUTRAL_LIGHT, linewidth=0.4, zorder=0)
            for dimension in tables.dimensions:
                rows = _curve_sets_of_row(tables, outcome, contact_type, dimension)
                strengths = np.sort(np.where(rows["best_shape_is_flat"], 0.0, 100.0 * rows["best_shape_held_out_r2"]))
                xs = np.concatenate(([0.0], strengths))
                ys = np.concatenate(([_N], _N - np.arange(1, _N + 1)))
                # At 0% a flat curve does not reach any level above 0, so the steps start after flat curves.
                ax.step(xs, ys, where="post", color=colors[dimension], linewidth=0.9, linestyle=styles[dimension], zorder=2)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, _N + 0.4)
            ax.set_yticks([0, 5, 11])
            ax.set_xticks([0, 10, 25, 50, 75, 100])
            ax.tick_params(labelsize=5.3, pad=1)
            if row_index == 0:
                ax.set_title(contact_type, fontweight="bold", pad=2)
            if row_index < len(tables.outcomes) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(STRENGTH_AXIS_LABEL, labelpad=1.5)
            if column_index == 0:
                ax.set_ylabel(tables.outcome_label(outcome).replace(" firing", "\nfiring").replace("max raw IFF", "max raw\nIFF"), fontsize=5.3, labelpad=1, linespacing=0.95)
    handles = [Line2D([], [], color=colors[dimension], linestyle=styles[dimension], linewidth=1.0, label=tables.dimension_label(dimension)) for dimension in tables.dimensions]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="zone under 10%"))
    _legend_bottom(figure, handles, x_pt=left, handlelength=2.2, title="how many of 11 neuron × contact types reach at least that strength", alignment="left")


def draw_strength_strips(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 14.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _row_labels(figure, tables, positions)
    for ax in axes:
        ax.set_xlim(-2, 102)
        ax.axvspan(0, 10, facecolor=NEUTRAL_PALE, edgecolor="none", zorder=0)
        for edge in (25, 50):
            ax.axvline(edge, color=NEUTRAL_LIGHT, linewidth=0.4, zorder=0)
    for ax, dimension in zip(axes, tables.dimensions):
        ax.text(50, top + 2.0, tables.dimension_label(dimension), ha="center", va="bottom", fontweight="bold", clip_on=False)
        for edge in (0, 10, 25, 50, 100):
            ax.text(edge, top - height - 1.0, f"{edge}", ha="center", va="top", fontsize=5.2, clip_on=False)
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            rows = _curve_sets_of_row(tables, outcome, contact_type, dimension)
            highest = _highest_neurons(_tally_row(tables, outcome, contact_type, dimension))
            for _, row in rows.iterrows():
                value = max(tables.strength_percent(row), 0.0)
                if row["neuron_id"] in highest:
                    ax.scatter(value, y + _ROW_PT / 2, s=8, c=NEUTRAL_INK, linewidths=0, zorder=3)
                else:
                    ax.scatter(value, y + _ROW_PT / 2, s=8, facecolors="#FFFFFF", edgecolors=NEUTRAL_MID, linewidths=0.4, zorder=2)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=3.5, color=NEUTRAL_INK, label="highest of the three dimensions"),
        Line2D([], [], marker="o", linestyle="", markersize=3.5, markerfacecolor="#FFFFFF", markeredgecolor=NEUTRAL_MID, label="not highest"),
        Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="zone under 10%"),
    ]
    _legend_bottom(figure, handles, y_pt=2.0, title=STRENGTH_AXIS_LABEL, alignment="left")


def draw_plain_table(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 28.0
    positions = _row_positions(tables, top)
    left = _LEFT_LABEL_PT
    width = figure.get_size_inches()[0] * 72.0 - left - _RIGHT_MARGIN_PT
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _row_labels(figure, tables, positions)
    short_levels = [level.replace("under ", "<").replace("over ", ">").replace("%", "") for level in tables.levels]
    columns = [("highest", 0.20), *zip(short_levels, (0.40, 0.53, 0.67, 0.81, 0.95))]
    for ax, dimension in zip(axes, tables.dimensions):
        ax.set_xlim(0, 1)
        ax.text(0.5, top + 11.0, tables.dimension_label(dimension), ha="center", va="bottom", fontweight="bold", clip_on=False)
        for name, x in columns:
            ax.text(x, top + 2.0, name, ha="center", va="bottom", fontsize=5.0, clip_on=False)
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            row = _tally_row(tables, outcome, contact_type, dimension)
            counts = _level_counts(tables, row)
            ax.text(columns[0][1], y + _ROW_PT / 2, f"{int(row['n_highest_among_non_flat'])}", ha="center", va="center", fontsize=6.3, fontweight="bold")
            for (name, x), level in zip(columns[1:], tables.levels):
                value = counts[level]
                ax.add_patch(Rectangle((x - 0.055, y + 1.5), 0.11, _ROW_PT - 3.0, facecolor=NEUTRAL_PALE if level == tables.config.bands.labels[0] else "#FFFFFF", edgecolor="none", zorder=0))
                ax.text(x, y + _ROW_PT / 2, str(value) if value else ".", ha="center", va="center", fontsize=6.0, color=NEUTRAL_INK if value else NEUTRAL_LIGHT)
    text_at_points(figure, left, 3.0, "Counts of 11 neuron × contact types. highest: highest strength of the three dimensions, among non-flat curves. Other columns: curve sets per strength band.", fontsize=5.0)


def draw_band_count_matrix(figure: Figure, tables: GalleryTables) -> None:
    top = figure.get_size_inches()[1] * 72.0 - 28.0
    positions = _row_positions(tables, top)
    height = top - positions[-1][2]
    axes, column_pt = _column_axes(figure, 3, top, height)
    _row_labels(figure, tables, positions)
    n_levels = len(tables.levels)
    box = column_pt / n_levels
    for ax, dimension in zip(axes, tables.dimensions):
        ax.set_xlim(0, column_pt)
        ax.text(column_pt / 2, top + 13.0, tables.dimension_label(dimension), ha="center", va="bottom", fontweight="bold", clip_on=False)
        for index, level in enumerate(tables.levels):
            ax.text((index + 0.5) * box, top + 2.0, level.replace(" ", "\n") if len(level) > 7 else level, ha="center", va="bottom", fontsize=4.6, linespacing=0.9, clip_on=False)
    for outcome, contact_type, y in positions:
        for ax, dimension in zip(axes, tables.dimensions):
            counts = _level_counts(tables, _tally_row(tables, outcome, contact_type, dimension))
            for index, level in enumerate(tables.levels):
                count = counts[level]
                if count == 0:
                    ax.add_patch(Rectangle((index * box + 0.5, y + 0.5), box - 1, _ROW_PT - 1, facecolor="#FFFFFF", edgecolor=NEUTRAL_PALE, linewidth=0.3))
                    continue
                ax.add_patch(Rectangle((index * box + 0.5, y + 0.5), box - 1, _ROW_PT - 1, facecolor=tables.level_fill(level), hatch=tables.level_hatch(level),
                                       edgecolor=tables.level_edge(level), linewidth=0.3))
                text = ax.text((index + 0.5) * box, y + _ROW_PT / 2, str(count), ha="center", va="center", fontsize=5.6, color=tables.level_ink(level))
                if tables.level_hatch(level):
                    text.set_bbox(dict(boxstyle="square,pad=0.08", facecolor=tables.level_fill(level), edgecolor="none"))
    text_at_points(figure, _LEFT_LABEL_PT, 3.0, "Number in each square: how many of 11 neuron × contact types fall in that strength band.", fontsize=5.8)


_TALLY_HEIGHT = 240.0

PROTOTYPES: tuple[Prototype, ...] = (
    Prototype("P01", "stacked_all_levels", _TALLY_HEIGHT,
              "Each bar counts 11 neuron × contact types by strength band. White: flat. Hatched grey: under 10%. Numbers are counts.",
              "Stacked bars per dimension", "How strong all curves are per row, no 'highest' at all", "Which dimension was highest", "Numbers printed in each segment", "Good: hatch and ramp", "Stacked bar; standard", draw_stacked_all_levels),
    Prototype("P02", "highest_with_bands", _TALLY_HEIGHT,
              "Bar length: in how many of 11 neuron × contact types this dimension has the highest strength among non-flat curves. Segments: that strength, by band. Pale: the rest of the 11.",
              "Stacked bars of 'highest' only", "The tally the sentence needs, with bands inside it", "Curves that are not highest", "Numbers printed; hatched under 10%", "Good", "Stacked bar; standard", draw_highest_with_bands),
    Prototype("P03", "unit_dots", _TALLY_HEIGHT,
              "One dot per neuron × contact type, 11 per row, strongest on the left. Fill: strength band. Black ring: this dimension has the highest strength of the three.",
              "Unit chart", "Keeps each of the 11 visible; never reads as a share", "Dots do not carry neuron names", "Hatched dots are readable at this size", "Good", "Isotype; from memory, unchecked", draw_unit_dots),
    Prototype("P04", "count_with_inner_bar", _TALLY_HEIGHT,
              "Printed count of 11, then a thin bar of the same count split by that strength's band.",
              "Number first, small bar second", "Reads as a table", "Short bars are thin", "Hatch hard to see in the thin bar", "Fair", "Table with in-line bars; standard", draw_count_with_inner_bar),
    Prototype("P05", "diverging_at_10_percent", _TALLY_HEIGHT,
              "Curve sets split at 10%: flat and under 10% to the left of the line, 10% or more to the right. Total on both sides: 11.",
              "Diverging stacked bars", "The weak side reads at a glance", "Numbers not printed", "Left side is plainly weak", "Good", "Diverging bars for ordered scales; standard", draw_diverging),
    Prototype("P06", "butterfly_tap_stroke", 156.0,
              "Tap to the left, stroke to the right, per outcome and dimension. Each side counts 11 by strength band, strongest next to the centre.",
              "Back-to-back stacked bars", "Compares taps with strokes directly", "Printed numbers", "Hatch shows on outer ends", "Good", "Population pyramid; standard", draw_butterfly),
    Prototype("P07", "mosaic_of_highest", 300.0,
              "Width: in how many of 11 neuron × contact types this dimension has the highest strength. Height inside: that strength by band.",
              "Mosaic per outcome and contact type", "Share among dimensions and strength together, on one rectangle", "Harder to compare across rows", "Thin columns are hard to read", "Fair", "Marimekko; standard", draw_mosaics),
    Prototype("P08", "words_per_row", _TALLY_HEIGHT,
              "One square per neuron × contact type: colour is the direction of the words. Hollow: under 10% or flat, so a word at low strength does not fill in.",
              "Word tally with filled and hollow squares", "Behaviour words with the strength guard", "Exact band above 10%", "Hollow squares are clear", "Weak: colours merge, hollow survives", "Unit chart; standard", draw_words_per_row),
    Prototype("P09", "pies", 342.0,
              "Pie of 11 per outcome, contact type and dimension: flat, then bands clockwise from the top.",
              "Pie matrix", "Familiar for shares of a small whole", "Angles compare poorly; no numbers", "Hatched wedges visible", "Fair", "Pie matrix; none checked", draw_pies),
    Prototype("P10", "named_winner_grid", 246.0,
              "One square per neuron × contact type × outcome: the dimension with the highest strength (V, D or A), with that strength printed. Fill: its band.",
              "Neuron-level table of the highest dimension", "Every count in the tally can be traced to a neuron; exact strength", "Dimension counts must be read by eye", "Numbers printed", "Good", "Annotated table; standard", draw_highest_dimension_grid),
    Prototype("P11", "how_many_reach", 462.0,
              "Steps: how many of 11 neuron × contact types reach at least that strength, per dimension. Grey zone: under 10%.",
              "Step curves per dimension", "Full range of strength without bands chosen by hand", "Tall; needs thought to read", "Steps below 10% sit in the grey zone", "Fair: three line styles", "Survival-curve layout; standard", draw_how_many_reach),
    Prototype("P12", "strength_strips", 252.0,
              "One dot per neuron × contact type on a 0 to 100% axis. Filled: this dimension has the highest strength of the three. Grey zone: under 10%.",
              "Strip plot with filled markers", "Shows a highest curve inside the weak zone at once; exact position", "Dots overlap near 0", "Dots crowd in the grey zone", "Good: no colour needed", "Strip plot; standard", draw_strength_strips),
    Prototype("P13", "plain_table", 246.0,
              "Counts of 11 per row, printed. Dot: zero. Grey column: under 10%.",
              "Plain number table", "Every number exact; closest to the sentence", "No visual pattern", "Printed", "Good", "Table", draw_plain_table),
    Prototype("P14", "band_count_matrix", 246.0,
              "A column for each strength band per dimension. Coloured square with a number: how many of 11. Empty: none.",
              "Band by dimension count matrix", "Each band has a fixed place, so columns compare directly", "Dense; 4.6 pt headers", "Under 10% has its own hatched column", "Good", "Heat table; standard", draw_band_count_matrix),
)


def key_messages(tables: GalleryTables) -> list[str]:
    """Return the messages this gallery carries, each read from the tally, or raise."""
    messages = []
    bands = tables.config.bands
    all_flat = tables.tally.groupby(["outcome", "contact_type"])["n_all_three_flat"].first().sum()
    per_dimension_total = len(tables.outcomes) * len(tables.contact_types) * _N
    for dimension in tables.dimensions:
        rows = tables.tally[tables.tally["dimension"] == dimension]
        if int(rows["n_curve_sets"].sum()) != per_dimension_total:
            raise ValueError(f"{dimension}: {int(rows['n_curve_sets'].sum())} curve sets, expected {per_dimension_total}")
        wins = ", ".join(f"{label}: {int(rows[f'wins_band_{column}'].sum())}" for label, column in zip(bands.labels, bands.columns))
        messages.append(
            f"{tables.dimension_label(dimension)} has the highest strength among non-flat curves in "
            f"{int(rows['n_highest_among_non_flat'].sum())} of {per_dimension_total} neuron × contact type × outcome rows ({wins}); "
            f"named flat in {int(rows['n_named_flat'].sum())}."
        )
    messages.append(
        f"All three dimensions are flat in {int(all_flat)} of {per_dimension_total} neuron × contact type × outcome rows. "
        "The highest counts and these add up to the total."
    )
    return messages


GALLERY = Gallery(
    result_key="C",
    folder_name="result_C",
    title="Result C: the tally per outcome and contact type",
    claim_check=(
        "Per outcome and contact type, this counts in how many of 11 neuron × contact types each dimension has "
        "the highest strength among non-flat curves, with that strength by band. It is a tally, no verdict: a "
        "dimension can be highest at a low strength, and each curve uses one dimension alone, so correlated "
        "dimensions share credit."
    ),
    key_messages=key_messages,
    prototypes=PROTOTYPES,
    ranking=(
        RankedChoice("P10", "Keep. Names which dimension is highest for each neuron × contact type and prints that strength, so every count can be traced and a highest curve at 0.4% is plainly 0.4%. Hardest to read as a verdict, since it does no adding up. The counts themselves must be read by eye."),
        RankedChoice("P02", "Keep. The direct picture of the tally sentence: in how many of 11 this dimension is highest, split by how strong it is. Bar length can still pull the eye towards one dimension, which the hatched and pale segments work against."),
        RankedChoice("P01", "Keep. All curves per row by band, with no highest at all, so it cannot be read as a verdict. It says how strong each dimension's curves are, and needs P02 or P10 for which is highest."),
        RankedChoice("P14", "Each band has a fixed column, so bands compare across rows. Dense."),
        RankedChoice("P12", "Shows highest curves inside the weak zone with real positions, no colour needed. Dots crowd near 0."),
        RankedChoice("P03", "Keeps each of the 11 visible. The rings make it busy."),
        RankedChoice("P13", "Every number exact and closest to the text. No visual pattern."),
        RankedChoice("P11", "Avoids hand-set bands entirely, but it is tall and takes thought."),
        RankedChoice("P05", "The weak side is obvious at once. Loses the printed numbers."),
        RankedChoice("P06", "Direct tap against stroke, which the tally does not ask for."),
        RankedChoice("P04", "Reads as a table, but the thin bars hide the hatch."),
        RankedChoice("P08", "The only one with behaviour words, without the exact bands above 10%."),
        RankedChoice("P07", "Packs share and strength in one shape, but hard to compare across rows."),
        RankedChoice("P09", "Familiar, but angles compare badly and no number is printed."),
    ),
    cross_cutting_notes=(
        "Velocity has the highest strength most often (95 of 154, against 25 for depth and 30 for area), but 13 of those 95 are under 10% and 41 are 10-25%. This is a tally of neuron × contact type × outcome rows, not a verdict.",
        "The three dimensions are not always compared on the same touches: velocity leaves out touches with no usable speed. In 18 of 154 rows its n is more than 10% below that of depth, lowest ratio 0.65 (ST13-01 tap). Each curve also uses one dimension alone, so correlated dimensions share credit.",
        "A dimension can count as highest at 0.4% (ST16-05 tap, mean mid-band firing, velocity). P10 and P12 show this directly.",
        "All three dimensions are flat in 4 of 154 rows: ST16-03 stroke mean and max core firing, and ST16-02 tap mean and max mid-band firing.",
        "Bands are descriptive, with hand-set edges. Numbers inside the hatched segments have a small solid patch so they stay readable.",
    ),
)
