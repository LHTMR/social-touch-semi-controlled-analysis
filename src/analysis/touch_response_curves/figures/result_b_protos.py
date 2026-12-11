"""Result B prototypes: all 22 × 7 × 3 strengths and shapes at a glance.

Every prototype draws all 462 curve sets, except where a caption states what one leaves
out. One function per prototype, so any can be redrawn alone. A figure's counts of curve
sets are asserted against the summary table.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle, Wedge

from analysis.touch_response_curves.figures.common import (
    LEVEL_FLAT,
    N_CURVE_SETS,
    WORD_FAMILIES,
    WORD_FAMILY_COLORS,
    WORD_FAMILY_FALLS,
    WORD_FAMILY_FLAT,
    WORD_FAMILY_NO_CHANGE,
    WORD_FAMILY_PEAK,
    WORD_FAMILY_RISES,
    WORD_FAMILY_VALLEY,
    Gallery,
    GalleryTables,
    Prototype,
    RankedChoice,
    curve_values,
    level_legend_handles,
    word_family_of,
)
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    NEUTRAL_INK,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    ORDERED_LEVEL_FILLS,
    axes_at_points,
    text_at_points,
)

_GRID_LEFT_PT = 62.0
_GRID_RIGHT_MARGIN_PT = 6.0
_GROUP_GAP_COLUMNS = 0.45
_CONTACT_GAP_ROWS = 0.8
_SHAPE_CODES = {
    "flat": "flat", "linear": "lin", "logarithmic": "log", "quadratic": "quad", "exponential": "exp", "sigmoid": "sig",
}
_FAMILY_LETTERS = {
    WORD_FAMILY_RISES: "r", WORD_FAMILY_FALLS: "f", WORD_FAMILY_PEAK: "p", WORD_FAMILY_VALLEY: "v",
    WORD_FAMILY_FLAT: "–", WORD_FAMILY_NO_CHANGE: "n",
}
_FAMILY_LETTER_KEY = "r rises, f falls, p peak, v valley, – flat, n no change in the range"
# Icons of the behaviour words, as x and y between 0 and 1.
_WORD_ICONS = {
    "flat": ((0, 0.5), (1, 0.5)),
    "rises steadily": ((0, 0.05), (1, 0.95)),
    "falls steadily": ((0, 0.95), (1, 0.05)),
    "rises, then levels off": ((0, 0.05), (0.45, 0.8), (1, 0.95)),
    "falls, then levels off": ((0, 0.95), (0.45, 0.2), (1, 0.05)),
    "rises slowly, then quickly": ((0, 0.05), (0.55, 0.2), (1, 0.95)),
    "falls slowly, then quickly": ((0, 0.95), (0.55, 0.8), (1, 0.05)),
    "peak": ((0, 0.1), (0.5, 0.95), (1, 0.1)),
    "valley": ((0, 0.9), (0.5, 0.05), (1, 0.9)),
    "no change between the percentile limits": ((0.15, 0.5), (0.45, 0.5), (0.55, 0.5), (0.85, 0.5)),
}


class _Grid:
    """Positions of the 22 rows and 21 columns of a one-axes grid of all curve sets."""

    def __init__(self, tables: GalleryTables) -> None:
        self.tables = tables
        self.x = {}
        position = 0.0
        for outcome in tables.outcomes:
            for dimension in tables.dimensions:
                self.x[(outcome, dimension)] = position
                position += 1.0
            position += _GROUP_GAP_COLUMNS
        self.width = position - _GROUP_GAP_COLUMNS
        self.y = {}
        position = 0.0
        for contact_type in tables.contact_types:
            for neuron in tables.neurons:
                self.y[(neuron, contact_type)] = position
                position += 1.0
            position += _CONTACT_GAP_ROWS
        self.height = position - _CONTACT_GAP_ROWS

    def rows(self):
        """Yield each summary row with the lower-left corner of its square."""
        for _, row in self.tables.summary.iterrows():
            yield row, self.x[(row["outcome"], row["dimension"])], self.y[(row["neuron_id"], row["contact_type"])]


def _grid_axes(figure: Figure, tables: GalleryTables, bottom_pt: float, height_pt: float) -> tuple:
    """Return axes labelled with neurons, contact types, outcomes and dimensions."""
    grid = _Grid(tables)
    width_pt = figure.get_size_inches()[0] * 72.0 - _GRID_LEFT_PT - _GRID_RIGHT_MARGIN_PT
    ax = axes_at_points(figure, _GRID_LEFT_PT, bottom_pt, width_pt, height_pt)
    ax.set_xlim(-0.02, grid.width + 0.02)
    ax.set_ylim(grid.height + 0.02, -0.02)
    ax.set_axis_off()
    for (neuron, contact_type), y in grid.y.items():
        ax.text(-0.2, y + 0.5, neuron, ha="right", va="center", fontsize=5.8)
    for contact_type in tables.contact_types:
        ys = [y for (_, contact), y in grid.y.items() if contact == contact_type]
        ax.text(-3.0, (min(ys) + max(ys) + 1) / 2, contact_type, rotation=90, ha="center", va="center", fontweight="bold")
    for outcome in tables.outcomes:
        xs = [x for (item, _), x in grid.x.items() if item == outcome]
        label = tables.outcome_label(outcome).replace(" firing", "\nfiring").replace("max raw IFF", "max raw\nIFF")
        ax.text((min(xs) + max(xs) + 1) / 2, -1.7, label, ha="center", va="bottom", fontsize=5.8, linespacing=0.95)
    for (_, dimension), x in grid.x.items():
        ax.text(x + 0.5, -0.2, tables.dimension_label(dimension), rotation=90, ha="center", va="bottom", fontsize=5.0)
    return ax, grid


def _legend_row(figure: Figure, handles: list, y_pt: float, x_pt: float = _GRID_LEFT_PT, **kwargs) -> None:
    width, height = figure.get_size_inches() * 72.0
    options = dict(handlelength=1.4, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, borderpad=0)
    options.update(kwargs)
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(x_pt / width, y_pt / height), **options)


def _level_square(ax, tables: GalleryTables, x: float, y: float, level: str, edge: str | None = None) -> None:
    ax.add_patch(
        Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=tables.level_fill(level),
                  edgecolor=edge or tables.level_edge(level), hatch=tables.level_hatch(level), linewidth=0.3)
    )


def draw_heatmap_with_shape_names(figure: Figure, tables: GalleryTables) -> None:
    ax, grid = _grid_axes(figure, tables, 40.0, 322.0)
    colormap = LinearSegmentedColormap.from_list("strength", ORDERED_LEVEL_FILLS[1:])
    norm = Normalize(vmin=10.0, vmax=100.0)
    for row, x, y in grid.rows():
        strength = tables.strength_percent(row)
        level = tables.level_of(row)
        if level == tables.config.bands.labels[0] or level == LEVEL_FLAT:
            _level_square(ax, tables, x, y, level)
            ink = NEUTRAL_INK
        else:
            rgba = colormap(norm(strength))
            ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=rgba, edgecolor="none"))
            ink = "#FFFFFF" if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.5 else NEUTRAL_INK
        ax.text(x + 0.5, y + 0.53, _SHAPE_CODES[row["best_shape"]], ha="center", va="center", fontsize=4.7, color=ink)
    bar = axes_at_points(figure, _GRID_LEFT_PT + 214.0, 14.0, 160.0, 7.0)
    gradient = np.linspace(10.0, 100.0, 256).reshape(1, -1)
    bar.imshow(gradient, aspect="auto", cmap=colormap, norm=norm, extent=(10, 100, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([10, 25, 50, 75, 100])
    bar.tick_params(axis="x", labelsize=5.5, length=1.5)
    bar.spines["left"].set_visible(False)
    bar.set_title("predicts, on unseen touches (%)", fontsize=5.8, pad=1.5, loc="left")
    _legend_row(
        figure,
        [h for h in level_legend_handles(tables)[:2]],
        14.0,
    )
    text_at_points(figure, _GRID_LEFT_PT, 3.0, "text in each square: the named shape", fontsize=5.8)


def _normalised_curve(tables: GalleryTables, row, n_points: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Return the named curve between the percentile limits, scaled to run from 0 to 1 in both axes."""
    view = tables.view(row["neuron_id"], row["contact_type"], row["outcome"], row["dimension"])
    grid = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], n_points)
    values = curve_values(view.named_fit, grid)
    span = np.ptp(values)
    scaled = (values - values.min()) / span if span > 0 else np.full(values.shape, 0.5)
    return np.linspace(0.0, 1.0, n_points), scaled


def draw_real_curve_squares(figure: Figure, tables: GalleryTables) -> None:
    ax, grid = _grid_axes(figure, tables, 28.0, 340.0)
    for row, x, y in grid.rows():
        level = tables.level_of(row)
        ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=tables.level_fill(level),
                               edgecolor=tables.level_edge(level), linewidth=0.3))
        px, py = _normalised_curve(tables, row)
        ax.plot(x + 0.14 + 0.72 * px, y + 0.82 - 0.64 * py, color=tables.level_ink(level), linewidth=0.7, solid_capstyle="butt")
    handles = [Rectangle((0, 0), 1, 1, facecolor=tables.level_fill(level), edgecolor=tables.level_edge(level), linewidth=0.4,
                         label=level) for level in tables.levels]
    _legend_row(figure, handles, 7.0, ncol=5)


def draw_bubbles(figure: Figure, tables: GalleryTables) -> None:
    ax, grid = _grid_axes(figure, tables, 42.0, 322.0)
    maximum_area = 62.0
    for row, x, y in grid.rows():
        family = word_family_of(row["words"])
        color = WORD_FAMILY_COLORS[family]
        level = tables.level_of(row)
        if level == LEVEL_FLAT:
            ax.plot([x + 0.28, x + 0.72], [y + 0.5, y + 0.5], color=NEUTRAL_MID, linewidth=0.6)
            continue
        area = max(1.5, maximum_area * tables.strength_percent(row) / 100.0)
        if level == tables.config.bands.labels[0]:
            ax.scatter(x + 0.5, y + 0.5, s=area, facecolors="#FFFFFF", edgecolors=color, linewidths=0.5)
        else:
            ax.scatter(x + 0.5, y + 0.5, s=area, c=color, linewidths=0)
    family_handles = [Line2D([], [], marker="o", linestyle="", markersize=4, color=WORD_FAMILY_COLORS[family], label=family)
                      for family in WORD_FAMILIES if family not in (WORD_FAMILY_FLAT,)]
    family_handles.append(Line2D([], [], color=NEUTRAL_MID, linewidth=0.8, label="flat"))
    family_handles.append(Line2D([], [], marker="o", linestyle="", markersize=4, markerfacecolor="#FFFFFF",
                                 markeredgecolor=NEUTRAL_MID, label="hollow: under 10%"))
    _legend_row(figure, family_handles, 16.0, ncol=7, handlelength=1.0)
    size_handles = [Line2D([], [], marker="o", linestyle="", color=NEUTRAL_MID, markersize=np.sqrt(maximum_area * value / 100.0),
                           label=f"{value}%") for value in (10, 25, 50, 90)]
    _legend_row(figure, size_handles, 2.0, ncol=4, handlelength=1.0, title=None)


def draw_word_icons(figure: Figure, tables: GalleryTables) -> None:
    ax, grid = _grid_axes(figure, tables, 54.0, 310.0)
    widths = _level_line_widths(tables)
    for row, x, y in grid.rows():
        level = tables.level_of(row)
        points = np.array(_WORD_ICONS[row["words"]])
        color = _level_line_color(tables, level)
        ax.plot(x + 0.12 + 0.76 * points[:, 0], y + 0.85 - 0.7 * points[:, 1], color=color, linewidth=widths[level],
                linestyle=_level_line_style(level), solid_capstyle="round")
    key_handles = [Line2D([], [], color=_level_line_color(tables, level), linewidth=widths[level], linestyle=_level_line_style(level), label=level) for level in tables.levels]
    _legend_row(figure, key_handles, 40.0, ncol=5, handlelength=2.0)
    key = axes_at_points(figure, _GRID_LEFT_PT, 2.0, 388.0, 32.0)
    key.set_xlim(0, 5)
    key.set_ylim(2, 0)
    key.set_axis_off()
    for index, (word, points) in enumerate(_WORD_ICONS.items()):
        points = np.array(points)
        column, line = index % 5, index // 5
        key.plot(column + 0.03 + 0.14 * points[:, 0], line + 0.75 - 0.5 * points[:, 1], color=NEUTRAL_INK, linewidth=0.8)
        name = "no change in the range" if word.startswith("no change") else word.replace(", then ", ",\nthen ")
        key.text(column + 0.2, line + 0.5, name, va="center", fontsize=5.2, linespacing=0.95)


def _level_line_widths(tables: GalleryTables) -> dict[str, float]:
    return dict(zip(tables.levels, (0.5, 0.5, 0.8, 1.2, 1.7)))


def _level_line_style(level: str):
    """A flat curve is dotted, so it differs from a curve under 10% in the same colour."""
    return (0, (1, 1.5)) if level == LEVEL_FLAT else "-"


def _level_line_color(tables: GalleryTables, level: str) -> str:
    return NEUTRAL_LIGHT if level in (LEVEL_FLAT, tables.config.bands.labels[0]) else tables.level_fill(level)


def draw_fill_level_squares(figure: Figure, tables: GalleryTables) -> None:
    ax, grid = _grid_axes(figure, tables, 28.0, 340.0)
    under_10 = tables.config.bands.labels[0]
    for row, x, y in grid.rows():
        level = tables.level_of(row)
        family = word_family_of(row["words"])
        background = NEUTRAL_PALE if level == under_10 else "#FFFFFF"
        ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, facecolor=background, edgecolor=NEUTRAL_MID, linewidth=0.3))
        share = tables.strength_percent(row) / 100.0
        height = 0.88 * max(share, 0.0)
        if height > 0 and level != LEVEL_FLAT:
            ax.add_patch(Rectangle((x + 0.06, y + 0.94 - height), 0.88, height, facecolor=WORD_FAMILY_COLORS[family], edgecolor="none"))
        if level == LEVEL_FLAT:
            ax.plot([x + 0.25, x + 0.75], [y + 0.5, y + 0.5], color=NEUTRAL_MID, linewidth=0.5)
    handles = [Rectangle((0, 0), 1, 1, facecolor=WORD_FAMILY_COLORS[family], edgecolor="none", label=family)
               for family in (WORD_FAMILY_RISES, WORD_FAMILY_FALLS, WORD_FAMILY_PEAK, WORD_FAMILY_VALLEY, WORD_FAMILY_NO_CHANGE)]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor=NEUTRAL_MID, linewidth=0.3, label="grey square: under 10%"))
    handles.append(Line2D([], [], color=NEUTRAL_MID, linewidth=0.6, label="flat"))
    _legend_row(figure, handles, 7.0, ncol=7, handlelength=1.1)


def draw_triple_bars(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    row_step = 16.0
    panel_gap = 36.0
    top_pt = figure.get_size_inches()[1] * 72.0 - 24.0
    left = 40.0
    width = figure.get_size_inches()[0] * 72.0 - left - 6.0
    column_step = width / len(tables.outcomes)
    bar_width_pt = 12.0
    for contact_index, contact_type in enumerate(tables.contact_types):
        panel_height = row_step * len(tables.neurons)
        bottom = top_pt - (contact_index + 1) * panel_height - contact_index * panel_gap
        ax = axes_at_points(figure, left, bottom, width, panel_height)
        ax.set_xlim(0, width)
        ax.set_ylim(0, panel_height)
        ax.set_axis_off()
        for neuron_index, neuron in enumerate(tables.neurons):
            baseline = panel_height - (neuron_index + 1) * row_step
            ax.text(-3, baseline + row_step / 2, neuron, ha="right", va="center", fontsize=5.8)
            ax.add_patch(Rectangle((0, baseline), width, 0.1 * (row_step - 1), facecolor=NEUTRAL_PALE, edgecolor="none"))
            ax.plot([0, width], [baseline, baseline], color=NEUTRAL_LIGHT, linewidth=0.3)
            for outcome_index, outcome in enumerate(tables.outcomes):
                rows = summary[(summary["neuron_id"] == neuron) & (summary["contact_type"] == contact_type)
                               & (summary["outcome"] == outcome)].set_index("dimension")
                for dimension_index, dimension in enumerate(tables.dimensions):
                    row = rows.loc[dimension]
                    x = outcome_index * column_step + (column_step - 3 * bar_width_pt) / 2 + dimension_index * bar_width_pt
                    bar_height = max(tables.strength_percent(row), 0.0) / 100.0 * (row_step - 1)
                    color = WORD_FAMILY_COLORS[word_family_of(row["words"])]
                    if bar_height > 0.3:
                        ax.add_patch(Rectangle((x + 1, baseline), bar_width_pt - 2, bar_height, facecolor=color, edgecolor="none"))
                    else:
                        ax.plot([x + 1, x + bar_width_pt - 1], [baseline + 0.3, baseline + 0.3], color=NEUTRAL_MID, linewidth=0.5)
        ax.text(-33, panel_height / 2, contact_type, rotation=90, va="center", ha="center", fontweight="bold")
        for outcome_index, outcome in enumerate(tables.outcomes):
            center = outcome_index * column_step + column_step / 2
            ax.text(center, panel_height + 8.5, tables.outcome_label(outcome), ha="center", va="bottom", fontsize=5.3)
            for dimension_index, dimension in enumerate(tables.dimensions):
                x = outcome_index * column_step + (column_step - 3 * bar_width_pt) / 2 + (dimension_index + 0.5) * bar_width_pt
                ax.text(x, panel_height + 1, tables.dimension_label(dimension)[0].upper(), ha="center", va="bottom", fontsize=5.0)
    handles = [Rectangle((0, 0), 1, 1, facecolor=WORD_FAMILY_COLORS[family], edgecolor="none", label=family)
               for family in (WORD_FAMILY_RISES, WORD_FAMILY_FALLS, WORD_FAMILY_PEAK, WORD_FAMILY_VALLEY, WORD_FAMILY_NO_CHANGE)]
    handles.append(Line2D([], [], color=NEUTRAL_MID, linewidth=0.6, label="flat"))
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="strip: under 10%"))
    _legend_row(figure, handles, 3.0, x_pt=left, ncol=7, handlelength=1.1)


def draw_strips(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    left, row_h, row_gap = 72.0, 24.0, 5.0
    gap_x = 14.0
    width = (figure.get_size_inches()[0] * 72.0 - left - 6.0 - 2 * gap_x) / 3
    top = figure.get_size_inches()[1] * 72.0 - 12.0
    markers = dict(zip(tables.contact_types, ("o", "D")))
    for outcome_index, outcome in enumerate(tables.outcomes):
        bottom = top - (outcome_index + 1) * row_h - outcome_index * row_gap
        for dimension_index, dimension in enumerate(tables.dimensions):
            ax = axes_at_points(figure, left + dimension_index * (width + gap_x), bottom, width, row_h)
            ax.axvspan(0, 10, facecolor=NEUTRAL_PALE, edgecolor="none", zorder=0)
            rows = summary[(summary["outcome"] == outcome) & (summary["dimension"] == dimension)]
            ys = {contact: value for contact, value in zip(tables.contact_types, (0.72, 0.28))}
            for _, row in rows.iterrows():
                family = word_family_of(row["words"])
                ax.scatter(tables.strength_percent(row), ys[row["contact_type"]], s=7, marker=markers[row["contact_type"]],
                           c=WORD_FAMILY_COLORS[family], linewidths=0.25, edgecolors="#FFFFFF", zorder=2)
            ax.set_xlim(-1.5, 100)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 10, 25, 50, 75, 100])
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if outcome_index < len(tables.outcomes) - 1:
                ax.tick_params(axis="x", labelbottom=False, length=1.5)
            else:
                ax.set_xlabel(f"{tables.dimension_label(dimension)}: predicts, on unseen touches (%)", labelpad=1.5, fontsize=5.8)
            if dimension_index == 0:
                ax.text(-0.04, 0.5, tables.outcome_label(outcome), transform=ax.transAxes, ha="right", va="center", fontsize=5.8)
    handles = [Line2D([], [], marker=marker, linestyle="", color=NEUTRAL_MID, markersize=3.2, label=contact)
               for contact, marker in markers.items()]
    handles.extend(Line2D([], [], marker="s", linestyle="", color=WORD_FAMILY_COLORS[family], markersize=3.5, label=family)
                   for family in WORD_FAMILIES)
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="under 10%"))
    _legend_row(figure, handles, 2.0, x_pt=left - 60.0, ncol=9, handlelength=1.0)


def draw_sorted_all(figure: Figure, tables: GalleryTables) -> None:
    ax = axes_at_points(figure, 34.0, 36.0, figure.get_size_inches()[0] * 72.0 - 46.0, figure.get_size_inches()[1] * 72.0 - 56.0)
    summary = tables.summary.sort_values("best_shape_held_out_r2", kind="stable").reset_index(drop=True)
    if len(summary) != N_CURVE_SETS:
        raise ValueError(f"Sorted {len(summary)} curve sets, expected {N_CURVE_SETS}")
    colors = [WORD_FAMILY_COLORS[word_family_of(words)] for words in summary["words"]]
    strengths = 100.0 * summary["best_shape_held_out_r2"].clip(lower=0.0)
    ax.axhspan(0, 10, facecolor=NEUTRAL_PALE, edgecolor="none", zorder=0)
    ax.bar(np.arange(N_CURVE_SETS), strengths, width=1.0, color=colors, linewidth=0, zorder=1)
    is_flat = summary["best_shape_is_flat"].to_numpy()
    n_flat = int(is_flat.sum())
    ax.set_xlim(-1, N_CURVE_SETS)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 10, 25, 50, 75, 100])
    ax.set_ylabel("predicts, on unseen touches (%)", labelpad=1.5)
    ax.set_xlabel("all 462 curve sets, weakest to strongest", labelpad=1.5)
    bands = tables.config.bands
    edges = np.searchsorted(100.0 * summary["best_shape_held_out_r2"].to_numpy(), [100.0 * edge for edge in bands.edges], side="left")
    starts = [n_flat, *edges]
    ends = [*edges, N_CURVE_SETS]
    ax.annotate(f"flat: {n_flat}", xy=(n_flat / 2, 0), xytext=(0, 34), textcoords="offset points", ha="center", fontsize=6)
    for start, end, label in zip(starts, ends, bands.labels):
        ax.axvline(start, color=NEUTRAL_MID, linewidth=0.4, zorder=2)
        # The last band is narrow, so its label sits on a second line to clear the one before it.
        ax.annotate(f"{label}: {end - start}", xy=((start + end) / 2, 100), xytext=(0, 8 if end == N_CURVE_SETS else 1),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6)
    if ends[-1] != N_CURVE_SETS or starts[0] != n_flat:
        raise ValueError("Band limits do not cover all curve sets")
    handles = [Rectangle((0, 0), 1, 1, facecolor=WORD_FAMILY_COLORS[family], edgecolor="none", label=family)
               for family in WORD_FAMILIES if family != WORD_FAMILY_FLAT]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="zone under 10%"))
    _legend_row(figure, handles, 3.0, x_pt=34.0, ncol=6, handlelength=1.1)


def _cross_table(figure: Figure, tables: GalleryTables, left: float, bottom: float, width: float, row_h: float,
                 labels: list[str], counts: np.ndarray, title: str) -> None:
    n_rows, n_columns = counts.shape
    ax = axes_at_points(figure, left, bottom, width, row_h * n_rows)
    ax.set_xlim(0, n_columns)
    ax.set_ylim(n_rows, 0)
    ax.set_axis_off()
    maximum = counts.max()
    for (i, j), value in np.ndenumerate(counts):
        shade = 1.0 - 0.75 * value / maximum
        ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=(shade, shade, shade), edgecolor="none"))
        ax.text(j + 0.5, i + 0.52, str(value), ha="center", va="center", fontsize=6, color="#FFFFFF" if shade < 0.55 else NEUTRAL_INK)
    for i, label in enumerate(labels):
        ax.text(-0.1, i + 0.5, label, ha="right", va="center", fontsize=6)
    for j, level in enumerate(tables.levels):
        ax.text(j + 0.5, -0.12, level, ha="center", va="bottom", fontsize=5.8, fontweight="bold" if level == tables.config.bands.labels[0] else None)
    ax.text(-0.1, -0.12, title, ha="right", va="bottom", fontsize=6, fontweight="bold")
    # A frame around the column under 10%, the one to read as weak.
    ax.add_patch(Rectangle((1, 0), 1, n_rows, facecolor="none", edgecolor=CATEGORICAL_COLORS[3], linewidth=0.9))


def draw_count_tables(figure: Figure, tables: GalleryTables) -> None:
    levels = [tables.level_of(row) for _, row in tables.summary.iterrows()]
    summary = tables.summary.assign(_level=levels)
    shape_counts = np.array([[int(((summary["best_shape"] == shape) & (summary["_level"] == level)).sum())
                              for level in tables.levels] for shape in tables.shapes])
    words = sorted(summary["words"].unique(), key=lambda word: (WORD_FAMILIES.index(word_family_of(word)), word))
    word_counts = np.array([[int(((summary["words"] == word) & (summary["_level"] == level)).sum())
                             for level in tables.levels] for word in words])
    if shape_counts.sum() != N_CURVE_SETS or word_counts.sum() != N_CURVE_SETS:
        raise ValueError(f"Count tables hold {shape_counts.sum()} and {word_counts.sum()}, expected {N_CURVE_SETS}")
    display_words = ["no change in the range" if word.startswith("no change") else word for word in words]
    height = figure.get_size_inches()[1] * 72.0
    _cross_table(figure, tables, 130.0, height - 14.0 - 6 * 15.0, 316.0, 15.0, list(tables.shapes), shape_counts, "named shape")
    _cross_table(figure, tables, 130.0, 6.0, 316.0, 15.0, display_words, word_counts, "words")


def draw_neuron_cards(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    left = 46.0
    n_neurons = len(tables.neurons)
    card_gap = 3.0
    card_w = (figure.get_size_inches()[0] * 72.0 - left - 4.0 - (n_neurons - 1) * card_gap) / n_neurons
    row_h = 12.0
    card_h = row_h * len(tables.outcomes)
    top = figure.get_size_inches()[1] * 72.0 - 12.0
    short_outcomes = {outcome: tables.outcome_label(outcome).replace(" firing", "") for outcome in tables.outcomes}
    for contact_index, contact_type in enumerate(tables.contact_types):
        bottom = top - (contact_index + 1) * card_h - contact_index * 28.0
        for neuron_index, neuron in enumerate(tables.neurons):
            ax = axes_at_points(figure, left + neuron_index * (card_w + card_gap), bottom, card_w, card_h)
            ax.set_xlim(0, 3)
            ax.set_ylim(len(tables.outcomes), 0)
            ax.set_axis_off()
            rows = summary[(summary["neuron_id"] == neuron) & (summary["contact_type"] == contact_type)]
            for _, row in rows.iterrows():
                i = tables.outcomes.index(row["outcome"])
                j = tables.dimensions.index(row["dimension"])
                level = tables.level_of(row)
                ax.add_patch(Rectangle((j + 0.04, i + 0.05), 0.92, 0.9, facecolor=tables.level_fill(level),
                                       edgecolor=tables.level_edge(level), linewidth=0.3, hatch=tables.level_hatch(level)))
                ink = tables.level_ink(level)
                letter = _FAMILY_LETTERS[word_family_of(row["words"])]
                if level == tables.config.bands.labels[0]:
                    ax.text(j + 0.5, i + 0.5, letter, ha="center", va="center", fontsize=5.0, color=ink,
                            bbox=dict(boxstyle="square,pad=0.05", facecolor=tables.level_fill(level), edgecolor="none"))
                else:
                    ax.text(j + 0.5, i + 0.5, letter, ha="center", va="center", fontsize=5.0, color=ink)
            ax.text(1.5, -0.15, neuron, ha="center", va="bottom", fontsize=5.3)
            if neuron_index == 0:
                for i, outcome in enumerate(tables.outcomes):
                    ax.text(-0.15, i + 0.5, short_outcomes[outcome], ha="right", va="center", fontsize=4.9)
            for j, dimension in enumerate(tables.dimensions):
                ax.text(j + 0.5, len(tables.outcomes) + 0.1, tables.dimension_label(dimension)[0].upper(), ha="center", va="top", fontsize=4.6)
        text_at_points(figure, 4.0, bottom + card_h + 2.0, contact_type, fontweight="bold")
    _legend_row(figure, level_legend_handles(tables), 14.0, x_pt=left, ncol=5)
    text_at_points(figure, left, 3.0, f"letter: {_FAMILY_LETTER_KEY}. V velocity, D depth, A area", fontsize=5.8)


def _ternary_point(shares: np.ndarray) -> tuple[float, float]:
    """Return x and y of three shares that sum to 1: first at the top, second left, third right."""
    return shares[2] + 0.5 * shares[0], shares[0] * np.sqrt(3) / 2


def draw_ternary(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    side = 196.0
    height = side * np.sqrt(3) / 2
    excluded_total = 0
    drawn_total = 0
    labels = tables.config.bands.labels
    for contact_index, contact_type in enumerate(tables.contact_types):
        left = 18.0 + contact_index * (side + 28.0)
        ax = axes_at_points(figure, left, 56.0, side, height)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, np.sqrt(3) / 2)
        ax.set_axis_off()
        ax.add_patch(Polygon([(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)], closed=True, facecolor="#FFFFFF", edgecolor=NEUTRAL_MID, linewidth=0.6))
        ax.annotate(tables.dimension_label(tables.dimensions[0]), xy=(0.5, np.sqrt(3) / 2), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom")
        ax.annotate(tables.dimension_label(tables.dimensions[1]), xy=(0, 0), xytext=(0, -3), textcoords="offset points", ha="center", va="top")
        ax.annotate(tables.dimension_label(tables.dimensions[2]), xy=(1, 0), xytext=(0, -3), textcoords="offset points", ha="center", va="top")
        ax.text(0.02, 0.8, contact_type, fontweight="bold", va="top", transform=ax.transData)
        n_excluded = 0
        rows = summary[summary["contact_type"] == contact_type]
        for (_, _), group in rows.groupby(["neuron_id", "outcome"]):
            strengths = group.set_index("dimension").loc[list(tables.dimensions), "best_shape_held_out_r2"].clip(lower=0.0).to_numpy()
            flat = group.set_index("dimension").loc[list(tables.dimensions), "best_shape_is_flat"].to_numpy()
            strengths = np.where(flat, 0.0, strengths)
            if strengths.sum() <= 0:
                n_excluded += 1
                continue
            drawn_total += 1
            x, y = _ternary_point(strengths / strengths.sum())
            highest = strengths.max()
            band = labels[int(tables.config.bands.index_of(np.array([highest]))[0])]
            area = 3.0 + 40.0 * highest
            if band == labels[0]:
                ax.scatter(x, y, s=area, facecolors="#FFFFFF", edgecolors=NEUTRAL_MID, linewidths=0.5, zorder=2, clip_on=False)
            else:
                ax.scatter(x, y, s=area, c=tables.level_fill(band), linewidths=0.2, edgecolors="#FFFFFF", zorder=3, clip_on=False)
        excluded_total += n_excluded
        text_at_points(figure, left, 34.0, f"{len(rows) // 3 - n_excluded} drawn, {n_excluded} with all three dimensions flat left out", fontsize=5.8)
    if drawn_total + excluded_total != N_CURVE_SETS // 3:
        raise ValueError(f"Ternary holds {drawn_total} + {excluded_total}, expected {N_CURVE_SETS // 3}")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4, markerfacecolor="#FFFFFF", markeredgecolor=NEUTRAL_MID, label=labels[0])]
    handles.extend(Line2D([], [], marker="o", linestyle="", markersize=4, color=tables.level_fill(label), label=label) for label in labels[1:])
    _legend_row(figure, handles, 4.0, x_pt=18.0, ncol=4, handlelength=1.0, title="strongest of the three dimensions")


def _ribbon(ax, x0: float, x1: float, y0_low: float, y0_high: float, y1_low: float, y1_high: float, color) -> None:
    t = np.linspace(0, 1, 40)
    s = 3 * t**2 - 2 * t**3
    low = y0_low + (y1_low - y0_low) * s
    high = y0_high + (y1_high - y0_high) * s
    ax.fill_between(x0 + (x1 - x0) * t, low, high, facecolor=color, edgecolor="none", zorder=1)


def _tint(color: str, amount: float) -> tuple[float, float, float]:
    channels = np.array([int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
    return tuple(channels + (1.0 - channels) * amount)


def draw_flow_of_counts(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary.assign(
        _family=[word_family_of(words) for words in tables.summary["words"]],
        _level=[tables.level_of(row) for _, row in tables.summary.iterrows()],
    )
    columns = [("_shape", list(tables.shapes)), ("_family", list(WORD_FAMILIES)), ("_level", list(tables.levels))]
    summary = summary.assign(_shape=summary["best_shape"])
    ax = axes_at_points(figure, 8.0, 8.0, figure.get_size_inches()[0] * 72.0 - 16.0, figure.get_size_inches()[1] * 72.0 - 26.0)
    ax.set_axis_off()
    node_width, gap = 0.04, 9.0
    xs = [0.09, 0.47, 0.85]
    tops: dict[tuple[str, str], list[float]] = {}
    ax.set_xlim(0, 1)
    total_height = N_CURVE_SETS + gap * 6
    ax.set_ylim(total_height, -18)
    for x, (column, names) in zip(xs, columns):
        y = (total_height - (N_CURVE_SETS + gap * (len(names) - 1))) / 2
        for name in names:
            count = int((summary[column] == name).sum())
            tops[(column, name)] = [y, y]
            is_level = column == "_level"
            fill = tables.level_fill(name) if is_level else (WORD_FAMILY_COLORS[name] if column == "_family" else NEUTRAL_MID)
            ax.add_patch(Rectangle((x, y), node_width, count, facecolor=fill, edgecolor=tables.level_edge(name) if is_level else "none",
                                   linewidth=0.4, hatch=tables.level_hatch(name) if is_level else None, zorder=2))
            side = -0.006 if column == "_shape" else 0.006
            anchor = x if column == "_shape" else x + node_width
            ax.text(anchor + side, y + count / 2, f"{name}: {count}", ha="right" if column == "_shape" else "left", va="center", fontsize=5.8, zorder=4)
            y += count + gap
    for (left_col, left_names), x_left, (right_col, right_names), x_right in zip(columns[:-1], xs[:-1], columns[1:], xs[1:]):
        for left_name in left_names:
            for right_name in right_names:
                count = int(((summary[left_col] == left_name) & (summary[right_col] == right_name)).sum())
                if count == 0:
                    continue
                source = tops[(left_col, left_name)]
                target = tops[(right_col, right_name)]
                fill = WORD_FAMILY_COLORS[right_name] if right_col == "_family" else (tables.level_fill(right_name) if right_name != LEVEL_FLAT else NEUTRAL_LIGHT)
                _ribbon(ax, x_left + node_width, x_right, source[1], source[1] + count, target[0], target[0] + count, _tint(fill, 0.6))
                source[1] += count
                target[0] += count
    for x, label in zip(xs, ("named shape", "words", "predicts, on unseen touches")):
        ax.text(x + node_width / 2, -6, label, ha="center", va="bottom", fontweight="bold")


def draw_curves_by_panel(figure: Figure, tables: GalleryTables) -> None:
    summary = tables.summary
    left, panel_h, panel_gap_x, panel_gap_y = 36.0, 44.0, 8.0, 7.0
    n_columns = len(tables.contact_types) * len(tables.dimensions)
    panel_w = (figure.get_size_inches()[0] * 72.0 - left - 4.0 - (n_columns - 1) * panel_gap_x) / n_columns
    top = figure.get_size_inches()[1] * 72.0 - 18.0
    widths = _level_line_widths(tables)
    order = {level: index for index, level in enumerate(tables.levels)}
    for outcome_index, outcome in enumerate(tables.outcomes):
        y_top = 0.0
        panels = []
        for contact_index, contact_type in enumerate(tables.contact_types):
            for dimension_index, dimension in enumerate(tables.dimensions):
                column = contact_index * len(tables.dimensions) + dimension_index
                ax = axes_at_points(figure, left + column * (panel_w + panel_gap_x), top - (outcome_index + 1) * panel_h - outcome_index * panel_gap_y, panel_w, panel_h)
                rows = summary[(summary["outcome"] == outcome) & (summary["contact_type"] == contact_type) & (summary["dimension"] == dimension)]
                rows = rows.assign(_order=[order[tables.level_of(row)] for _, row in rows.iterrows()]).sort_values("_order")
                x_high = 0.0
                for _, row in rows.iterrows():
                    level = tables.level_of(row)
                    view = tables.view(row["neuron_id"], contact_type, outcome, dimension)
                    grid = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], 60)
                    values = curve_values(view.named_fit, grid)
                    ax.plot(grid, values, color=_level_line_color(tables, level), linewidth=widths[level], linestyle=_level_line_style(level), zorder=order[level] + 1)
                    y_top = max(y_top, values.max())
                    x_high = max(x_high, row["x_percentile_upper"])
                ax.set_xlim(0, x_high * 1.03)
                ax.tick_params(labelsize=4.8, length=1.5, pad=1)
                ax.locator_params(axis="x", nbins=3)
                ax.locator_params(axis="y", nbins=3)
                if column > 0:
                    ax.tick_params(axis="y", labelleft=False)
                if outcome_index == 0:
                    ax.set_title(f"{contact_type}\n{tables.dimension_label(dimension)}", fontsize=5.8, pad=2, linespacing=1.0)
                if outcome_index == len(tables.outcomes) - 1:
                    ax.set_xlabel(tables.dimension_unit(dimension), labelpad=0.5, fontsize=5.3)
                if column == 0:
                    ax.set_ylabel(tables.outcome_label(outcome).replace(" firing", "\nfiring").replace("max raw IFF", "max raw\nIFF") + " (Hz)", fontsize=5.0, labelpad=1, linespacing=0.95)
                panels.append(ax)
        for ax in panels:
            ax.set_ylim(0, y_top * 1.05)
    handles = [Line2D([], [], color=_level_line_color(tables, level), linewidth=widths[level], linestyle=_level_line_style(level), label=level) for level in tables.levels]
    _legend_row(figure, handles, 3.0, x_pt=left, ncol=5, handlelength=2.0)


def draw_rings(figure: Figure, tables: GalleryTables) -> None:
    size = figure.get_size_inches()[0] * 72.0 - 76.0
    ax = axes_at_points(figure, 38.0, 24.0, size, size)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_axis_off()
    n_rings = len(tables.outcomes) * len(tables.dimensions)
    inner = 0.28
    ring_w = (1.0 - inner) / (n_rings + len(tables.outcomes) - 1)
    ring_of = {}
    position = 0
    for outcome in tables.outcomes:
        for dimension in tables.dimensions:
            ring_of[(outcome, dimension)] = position
            position += 1
        position += 1
    sectors = [(neuron, contact_type) for contact_type in tables.contact_types for neuron in tables.neurons]
    sector_step = 360.0 / (len(sectors) + 2)
    sector_of = {}
    start = 90.0 - sector_step
    position = 0
    for index, key in enumerate(sectors):
        if index == len(tables.neurons):
            position += 1
        sector_of[key] = start - position * sector_step
        position += 1
    for _, row in tables.summary.iterrows():
        level = tables.level_of(row)
        radius = inner + (ring_of[(row["outcome"], row["dimension"])] + 1) * ring_w
        angle = sector_of[(row["neuron_id"], row["contact_type"])]
        ax.add_patch(Wedge((0, 0), radius, angle - sector_step, angle, width=ring_w * 0.92, facecolor=tables.level_fill(level),
                           edgecolor=tables.level_edge(level), linewidth=0.2, hatch=tables.level_hatch(level)))
    for (neuron, contact_type), angle in sector_of.items():
        middle = np.deg2rad(angle - sector_step / 2)
        rotation = np.rad2deg(middle)
        flip = 90 < (rotation % 360) < 270
        ax.text(1.02 * np.cos(middle), 1.02 * np.sin(middle), f"{neuron}", rotation=rotation + 180 if flip else rotation,
                rotation_mode="anchor", ha="right" if flip else "left", va="center", fontsize=5.3)
    ax.text(0, 0, "centre to edge:\noutcomes as listed,\neach with velocity,\ndepth, area", ha="center", va="center", fontsize=5.3)
    ax.text(0.66, 0.92, "tap: clockwise", fontweight="bold", fontsize=5.8)
    ax.text(-1.02, -0.98, "stroke: clockwise", fontweight="bold", fontsize=5.8)
    _legend_row(figure, level_legend_handles(tables), 4.0, x_pt=38.0, ncol=5)
    outcomes_text = ", ".join(tables.outcome_label(outcome) for outcome in tables.outcomes)
    text_at_points(figure, 4.0, figure.get_size_inches()[1] * 72.0 - 9.0, f"Rings: {outcomes_text}", fontsize=5.0)


def draw_touches_against_strength(figure: Figure, tables: GalleryTables) -> None:
    ax = axes_at_points(figure, 34.0, 44.0, figure.get_size_inches()[0] * 72.0 - 42.0, figure.get_size_inches()[1] * 72.0 - 52.0)
    ax.axhspan(0, 10, facecolor=NEUTRAL_PALE, edgecolor="none", zorder=0)
    for family in WORD_FAMILIES:
        rows = tables.summary[[word_family_of(words) == family for words in tables.summary["words"]]]
        ax.scatter(rows["n_touches"], 100.0 * rows["best_shape_held_out_r2"].clip(lower=0.0), s=7,
                   c=WORD_FAMILY_COLORS[family], linewidths=0.2, edgecolors="#FFFFFF", label=family, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(6, 1600)
    ax.set_ylim(-2, 100)
    ax.set_xticks([8, 25, 50, 100, 250, 500, 1000])
    ax.set_xticklabels(["8", "25", "50", "100", "250", "500", "1000"])
    ax.minorticks_off()
    ax.set_yticks([0, 10, 25, 50, 75, 100])
    ax.set_xlabel("touches behind the curve (logarithmic axis)", labelpad=1.5)
    ax.set_ylabel("predicts, on unseen touches (%)", labelpad=1.5)
    extreme = tables.summary[tables.summary["n_touches"] <= 8]
    strongest = extreme[extreme["best_shape_held_out_r2"] > 0.5]
    ax.annotate(
        f"{strongest['neuron_id'].iloc[0]} × {strongest['contact_type'].iloc[0]}: {len(strongest)} curve sets over 50%, on 8 touches",
        xy=(8.2, 91.7), xytext=(13, 96), fontsize=6, va="center", arrowprops=dict(arrowstyle="-", linewidth=0.4, color=NEUTRAL_MID),
    )
    handles, _ = ax.get_legend_handles_labels()
    handles = list(handles) + [Rectangle((0, 0), 1, 1, facecolor=NEUTRAL_PALE, edgecolor="none", label="zone under 10%")]
    _legend_row(figure, handles, 3.0, x_pt=34.0, ncol=7, handlelength=1.0)


PROTOTYPES: tuple[Prototype, ...] = (
    Prototype("P01", "heatmap_with_shape_names", 408.0,
              "One square per curve set: 22 neuron × contact types, 7 outcomes, 3 dimensions. Colour: how much the named curve predicts on unseen touches. Hatched grey: under 10%. White: flat. Text: the named shape.",
              "Heatmap, continuous strength with printed shape name", "Every curve set findable; exact shape", "Words; 4.7 pt text is small", "Under 10% is hatched and cannot join the ramp", "Ramp keeps its order; hatch survives", "Standard heatmap", draw_heatmap_with_shape_names),
    Prototype("P02", "real_curve_squares", 414.0,
              "One square per curve set, holding its named curve between the 5th and 95th percentile, stretched to the square. Fill: strength band. A stretched curve shows shape only, not the size of its change.",
              "Grid of tiny real curves on band fills", "Actual shapes and bands together, no codes to learn", "Curve size is normalised", "Weak curves still show their shape, on grey", "Band fills keep order; curves stay visible", "Sparkline grid; Tufte, from memory, unchecked", draw_real_curve_squares),
    Prototype("P03", "bubbles", 408.0,
              "Circle area: strength. Colour: direction of the words. Hollow circle: under 10%. Dash: flat.",
              "Bubble grid", "Strong results pop out; weak ones recede", "Exact shape word; area is hard to read exactly", "Under 10% are small hollow rings", "Colour fades, area and hollowness survive", "Dot-plot matrix; standard", draw_bubbles),
    Prototype("P04", "word_icons", 408.0,
              "Icon of the behaviour word per curve set. Line weight and colour: strength band, thin and light under 10%. Icons are the word, not the fitted curve.",
              "Pictogram grid", "All ten words directly readable without colour", "Icons are generic; a learning cost", "Weak icons are thin and light", "Weight survives", "Glyph matrix; used in earlier gallery work", draw_word_icons),
    Prototype("P05", "fill_level_squares", 414.0,
              "Each square fills from the bottom to its strength: a full square would be 100%. Fill colour: direction of the words. Grey square: under 10%. Dash: flat.",
              "Thermometer squares", "Strength as length, the most accurate visual channel", "Exact shape word; small fills are thin", "Grey background marks under 10% at once", "Height survives; direction colours merge", "Horizon-style fills; none checked", draw_fill_level_squares),
    Prototype("P06", "three_bars_per_outcome", 432.0,
              "Three bars per neuron × contact type × outcome: V velocity, D depth, A area. Bar height: strength, 0 to 100%. Colour: direction of the words. Pale strip: under 10%. Dash: flat.",
              "Small bars, tap panel over stroke panel", "Compares dimensions inside one outcome directly", "Tallest grid; exact shape word", "Short bars sit in the pale strip", "Height survives; direction colours merge", "Grouped bars; standard", draw_triple_bars),
    Prototype("P07", "strips_per_outcome", 252.0,
              "One dot per neuron × contact type on a 0 to 100% axis, per outcome and dimension. Circle: tap. Diamond: stroke. Colour: direction of the words. Grey zone: under 10%.",
              "Strip plots", "Exact strength on a real axis; distribution per outcome", "Which neuron is which", "Dots crowd in the grey zone", "Marker shape survives", "Strip plot; standard", draw_strips),
    Prototype("P08", "sorted_all", 216.0,
              "All 462 curve sets as bars from weakest to strongest. Colour: direction of the words. Counts above: curve sets per band.",
              "Rank-ordered bars", "The whole distribution: most are weak", "Which curve set is which", "Grey zone shows how many stay under 10%", "Length survives", "Ranked bar; standard", draw_sorted_all),
    Prototype("P09", "count_tables", 276.0,
              "Curve sets by named shape and by words, against strength band. Numbers sum to 462 in each table. Darker: more. Frame: under 10%.",
              "Two cross-tables", "Whether each shape or word goes with weak or strong curves", "Every neuron", "Printed counts", "Good", "Plain contingency table", draw_count_tables),
    Prototype("P10", "neuron_cards", 246.0,
              "A small grid per neuron × contact type: outcomes as rows, V velocity, D depth, A area as columns. Fill: strength band. Letter: direction of the words.",
              "Faceted mini heatmaps", "One neuron × contact type reads as one card; never pools across", "Comparison along one outcome is harder", "Under 10% hatched", "Band order and hatch survive", "Small multiples; standard", draw_neuron_cards),
    Prototype("P11", "ternary_of_shares", 252.0,
              "Each point is one neuron × contact type × outcome: how its strength divides across velocity, depth and area. Flat counts as 0. Size and colour: strength of its strongest dimension. Hollow: under 10%.",
              "Two ternary plots", "Which dimension carries the strength", "Shape; a weak point near a corner can look decisive, so it is hollow", "Hollow small rings", "Fair", "Ternary plots; standard", draw_ternary),
    Prototype("P12", "flow_of_counts", 348.0,
              "All 462 curve sets flowing from named shape to words to strength band. Band width: number of curve sets.",
              "Alluvial diagram", "How shapes, words and strength connect", "Every neuron", "Thin flows are hard to follow", "Fair", "Alluvial diagram; standard", draw_flow_of_counts),
    Prototype("P13", "curves_per_panel", 408.0,
              "All 11 named curves per outcome, contact type and dimension, in measured units, between the 5th and 95th percentile. Line weight and colour: strength band.",
              "Overlaid real curves, small multiples", "Real size of each curve in Hz, and in mm/s, mm or mm²", "Which neuron is which", "Weak curves are thin and pale behind", "Weight survives", "Spaghetti small multiples; standard", draw_curves_by_panel),
    Prototype("P14", "rings", 456.0,
              "Sectors: neuron × contact types. Rings: outcomes, each with velocity, depth and area, from the centre outward. Fill: strength band.",
              "Circular heatmap", "Compact overview of bands", "Shape; lengths are distorted; hard to find one outcome", "Under 10% hatched", "Fair", "Circular heatmap, common in genomics; from memory, unchecked", draw_rings),
    Prototype("P15", "touches_against_strength", 276.0,
              "Each point is one curve set: touches behind it against strength. Colour: direction of the words. Grey zone: under 10%.",
              "Scatter of n against strength", "Shows that the strongest results include curves on very few touches", "Which curve set is which", "Grey zone holds most points", "Fair", "Funnel-like plot; standard", draw_touches_against_strength),
)


def key_messages(tables: GalleryTables) -> list[str]:
    """Return the messages this gallery carries, each read from the summary, or raise."""
    levels = [tables.level_of(row) for _, row in tables.summary.iterrows()]
    counts = {level: levels.count(level) for level in tables.levels}
    if sum(counts.values()) != N_CURVE_SETS:
        raise ValueError(f"Levels hold {sum(counts.values())} curve sets, expected {N_CURVE_SETS}")
    shape_counts = tables.summary["best_shape"].value_counts()
    strongest = tables.summary.sort_values("best_shape_held_out_r2").iloc[-1]
    over_half = tables.summary[tables.summary["best_shape_held_out_r2"] > 0.5]
    few = over_half[over_half["n_touches"] <= 8]
    return [
        f"Strength of the {N_CURVE_SETS} curve sets: " + ", ".join(f"{level}: {counts[level]}" for level in tables.levels) + ". Descriptive bands.",
        f"Named shapes: " + ", ".join(f"{shape}: {shape_counts[shape]}" for shape in tables.shapes) + ".",
        f"Strongest: {strongest['neuron_id']} × {strongest['contact_type']}, {tables.outcome_label(strongest['outcome'])}, "
        f"{tables.dimension_label(strongest['dimension'])}: {tables.strength_text(strongest)} on {int(strongest['n_touches'])} touches.",
        f"Of the {len(over_half)} curve sets over 50%, {len(few)} rest on 8 touches.",
    ]


GALLERY = Gallery(
    result_key="B",
    folder_name="result_B",
    title="Result B: all 22 × 7 × 3 curve sets at a glance",
    claim_check=(
        "Across the 462 curve sets, most curves predict little on unseen touches and a few predict a lot. This "
        "is descriptive and holds per neuron × contact type; a count across them is a tally, and nothing here "
        "tests one curve set against another."
    ),
    key_messages=key_messages,
    prototypes=PROTOTYPES,
    ranking=(
        RankedChoice("P02", "Keep. Each square holds the actual curve and its band, so shape and strength are both seen with no code to learn, and a hump on a grey square plainly reads as weak. The curve is stretched to its square, so it shows shape, not size."),
        RankedChoice("P01", "Keep. Every curve set can be found and its named shape read as text, on a continuous strength scale with under 10% hatched apart. Shows the shape name rather than the words."),
        RankedChoice("P05", "Keep. Strength is a length, the easiest thing to read accurately, so most squares look nearly empty, which is true. Direction only, not the exact word."),
        RankedChoice("P15", "Not an overview, but the best companion to any of the three: it shows that the highest strengths include curves on 8 touches."),
        RankedChoice("P10", "One card per neuron × contact type, which fits per-neuron reporting. Reading across neurons is harder."),
        RankedChoice("P13", "The real size of the curves in Hz and in measured units. Busy, and neurons cannot be told apart."),
        RankedChoice("P08", "The clearest single picture of how weak most curves are. No neuron can be found on it."),
        RankedChoice("P09", "Exact counts of shape and words against band. A table more than an overview."),
        RankedChoice("P04", "All ten words without colour, but icons are not the fitted curve and need learning."),
        RankedChoice("P07", "Real strength axis per outcome and dimension. Neurons not identifiable."),
        RankedChoice("P03", "Strong results stand out at once, but circle areas are hard to compare."),
        RankedChoice("P06", "Direct comparison of the three dimensions inside an outcome, but tallest and hard to scan."),
        RankedChoice("P12", "Shows how shape, words and strength connect, but the flows cross heavily."),
        RankedChoice("P11", "Shows where strength lies across dimensions, but the position of a weak point can look decisive."),
        RankedChoice("P14", "Compact and striking, the hardest to read accurately."),
    ),
    cross_cutting_notes=(
        "Of the 22 curve sets over 50%, 4 rest on 8 touches: ST16-02 tap, mean and max core firing, velocity and depth. The highest in the whole table, 91.7%, is one of them. With 8 touches each unseen group holds about 2. Only P15 shows this; the others hide n.",
        "47 of the 117 named sigmoids have 2 touches or fewer inside their transition (centre plus or minus 2 widths), so they are really two levels with a jump no touch sits on. They show as sharp steps in P02 and P13. 72 have at most 5% of their touches inside it, and 42 of those predict 10% or more.",
        "ST14-02 stroke, mean mid-band and mean outer-band firing against depth: the words say no change between the percentile limits, yet they predict 6.9% and 5.6%. For mid-band the whole step lies outside the 5th to 95th percentile, at depth 1.46 mm with 8 touches below it. Drawn as a flat line in P02, in the pale no-change colour elsewhere.",
        "Sigmoid did not converge in 5 curve sets. Each still has a named shape from the other five, as the table says, so no square is blank and none is drawn as a failure.",
        "The strength bands have hand-set edges and are descriptive only. Hatch on small squares reads as texture at print size; check with the greyscale switch in index.html.",
    ),
)
