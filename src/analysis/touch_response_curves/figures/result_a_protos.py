"""Result A prototypes: one neuron × contact type × outcome × dimension.

Every prototype shows the same three real examples (a strong fit, a weak fit and a flat
curve) with their touches, named curve, words, strength and coverage. Panel size is the
same within a prototype. One function per prototype, so any can be redrawn alone.
"""

from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from analysis.touch_response_curves.figures.common import (
    CurveSetView,
    Gallery,
    GalleryTables,
    Prototype,
    RankedChoice,
    curve_values,
)
from analysis.touch_response_curves.presentation import (
    CATEGORICAL_COLORS,
    HIGHLIGHT_PALE,
    NEUTRAL_INK,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    NEUTRAL_PALE,
    axes_at_points,
    text_at_points,
)

# The worked examples of the plan: (neuron, contact type, outcome, dimension).
EXAMPLES = (
    ("ST14-01", "stroke", "mean_core_firing", "velocity"),
    ("ST18-01", "stroke", "mean_core_firing", "velocity"),
    ("ST16-03", "stroke", "mean_core_firing", "velocity"),
)
EXPECTED_EXAMPLE_STRENGTHS = ("75.0%", "10.1%", "0.0%")

_LEFT_PT = 30.0
_PANEL_WIDTH_PT = 122.0
_PANEL_GAP_PT = 28.0
_CURVE_COLOR = CATEGORICAL_COLORS[3]
_TOUCH_COLOR = NEUTRAL_LIGHT
_WRAP_CHARACTERS = 31
_LINE_PT = 8.4
_FOOT_FONT_PT = 6.0


def _example_views(tables: GalleryTables) -> list[CurveSetView]:
    views = [tables.view(*example) for example in EXAMPLES]
    printed = tuple(tables.strength_text(view.summary) for view in views)
    if printed != EXPECTED_EXAMPLE_STRENGTHS:
        raise ValueError(f"Examples print {printed}, expected {EXPECTED_EXAMPLE_STRENGTHS}")
    return views


def _column_left(index: int) -> float:
    return _LEFT_PT + index * (_PANEL_WIDTH_PT + _PANEL_GAP_PT)


def _panel_row(figure: Figure, bottom_pt: float, height_pt: float, width_pt: float = _PANEL_WIDTH_PT):
    return [axes_at_points(figure, _column_left(index), bottom_pt, width_pt, height_pt) for index in range(3)]


def _x_limits(view: CurveSetView) -> tuple[float, float]:
    span = view.x.max() - view.x.min()
    return max(0.0, view.x.min() - 0.03 * span), view.x.max() + 0.03 * span


def _y_limits(view: CurveSetView) -> tuple[float, float]:
    return 0.0, 1.05 * view.y.max()


def _set_measured_axes(ax, tables: GalleryTables, view: CurveSetView, show_x_label: bool = True) -> None:
    row = view.summary
    ax.set_xlim(*_x_limits(view))
    ax.set_ylim(*_y_limits(view))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if show_x_label:
        ax.set_xlabel(tables.dimension_axis_label(row["dimension"]), labelpad=1.5)
    ax.set_ylabel(f"{tables.outcome_label(row['outcome'])} (Hz)", labelpad=1.5)


def _draw_touches(ax, view: CurveSetView, color: str = _TOUCH_COLOR, size: float = 3.0) -> None:
    ax.scatter(view.x, view.y, s=size, c=color, linewidths=0, zorder=2)


def _draw_curve(ax, view: CurveSetView, color: str = _CURVE_COLOR, width: float = 1.5, style: str = "-") -> None:
    """Draw the named curve: full weight inside the range the words describe, thin beyond it."""
    row = view.summary
    full = np.linspace(view.x.min(), view.x.max(), 400)
    inside = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], 300)
    ax.plot(full, curve_values(view.named_fit, full), color=color, linewidth=0.6, linestyle=style, zorder=3)
    ax.plot(inside, curve_values(view.named_fit, inside), color=color, linewidth=width, linestyle=style, zorder=4)


def _shade_gap(ax, view: CurveSetView) -> None:
    row = view.summary
    if row["gap_status"] == "gap_found":
        ax.axvspan(row["gap_lower_x"], row["gap_upper_x"], facecolor=HIGHLIGHT_PALE, edgecolor="none", zorder=0)


def _above(ax, text: str, offset_pt: float, x_fraction: float = 0.0, **kwargs) -> None:
    ax.annotate(
        text,
        xy=(x_fraction, 1.0),
        xycoords="axes fraction",
        xytext=(0, offset_pt),
        textcoords="offset points",
        ha=kwargs.pop("ha", "left"),
        va="bottom",
        **kwargs,
    )


def _below(ax, text: str, offset_pt: float, font_pt: float = _FOOT_FONT_PT, **kwargs) -> None:
    ax.annotate(
        text,
        xy=(0.0, 0.0),
        xycoords="axes fraction",
        xytext=(0, -offset_pt),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=font_pt,
        **kwargs,
    )


def _phrase_lines(tables: GalleryTables, view: CurveSetView) -> list[str]:
    return textwrap.wrap(tables.phrase(view.summary), _WRAP_CHARACTERS)


def _name_of(view: CurveSetView) -> str:
    return f"{view.summary['neuron_id']} × {view.summary['contact_type']}"


def _header_words(ax, tables: GalleryTables, view: CurveSetView, base_offset_pt: float) -> None:
    """Write the name and the words above the panel, from ``base_offset_pt`` upward."""
    lines = _phrase_lines(tables, view)
    for index, line in enumerate(reversed(lines)):
        _above(ax, line, base_offset_pt + index * _LINE_PT)
    # Names align across panels, whether the words take one line or two.
    _above(ax, _name_of(view), base_offset_pt + 2 * _LINE_PT, fontweight="bold")


def _strength_line(ax, tables: GalleryTables, view: CurveSetView, offset_pt: float) -> None:
    strength = tables.strength_text(view.summary)
    _above(ax, f"predicts {strength} on unseen touches", offset_pt)


def _footer(ax, tables: GalleryTables, view: CurveSetView, offset_pt: float = 20.0, font_pt: float = _FOOT_FONT_PT) -> None:
    _below(ax, f"n = {int(view.summary['n_touches'])} touches", offset_pt, font_pt)
    _below(ax, tables.gap_text(view.summary), offset_pt + 7.5, font_pt)


def _gap_with_denominator(tables: GalleryTables, view: CurveSetView) -> str:
    """Return the gap in words, which carries n when a gap exists, otherwise n and no gap."""
    if view.summary["gap_status"] == "gap_found":
        return tables.gap_text(view.summary)
    return f"n = {int(view.summary['n_touches'])}; {tables.gap_text(view.summary)}"


def _coverage_bins(tables: GalleryTables, view: CurveSetView) -> tuple[np.ndarray, np.ndarray]:
    """Return the coverage bins as the run defined them, raising if the table's gap disagrees."""
    settings = tables.config.fit_settings.coverage
    lower, upper = np.percentile(view.x, (settings.lower_percentile, settings.upper_percentile))
    counts, edges = np.histogram(view.x, bins=settings.n_bins, range=(lower, upper))
    row = view.summary
    if row["gap_status"] == "gap_found" and not (
        np.any(np.isclose(edges, row["gap_lower_x"])) and np.any(np.isclose(edges, row["gap_upper_x"]))
    ):
        raise ValueError(f"Table gap {row['gap_lower_x']}–{row['gap_upper_x']} is not on the bin edges {edges}")
    return counts, edges


def _legend_at_bottom(figure: Figure, handles: list, y_pt: float, **kwargs) -> None:
    """Add a legend whose lower left sits at the panels' left edge, ``y_pt`` above the canvas bottom."""
    width, height = figure.get_size_inches() * 72.0
    options = dict(handlelength=2.2, handleheight=0.9, columnspacing=1.2, borderaxespad=0, borderpad=0, ncol=len(handles))
    options.update(kwargs)
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(_LEFT_PT / width, y_pt / height), **options)


def draw_annotated_scatter(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 44.0, 130.0), views):
        _shade_gap(ax, view)
        _draw_touches(ax, view)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _above(ax, tables.strength_text(view.summary), 10.0, fontsize=13, fontweight="bold")
        _above(ax, "predicts, on unseen touches", 2.0, fontsize=_FOOT_FONT_PT)
        _header_words(ax, tables, view, 26.0)
        _footer(ax, tables, view)


def draw_strength_meter(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    panels = _panel_row(figure, 44.0, 118.0)
    edges = 100.0 * np.array(tables.config.bands.edges)
    for ax, view in zip(panels, views):
        _shade_gap(ax, view)
        _draw_touches(ax, view)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        box = ax.get_position()
        figure_width, figure_height = figure.get_size_inches() * 72.0
        meter = axes_at_points(figure, box.x0 * figure_width, box.y1 * figure_height + 10.0, _PANEL_WIDTH_PT, 8.0)
        strength = tables.strength_percent(view.summary)
        level = tables.level_of(view.summary)
        meter.barh(0, 100, height=1, color="#FFFFFF", edgecolor=NEUTRAL_INK, linewidth=0.5)
        meter.barh(0, strength, height=1, color=tables.level_fill(level) if strength > 0 else "#FFFFFF",
                   hatch=tables.level_hatch(level), edgecolor=tables.level_edge(level), linewidth=0.0)
        meter.set_xlim(0, 100)
        meter.set_ylim(-0.5, 0.5)
        meter.set_yticks([])
        meter.set_xticks(edges)
        meter.set_xticklabels([f"{edge:.0f}" for edge in edges], fontsize=5.5)
        meter.tick_params(axis="x", length=1.5, pad=0.5)
        meter.spines["left"].set_visible(False)
        meter.spines["bottom"].set_visible(False)
        _above(meter, f"predicts {tables.strength_text(view.summary)} on unseen touches", 1.0, fontweight="bold")
        _header_words(meter, tables, view, 10.0)


def draw_waffle(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 104.0, 104.0), views):
        _shade_gap(ax, view)
        _draw_touches(ax, view)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        _header_words(ax, tables, view, 2.0)
    for index, view in enumerate(views):
        side = 58.0
        waffle = axes_at_points(figure, _column_left(index), 8.0, side, side)
        filled = int(round(tables.strength_percent(view.summary)))
        level = tables.level_of(view.summary)
        for square in range(100):
            row, column = divmod(square, 10)
            is_filled = square < filled
            waffle.add_patch(
                Rectangle(
                    (column + 0.08, row + 0.08), 0.84, 0.84,
                    facecolor=tables.level_fill(level) if is_filled else NEUTRAL_PALE,
                    edgecolor="none",
                )
            )
        waffle.set_xlim(0, 10)
        waffle.set_ylim(0, 10)
        waffle.set_axis_off()
        text_at_points(figure, _column_left(index) + side + 5.0, 37.0, tables.strength_text(view.summary),
                       fontsize=11, fontweight="bold", va="bottom")
        text_at_points(figure, _column_left(index) + side + 5.0, 35.0, "predicts, on\nunseen touches",
                       fontsize=_FOOT_FONT_PT, va="top")


def _curve_style_of(tables: GalleryTables, level: str) -> dict:
    labels = tables.config.bands.labels
    styles = {
        "flat": dict(color=NEUTRAL_MID, width=0.7, style=(0, (1, 1.5))),
        labels[0]: dict(color=NEUTRAL_MID, width=0.7, style=(0, (3, 2))),
        labels[1]: dict(color=tables.level_fill(labels[1]), width=1.1, style="-"),
        labels[2]: dict(color=tables.level_fill(labels[2]), width=1.7, style="-"),
        labels[3]: dict(color=tables.level_fill(labels[3]), width=2.4, style="-"),
    }
    return styles[level]


def draw_curve_weight(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 72.0, 124.0), views):
        _shade_gap(ax, view)
        _draw_touches(ax, view, color=NEUTRAL_LIGHT)
        _draw_curve(ax, view, **_curve_style_of(tables, tables.level_of(view.summary)))
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        _strength_line(ax, tables, view, 2.0)
        _header_words(ax, tables, view, 11.0)
    handles = []
    for level in tables.levels:
        style = _curve_style_of(tables, level)
        handles.append(Line2D([], [], color=style["color"], linewidth=style["width"], linestyle=style["style"], label=level))
    _legend_at_bottom(figure, handles, 2.0, handlelength=3.0, title="curve weight: how much it predicts on unseen touches", alignment="left")


_DENSITY_LOWER_BOUNDS = (1, 2, 3, 5, 9)
_DENSITY_GREYS = ("#FFFFFF", "#D4D4D4", "#ABABAB", "#858585", "#5E5E5E", "#333333")
_DENSITY_LABELS = ("1", "2", "3–4", "5–8", "9 or more")


def draw_density_squares(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 74.0, 122.0), views):
        x_limits, y_limits = _x_limits(view), _y_limits(view)
        counts, x_edges, y_edges = np.histogram2d(view.x, view.y, bins=(24, 18), range=(x_limits, y_limits))
        color_index = np.digitize(counts, _DENSITY_LOWER_BOUNDS, right=False)
        for (i, j), value in np.ndenumerate(color_index):
            if counts[i, j] > 0:
                ax.add_patch(Rectangle((x_edges[i], y_edges[j]), x_edges[i + 1] - x_edges[i], y_edges[j + 1] - y_edges[j],
                                       facecolor=_DENSITY_GREYS[value], edgecolor="none", zorder=1))
        _draw_curve(ax, view)
        if view.summary["gap_status"] == "gap_found":
            for edge in (view.summary["gap_lower_x"], view.summary["gap_upper_x"]):
                ax.axvline(edge, color=CATEGORICAL_COLORS[0], linewidth=0.7, linestyle=(0, (2, 1.5)), zorder=2)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        _strength_line(ax, tables, view, 2.0)
        _header_words(ax, tables, view, 11.0)
    handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none", label=label)
               for color, label in zip(_DENSITY_GREYS[1:], _DENSITY_LABELS)]
    _legend_at_bottom(figure, handles, 3.0, title="touches per square", alignment="left", handlelength=1.4)


def draw_coverage_bars(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    sparse_share = tables.config.fit_settings.coverage.sparse_share
    tops = _panel_row(figure, 86.0, 110.0)
    bottoms = _panel_row(figure, 26.0, 44.0)
    for top, bottom, view in zip(tops, bottoms, views):
        _shade_gap(top, view)
        _draw_touches(top, view)
        _draw_curve(top, view)
        _set_measured_axes(top, tables, view, show_x_label=False)
        top.tick_params(axis="x", labelbottom=False)
        _strength_line(top, tables, view, 2.0)
        _header_words(top, tables, view, 11.0)

        counts, edges = _coverage_bins(tables, view)
        n = int(view.summary["n_touches"])
        shares = 100.0 * counts / n
        is_sparse = counts < sparse_share * n
        colors = [CATEGORICAL_COLORS[0] if sparse else NEUTRAL_LIGHT for sparse in is_sparse]
        bottom.bar(edges[:-1], shares, width=np.diff(edges), align="edge", color=colors, edgecolor="#FFFFFF", linewidth=0.3)
        bottom.axhline(100.0 * sparse_share, color=NEUTRAL_INK, linewidth=0.5, linestyle=(0, (2, 1.5)))
        bottom.set_xlim(top.get_xlim())
        bottom.yaxis.set_major_locator(MaxNLocator(3))
        bottom.xaxis.set_major_locator(MaxNLocator(4))
        bottom.set_xlabel(tables.dimension_axis_label(view.summary["dimension"]), labelpad=1.5)
        bottom.set_ylabel("touches (%)", labelpad=1.5)
        _above(bottom, tables.gap_text(view.summary), 1.0, fontsize=_FOOT_FONT_PT)


def draw_residuals(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    tops = _panel_row(figure, 104.0, 100.0)
    bottoms = _panel_row(figure, 44.0, 54.0)
    for top, bottom, view in zip(tops, bottoms, views):
        _shade_gap(top, view)
        _draw_touches(top, view)
        _draw_curve(top, view)
        _set_measured_axes(top, tables, view, show_x_label=False)
        top.tick_params(axis="x", labelbottom=False)
        _strength_line(top, tables, view, 2.0)
        _header_words(top, tables, view, 11.0)

        _shade_gap(bottom, view)
        residuals = view.y - curve_values(view.named_fit, view.x)
        bottom.axhline(0.0, color=_CURVE_COLOR, linewidth=0.9, zorder=3)
        bottom.scatter(view.x, residuals, s=3.0, c=_TOUCH_COLOR, linewidths=0, zorder=2)
        limit = 1.05 * np.abs(residuals).max()
        bottom.set_ylim(-limit, limit)
        bottom.set_xlim(top.get_xlim())
        bottom.xaxis.set_major_locator(MaxNLocator(4))
        bottom.yaxis.set_major_locator(MaxNLocator(3))
        bottom.set_xlabel(tables.dimension_axis_label(view.summary["dimension"]), labelpad=1.5)
        bottom.set_ylabel("minus curve (Hz)", labelpad=1.5, fontsize=6.0)
        _footer(bottom, tables, view)


def draw_measured_vs_curve(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    tops = _panel_row(figure, 148.0, 96.0)
    bottoms = _panel_row(figure, 26.0, 96.0)
    for top, bottom, view in zip(tops, bottoms, views):
        _shade_gap(top, view)
        _draw_touches(top, view)
        _draw_curve(top, view)
        _set_measured_axes(top, tables, view)
        _strength_line(top, tables, view, 2.0)
        _header_words(top, tables, view, 11.0)
        _below(top, _gap_with_denominator(tables, view), 19.0)

        predicted = curve_values(view.named_fit, view.x)
        top_limit = 1.05 * view.y.max()
        bottom.plot([0, top_limit], [0, top_limit], color=NEUTRAL_INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        bottom.scatter(predicted, view.y, s=3.0, c=CATEGORICAL_COLORS[2], linewidths=0, zorder=2)
        bottom.set_xlim(0, top_limit)
        bottom.set_ylim(0, top_limit)
        bottom.xaxis.set_major_locator(MaxNLocator(4))
        bottom.yaxis.set_major_locator(MaxNLocator(4))
        bottom.set_xlabel("curve's value at the touch (Hz)", labelpad=1.5)
        bottom.set_ylabel("measured firing (Hz)", labelpad=1.5)


def draw_sticks_to_curve(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 66.0, 130.0), views):
        _shade_gap(ax, view)
        predicted = curve_values(view.named_fit, view.x)
        segments = np.stack((np.column_stack((view.x, predicted)), np.column_stack((view.x, view.y))), axis=1)
        ax.add_collection(LineCollection(segments, colors=NEUTRAL_LIGHT, linewidths=0.3, zorder=1))
        _draw_touches(ax, view, color=NEUTRAL_MID, size=2.0)
        ax.axhline(view.y.mean(), color=NEUTRAL_INK, linewidth=0.7, linestyle=(0, (3, 2)), zorder=3)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        _strength_line(ax, tables, view, 2.0)
        _header_words(ax, tables, view, 11.0)
    _legend_at_bottom(
        figure,
        [
            Line2D([], [], color=_CURVE_COLOR, linewidth=1.5, label="named curve"),
            Line2D([], [], color=NEUTRAL_INK, linewidth=0.7, linestyle=(0, (3, 2)), label="average of the touches"),
            Line2D([], [], color=NEUTRAL_LIGHT, linewidth=0.8, label="distance from touch to curve"),
        ],
        3.0,
    )


def draw_supported_curve(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    panels = _panel_row(figure, 56.0, 124.0)
    for ax, view in zip(panels, views):
        row = view.summary
        _draw_touches(ax, view)
        grid = np.linspace(view.x.min(), view.x.max(), 500)
        values = curve_values(view.named_fit, grid)
        in_range = (grid >= row["x_percentile_lower"]) & (grid <= row["x_percentile_upper"])
        in_gap = np.zeros(grid.shape, dtype=bool)
        if row["gap_status"] == "gap_found":
            in_gap = (grid >= row["gap_lower_x"]) & (grid <= row["gap_upper_x"])
        ax.plot(grid, np.where(in_range & ~in_gap, values, np.nan), color=_CURVE_COLOR, linewidth=1.6, zorder=4)
        ax.plot(grid, np.where(in_gap | ~in_range, values, np.nan), color=_CURVE_COLOR, linewidth=0.8,
                linestyle=(0, (1, 1.5)), zorder=4)
        _set_measured_axes(ax, tables, view, show_x_label=False)
        ax.tick_params(axis="x", labelbottom=False)
        _strength_line(ax, tables, view, 2.0)
        _header_words(ax, tables, view, 11.0)

        box = ax.get_position()
        width, height = figure.get_size_inches() * 72.0
        rug = axes_at_points(figure, box.x0 * width, box.y0 * height - 10.0, _PANEL_WIDTH_PT, 8.0)
        rug.vlines(view.x, 0, 1, color=NEUTRAL_INK, linewidth=0.25)
        rug.set_xlim(ax.get_xlim())
        rug.set_ylim(0, 1)
        rug.set_yticks([])
        rug.xaxis.set_major_locator(MaxNLocator(4))
        rug.spines["left"].set_visible(False)
        rug.set_xlabel(tables.dimension_axis_label(row["dimension"]), labelpad=1.5)
        _footer(rug, tables, view)
    _legend_at_bottom(
        figure,
        [
            Line2D([], [], color=_CURVE_COLOR, linewidth=1.6, label="curve with touches behind it"),
            Line2D([], [], color=_CURVE_COLOR, linewidth=0.8, linestyle=(0, (1, 1.5)),
                   label="curve across a sparse stretch, or outside the 5th to 95th percentile"),
        ],
        2.0,
    )


_STRIP_LEFT_LIMIT = -20.0


def draw_six_shapes(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    tops = _panel_row(figure, 126.0, 104.0)
    strip_inset_pt = 16.0
    for index, (top, view) in enumerate(zip(tops, views)):
        bottom = axes_at_points(figure, _column_left(index) + strip_inset_pt, 36.0, _PANEL_WIDTH_PT - strip_inset_pt, 62.0)
        _shade_gap(top, view)
        _draw_touches(top, view)
        grid = np.linspace(view.x.min(), view.x.max(), 400)
        fits = view.all_fits.set_index("shape", drop=False)
        for shape in tables.shapes:
            fit = fits.loc[shape]
            if fit["status"] != "converged" or fit["is_named_shape"]:
                continue
            color, width, style = (
                (NEUTRAL_INK, 0.8, (0, (3, 1.5))) if fit["is_tied_shape"] else (NEUTRAL_MID, 0.5, "-")
            )
            top.plot(grid, curve_values(fit, grid), color=color, linewidth=width, linestyle=style, zorder=3)
        _draw_curve(top, view)
        _set_measured_axes(top, tables, view)
        _strength_line(top, tables, view, 2.0)
        _header_words(top, tables, view, 11.0)

        for position, shape in enumerate(reversed(tables.shapes)):
            fit = fits.loc[shape]
            if fit["status"] != "converged":
                bottom.text(_STRIP_LEFT_LIMIT, position, "did not converge", fontsize=5.5, va="center")
                continue
            value = 100.0 * fit["held_out_r2_mean"]
            bottom.hlines(position, _STRIP_LEFT_LIMIT, 100, color=NEUTRAL_PALE, linewidth=0.5, zorder=0)
            color = _CURVE_COLOR if fit["is_named_shape"] else (NEUTRAL_INK if fit["is_tied_shape"] else NEUTRAL_MID)
            if value < _STRIP_LEFT_LIMIT:
                bottom.plot(_STRIP_LEFT_LIMIT + 2.0, position, marker="<", markersize=3, color=color, zorder=2)
                bottom.text(_STRIP_LEFT_LIMIT + 6.0, position, f"{value:.0f}%", fontsize=5.5, va="center")
            else:
                bottom.plot(value, position, marker="o", markersize=3, color=color, zorder=2)
        bottom.set_xlim(_STRIP_LEFT_LIMIT, 100)
        bottom.set_xticks([0, 25, 50, 75])
        bottom.set_ylim(-0.6, len(tables.shapes) - 0.4)
        bottom.set_yticks(range(len(tables.shapes)))
        bottom.set_yticklabels(list(reversed(tables.shapes)), fontsize=5.5)
        bottom.tick_params(axis="y", length=0)
        bottom.axvline(0, color=NEUTRAL_MID, linewidth=0.4, zorder=0)
        bottom.set_xlabel("predicts, on unseen touches (%)", labelpad=1.5)
        _below(top, _gap_with_denominator(tables, view), 19.0)
    _legend_at_bottom(
        figure,
        [
            Line2D([], [], color=_CURVE_COLOR, linewidth=1.5, label="named shape"),
            Line2D([], [], color=NEUTRAL_INK, linewidth=0.8, linestyle=(0, (3, 1.5)), label="tied with the highest score"),
            Line2D([], [], color=NEUTRAL_MID, linewidth=0.5, label="not tied"),
        ],
        2.0,
    )


def draw_report_rows(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    height_pt = 88.0
    row_step_pt = 110.0
    for index, view in enumerate(views):
        bottom_pt = 24.0 + (2 - index) * row_step_pt
        ax = axes_at_points(figure, _LEFT_PT, bottom_pt, 170.0, height_pt)
        _shade_gap(ax, view)
        _draw_touches(ax, view)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)

        row = view.summary
        left = 222.0
        top = bottom_pt + height_pt
        text_at_points(figure, left, top, _name_of(view), fontweight="bold", va="top")
        for line_index, line in enumerate(textwrap.wrap(tables.phrase(row), 60)):
            text_at_points(figure, left, top - 9.0 - line_index * _LINE_PT, line, va="top")
        meter = axes_at_points(figure, left, top - 40.0, 160.0, 9.0)
        strength = tables.strength_percent(row)
        level = tables.level_of(row)
        meter.barh(0, 100, height=1, color="#FFFFFF", edgecolor=NEUTRAL_INK, linewidth=0.5)
        meter.barh(0, strength, height=1, color=tables.level_fill(level), hatch=tables.level_hatch(level), linewidth=0)
        meter.set_xlim(0, 100)
        meter.set_ylim(-0.5, 0.5)
        meter.set_axis_off()
        text_at_points(figure, left + 165.0, top - 40.0, tables.strength_text(row), fontsize=10, fontweight="bold", va="bottom")
        text_at_points(figure, left, top - 43.0, "predicts, on unseen touches", fontsize=_FOOT_FONT_PT, va="top")
        unit = tables.dimension_unit(row["dimension"])
        lines = [
            f"n = {int(row['n_touches'])} touches",
            f"range {tables.x_text(row['dimension'], row['x_percentile_lower'])}–"
            f"{tables.x_text(row['dimension'], row['x_percentile_upper'])} {unit}, 5th to 95th percentile",
            tables.gap_text(row),
        ]
        for line_index, line in enumerate(lines):
            text_at_points(figure, left, top - 54.0 - line_index * 8.0, line, fontsize=_FOOT_FONT_PT + 0.5, va="top")


_MINIMUM_TOUCHES_FOR_BOX = 5


def draw_boxes_per_bin(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    for ax, view in zip(_panel_row(figure, 44.0, 130.0), views):
        _shade_gap(ax, view)
        _draw_touches(ax, view, color=NEUTRAL_LIGHT, size=2.0)
        _, edges = _coverage_bins(tables, view)
        for lower, upper in zip(edges[:-1], edges[1:]):
            inside = view.y[(view.x >= lower) & (view.x < upper)]
            centre = (lower + upper) / 2
            box_width = 0.7 * (upper - lower)
            if inside.size < _MINIMUM_TOUCHES_FOR_BOX:
                continue
            q10, q25, q50, q75, q90 = np.percentile(inside, (10, 25, 50, 75, 90))
            ax.vlines(centre, q10, q90, color=NEUTRAL_INK, linewidth=0.6, zorder=3)
            ax.add_patch(Rectangle((centre - box_width / 2, q25), box_width, q75 - q25, facecolor="#FFFFFF",
                                   edgecolor=NEUTRAL_INK, linewidth=0.5, zorder=4))
            ax.hlines(q50, centre - box_width / 2, centre + box_width / 2, color=NEUTRAL_INK, linewidth=0.8, zorder=5)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)
        _strength_line(ax, tables, view, 2.0)
        _header_words(ax, tables, view, 11.0)


def draw_three_dimensions(figure: Figure, tables: GalleryTables) -> None:
    height_pt = 78.0
    row_step_pt = 134.0
    panel_width_pt = 116.0
    column_step_pt = 148.0
    for row_index, example in enumerate(EXAMPLES):
        neuron, contact_type, outcome, _ = example
        for column, dimension in enumerate(tables.dimensions):
            view = tables.view(neuron, contact_type, outcome, dimension)
            row = view.summary
            level = tables.level_of(row)
            ax = axes_at_points(figure, _LEFT_PT + column * column_step_pt, 36.0 + (2 - row_index) * row_step_pt, panel_width_pt, height_pt)
            _shade_gap(ax, view)
            _draw_touches(ax, view, size=2.0)
            _draw_curve(ax, view, **_curve_style_of(tables, level))
            _set_measured_axes(ax, tables, view)
            if column > 0:
                ax.set_ylabel("")
            _above(ax, f"{tables.strength_text(row)}, {row['words']}", 2.0, fontweight="bold", fontsize=6.3)
            if column == 0:
                _above(ax, f"{neuron} × {contact_type}", 11.0, fontweight="bold")
            _footer(ax, tables, view, offset_pt=19.0, font_pt=5.2)


def draw_marginal_histograms(figure: Figure, tables: GalleryTables) -> None:
    views = _example_views(tables)
    main_width = 96.0
    main_height = 110.0
    side = 20.0
    for index, view in enumerate(views):
        left = _column_left(index)
        ax = axes_at_points(figure, left, 44.0, main_width, main_height)
        _shade_gap(ax, view)
        _draw_touches(ax, view)
        _draw_curve(ax, view)
        _set_measured_axes(ax, tables, view)
        _footer(ax, tables, view)

        top = axes_at_points(figure, left, 44.0 + main_height + 2.0, main_width, side)
        top.hist(view.x, bins=24, range=ax.get_xlim(), color=NEUTRAL_MID)
        top.set_xlim(ax.get_xlim())
        top.set_axis_off()

        right = axes_at_points(figure, left + main_width + 2.0, 44.0, side, main_height)
        right.hist(view.y, bins=24, range=ax.get_ylim(), orientation="horizontal", color=NEUTRAL_MID)
        right.set_ylim(ax.get_ylim())
        right.set_axis_off()
        row = view.summary
        grid = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], 200)
        values = curve_values(view.named_fit, grid)
        low, high = values.min(), values.max()
        marker_x = right.get_xlim()[1]
        if high > low:
            right.vlines(marker_x, low, high, color=_CURVE_COLOR, linewidth=2.0, clip_on=False, zorder=4)
        else:
            right.plot(marker_x, low, marker="D", markersize=2.5, color=_CURVE_COLOR, clip_on=False, zorder=4)

        _above(top, f"predicts {tables.strength_text(row)} on unseen touches", 2.0)
        _header_words(top, tables, view, 11.0)


PROTOTYPES: tuple[Prototype, ...] = (
    Prototype(
        "P01", "annotated_scatter", 228.0,
        "Touches, named curve and words, with strength as the largest text. Thick curve: 5th to 95th percentile of the dimension. Pale band: sparse stretch of touches.",
        "Scatter of touches, curve, big printed number", "All five items in the simplest form", "Curve looks equally bold at 75.0% and 10.1%; only the number guards",
        "Weak curves read only through the number", "Touches and curve survive; pale band fades", "Standard scatter with fit", draw_annotated_scatter),
    Prototype(
        "P02", "strength_meter", 222.0,
        "Same panels, with a 0 to 100% meter above each. Meter ticks are the band edges 10, 25 and 50%.",
        "Scatter plus a filled horizontal meter", "Strength visible at the same scale across panels", "A little height",
        "10.1% is a short bar and 0.0% an empty one, plainly different from 75.0%", "Meter fill keeps its length; band colour is not needed", "Progress meter, common in dashboards; none checked for science", draw_strength_meter),
    Prototype(
        "P03", "waffle_of_100", 240.0,
        "Same panels, with 100 squares under each: one filled square is 1% predicted on unseen touches, rounded to a whole square.",
        "Scatter plus a 10 by 10 waffle", "Strength as a count of squares, easy to explain aloud", "Takes the most height; rounds to whole percent",
        "10 of 100 squares looks small; 0 of 100 is empty", "Good: filled against empty", "Waffle charts for shares; none checked for science", draw_waffle),
    Prototype(
        "P04", "curve_weight_by_band", 240.0,
        "The curve's weight, colour and dashing follow its strength band, so a weak curve looks weak before any number is read.",
        "Curve line style encodes the band", "Weak fits cannot look bold; compact", "Band only, the exact number moves to small text",
        "Under 10% is a thin dashed grey line and flat a dotted one", "Weight and dash survive", "Line weight for certainty; from memory, unchecked", draw_curve_weight),
    Prototype(
        "P05", "density_squares", 240.0,
        "Touches as counts per small square (grey), named curve on top. Dashed verticals: limits of the sparse stretch.",
        "Two-dimensional count map plus curve", "Dense clouds such as ST18-01's 1065 touches stop being one grey blob", "Single touches are harder to pick out at small n",
        "ST16-03's 51 touches stay readable as single squares", "Good: already grey", "Binned scatter for large n; standard", draw_density_squares),
    Prototype(
        "P06", "coverage_bars", 240.0,
        "Bars below each panel: share of touches in the 10 coverage bins between the 1st and 99th percentile. Orange: under the 2% limit (dashed), so counted as sparse.",
        "Scatter plus the coverage histogram", "Shows exactly how the coverage gap is defined", "Less height for the scatter",
        "Sparse bins are coloured bars rather than an empty look", "Orange against grey survives weakly; dashed limit helps", "Marginal histogram; standard", draw_coverage_bars),
    Prototype(
        "P07", "residuals_below", 246.0,
        "Lower panels: each touch's distance from the named curve. A strong curve leaves a narrow band compared with the panel above.",
        "Scatter plus residual panel", "Shows what the curve leaves unexplained, against x", "Measures distance in Hz, so compare with the panel above",
        "Flat curve's residuals repeat the touches, which is correct", "Good", "Residual plot; standard", draw_residuals),
    Prototype(
        "P08", "measured_against_curve", 288.0,
        "Lower panels: measured firing against the curve's value at each touch, on all touches. Dashed line: perfect agreement. The printed strength comes from unseen touches.",
        "Scatter plus predicted against measured", "Prediction quality as distance from a diagonal; flat becomes one vertical column", "Twice the panels",
        "A flat curve becomes a single column, plainly no prediction", "Good", "Observed against predicted; standard", draw_measured_vs_curve),
    Prototype(
        "P09", "sticks_to_curve", 240.0,
        "A vertical stick joins each touch to the named curve. Dashed line: the average of the touches, the guess that scores 0%.",
        "Scatter with drop lines and reference line", "Shows what the strength compares: curve against guessing the average", "Dense at 1065 touches",
        "Sticks merge at high n; flat curve lies on the average", "Fair: dashed line against solid", "Drop lines in regression teaching; from memory, unchecked", draw_sticks_to_curve),
    Prototype(
        "P10", "curve_dotted_where_unsupported", 228.0,
        "The curve is solid only where touches sit behind it, and dotted across a sparse stretch or outside the 5th to 95th percentile. Strip below: one tick per touch.",
        "Curve line style encodes coverage, with a rug", "Coverage gap read on the curve itself, no shading", "Strength is small text",
        "Gap is visible as dotted line and empty rug", "Very good: no colour needed", "Dashing for extrapolation; from memory, unchecked", draw_supported_curve),
    Prototype(
        "P11", "all_six_shapes", 276.0,
        "All six shapes on the touches, with each one's strength in the strip below. Left-pointing triangle: a strength below -20%, printed beside it. Strength can be negative: worse than guessing the average.",
        "Scatter, six curves, dot strip per shape", "Shows why a shape was named and which were tied", "The busiest panel; extreme shapes leave the axes",
        "Non-named curves stay thin", "Fair: three line kinds", "None known", draw_six_shapes),
    Prototype(
        "P12", "report_rows", 342.0,
        "One row per curve set, the panel beside its words, meter and numbers. Meter runs from 0 to 100%.",
        "Row layout, scatter beside a text block", "All facts readable as a table; words never squeezed", "The tallest",
        "Printed numbers are easy to read", "Good", "Forest-table layout; from memory, unchecked", draw_report_rows),
    Prototype(
        "P13", "boxes_per_bin", 228.0,
        "Boxes per coverage bin with at least 5 touches: middle half, median, 10th to 90th percentile. Pale points: all touches.",
        "Binned box plot under the curve", "Shows spread at each point of the range; a bin without a box has too few touches to summarise", "Boxes draw the eye away from single touches",
        "Sparse bins have no box, which itself shows the gap", "Good", "Box plots over bins; standard", draw_boxes_per_bin),
    Prototype(
        "P14", "three_dimensions_grid", 408.0,
        "Same three neuron × contact types against velocity, depth and area, each its own panel. Curve weight follows its strength band. Depth and area are never merged.",
        "3 by 3 small multiples", "Shows a shape word at low strength (ST18-01 depth: falls steadily, 1.4%) beside a stronger curve", "Each panel smaller; n differs between dimensions",
        "Weak curves are thin and dashed", "Good", "Small multiples; standard", draw_three_dimensions),
    Prototype(
        "P15", "marginal_histograms", 228.0,
        "Histograms of touches along each axis. Orange-red bar on the right margin: how far the curve moves between the 5th and 95th percentile, against how far firing spreads.",
        "Scatter with marginals and a range bar", "Shows curve range against firing spread; a flat curve is a single point", "Histogram scales differ across panels",
        "Bar for a flat curve collapses to one point", "Fair: the bar becomes mid grey", "Marginal histogram; standard", draw_marginal_histograms),
)


def key_messages(tables: GalleryTables) -> list[str]:
    """Return the messages this gallery carries, each read from the tables, or raise."""
    views = _example_views(tables)
    messages = []
    for view, role in zip(views, ("Strong fit", "Weak fit", "Flat")):
        row = view.summary
        messages.append(
            f"{role}: {_name_of(view)}: {tables.phrase(row)}; predicts {tables.strength_text(row)} on unseen "
            f"touches, n = {int(row['n_touches'])}; {tables.gap_text(row)}. "
            f"Shape named: {row['best_shape']}. Descriptive."
        )
    return messages


GALLERY = Gallery(
    result_key="A",
    folder_name="result_A",
    title="Result A: one neuron × contact type × outcome × dimension",
    claim_check=(
        "One curve set can be stated in plain words: what firing does along one measured dimension, how much "
        "that curve predicts on unseen touches, and where touches are missing. The three examples support this "
        "as description only; the words describe the curve, and the printed strength says how far to believe it."
    ),
    key_messages=key_messages,
    prototypes=PROTOTYPES,
    ranking=(
        RankedChoice("P02", "Keep. A bar from 0 to 100% sits above every panel, so 10.1% is a short bar and 0.0% an empty one before a word is read. Touches, curve, gap and words stay as in the plainest design, at little extra height."),
        RankedChoice("P04", "Keep. The curve itself looks weak when it is weak: thick and dark at 75.0%, thin and pale at 10.1%, dotted when flat. A glance at the line alone cannot mislead."),
        RankedChoice("P10", "Keep. The curve is dotted across the 68 to 104 mm/s stretch, so the reader sees it has almost no touches behind it, and the strip of ticks shows each touch. It reads without colour. Its strength is small text, so it would want the bar of P02."),
        RankedChoice("P14", "The only design showing a shape word under 10%, such as ST18-01 depth, falls steadily, 1.4%. Worth having as a second figure rather than instead of one of the above."),
        RankedChoice("P06", "Shows exactly how a coverage gap is counted. Good for Methods, more than the reader needs for one sentence."),
        RankedChoice("P11", "Answers why this shape was named. Busy, and these three examples have no tied shapes to show."),
        RankedChoice("P08", "A flat curve collapsing to one column is a striking picture of no prediction, but it doubles the panels."),
        RankedChoice("P01", "The plain baseline. The curve looks equally bold at 75.0% and 0.0%, so only the number guards it."),
        RankedChoice("P12", "Everything readable as text, and the tallest. Good if the figure must carry its sentences."),
        RankedChoice("P03", "Easy to explain aloud, but takes much height for one number."),
        RankedChoice("P07", "Honest about what is left unexplained, but needs comparing two panels."),
        RankedChoice("P13", "Shows spread along the range and the bins too thin to summarise. The boxes draw the eye away from the touches."),
        RankedChoice("P15", "Curve range against firing spread is a good idea, but harder to explain."),
        RankedChoice("P05", "Solves the dense cloud of ST18-01 but makes the sparse examples look broken."),
        RankedChoice("P09", "Shows what the score compares, but the sticks merge at 1065 touches."),
    ),
    cross_cutting_notes=(
        "The weak example at 10.1% falls in the 10-25% band, so only P14 shows a shape word under 10%.",
        "ST14-01 stroke: much of the 75.0% comes from the two clumps of touches on either side of the 68 to 104 mm/s stretch. Inside the 56 slower touches the same curve explains 34%, inside the 31 faster touches 27%, and two plain averages, one per clump, already explain 65%. Every design shows the stretch; none can say what happens inside it. Measured from the tables, in a scratch check.",
        "ST18-01 stroke: 158 touches above 100 mm/s sit under 10 Hz, median 6.3 Hz, apart from the main cloud. Seen in the drawing and counted, but not traced to a cause.",
        "Thick curve: 5th to 95th percentile, the range the words describe. Thin line beyond: the same curve outside that range.",
        "Width is 456 pt, taken from the figure procedure. No journal is chosen for this article, so it is provisional.",
    ),
)
