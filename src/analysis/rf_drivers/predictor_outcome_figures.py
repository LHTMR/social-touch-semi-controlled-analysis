"""Figures of the predictor x outcome layer. Drawn off-screen (Agg); no window is opened.

* :func:`outcome_figure`: one outcome of every neuron against the skin
  curvature under its RF, by neuron type, and tap against stroke within each
  neuron. Colour = neuron type, marker shape = recording site. A plain value is
  a filled marker; a lower bound a filled marker with an upward arrow (the true
  value is at or above it); a value that is indeterminate or undefined is a
  hollow marker on the rug along the bottom of the panel, where it has a
  position along the horizontal axis but no height.
* :func:`confounding_figure`: how many neurons share each pair of levels of
  type, site and participant, as heat tables with the units named in the cells.

Nothing is fitted or pooled in these figures.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from analysis.rf_drivers.descriptors import CensorKind  # noqa: E402
from analysis.rf_drivers.figures import UNIT_TYPE_COLOURS  # noqa: E402

SITE_MARKERS: tuple[str, ...] = ("o", "s", "D", "v", "P", "X", "*", "h")
_RUG_HEIGHT = 0.035          # axes fraction at which values without a height are drawn
_PLAIN, _RIGHT = CensorKind.NONE.value, CensorKind.RIGHT.value
_NO_HEIGHT = (CensorKind.INDETERMINATE.value, CensorKind.UNDEFINED.value)
_VALUE_COLUMNS = ("unit_name", "unit_type", "site", "value", "censor_kind")


def site_markers(sites: Sequence[str]) -> dict[str, str]:
    """One marker shape per site, in sorted order; raises when there are more sites than shapes."""
    sites = sorted(set(sites))
    if len(sites) > len(SITE_MARKERS):
        raise ValueError(f"{len(sites)} sites but only {len(SITE_MARKERS)} marker shapes.")
    return dict(zip(sites, SITE_MARKERS))


def _require(table: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{what} has no column(s) {missing}.")


def _draw_value(axis, x: float, value: float, kind: str, *, colour: str, marker: str, label: str) -> None:
    """One neuron's value with its censor mark (see the module docstring)."""
    if kind in _NO_HEIGHT:
        on_rug = blended_transform_factory(axis.transData, axis.transAxes)
        axis.plot([x], [_RUG_HEIGHT], transform=on_rug, marker=marker, ms=7, mfc="none", mec=colour, mew=1.2,
                  ls="none", clip_on=False)
        axis.annotate(label, (x, _RUG_HEIGHT), xycoords=on_rug, fontsize=5.5, xytext=(0, 6),
                      textcoords="offset points", ha="center", color="0.35")
        return
    if kind not in (_PLAIN, _RIGHT):
        raise ValueError(f"Unknown censoring kind {kind!r}.")
    if not np.isfinite(value):
        raise ValueError(f"{label}: a value of kind {kind!r} is not a finite number.")
    axis.plot([x], [value], marker=marker, ms=7, color=colour, mec="k", mew=0.4, ls="none")
    if kind == _RIGHT:
        axis.annotate("", xy=(x, value), xycoords="data", xytext=(0, 22), textcoords="offset points",
                      arrowprops=dict(arrowstyle="<-", color=colour, lw=1.3))
    axis.annotate(label, (x, value), fontsize=6, xytext=(5, -2), textcoords="offset points")


def _draw_table(axis, x: np.ndarray, table: pd.DataFrame, markers: Mapping[str, str]) -> None:
    for position, row in zip(x, table.itertuples()):
        _draw_value(axis, float(position), float(row.value), row.censor_kind,
                    colour=UNIT_TYPE_COLOURS[row.unit_type], marker=markers[row.site], label=str(row.unit_name))


def _pad_for_marks(axis) -> None:
    """Room below for the rug and above for the lower-bound arrows."""
    low, high = axis.get_ylim()
    span = high - low
    axis.set_ylim(low - 0.12 * span, high + 0.14 * span)
    axis.axhline(low - 0.06 * span, color="0.8", lw=0.6, ls=":")


def outcome_figure(values: pd.DataFrame, gesture_contrasts: pd.DataFrame, *, outcome_label: str, unit: str,
                   curvature_column: str, curvature_label: str, cell_words: str, gesture_words: tuple[str, str],
                   contrast_cell_words: str) -> Figure:
    """One outcome: against skin curvature, by neuron type, and tap against stroke within each neuron.

    *values*: one row per neuron of one cell (columns ``unit_name``,
    ``unit_type``, ``site``, ``value``, ``censor_kind`` and *curvature_column*
    in 1/mm, NaN where the neuron has no curvature value). *gesture_contrasts*:
    the rows of the within-neuron contrast table of this outcome for one
    gesture contrast (``value_a`` / ``censor_a`` = first gesture).
    """
    _require(values, [*_VALUE_COLUMNS, curvature_column], "The neuron value table")
    _require(gesture_contrasts, ["unit_name", "unit_type", "site", "value_a", "censor_a", "value_b", "censor_b",
                                 "difference_kind"], "The gesture contrast table")
    if values.empty:
        raise ValueError(f"No neuron has a described cell for {outcome_label!r} ({cell_words}).")
    if values["unit_name"].duplicated().any() or gesture_contrasts["unit_name"].duplicated().any():
        raise ValueError("A neuron appears twice in the tables of one figure.")
    unknown = sorted((set(values["unit_type"]) | set(gesture_contrasts["unit_type"])) - set(UNIT_TYPE_COLOURS))
    if unknown:
        raise ValueError(f"No colour for unit type(s) {unknown}.")
    markers = site_markers([*values["site"], *gesture_contrasts["site"]])
    y_label = f"{outcome_label} ({unit})" if unit != "-" else f"{outcome_label} (no unit)"
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # -- against curvature
    axis = axes[0]
    known = values[values[curvature_column].notna()]
    without = values[values[curvature_column].isna()]
    _draw_table(axis, 1e3 * known[curvature_column].to_numpy(dtype=float), known, markers)
    axis.set_xlabel(curvature_label + "\n(per metre; 1 per metre = 0.001 per mm)", fontsize=9)
    title = f"against skin curvature: {len(known)} of {len(values)} neurons have a curvature value"
    if len(without):
        title += "\nwithout one: " + ", ".join(without["unit_name"].astype(str))
    axis.set_title(title, fontsize=8)

    # -- by neuron type
    axis = axes[1]
    types = sorted(values["unit_type"].unique())
    positions = np.empty(len(values))
    for index, unit_type in enumerate(types):
        mine = np.flatnonzero((values["unit_type"] == unit_type).to_numpy())
        positions[mine] = index + (np.arange(len(mine)) - (len(mine) - 1) / 2.0) * 0.22
    _draw_table(axis, positions, values, markers)
    axis.set_xticks(range(len(types)))
    axis.set_xticklabels(types)
    axis.set_xlim(-0.6, len(types) - 0.4)
    axis.set_xlabel("neuron type")
    axis.set_title(f"by neuron type ({len(values)} neurons)", fontsize=8)

    # -- tap against stroke, within neuron
    axis = axes[2]
    both = gesture_contrasts[(gesture_contrasts["censor_a"] != "cell_not_described")
                             & (gesture_contrasts["censor_b"] != "cell_not_described")]
    offsets = (np.arange(len(both)) - (len(both) - 1) / 2.0) * 0.035 if len(both) else np.array([])
    n_lines = 0
    for offset, row in zip(offsets, both.itertuples()):
        colour, marker = UNIT_TYPE_COLOURS[row.unit_type], markers[row.site]
        has_height = row.censor_a in (_PLAIN, _RIGHT) and row.censor_b in (_PLAIN, _RIGHT)
        if has_height:
            bounded = _RIGHT in (row.censor_a, row.censor_b)
            axis.plot([offset, 1 + offset], [row.value_a, row.value_b], color=colour, lw=1.0,
                      ls="--" if bounded else "-", alpha=0.8)
            n_lines += 1
        _draw_value(axis, offset, float(row.value_a), row.censor_a, colour=colour, marker=marker, label="")
        _draw_value(axis, 1 + offset, float(row.value_b), row.censor_b, colour=colour, marker=marker,
                    label=str(row.unit_name))
    axis.set_xticks([0, 1])
    axis.set_xticklabels(list(gesture_words))
    axis.set_xlim(-0.5, 1.6)
    axis.set_xlabel(f"gesture ({contrast_cell_words})")
    axis.set_title(f"{gesture_words[0]} against {gesture_words[1]} in the same neuron: {len(both)} neurons have "
                   f"both maps,\n{n_lines} joined (solid: two plain values; dashed: a lower bound on either side)",
                   fontsize=8)

    for axis in axes:
        axis.set_ylabel(y_label)
        if axis.has_data():
            _pad_for_marks(axis)
    handles = [Line2D([], [], color=colour, marker="o", ls="none", label=name)
               for name, colour in UNIT_TYPE_COLOURS.items()]
    handles += [Line2D([], [], color="0.5", marker=marker, ls="none", label=site) for site, marker in markers.items()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="plain value"),
                Line2D([], [], color="0.3", marker=r"$\uparrow$", ls="none", ms=9,
                       label="arrow: lower bound, the true value is at or above the marker"),
                Line2D([], [], color="0.3", marker="o", mfc="none", ls="none",
                       label="hollow, on the bottom rug: indeterminate or undefined (no height)")]
    figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    figure.suptitle(f"{outcome_label}, map of {cell_words}: one point per neuron, description only (no test)",
                    fontsize=11)
    figure.subplots_adjust(wspace=0.24, bottom=0.24, top=0.84)
    return figure


def confounding_figure(neurons: pd.DataFrame, predictors: Mapping[str, str]) -> Figure:
    """Heat tables of the number of neurons at each pair of levels of the categorical predictors.

    *predictors*: column -> plain words. Each cell holds the count and the
    names of its units; an empty cell is a combination that was not recorded.
    """
    columns = list(predictors)
    _require(neurons, ["unit_name", *columns], "The neuron table")
    if len(columns) < 2:
        raise ValueError("The confounding figure needs at least two categorical predictors.")
    pairs = [(a, b) for index, a in enumerate(columns) for b in columns[index + 1:]]
    figure, axes = plt.subplots(1, len(pairs), figsize=(6.6 * len(pairs), 5.4), squeeze=False)
    largest = int(max(neurons.groupby([a, b]).size().max() for a, b in pairs))
    for axis, (rows_of, columns_of) in zip(axes[0], pairs):
        row_levels, column_levels = sorted(neurons[rows_of].unique()), sorted(neurons[columns_of].unique())
        counts = np.zeros((len(row_levels), len(column_levels)), dtype=int)
        for i, row_level in enumerate(row_levels):
            for j, column_level in enumerate(column_levels):
                mine = neurons[(neurons[rows_of] == row_level) & (neurons[columns_of] == column_level)]
                counts[i, j] = len(mine)
                if len(mine):
                    names = "\n".join(sorted(mine["unit_name"].astype(str)))
                    axis.text(j, i, f"{len(mine)}\n{names}", ha="center", va="center", fontsize=6.5,
                              color="white" if len(mine) > largest / 2 else "black")
        axis.imshow(counts, cmap="Blues", vmin=0, vmax=max(largest, 1), aspect="auto")
        axis.set_xticks(range(len(column_levels)))
        axis.set_xticklabels(column_levels, rotation=25, ha="right", fontsize=8)
        axis.set_yticks(range(len(row_levels)))
        axis.set_yticklabels(row_levels, fontsize=8)
        axis.set_xlabel(predictors[columns_of])
        axis.set_ylabel(predictors[rows_of])
        empty = int((counts == 0).sum())
        axis.set_title(f"{predictors[rows_of]} by {predictors[columns_of]}: {empty} of {counts.size} "
                       f"combinations were not recorded", fontsize=8)
    figure.suptitle(f"Number of neurons at each combination of levels ({len(neurons)} neurons): "
                    f"type, site and participant are entangled", fontsize=11)
    figure.subplots_adjust(wspace=0.32, bottom=0.2, top=0.86)
    return figure
