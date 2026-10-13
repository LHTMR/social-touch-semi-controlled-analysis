"""Figures of the descriptive layer. Drawn off-screen, saved as PNG and PDF; no window is opened.

* :func:`neuron_map_figure`: for one neuron and contactor, one row per touch
  subset with the neural map, the contact-exposure map of the same touches and
  their difference, in the flattening of the mesh. Each panel shows the scan
  edge (black), the edge of the coverage (grey) and the RF region (the part of
  the map above the floor that holds the peak; satellites dotted).
* :func:`across_neuron_figure`: each descriptor against unit type, site and
  skin curvature, every neuron labelled. A lower bound is an upward triangle,
  a value that can be off either way an open circle, a plain value a disc;
  block-resampling spreads are drawn as bars and named in the legend.
* :func:`iff_statistic_figure`: how each descriptor changes when the map is
  built from another statistic of the IFF, per neuron.

The difference panel compares two maps that share no unit (Hz and a depth
weight): each is first rescaled to its own contrast, ``(m - background) /
(peak - background)``, with the background and peak the descriptors use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402
from numpy import ndarray  # noqa: E402

from analysis.rf_drivers.describe import PRIMARY_VARIANT, SETTLED_STATISTIC  # noqa: E402

FIGURE_FORMATS: tuple[str, ...] = ("png", "pdf")
UNIT_TYPE_COLOURS: dict[str, str] = {
    "SAI": "#1b9e77", "SAII": "#d95f02", "Field": "#7570b3", "HFA": "#e7298a", "CT": "#66a61e",
}
_MARKERS = {"none": dict(marker="o"), "right": dict(marker="^"), "indeterminate": dict(marker="o", mfc="none")}
ACROSS_NEURON_DESCRIPTORS: tuple[str, ...] = ("area_0.5", "area_eff", "sigma_along", "sigma_across", "elongation")


def save_figure(figure: Figure, folder: Path, stem: str, *, overwrite: bool) -> list[Path]:
    """Write *figure* as PNG and PDF and close it; refuses to replace a file unless told to."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Figure folder does not exist: {folder}")
    paths = [folder / f"{stem}.{extension}" for extension in FIGURE_FORMATS]
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Figure file(s) already exist and overwrite is False: {existing}")
    for path in paths:
        figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return paths


def _mask_outline(faces: ndarray, mask: ndarray) -> ndarray:
    """(K, 2) mesh edges between a triangle wholly inside ``mask`` and one that is not (or nothing)."""
    inside = mask[faces].all(axis=1)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner_inside = np.tile(inside, 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner_inside = edges[order], owner_inside[order]
    same = np.concatenate([[False], np.all(edges[1:] == edges[:-1], axis=1)])
    group = np.cumsum(~same) - 1
    n_inside = np.bincount(group, weights=owner_inside.astype(float))
    n_total = np.bincount(group)
    first = np.flatnonzero(~same)
    if np.any(n_total > 2):
        raise ValueError("A mesh edge is shared by more than two faces.")
    # One inside face: the other side is a face outside the mask, or the scan edge.
    return edges[first[n_inside == 1]]


def _draw_edges(axis, chart: ndarray, edges: ndarray, **style) -> None:
    if len(edges):
        axis.add_collection(LineCollection(chart[edges], **style))


def neuron_map_figure(
    chart_mm: ndarray,
    faces: ndarray,
    maps: dict,
    descriptor_table: pd.DataFrame,
    *,
    session_id: str,
    contactor: str,
    subsets: Sequence[str],
    title: str,
) -> Figure:
    """Neural map, contact-exposure map and their contrast-scaled difference, one row per subset.

    ``maps`` holds the session's descriptive-map arrays; ``descriptor_table``
    the tidy descriptor table (for the peak, the background and the censoring
    of each map). Raises when a requested subset was not described.
    """
    if len(subsets) == 0:
        raise ValueError("At least one subset is needed.")
    everything = np.ones(len(chart_mm), dtype=bool)
    figure, axes = plt.subplots(len(subsets), 3, figsize=(13.5, 4.2 * len(subsets)), squeeze=False)
    for row, subset in enumerate(subsets):
        prefix = f"{contactor}|{subset}|"
        if prefix + "neural" not in maps:
            raise ValueError(f"{session_id}: the cell {contactor!r} / {subset!r} has no descriptive map.")
        cell = descriptor_table[
            (descriptor_table["session_id"] == session_id) & (descriptor_table["contactor"] == contactor)
            & (descriptor_table["subset"] == subset) & (descriptor_table["variant"] == PRIMARY_VARIANT)
            & (descriptor_table["statistic"] == SETTLED_STATISTIC)].set_index("descriptor")
        if len(cell) == 0:
            raise ValueError(f"{session_id}: no descriptor row for the cell {contactor!r} / {subset!r}.")
        support = maps[prefix + "support"]
        scaled = {}
        for side in ("neural", "contact"):
            peak, background = (cell.loc[name, f"{side}_value"] for name in ("peak_hz", "background_hz"))
            scaled[side] = (maps[prefix + side] - background) / (peak - background) if peak > background else None
        panels = [("neural", maps[prefix + "neural"], "viridis", "Hz"),
                  ("contact", maps[prefix + "contact"], "cividis", "mean depth weight")]
        hidden = ~support[faces].all(axis=1)
        for column, (side, values, colour_map, label) in enumerate(panels):
            axis = axes[row, column]
            # A triangulation of its own per panel: the mask is read when the figure is drawn, not here.
            triangulation = Triangulation(chart_mm[:, 0], chart_mm[:, 1], faces, mask=hidden)
            image = axis.tripcolor(triangulation, np.where(support, values, 0.0), cmap=colour_map, shading="gouraud")
            figure.colorbar(image, ax=axis, shrink=0.75, label=label)
            if prefix + f"{side}_region" in maps:
                _draw_edges(axis, chart_mm, _mask_outline(faces, maps[prefix + f"{side}_region"]),
                            colors="red", linewidths=1.2)
                _draw_edges(axis, chart_mm, _mask_outline(faces, maps[prefix + f"{side}_satellites"]),
                            colors="red", linewidths=0.8, linestyles="dotted")
            kind = cell.loc["area_0.5", f"{side}_censor_kind"]
            area = cell.loc["area_0.5", f"{side}_value"]
            bound = {"right": ">= ", "indeterminate": "~ ", "none": "", "undefined": "n/a "}[kind]
            axis.set_title(f"{subset}: {side} map, n = {int(cell['n_touches'].iloc[0])} touches\n"
                           f"region {bound}{area:.0f} mm$^2$ ({kind})", fontsize=9)
        axis = axes[row, 2]
        if scaled["neural"] is None or scaled["contact"] is None:
            axis.text(0.5, 0.5, "no contrast:\nno difference map", ha="center", va="center", transform=axis.transAxes)
        else:
            difference = np.where(support, scaled["neural"] - scaled["contact"], 0.0)
            limit = float(np.max(np.abs(difference[support])))
            triangulation = Triangulation(chart_mm[:, 0], chart_mm[:, 1], faces, mask=hidden)
            image = axis.tripcolor(triangulation, difference, cmap="RdBu_r", vmin=-limit, vmax=limit,
                                   shading="gouraud")
            figure.colorbar(image, ax=axis, shrink=0.75, label="neural - contact (each scaled to its contrast)")
            ratio = cell.loc["area_0.5", "log_ratio"]
            axis.set_title(f"{subset}: difference\nln(area neural / contact) = {ratio:+.2f} "
                           f"({cell.loc['area_0.5', 'difference_kind']})", fontsize=9)
        for axis in axes[row]:
            _draw_edges(axis, chart_mm, _mask_outline(faces, everything), colors="black", linewidths=1.0)
            _draw_edges(axis, chart_mm, _mask_outline(faces, support), colors="0.45", linewidths=0.8)
            observed = chart_mm[support]
            pad = 8.0
            axis.set_xlim(observed[:, 0].min() - pad, observed[:, 0].max() + pad)
            axis.set_ylim(observed[:, 1].min() - pad, observed[:, 1].max() + pad)
            axis.set_aspect("equal")
            axis.set_xlabel("flattened skin (mm)")
    figure.legend(handles=[
        Line2D([], [], color="black", lw=1.0, label="scan edge"),
        Line2D([], [], color="0.45", lw=0.8, label="coverage edge (>= touch floor)"),
        Line2D([], [], color="red", lw=1.2, label="RF region (part above the floor holding the peak)"),
        Line2D([], [], color="red", lw=0.8, ls="dotted", label="satellites"),
    ], loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.suptitle(title, fontsize=11)
    return figure


def _plot_points(axis, x, table: pd.DataFrame, key: str, with_spread: bool) -> None:
    for position, (_, neuron) in zip(x, table.iterrows()):
        kind = neuron[f"{key}_censor"]
        if kind == "undefined" or pd.isna(neuron[key]):
            continue
        colour = UNIT_TYPE_COLOURS[neuron["unit_type"]]
        if with_spread and not pd.isna(neuron[f"{key}_neural_value_low"]):
            axis.plot([position, position], [neuron[f"{key}_neural_value_low"], neuron[f"{key}_neural_value_high"]],
                      color=colour, lw=1.0, alpha=0.6)
        axis.plot([position], [neuron[key]], color=colour, ms=7, ls="none", **_MARKERS[kind])
        axis.annotate(str(neuron["unit_name"]), (position, neuron[key]), fontsize=6, xytext=(3, 3),
                      textcoords="offset points")


def across_neuron_figure(neuron_table: pd.DataFrame, *, subset: str, curvature_column: str) -> Figure:
    """Each descriptor of the ``subset`` map against unit type, site and ``curvature_column``.

    Description only: every neuron is drawn and labelled, nothing is pooled.
    A neuron without a curvature value is absent from the curvature column and
    counted in its title.
    """
    for column in ("unit_type", "site", "unit_name", curvature_column):
        if column not in neuron_table.columns:
            raise ValueError(f"The neuron table has no column {column!r}.")
    unknown = sorted(set(neuron_table["unit_type"]) - set(UNIT_TYPE_COLOURS))
    if unknown:
        raise ValueError(f"No colour for unit type(s) {unknown}.")
    descriptors = ACROSS_NEURON_DESCRIPTORS
    figure, axes = plt.subplots(len(descriptors), 3, figsize=(13, 2.9 * len(descriptors)), squeeze=False)
    rng = np.random.default_rng(0)
    for row, name in enumerate(descriptors):
        key = f"{subset}_{name}"
        if key not in neuron_table.columns:
            raise ValueError(f"The neuron table has no column {key!r}.")
        for column, category in enumerate(("unit_type", "site")):
            axis = axes[row, column]
            levels = sorted(neuron_table[category].unique())
            x = neuron_table[category].map({level: i for i, level in enumerate(levels)}).to_numpy(dtype=float)
            _plot_points(axis, x + rng.uniform(-0.18, 0.18, len(x)), neuron_table, key, with_spread=True)
            axis.set_xticks(range(len(levels)))
            axis.set_xticklabels(levels, fontsize=7, rotation=15)
            axis.set_xlim(-0.6, len(levels) - 0.4)
            axis.set_ylabel(name)
        axis = axes[row, 2]
        known = neuron_table[neuron_table[curvature_column].notna()]
        _plot_points(axis, 1e3 * known[curvature_column].to_numpy(), known, key, with_spread=True)
        axis.set_xlabel(f"{curvature_column} (1e-3 / mm)")
        axis.set_title(f"{len(known)} of {len(neuron_table)} neurons have a value", fontsize=7)
        for axis in axes[row]:
            if not name.startswith("elongation"):
                axis.set_yscale("log")
    spreads = sorted(set(neuron_table[f"{subset}_interval_kind"].dropna()))
    handles = [Line2D([], [], color=colour, marker="o", ls="none", label=name)
               for name, colour in UNIT_TYPE_COLOURS.items()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="value"),
                Line2D([], [], color="0.3", marker="^", ls="none", label="lower bound (cut by coverage or scan edge)"),
                Line2D([], [], color="0.3", marker="o", mfc="none", ls="none", label="indeterminate"),
                Line2D([], [], color="0.3", lw=1.0, label="block-resampling spread: " + " / ".join(spreads))]
    figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    figure.suptitle(f"Descriptors of the '{subset}' map of each neuron (description, no pooled statistic)",
                    fontsize=11)
    figure.subplots_adjust(hspace=0.5, wspace=0.28, bottom=0.07, top=0.95)
    return figure


def iff_statistic_figure(rows: pd.DataFrame, neurons: pd.DataFrame, *, contactor: str, subset: str,
                         descriptors: Sequence[str]) -> Figure:
    """Per descriptor, the value under each statistic for every neuron, on one axis per descriptor.

    ``rows`` is the per-statistic descriptor table; ``neurons`` gives the unit
    type and name of each session. Lines join the four values of a neuron.
    """
    cell = rows[(rows["contactor"] == contactor) & (rows["subset"] == subset) & (rows["variant"] == PRIMARY_VARIANT)]
    if len(cell) == 0:
        raise ValueError(f"No per-statistic row for the cell {contactor!r} / {subset!r}.")
    neurons = neurons.set_index("session_id")
    codes = [code for code in ("W", "X", "U", "S") if code in set(cell["statistic"])]
    labels = {"W": "W\nsettled", "X": "X\nmax IFF", "U": "U\nmean IFF", "S": "S\nspike rate"}
    figure, axes = plt.subplots(1, len(descriptors), figsize=(3.4 * len(descriptors), 4.0), squeeze=False)
    for axis, name in zip(axes[0], descriptors):
        table = cell[cell["descriptor"] == name]
        if len(table) == 0:
            raise ValueError(f"Descriptor {name!r} is missing from the per-statistic rows.")
        for session_id, group in table.groupby("session_id"):
            group = group.set_index("statistic").reindex(codes)
            colour = UNIT_TYPE_COLOURS[neurons.loc[session_id, "unit_type"]]
            axis.plot(range(len(codes)), group["neural_value"].to_numpy(dtype=float), color=colour, lw=0.8,
                      alpha=0.7)
            for position, code in enumerate(codes):
                kind = group.loc[code, "neural_censor_kind"]
                if kind in _MARKERS:
                    axis.plot([position], [group.loc[code, "neural_value"]], color=colour, ms=6, ls="none",
                              **_MARKERS[kind])
            axis.annotate(str(neurons.loc[session_id, "unit_name"]),
                          (len(codes) - 1, group["neural_value"].iloc[-1]), fontsize=6, xytext=(3, 0),
                          textcoords="offset points")
        axis.set_xticks(range(len(codes)))
        axis.set_xticklabels([labels[code] for code in codes], fontsize=7)
        axis.set_xlim(-0.4, len(codes) - 0.3)
        axis.set_title(name, fontsize=9)
        if name not in ("elongation", "n_hotspots", "n_satellites"):
            axis.set_yscale("log")
    figure.legend(handles=[Line2D([], [], color=colour, marker="o", ls="none", label=name)
                           for name, colour in UNIT_TYPE_COLOURS.items()]
                  + [Line2D([], [], color="0.3", marker="^", ls="none", label="lower bound"),
                     Line2D([], [], color="0.3", marker="o", mfc="none", ls="none", label="indeterminate")],
                  loc="lower center", ncol=7, fontsize=7, frameon=False)
    figure.suptitle(f"Map descriptors under four statistics of the IFF ({contactor}, '{subset}'; same touches, "
                    f"support and smoothing)", fontsize=10)
    figure.subplots_adjust(bottom=0.2, top=0.86, wspace=0.35)
    return figure


def surrogate_figure(rows: pd.DataFrame, *, title: str) -> Figure:
    """Observed value of each quantity against its surrogate band, one panel per quantity, one position per cell.

    ``rows`` are the surrogate-table rows of one session. The bar is the
    surrogate band, the tick its median, the marker the observed value (filled
    when it lies outside the band); the rank p is written beside it.
    """
    if len(rows) == 0 or rows["session_id"].nunique() != 1:
        raise ValueError("surrogate_figure needs the rows of exactly one session.")
    quantities = [(name, field) for name, field in rows[["descriptor", "quantity"]].drop_duplicates().itertuples(
        index=False) if field != "neural_value"]
    cells = list(rows[["contactor", "subset"]].drop_duplicates().itertuples(index=False))
    n_columns = 4
    n_rows = int(np.ceil(len(quantities) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(4.2 * n_columns, 3.4 * n_rows), squeeze=False)
    for axis in axes.ravel()[len(quantities):]:
        axis.set_visible(False)
    for axis, (name, field) in zip(axes.ravel(), quantities):
        table = rows[(rows["descriptor"] == name) & (rows["quantity"] == field)].set_index(["contactor", "subset"])
        for position, cell in enumerate(cells):
            if tuple(cell) not in table.index:
                continue
            row = table.loc[tuple(cell)]
            if pd.isna(row["surrogate_median"]):
                continue
            axis.plot([position, position], [row["surrogate_low"], row["surrogate_high"]], color="0.55", lw=5,
                      alpha=0.6, solid_capstyle="butt")
            axis.plot([position - 0.2, position + 0.2], [row["surrogate_median"]] * 2, color="0.2", lw=1.2)
            if pd.isna(row["observed"]):
                continue
            outside = not bool(row["inside_band"])
            axis.plot([position], [row["observed"]], marker="D", ms=6, color="crimson",
                      mfc="crimson" if outside else "none", ls="none")
            axis.annotate(f"p={row['p_rank']:.3f}", (position, row["observed"]), fontsize=6, xytext=(6, 0),
                          textcoords="offset points")
        axis.set_xticks(range(len(cells)))
        axis.set_xticklabels([f"{contactor}\n{subset}" for contactor, subset in cells], fontsize=6, rotation=30)
        axis.set_xlim(-0.6, len(cells) - 0.2)
        axis.set_title(f"{name}: " + ("ln(neural / contact)" if field == "log_ratio" else "mm"), fontsize=8)
        if field == "log_ratio":
            axis.axhline(0.0, color="0.8", lw=0.8)
    figure.legend(handles=[
        Line2D([], [], color="0.55", lw=5, alpha=0.6, label="surrogate band"),
        Line2D([], [], color="0.2", lw=1.2, label="surrogate median"),
        Line2D([], [], color="crimson", marker="D", mfc="crimson", ls="none", label="observed, outside the band"),
        Line2D([], [], color="crimson", marker="D", mfc="none", ls="none", label="observed, inside the band"),
    ], loc="lower center", ncol=4, fontsize=7, frameon=False)
    figure.suptitle(title, fontsize=10)
    figure.subplots_adjust(hspace=0.75, wspace=0.3, bottom=0.14, top=0.9)
    return figure
