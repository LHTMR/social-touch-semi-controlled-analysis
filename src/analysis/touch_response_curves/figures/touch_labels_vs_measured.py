"""Does what the toucher was instructed land where it should on what was measured?

One stacked count histogram per neuron x contact type x dimension: x is the measured value, the
stacks are the instructed label of that same dimension. Descriptive only: no threshold says where
a label is supposed to land.

Two stages, because reading the merged session CSVs takes minutes:
    labels   read the labels of all touches from the merged CSVs, write them as one table
    figures  PNGs, summary CSV, README.md and index.html from that table

Config: configs/touch_labels_vs_measured.yaml. No window opens: figures are drawn on Agg canvases.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator
from ruamel.yaml import YAML

from analysis.touch_response_curves.retired_velocity import raise_if_retired_velocity

TOP_LEVEL_KEYS = {"input", "expected", "output", "colours", "dimensions", "figure", "dots"}
KEY_COLUMNS = ["block_order_id", "trial_id", "single_touch_id"]
ID_COLUMNS = ["touch_id", "neuron_id", "contact_type", "touch"]
NO_LABEL = "no label"
TOP_N_LISTED = 5


# ---------------------------------------------------------------------- config
def read_config(path: Path) -> dict[str, Any]:
    """Read and check the config. Raises on an unknown or missing top-level key or a bad colour ramp."""
    config = YAML(typ="safe").load(Path(path).read_text(encoding="utf-8"))
    raise_if_retired_velocity(config, f"touch labels config {path}")
    if set(config) != TOP_LEVEL_KEYS:
        raise ValueError(f"{path}: top-level keys {sorted(config)} != {sorted(TOP_LEVEL_KEYS)}")
    for dimension in config["dimensions"]:
        check_ramp(dimension, config["colours"]["min_lightness_step"])
    return config


def lightness(colour: str) -> float:
    """CIE L* of a #rrggbb colour."""
    if len(colour) != 7 or colour[0] != "#":
        raise ValueError(f"Expected #rrggbb, got {colour!r}")
    channels = np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
    root = luminance ** (1 / 3) if luminance > 0.008856 else 7.787 * luminance + 16 / 116
    return 116 * root - 16


def check_ramp(dimension: dict[str, Any], min_step: float) -> None:
    """A ramp must get darker from the lowest label to the highest, by min_step per step."""
    values = [lightness(label["colour"]) for label in dimension["labels"]]
    steps = -np.diff(values)
    if (steps < min_step).any():
        raise ValueError(f"{dimension['key']}: L* {np.round(values, 1)} does not fall by {min_step} per step")


# ---------------------------------------------------------------------- bins and counts
def bin_edges(anchor: float, half_width: float, max_value: float) -> np.ndarray:
    """Every second similarity box, as edges.

    A box's centre is anchor + i * half_width and its width 2 * half_width. Even i gives boxes that
    touch without overlapping, so the first bin starts one half-width below the anchor. Bins are
    half-open [left, right), and the last one lies strictly above max_value.
    """
    if not half_width > 0 or max_value < anchor:
        raise ValueError(f"Bad bins: anchor {anchor}, half width {half_width}, max {max_value}")
    first = anchor - half_width
    width = 2 * half_width
    n_bins = int(np.floor((max_value - first) / width)) + 1
    return first + width * np.arange(n_bins + 1)


def stack_counts(values: np.ndarray, labels: np.ndarray, edges: np.ndarray, categories: list[str]) -> pd.DataFrame:
    """Touches per bin (rows) and label (columns). Raises unless every touch is counted exactly once."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=object)
    if values.shape != labels.shape or not np.isfinite(values).all():
        raise ValueError("values and labels must have the same shape, and values must be finite")
    unknown = set(labels) - set(categories)
    if unknown:
        raise ValueError(f"Labels outside the category list: {sorted(unknown)}")
    index = np.searchsorted(edges, values, side="right") - 1
    if ((index < 0) | (index >= len(edges) - 1)).any():
        raise ValueError(f"Values outside the bins [{edges[0]}, {edges[-1]})")
    counts = pd.DataFrame(0, index=range(len(edges) - 1), columns=categories, dtype=int)
    for category in categories:
        chosen = index[labels == category]
        counts[category] = np.bincount(chosen, minlength=len(edges) - 1)
    if counts.to_numpy().sum() != len(values):
        raise AssertionError(f"Stacked total {counts.to_numpy().sum()} != {len(values)} touches")
    return counts


def medians_rise(medians: list[float]) -> str:
    """'yes' if medians strictly rise in label order, 'no' if not, 'one label only' if nothing to compare."""
    if len(medians) < 2:
        return "one label only"
    return "yes" if (np.diff(medians) > 0).all() else "no"


def p10_p90_overlap(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Shared length of two p10-p90 ranges over the length of their union. NaN if the union has no length."""
    union = max(first[1], second[1]) - min(first[0], second[0])
    if union <= 0:
        return float("nan")
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0])) / union


# ---------------------------------------------------------------------- labels stage
def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_checked_table(path: str, expected_sha: str) -> pd.DataFrame:
    if sha256_of(Path(path)) != expected_sha:
        raise ValueError(f"{path}: sha256 differs from the config")
    table = pd.read_csv(path, dtype={"block_order_id": str})
    if table["touch_id"].duplicated().any():
        raise ValueError(f"{path}: repeated touch_id")
    return table


def _session_folder(config: dict[str, Any], neuron: str) -> Path:
    folders = [p for p in Path(config["input"]["merged_root"]).glob(f"*_{neuron}") if p.is_dir()]
    if len(folders) != 1:
        raise ValueError(f"{neuron}: expected one merged session folder, found {folders}")
    return folders[0]


def _labels_of_session(path: Path, label_columns: list[str]) -> pd.DataFrame:
    """One row per touch key of a merged session CSV. Raises if a touch carries two values of a label."""
    text = {column: str for column in label_columns + ["block_order_id", "type_metadata"]}
    frame = pd.read_csv(path, usecols=KEY_COLUMNS + ["type_metadata"] + label_columns, dtype=text)
    frame = frame[frame["trial_id"].notna() & frame["single_touch_id"].notna() & frame["block_order_id"].notna()]
    for column in KEY_COLUMNS:
        numbers = pd.to_numeric(frame[column])
        if (numbers != numbers.round()).any():
            raise ValueError(f"{path}: {column} holds a non-integer")
        frame[column] = numbers.astype("int64")
    frame = frame[frame["single_touch_id"] != 0]
    grouped = frame.groupby(KEY_COLUMNS, sort=True)[["type_metadata"] + label_columns]
    repeated = grouped.nunique().gt(1).any()
    if repeated.any():
        raise ValueError(f"{path}: a touch carries two values of {list(repeated[repeated].index)}")
    return grouped.first().reset_index()


def build_labels_table(config: dict[str, Any]) -> pd.DataFrame:
    """The labels of all touches, joined one-to-one on neuron, block, trial and touch."""
    expected = config["expected"]
    every = _read_checked_table(config["input"]["all_table_path"], config["input"]["all_table_sha256"])
    if len(every) != expected["n_all_touches"]:
        raise ValueError(f"{len(every)} touches != {expected['n_all_touches']}")
    keys = every[ID_COLUMNS + KEY_COLUMNS].copy()
    keys["block_order_id"] = pd.to_numeric(keys["block_order_id"]).astype("int64")
    label_columns = [dimension["label_column"] for dimension in config["dimensions"]]
    parts = []
    for neuron, touches in keys.groupby("neuron_id", sort=True):
        folder = _session_folder(config, neuron)
        path = folder / config["input"]["merged_csv_name"].format(session=folder.name)
        labels = _labels_of_session(path, label_columns)
        joined = touches.merge(labels, on=KEY_COLUMNS, how="left", validate="one_to_one", indicator=True)
        absent = joined[joined["_merge"] != "both"]
        if len(absent):
            raise ValueError(f"{neuron}: {len(absent)} touches not in {path}: {absent['touch_id'].tolist()[:10]}")
        wrong = joined[joined["type_metadata"].notna() & (joined["type_metadata"] != joined["contact_type"])]
        if len(wrong):
            raise ValueError(f"{neuron}: contact type differs from {path}: {wrong['touch_id'].tolist()[:10]}")
        parts.append(joined.drop(columns=["_merge", "type_metadata"]))
    table = pd.concat(parts, ignore_index=True)
    if len(table) != len(every) or set(table["touch_id"]) != set(every["touch_id"]):
        raise AssertionError("The join did not account for every touch")
    return table


def write_labels_stage(config: dict[str, Any]) -> Path:
    """Write the labels table and the size and time of the CSVs it came from."""
    folder = Path(config["output"]["folder"])
    target = folder / config["output"]["labels_table_name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    build_labels_table(config).to_csv(target, index=False)
    (folder / config["output"]["labels_sources_name"]).write_text(
        json.dumps(_source_stamps(config), indent=1), encoding="utf-8")
    return target


def _source_stamps(config: dict[str, Any]) -> dict[str, list[float]]:
    every = pd.read_csv(config["input"]["all_table_path"], usecols=["neuron_id"])
    stamps = {}
    for neuron in sorted(every["neuron_id"].unique()):
        folder = _session_folder(config, neuron)
        path = folder / config["input"]["merged_csv_name"].format(session=folder.name)
        stamps[str(path)] = [path.stat().st_size, path.stat().st_mtime]
    return stamps


# ---------------------------------------------------------------------- loading for the figures
@dataclass(frozen=True)
class Touches:
    valid: pd.DataFrame
    invalid: pd.DataFrame
    neurons: list[str]
    contact_types: list[str]


def load_touches(config: dict[str, Any]) -> Touches:
    """Valid and invalid touches with one measured value and one label per dimension."""
    folder = Path(config["output"]["folder"])
    labels_path = folder / config["output"]["labels_table_name"]
    if not labels_path.is_file():
        raise FileNotFoundError(f"{labels_path}: run the labels stage first")
    stored = json.loads((folder / config["output"]["labels_sources_name"]).read_text(encoding="utf-8"))
    if stored != _source_stamps(config):
        raise ValueError("A merged session CSV changed since the labels stage: run it again")
    expected = config["expected"]
    every = _read_checked_table(config["input"]["all_table_path"], config["input"]["all_table_sha256"])
    valid = _read_checked_table(config["input"]["valid_table_path"], config["input"]["valid_table_sha256"])
    listed = pd.read_csv(config["input"]["invalid_list_path"])
    if len(valid) != expected["n_valid_touches"] or len(listed) != expected["n_invalid_touches"]:
        raise ValueError(f"{len(valid)} valid and {len(listed)} invalid touches differ from the config")
    if set(valid["touch_id"]) | set(listed["touch_id"]) != set(every["touch_id"]) \
            or set(valid["touch_id"]) & set(listed["touch_id"]):
        raise ValueError("Valid and invalid touches do not split the full table")
    labels = pd.read_csv(labels_path, dtype=str)
    if set(labels["touch_id"]) != set(every["touch_id"]) or labels["touch_id"].duplicated().any():
        raise ValueError(f"{labels_path}: touches differ from the full table")
    valid = _with_dimensions(valid, labels, config, require_positive=True)
    invalid = every[every["touch_id"].isin(listed["touch_id"])]
    invalid = _with_dimensions(invalid, labels, config, require_positive=False)
    neurons = sorted(valid["neuron_id"].unique())
    if len(neurons) != expected["n_neurons"] or set(valid["contact_type"]) != set(expected["contact_types"]):
        raise ValueError(f"Neurons {neurons} or contact types differ from the config")
    return Touches(valid, invalid, neurons, list(expected["contact_types"]))


def _with_dimensions(table: pd.DataFrame, labels: pd.DataFrame, config: dict[str, Any],
                     require_positive: bool) -> pd.DataFrame:
    """Add measured_<key> and label_<key> per dimension. Raises on a label the config does not list."""
    label_columns = [dimension["label_column"] for dimension in config["dimensions"]]
    out = table.merge(labels[["touch_id"] + label_columns], on="touch_id", how="left", validate="one_to_one")
    if len(out) != len(table):
        raise AssertionError("The label join changed the number of touches")
    for dimension in config["dimensions"]:
        key = dimension["key"]
        measured = pd.Series(np.nan, index=out.index, dtype=float)
        for contact_type, column in dimension["columns"].items():
            chosen = out["contact_type"] == contact_type
            measured[chosen] = out.loc[chosen, column].astype(float)
        if require_positive and not (measured > 0).all():
            raise ValueError(f"{key}: a valid touch has a blank or non-positive value")
        out[f"measured_{key}"] = measured
        known = {label["value"]: label["value"] for label in dimension["labels"]}
        raw = out[dimension["label_column"]]
        unknown = set(raw.dropna()) - set(known)
        if unknown:
            raise ValueError(f"{key}: labels the config does not list: {sorted(unknown)}")
        if raw.isna().all():
            raise ValueError(f"{key}: the whole dimension has no labels")
        out[f"label_{key}"] = raw.fillna(NO_LABEL)
    return out


def dimension_bins(config: dict[str, Any], touches: Touches) -> dict[str, dict[str, Any]]:
    """Edges per dimension, shared by all its figures, with the anchors checked against the box axes.

    The boxes are anchored per contact type on that contact type's lowest valid value. One set of
    edges per dimension needs one anchor: the lowest valid value over both contact types.
    """
    axes = pd.read_csv(config["input"]["box_axes_path"])
    bins = {}
    for dimension in config["dimensions"]:
        key = dimension["key"]
        half_width = float(dimension["box_half_width"])
        anchors = {}
        for contact_type in touches.contact_types:
            rows = axes[(axes["contact_type"] == contact_type) & (axes["axis"] == key)]
            if rows.empty or rows["tmin"].nunique() != 1 or (rows["h"] != half_width).any():
                raise ValueError(f"{key} {contact_type}: box axes differ from the config")
            lowest = touches.valid.loc[touches.valid["contact_type"] == contact_type, f"measured_{key}"].min()
            if abs(lowest - rows["tmin"].iloc[0]) > 1e-9:
                raise ValueError(f"{key} {contact_type}: lowest value {lowest} != box t_min {rows['tmin'].iloc[0]}")
            anchors[contact_type] = float(lowest)
        anchor = min(anchors.values())
        edges = bin_edges(anchor, half_width, float(touches.valid[f"measured_{key}"].max()))
        bins[key] = {"edges": edges, "anchors": anchors, "anchor": anchor, "width": 2 * half_width}
    return bins


def categories_of(dimension: dict[str, Any]) -> list[str]:
    """Labels in their natural order, then the no-label category."""
    return [label["value"] for label in dimension["labels"]] + [NO_LABEL]


# ---------------------------------------------------------------------- summary
def summarise(config: dict[str, Any], touches: Touches, bins: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per neuron x contact type x dimension x label with a touch, valid or invalid."""
    rows = []
    for neuron in touches.neurons:
        for contact_type in touches.contact_types:
            valid = _unit(touches.valid, neuron, contact_type)
            invalid = _unit(touches.invalid, neuron, contact_type)
            for dimension in config["dimensions"]:
                rows.extend(_summary_rows(dimension, neuron, contact_type, valid, invalid, bins))
    return pd.DataFrame(rows)


def _unit(table: pd.DataFrame, neuron: str, contact_type: str) -> pd.DataFrame:
    return table[(table["neuron_id"] == neuron) & (table["contact_type"] == contact_type)]


def _summary_rows(dimension: dict[str, Any], neuron: str, contact_type: str, valid: pd.DataFrame,
                  invalid: pd.DataFrame, bins: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    key = dimension["key"]
    if valid.empty:
        raise ValueError(f"{neuron} {contact_type}: no valid touches")
    text = {label["value"]: label["text"] for label in dimension["labels"]}
    text[NO_LABEL] = NO_LABEL
    rows, medians, ranges, present = [], [], [], []
    for order, category in enumerate(categories_of(dimension), start=1):
        values = valid.loc[valid[f"label_{key}"] == category, f"measured_{key}"].to_numpy()
        lost = int((invalid[f"label_{key}"] == category).sum())
        if len(values) == 0 and lost == 0:
            continue
        low, middle, high = np.percentile(values, [10, 50, 90]) if len(values) else (np.nan, np.nan, np.nan)
        rows.append({"neuron_id": neuron, "contact_type": contact_type, "dimension": key, "unit": dimension["unit"],
                     "label": text[category], "label_order": "" if category == NO_LABEL else order,
                     "n_valid_touches": len(values), "n_invalid_touches_lost": lost,
                     "p10": low, "median": middle, "p90": high})
        if category != NO_LABEL and len(values):
            medians.append(float(middle))
            ranges.append((float(low), float(high)))
            present.append((text[category], len(values)))
    drops = [(medians[i] - medians[i + 1], i) for i in range(len(medians) - 1)]
    worst = max(drops) if drops else (float("nan"), None)
    shown_drop = worst[0] if drops and worst[0] > 0 else float("nan")
    for row in rows:
        row["medians_rise_in_label_order"] = medians_rise(medians)
        row["largest_median_drop_between_neighbours"] = shown_drop
        row["largest_drop_in_bin_widths"] = shown_drop / bins[key]["width"]
        row["largest_drop_between"] = "" if np.isnan(shown_drop) else \
            f"{present[worst[1]][0]} (n={present[worst[1]][1]}) to {present[worst[1] + 1][0]} (n={present[worst[1] + 1][1]})"
        row["lowest_highest_p10_p90_overlap"] = p10_p90_overlap(ranges[0], ranges[-1]) if len(ranges) > 1 else float("nan")
    return rows


# ---------------------------------------------------------------------- drawing
def _edge_colour(fill: str, colours: dict[str, Any]) -> str:
    """Dark outline on light fills, light outline on dark ones, so neighbouring bars stay apart."""
    return colours["bar_edge_on_dark_colour"] if lightness(fill) < colours["dark_fill_lightness"] else colours["bar_edge_colour"]


def _draw_stack(ax: Any, dimension: dict[str, Any], counts: pd.DataFrame, edges: np.ndarray, config: dict[str, Any]) -> None:
    colours = config["colours"]
    colour = {label["value"]: label["colour"] for label in dimension["labels"]}
    bottom = np.zeros(len(edges) - 1)
    for category in counts.columns:
        heights = counts[category].to_numpy()
        if heights.sum() == 0:
            continue
        no_label = category == NO_LABEL
        ax.bar(edges[:-1], heights, width=np.diff(edges), bottom=bottom, align="edge",
               color=colours["no_label_colour"] if no_label else colour[category],
               edgecolor=_edge_colour(colours["no_label_colour"] if no_label else colour[category], colours),
               linewidth=0.45,
               hatch=colours["no_label_hatch"] if no_label else None, zorder=2)
        bottom = bottom + heights
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, max(bottom.max() * 1.06, 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.xaxis.set_major_locator(MultipleLocator(dimension["tick_step"]))
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _draw_nominals(ax: Any, dimension: dict[str, Any], present: set[str], numbered: bool) -> None:
    """Dashed line per label with a numeric meaning, for the labels this figure holds."""
    for label in dimension["labels"]:
        if label["nominal"] is None or label["value"] not in present:
            continue
        ax.axvline(label["nominal"], color="#222222", linewidth=0.8, linestyle=(0, (3, 2)), zorder=3)
        if numbered:
            ax.annotate(label["short"], xy=(label["nominal"], 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)


def _legend_handles(dimension: dict[str, Any], labels: pd.Series, config: dict[str, Any]) -> list[Patch]:
    colours = config["colours"]
    handles = []
    for label in dimension["labels"]:
        n = int((labels == label["value"]).sum())
        if n:
            handles.append(Patch(facecolor=label["colour"], edgecolor=colours["bar_edge_colour"], linewidth=0.5,
                                 label=f"{label['text']}: n = {n}"))
    n_missing = int((labels == NO_LABEL).sum())
    if n_missing:
        handles.append(Patch(facecolor=colours["no_label_colour"], edgecolor=colours["bar_edge_colour"], linewidth=0.5,
                             hatch=colours["no_label_hatch"], label=f"{colours['no_label_text']}: n = {n_missing}"))
    return handles


def draw_figure(config: dict[str, Any], dimension: dict[str, Any], neuron: str, contact_type: str,
                valid: pd.DataFrame, invalid: pd.DataFrame, edges: np.ndarray, path: Path) -> pd.DataFrame:
    """One neuron x contact type x dimension. Returns the counts, whose total was asserted."""
    key = dimension["key"]
    counts = stack_counts(valid[f"measured_{key}"].to_numpy(), valid[f"label_{key}"].to_numpy(), edges,
                          categories_of(dimension))
    figure = Figure(figsize=(10.5, 5.2))
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.075, 0.115, 0.645, 0.71))
    _draw_stack(ax, dimension, counts, edges, config)
    present = set(valid[f"label_{key}"])
    _draw_nominals(ax, dimension, present, numbered=True)
    ax.set_xlabel(dimension["axis_text"][contact_type], fontsize=11)
    ax.set_ylabel("Single touches (count)", fontsize=11)
    ax.tick_params(labelsize=10)
    figure.text(0.075, 0.955, f"{neuron} × {contact_type}: {dimension['title']}", fontsize=14, fontweight="bold")
    figure.text(0.075, 0.905, f"n = {len(valid)} valid touches; bins {_number(edges[1] - edges[0])} {dimension['unit']} wide",
                fontsize=10.5)
    figure.legend(handles=_legend_handles(dimension, valid[f"label_{key}"], config),
                           title=f"{dimension['legend_title']}, lowest to highest", loc="upper left",
                           bbox_to_anchor=(0.735, 0.83), frameon=False, fontsize=10, title_fontsize=10,
                           alignment="left", handlelength=1.6, handleheight=1.2)
    notes = [_left_out_text(len(invalid))]
    if any(label["nominal"] is not None for label in dimension["labels"]):
        notes.append("Dashed lines: instructed speed,\nnumbered in cm/s above the plot")
    figure.text(0.742, 0.115, "\n".join(notes), fontsize=9.5, color="#444444", va="bottom")
    figure.savefig(path, dpi=config["figure"]["dpi"], facecolor="white")
    return counts


def draw_overview(config: dict[str, Any], dimension: dict[str, Any], touches: Touches, edges: np.ndarray, path: Path) -> None:
    """All 22 neuron x contact types of one dimension: same bins, y-axis free per panel."""
    key = dimension["key"]
    n_rows = len(touches.neurons)
    figure = Figure(figsize=(14, 1.72 * n_rows + 1.3))
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_rows, len(touches.contact_types), sharex=True, squeeze=False,
                           gridspec_kw={"left": 0.055, "right": 0.99, "top": 1 - 1.1 / (1.72 * n_rows + 1.3),
                                        "bottom": 0.035, "hspace": 0.32, "wspace": 0.09})
    for row, neuron in enumerate(touches.neurons):
        for column, contact_type in enumerate(touches.contact_types):
            ax = axes[row, column]
            valid = _unit(touches.valid, neuron, contact_type)
            counts = stack_counts(valid[f"measured_{key}"].to_numpy(), valid[f"label_{key}"].to_numpy(), edges,
                                  categories_of(dimension))
            _draw_stack(ax, dimension, counts, edges, config)
            _draw_nominals(ax, dimension, set(valid[f"label_{key}"]), numbered=False)
            ax.set_title(f"{neuron} × {contact_type}, n = {len(valid)}", fontsize=10.5, loc="left", pad=3)
            ax.tick_params(labelsize=9, labelbottom=True)
            if column == 0:
                ax.set_ylabel("Touches", fontsize=9.5)
            if row == n_rows - 1:
                ax.set_xlabel(dimension["axis_text"][contact_type], fontsize=10)
    figure.suptitle(f"All 22 neuron × contact types: {dimension['title']}", x=0.055, ha="left", fontsize=15, fontweight="bold",
                    y=0.995)
    note = " Dashed lines: instructed speeds." if any(label["nominal"] is not None for label in dimension["labels"]) else ""
    figure.legend(handles=_legend_handles(dimension, touches.valid[f"label_{key}"], config),
                  title=f"{dimension['legend_title']}, lowest to highest, with n over all 22 (y-axis differs per panel).{note}",
                  loc="upper left", bbox_to_anchor=(0.05, 1 - 0.35 / (1.72 * n_rows + 1.3)), ncols=6, frameon=False,
                  fontsize=10, title_fontsize=10, alignment="left")
    figure.savefig(path, dpi=config["figure"]["overview_dpi"], facecolor="white")


def dot_positions(labels: np.ndarray, hands: np.ndarray, label_order: list[str], hand_offsets: dict[str, float],
                  jitter: float, rng: np.random.Generator) -> np.ndarray:
    """x of each dot: its label's place, its hand type's sideways offset, and random jitter.

    Raises on a label or hand type outside the lists, so a touch can never go undrawn.
    """
    place = {label: float(i) for i, label in enumerate(label_order)}
    unknown = (set(labels) - set(place)) | (set(hands) - set(hand_offsets))
    if unknown:
        raise ValueError(f"Touches with a label or hand type the dot figures do not list: {sorted(unknown)}")
    base = np.array([place[label] + hand_offsets[hand] for label, hand in zip(labels, hands)], dtype=float)
    return base + rng.uniform(-jitter, jitter, len(base))


def dimension_y_limits(config: dict[str, Any], touches: Touches) -> dict[str, tuple[float, float]]:
    """One y-range per dimension, shared by all its dot figures."""
    top = config["dots"]["y_top_margin"]
    return {d["key"]: (0.0, float(touches.valid[f"measured_{d['key']}"].max()) * top) for d in config["dimensions"]}


def _draw_dots(ax: Any, dimension: dict[str, Any], valid: pd.DataFrame, y_limits: tuple[float, float],
               config: dict[str, Any], size: float, alpha: float, tick_size: float) -> None:
    """Dots, the stepped instructed line if the labels have numbers, and n per label under the axis."""
    dots = config["dots"]
    key = dimension["key"]
    labels = valid[f"label_{key}"].to_numpy(dtype=object)
    hands = valid[f"label_{dots['hand_dimension']}"].to_numpy(dtype=object)
    label_order = [label["value"] for label in dimension["labels"]]
    offsets = {hand["value"]: hand["offset"] for hand in dots["hand_types"]}
    x = dot_positions(labels, hands, label_order, offsets, dots["jitter"], np.random.default_rng(dots["seed"]))
    y = valid[f"measured_{key}"].to_numpy(dtype=float)
    n_drawn = 0
    for hand in dots["hand_types"]:
        chosen = hands == hand["value"]
        ax.scatter(x[chosen], y[chosen], s=size, c=hand["colour"], marker=hand["marker"], alpha=alpha, linewidths=0, zorder=2)
        n_drawn += int(chosen.sum())
    if n_drawn != len(valid):
        raise AssertionError(f"{n_drawn} dots drawn for {len(valid)} touches")
    nominals = [label["nominal"] for label in dimension["labels"]]
    if any(value is not None for value in nominals):
        if any(value is None for value in nominals):
            raise ValueError(f"{key}: some labels have a nominal value and some do not")
        ax.stairs(nominals, np.arange(len(nominals) + 1) - 0.5, baseline=None, color="black", linewidth=1.3, zorder=3)
    ticks = [f"{label['short']}\nn = {int((labels == label['value']).sum())}" for label in dimension["labels"]]
    ax.set_xticks(range(len(ticks)), ticks)
    ax.tick_params(axis="x", labelsize=tick_size, length=0)
    ax.tick_params(axis="y", labelsize=tick_size)
    ax.set_xlim(-0.55, len(ticks) - 0.45)
    ax.set_ylim(*y_limits)
    ax.yaxis.set_major_locator(MultipleLocator(dimension["tick_step"]))
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _dot_legend_handles(config: dict[str, Any], dimension: dict[str, Any], valid: pd.DataFrame) -> list[Line2D]:
    dots = config["dots"]
    hands = valid[f"label_{dots['hand_dimension']}"]
    handles = []
    for hand in dots["hand_types"]:
        n = int((hands == hand["value"]).sum())
        if n:
            handles.append(Line2D([], [], linestyle="none", marker=hand["marker"], markersize=6, markerfacecolor=hand["colour"],
                                  markeredgewidth=0, label=f"{hand['text']}: n = {n}"))
    if dimension["labels"][0]["nominal"] is not None:
        handles.append(Line2D([], [], color="black", linewidth=1.3, label=f"instructed value, in {dimension['unit']}"))
    return handles


def draw_dot_figure(config: dict[str, Any], dimension: dict[str, Any], neuron: str, contact_type: str, valid: pd.DataFrame,
                    invalid: pd.DataFrame, y_limits: tuple[float, float], path: Path) -> None:
    """One neuron x contact type x dimension: one dot per valid touch, in the style of the labelled-rhythm figure."""
    dots = config["dots"]
    figure = Figure(figsize=(10.5, 5.2))
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.075, 0.175, 0.645, 0.65))
    _draw_dots(ax, dimension, valid, y_limits, config, dots["size"], dots["alpha"], 10)
    ax.set_xlabel(dimension["dots_axis_text"], fontsize=11)
    ax.set_ylabel(dimension["axis_text"][contact_type], fontsize=10.5 if len(dimension["axis_text"][contact_type]) < 45 else 9.5)
    figure.text(0.075, 0.955, f"{neuron} × {contact_type}: {dimension['title']}", fontsize=14, fontweight="bold")
    figure.text(0.075, 0.905, f"n = {len(valid)} valid touches, one dot each", fontsize=10.5)
    figure.legend(handles=_dot_legend_handles(config, dimension, valid), title="Hand type", loc="upper left",
                  bbox_to_anchor=(0.735, 0.83), frameon=False, fontsize=10, title_fontsize=10, alignment="left")
    figure.text(0.742, 0.175, _left_out_text(len(invalid)), fontsize=9.5, color="#444444", va="bottom")
    figure.savefig(path, dpi=config["figure"]["dpi"], facecolor="white")


def draw_dot_overview(config: dict[str, Any], dimension: dict[str, Any], touches: Touches, y_limits: tuple[float, float],
                      path: Path) -> None:
    """All 22 neuron x contact types of one dimension as dots, on one y-range."""
    dots = config["dots"]
    n_rows = len(touches.neurons)
    height = 2.0 * n_rows + 1.3
    figure = Figure(figsize=(14, height))
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_rows, len(touches.contact_types), squeeze=False,
                           gridspec_kw={"left": 0.06, "right": 0.99, "top": 1 - 1.1 / height, "bottom": 0.035,
                                        "hspace": 0.5, "wspace": 0.09})
    for row, neuron in enumerate(touches.neurons):
        for column, contact_type in enumerate(touches.contact_types):
            ax = axes[row, column]
            valid = _unit(touches.valid, neuron, contact_type)
            _draw_dots(ax, dimension, valid, y_limits, config, dots["overview_size"], dots["alpha"], 8.5)
            ax.set_title(f"{neuron} × {contact_type}, n = {len(valid)}", fontsize=10.5, loc="left", pad=3)
            if column == 0:
                ax.set_ylabel(f"{dimension['title'].capitalize()} ({dimension['unit']})", fontsize=9.5)
    figure.suptitle(f"All 22 neuron × contact types: {dimension['title']}, one dot per valid touch", x=0.06, ha="left",
                    fontsize=15, fontweight="bold", y=0.995)
    figure.legend(handles=_dot_legend_handles(config, dimension, touches.valid),
                  title=f"Hand type, with n over all 22. Under each panel: {dimension['dots_axis_text'].lower()}, with n per label.",
                  loc="upper left", bbox_to_anchor=(0.055, 1 - 0.35 / height), ncols=4, frameon=False, fontsize=10,
                  title_fontsize=10, alignment="left")
    figure.savefig(path, dpi=config["figure"]["overview_dpi"], facecolor="white")


def _left_out_text(n_invalid: int) -> str:
    if n_invalid == 0:
        return "Left out: no invalid touches"
    return f"Left out: {n_invalid} invalid touch{'' if n_invalid == 1 else 'es'}"


def _number(value: float) -> str:
    return f"{value:g}"


# ---------------------------------------------------------------------- page and README
def figure_name(neuron: str, contact_type: str, dimension_key: str) -> str:
    return f"{neuron}_{contact_type}_{dimension_key}.png"


def write_index(config: dict[str, Any], touches: Touches, folder: Path) -> Path:
    """The offline selector page. Generated here, never written by hand."""
    dimension_keys = [dimension["key"] for dimension in config["dimensions"]]
    state = {"neurons": touches.neurons, "contacts": touches.contact_types, "dimensions": dimension_keys,
             "folder": str(folder).replace("/", "\\"), "dots_folder": config["output"]["dots_folder"]}
    background = config["colours"]["background"]
    page = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Instructed labels against measured values</title><style>
body { font-family: Arial, sans-serif; margin: 0; color: #222; background: BACKGROUND; }
header { position: sticky; top: 0; background: BACKGROUND; padding: 10px 18px; border-bottom: 1px solid #bbb; z-index: 2; }
h1 { font-size: 18px; margin: 0 0 8px; }
label { font-size: 14px; margin-right: 12px; }
select, button { font-size: 14px; padding: 3px 6px; }
main { padding: 14px 18px; }
img { display: block; width: 100%; max-width: 1200px; height: auto; background: #fff; border: 1px solid #bbb; }
#path { font-family: Consolas, monospace; font-size: 12px; color: #444; margin: 0 0 8px; word-break: break-all; }
p.note { font-size: 13px; margin: 8px 0 0; max-width: 980px; line-height: 1.35; }
</style></head><body><header><h1>Instructed labels against measured values</h1>
<label>Style <select id="style"><option value="dots">Dots</option><option value="histogram">Histogram</option></select></label>
<label>Show <select id="view"><option value="one">One neuron × contact type</option><option value="all">All 22 neuron × contact types</option></select></label>
<label>Neuron <select id="neuron"></select></label><label>Contact type <select id="contact"></select></label><label>Dimension <select id="dimension"></select></label>
<button id="previous">Previous</button> <button id="next">Next</button>
<p class="note" id="note"></p>
</header><main><div id="path"></div><img id="image" alt=""></main><script>
const state = STATE;
const [style, view, neuron, contact, dimension] = ['style', 'view', 'neuron', 'contact', 'dimension'].map(id => document.getElementById(id));
const note = document.getElementById('note');
const notes = {
  dots: 'One dot per valid touch, above the label the toucher was instructed. Colour and sideways offset show the hand type. All figures of a dimension share the y-range. The black line is the instructed speed. README.md explains the folder.',
  histogram: 'Each bar counts single touches in one bin of the measured value, stacked by what the toucher was instructed. All figures of a dimension share bins and x-range; the y-axis differs. README.md explains the folder.'
};
const image = document.getElementById('image');
const path = document.getElementById('path');
function fill(select, items) {
  for (const item of items) {
    const option = document.createElement('option');
    option.value = item;
    option.textContent = item;
    select.appendChild(option);
  }
}
fill(neuron, state.neurons); fill(contact, state.contacts); fill(dimension, state.dimensions);
function currentName() {
  const prefix = style.value === 'dots' ? state.dots_folder + '/' : '';
  if (view.value === 'all') return prefix + 'overview_' + dimension.value + '.png';
  return prefix + neuron.value + '_' + contact.value + '_' + dimension.value + '.png';
}
function show() {
  neuron.disabled = view.value === 'all';
  contact.disabled = view.value === 'all';
  const name = currentName();
  image.src = name;
  image.alt = name;
  note.textContent = notes[style.value];
  path.textContent = state.folder + '\\\\' + name.split('/').join('\\\\');
}
for (const select of [style, view, neuron, contact, dimension]) select.addEventListener('change', show);
function step(offset) {
  const pairs = [];
  for (const c of state.contacts) for (const n of state.neurons) pairs.push([n, c]);
  const here = pairs.findIndex(([n, c]) => n === neuron.value && c === contact.value);
  const [n, c] = pairs[(here + offset + pairs.length) % pairs.length];
  neuron.value = n; contact.value = c; show();
}
document.getElementById('previous').addEventListener('click', () => step(-1));
document.getElementById('next').addEventListener('click', () => step(1));
document.addEventListener('keydown', event => {
  if (event.target.tagName === 'SELECT') return;
  if (event.key === 'ArrowLeft') step(-1);
  if (event.key === 'ArrowRight') step(1);
});
show();
</script></body></html>
""".replace("BACKGROUND", background).replace("STATE", json.dumps(state))
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def _label_totals(config: dict[str, Any], touches: Touches) -> pd.DataFrame:
    rows = []
    for dimension in config["dimensions"]:
        key = dimension["key"]
        text = {label["value"]: label["text"] for label in dimension["labels"]}
        text[NO_LABEL] = NO_LABEL
        for category in categories_of(dimension):
            row = {"dimension": key, "label": text[category]}
            for contact_type in touches.contact_types:
                row[f"valid {contact_type}"] = int(((touches.valid["contact_type"] == contact_type)
                                                    & (touches.valid[f"label_{key}"] == category)).sum())
                row[f"lost {contact_type}"] = int(((touches.invalid["contact_type"] == contact_type)
                                                   & (touches.invalid[f"label_{key}"] == category)).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _lost_per_unit(config: dict[str, Any], touches: Touches) -> pd.DataFrame:
    """Invalid touches per neuron x contact type, most first, with how many are whole hand and the top speed."""
    speed = next(d for d in config["dimensions"] if d["key"] == "velocity")["labels"][-1]
    rows = []
    for (neuron, contact_type), part in touches.invalid.groupby(["neuron_id", "contact_type"]):
        rows.append({"neuron × contact type": f"{neuron} × {contact_type}", "lost": len(part),
                     "valid": len(_unit(touches.valid, neuron, contact_type)),
                     "lost, whole hand": int((part["label_area"] == "whole hand").sum()),
                     f"lost, {speed['text']}": int((part["label_velocity"] == speed["value"]).sum())})
    return pd.DataFrame(rows).sort_values("lost", ascending=False)


def _markdown_table(table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + " --- |" * len(table.columns)]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False))
    return "\n".join(lines)


def figure_level(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per figure: the figure-level columns of the summary, which repeat on each of its rows."""
    columns = ["neuron_id", "contact_type", "dimension", "unit", "medians_rise_in_label_order",
               "largest_median_drop_between_neighbours", "largest_drop_in_bin_widths", "largest_drop_between",
               "lowest_highest_p10_p90_overlap"]
    return summary[columns].drop_duplicates(["neuron_id", "contact_type", "dimension"]).reset_index(drop=True)


def _order_tally(figures: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for dimension in config["dimensions"]:
        chosen = figures[figures["dimension"] == dimension["key"]]
        counts = chosen["medians_rise_in_label_order"].value_counts()
        rows.append({"dimension": dimension["key"], "medians rise": int(counts.get("yes", 0)),
                     "medians do not rise": int(counts.get("no", 0)),
                     "one label only": int(counts.get("one label only", 0))})
    return pd.DataFrame(rows)


def _ranked_lists(figures: pd.DataFrame, summary: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Largest median drops and largest overlaps, ranked: no threshold decides what counts."""
    drops = figures.dropna(subset=["largest_drop_in_bin_widths"]).sort_values("largest_drop_in_bin_widths", ascending=False)
    lines_drop = [  # every figure whose medians fall somewhere, largest fall first
        f"- {r.neuron_id} × {r.contact_type}, {r.dimension}: median falls {r.largest_median_drop_between_neighbours:.2f} {r.unit} "
        f"({r.largest_drop_in_bin_widths:.2f} bins) from {r.largest_drop_between}"
        for r in drops.itertuples()]
    overlaps = figures.dropna(subset=["lowest_highest_p10_p90_overlap"]).sort_values("lowest_highest_p10_p90_overlap", ascending=False)
    lines_overlap = []
    for r in overlaps.head(TOP_N_LISTED).itertuples():
        labelled = summary[(summary["neuron_id"] == r.neuron_id) & (summary["contact_type"] == r.contact_type)
                           & (summary["dimension"] == r.dimension) & (summary["label"] != NO_LABEL)
                           & (summary["n_valid_touches"] > 0)]
        first, last = labelled.iloc[0], labelled.iloc[-1]
        lines_overlap.append(
            f"- {r.neuron_id} × {r.contact_type}, {r.dimension}: {r.lowest_highest_p10_p90_overlap:.0%} overlap between "
            f"{first['label']} (n={first['n_valid_touches']}, {first['p10']:.2f} to {first['p90']:.2f}) and "
            f"{last['label']} (n={last['n_valid_touches']}, {last['p10']:.2f} to {last['p90']:.2f}) {r.unit}")
    return lines_drop, lines_overlap


def write_readme(config: dict[str, Any], touches: Touches, bins: dict[str, dict[str, Any]], summary: pd.DataFrame,
                 folder: Path) -> Path:
    """README.md, with every number taken from this run."""
    figures = figure_level(summary)
    tally = _order_tally(figures, config)
    n_rise = int(tally["medians rise"].sum())
    n_not = int(tally["medians do not rise"].sum())
    n_one = int(tally["one label only"].sum())
    drops, overlaps = _ranked_lists(figures, summary)
    if len(drops) != n_not:
        raise AssertionError(f"{n_not} figures do not rise but {len(drops)} have a fall: a tie needs its own wording")
    one_label = figures[figures["medians_rise_in_label_order"] == "one label only"]
    one_label_text = "; ".join(f"{r.neuron_id} × {r.contact_type}, {r.dimension}" for r in one_label.itertuples())
    lost = _lost_per_unit(config, touches)
    totals = _label_totals(config, touches)
    n_no_label = int(sum((touches.valid[f"label_{d['key']}"] == NO_LABEL).sum() for d in config["dimensions"]))
    velocity_edges = bins["velocity"]["edges"]
    example_low, example_high = velocity_edges[1], velocity_edges[2]
    example_value = (example_low + example_high) / 2
    bin_rows = []
    for dimension in config["dimensions"]:
        b = bins[dimension["key"]]
        bin_rows.append({"dimension": dimension["key"], "bin width": f"{_number(b['width'])} {dimension['unit']}",
                         "number of bins": len(b["edges"]) - 1,
                         "first bin": f"{b['edges'][0]:.3f} to {b['edges'][1]:.3f}",
                         "x-range": f"{b['edges'][0]:.3f} to {b['edges'][-1]:.3f}",
                         "box anchor, tap": f"{b['anchors']['tap']:.3f}", "box anchor, stroke": f"{b['anchors']['stroke']:.3f}",
                         "stroke edges shifted from stroke boxes by": f"{b['anchors']['stroke'] - b['anchor']:.3f}"})
    text = f"""# Instructed labels against measured values

**Question.** Does what the toucher was instructed to do land roughly where it should on what was actually measured?

**What a figure shows.** One figure is one neuron × contact type and one touch dimension. Each bar counts single touches whose measured value falls in that bin. The colours inside a bar are the instructed label of that same dimension, lightest for the lowest label, darkest for the highest.

**Worked example.** A tap with a measured {config["dimensions"][0].get("readme_tap_words", "approach velocity")} of {example_value:.1f} mm/s goes in the bin from {example_low:.2f} to {example_high:.2f} mm/s. If the toucher was instructed 9 cm/s, it adds 1 to the 9 cm/s part of that bar.

## Files

- `<neuron>_<contact type>_<dimension>.png`: the 66 figures (11 neurons × tap, stroke × velocity, depth, area).
- `{config['output']['dots_folder']}/`: the same 66 and 3 overviews as dots: one dot per valid touch above its instructed label, coloured and offset by hand type, on one y-range per dimension, with a black stepped line at the instructed speed on velocity only.
- `index.html`: menus to go through the figures, one at a time, in either style (dots first). It works offline.
- `{config['output']['summary_csv_name']}`: one row per neuron × contact type × dimension × label.
- `overview_velocity.png`, `overview_depth.png`, `overview_area.png`: all 22 neuron × contact types of one dimension, with the same bins.
- `{config['output']['labels_table_name']}`: the label of each of the 7156 touches, as read from the merged session CSVs.

Code: `src/analysis/touch_response_curves/figures/touch_labels_vs_measured.py`, launcher `scripts/run_touch_labels_vs_measured.py`, config `{config["output"].get("config_name", "configs/touch_labels_vs_measured.yaml")}`.

## The labels

They come from the merged session CSVs (`3_merged/<session>/<session>_semicontrolled_aggregated_session.csv`), joined one-to-one on neuron, block, trial and touch, with every touch accounted for.

- Velocity: column `speed_metadata`, values 1, 3, 9, 18 and 24. They are speeds in cm/s, so the figures mark them at 10, 30, 90, 180 and 240 mm/s. A figure marks only the speeds it holds.
- Depth: column `force_metadata`, values light, moderate, strong. The label is an instructed force, not a depth, and has no number, so nothing is marked on the axis.
- Area: column `contact_area_metadata`, values one finger tip, two finger pads, whole hand. These have no number either. Only ST14-01 has two finger pads.

{config["dimensions"][0].get("readme_definition", "Velocity is the new velocity only: approach speed over the 100 ms before contact for taps, speed along the skin for strokes.")} Depth and area stay separate.

Valid touches with no label: {n_no_label} across the three dimensions. They would appear as a grey hatched "no label" part.

Counts per label over all neurons, with the invalid touches each label lost. A valid touch has depth, area and {config["dimensions"][0].get("readme_velocity_word", "new velocity")} all above 0.

{_markdown_table(totals)}

The lost touches are not spread evenly, so some labels are thinner on some neurons. These are the neuron × contact types that lost any touch:

{_markdown_table(lost)}

## Bins: a choice to confirm

Your heatmaps' similarity boxes use two dimensions at a time; each figure here uses one. On one dimension they are {_number(bins['velocity']['width'])} mm/s, {_number(bins['depth']['width'])} mm and {_number(bins['area']['width'])} mm² wide, and each box starts half a width after the one before, so they overlap. A touch can sit in two boxes, and a count would then count it twice. These figures therefore use every second box: the same widths, without overlap, so each touch is counted once. Each figure's stacked total is asserted equal to its number of valid touches. There is no minimum number of touches per bin.

One difference to know about. The heatmaps anchor their boxes separately for tap and stroke, on the lowest valid value of that contact type. You also asked for the same bin edges across all figures of a dimension, and both cannot hold for both contact types. Here all figures use the lower anchor, which is tap's on all three dimensions. So tap bins are exactly every second tap box, and stroke bins have the box widths but are shifted from the stroke boxes by the amount in the last column:

{_markdown_table(pd.DataFrame(bin_rows))}

The first box is centred on the lowest measured value, so the first bin reaches below zero, although no touch is there. All figures of a dimension have the same bin edges and the same x-range, so they can be compared; the y-axis varies per figure.

## Do the medians rise in label order?

Described only: no threshold says where a label is supposed to land. A figure counts as rising when each label's median is strictly above the one before it, among labels that have touches there. Medians of labels with few touches move easily, so read them with the printed n.

Out of 66 figures, {n_rise} rise, {n_not} do not, and {n_one} have only one label, so there is nothing to compare.

{_markdown_table(tally)}

Only one label: {one_label_text}.

Every figure whose medians do not rise, largest fall in median between neighbouring labels first:

{chr(10).join(drops)}

Largest overlap of the 10th to 90th percentile ranges of the lowest and highest label, as shared length over combined length:

{chr(10).join(overlaps)}

These rankings cover all figures, including labels with very few touches. Nothing here says anything about kinds of neuron.

## Summary table columns

`p10`, `median` and `p90` are the 10th percentile, median and 90th percentile of the measured value, in `unit`, for that label's valid touches. `n_invalid_touches_lost` is that label's touches that failed the validity rule; such a label can have 0 valid touches and blank percentiles. The last five columns describe the whole figure and repeat on each of its rows. `largest_drop_in_bin_widths` is blank when no median falls.
"""
    path = folder / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------- figures stage
def write_figures_stage(config: dict[str, Any]) -> dict[str, Any]:
    """All outputs of the figures stage. Raises unless all figures hold all valid touches."""
    folder = Path(config["output"]["folder"])
    touches = load_touches(config)
    bins = dimension_bins(config, touches)
    n_written = 0
    for neuron in touches.neurons:
        for contact_type in touches.contact_types:
            valid = _unit(touches.valid, neuron, contact_type)
            invalid = _unit(touches.invalid, neuron, contact_type)
            for dimension in config["dimensions"]:
                counts = draw_figure(config, dimension, neuron, contact_type, valid, invalid, bins[dimension["key"]]["edges"],
                                     folder / figure_name(neuron, contact_type, dimension["key"]))
                if counts.to_numpy().sum() != len(valid):
                    raise AssertionError(f"{neuron} {contact_type} {dimension['key']}: total differs from {len(valid)}")
                n_written += 1
    expected = len(touches.neurons) * len(touches.contact_types) * len(config["dimensions"])
    dots_folder = folder / config["output"]["dots_folder"]
    dots_folder.mkdir(exist_ok=True)
    y_limits = dimension_y_limits(config, touches)
    for neuron in touches.neurons:
        for contact_type in touches.contact_types:
            valid = _unit(touches.valid, neuron, contact_type)
            invalid = _unit(touches.invalid, neuron, contact_type)
            for dimension in config["dimensions"]:
                draw_dot_figure(config, dimension, neuron, contact_type, valid, invalid, y_limits[dimension["key"]],
                                dots_folder / figure_name(neuron, contact_type, dimension["key"]))
    for dimension in config["dimensions"]:
        draw_dot_overview(config, dimension, touches, y_limits[dimension["key"]], dots_folder / f"overview_{dimension['key']}.png")
    if n_written != expected:
        raise AssertionError(f"{n_written} figures != {expected}")
    for dimension in config["dimensions"]:
        draw_overview(config, dimension, touches, bins[dimension["key"]]["edges"], folder / f"overview_{dimension['key']}.png")
    summary = summarise(config, touches, bins)
    summary.to_csv(folder / config["output"]["summary_csv_name"], index=False, encoding="utf-8-sig")
    write_index(config, touches, folder)
    write_readme(config, touches, bins, summary, folder)
    return {"touches": touches, "bins": bins, "summary": summary, "n_figures": n_written}
