"""Check what the figures of all 13 outcomes drew against the raw tables, independently of the drawing code.

Reads each figure's record of what it drew and the PNG itself, and works out every expected value
again from the tables with pandas: printed numbers, levels, colours in pixels, points, curves, counts
and the shares of the triangles. Nothing from ``all_outcomes_data`` is used except the column names of
the score under test and the list of outcomes the figures ignore, so a mistake in the figure code cannot hide here. Curves share only the shape
functions.

Usage, with ``PYTHONPATH=src``, once per version:

    python -m analysis.touch_response_curves.figures.all_outcomes_claim_check training_average
    python -m analysis.touch_response_curves.figures.all_outcomes_claim_check overall_average

Writes <version>\\checks\\claim_check_report.txt and exits non-zero on any failure.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.image import imread

from analysis.touch_response_curves.curve_shapes import CURVE_SHAPES
from analysis.touch_response_curves.figures.all_outcomes_data import EXCLUDED_MAP_OUTCOMES, MAP_SCORES, N_TABLE_MAP_SETS
from analysis.touch_response_curves.figures.figure_run_settings import SETTINGS

_KEY = ["neuron_id", "contact_type", "outcome", "dimension"]
_EDGES = (0.10, 0.25, 0.50)
_BANDS = ("0–10%", "10–25%", "25–50%", "over 50%")
_NOT_COMPUTABLE = "not computable"
_FLAT = "flat"
_BELOW = "below 0"
_FILLS = {
    _NOT_COMPUTABLE: "#E6E6E6",
    _FLAT: "#FFFFFF",
    _BELOW: "#E69F00",
    "0–10%": "#BDBDBD",
    "10–25%": "#56B4E9",
    "25–50%": "#0072B2",
    "over 50%": "#0A2F4E",
}
_LINE_COLORS = {
    _FLAT: "#BDBDBD",
    _BELOW: "#E69F00",
    "0–10%": "#BDBDBD",
    "10–25%": "#56B4E9",
    "25–50%": "#0072B2",
    "over 50%": "#0A2F4E",
}
_LINE_WIDTHS = {_FLAT: 0.5, _BELOW: 0.7, "0–10%": 0.5, "10–25%": 0.8, "25–50%": 1.2, "over 50%": 1.7}
_NOUNS = {"linear": "a straight line", "logarithmic": "a logarithmic curve", "quadratic": "a quadratic", "exponential": "an exponential", "sigmoid": "a sigmoid"}
_NUMBER = r"−?\d+\.\d"
_FORBIDDEN = re.compile(r"\b(cells?|leaks?|leakage|neuron types?)\b|_|\bP15\b|\bP02\b|\bP04\b|\bP11\b", re.IGNORECASE)
_NUMERIC_TOLERANCE = 1e-6
_MIN_FILL_SHARE = 0.30
_LOWEST_PRINTED = -1.0
_BELOW_LOWEST_TEXT = "below −100"
_NEGATIVE_PERCENT = re.compile(r"−(\d+(?:\.\d+)?)%")
_N_OUTCOMES = 13
_N_PAGES = 5
_N_CURVE_SETS = 858
_IGNORED_WORD = re.compile(r"coverage.matched", re.IGNORECASE)


class Checks:
    """Counts checks per name and keeps every failure, so one report shows them all."""

    def __init__(self) -> None:
        self.passed: Counter = Counter()
        self.failures: list[str] = []

    def that(self, condition: bool, name: str, detail: object = "") -> None:
        if condition:
            self.passed[name] += 1
        else:
            self.failures.append(f"{name}: {detail}")


def text_of(value: float) -> str:
    """Return a percent with one decimal and a true minus sign, never -0.0, written apart from the figures' code."""
    number = round(100.0 * value + 0.0, 10)
    text = f"{number:.1f}"
    if float(text) == 0:
        text = "0.0"
    return text.replace("-", "−")


def prediction_text(value: float) -> str:
    return _BELOW_LOWEST_TEXT if value < _LOWEST_PRINTED else text_of(value)


def x_text(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    return text.replace("-", "−")


class Raw:
    """The raw tables, read here with no help from the drawing code."""

    def __init__(self, firing_dir: Path, map_dir: Path, map_score) -> None:
        self.map_score = map_score
        self.firing = pd.read_csv(firing_dir / "curve_summary.csv", encoding="utf-8")
        self.firing_fits = pd.read_parquet(firing_dir / "curve_fits.parquet")
        map_table = pd.read_csv(map_dir / "curve_summary.csv", encoding="utf-8")
        if len(map_table) != N_TABLE_MAP_SETS or (SETTINGS.tables_hold_excluded_outcomes and not set(EXCLUDED_MAP_OUTCOMES) <= set(map_table["outcome"])):
            raise ValueError(f"The map table changed: {len(map_table)} rows")
        self.map = map_table[~map_table["outcome"].isin(EXCLUDED_MAP_OUTCOMES)]
        map_fits = pd.read_parquet(map_dir / "curve_fits.parquet")
        self.map_fits = map_fits[~map_fits["outcome"].isin(EXCLUDED_MAP_OUTCOMES)]
        self.firing_meta = json.load(open(firing_dir / "run_meta.json", encoding="utf-8"))["config"]
        self.map_meta = json.load(open(map_dir / "run_meta.json", encoding="utf-8"))["config"]
        touches = pd.read_csv(self.firing_meta["input"]["touch_table_path"])
        groups = pd.read_csv(self.map_meta["input"]["groups_outcomes_path"])
        self.points = {}
        for meta_dimension in self.firing_meta["dimensions"]:
            for meta_outcome in self.firing_meta["outcomes"]:
                for contact in ("tap", "stroke"):
                    unit = touches[touches["contact_type"] == contact]
                    x_name = meta_dimension["columns"][contact]
                    good = unit[meta_outcome["column"]].notna() & unit[x_name].notna() & (unit[x_name] > 0)
                    for neuron, of_neuron in unit[good].groupby("neuron_id"):
                        self.points[(neuron, contact, meta_outcome["key"], meta_dimension["key"])] = (
                            of_neuron[x_name].to_numpy(float),
                            of_neuron[meta_outcome["column"]].to_numpy(float),
                        )
        for meta_dimension in self.map_meta["dimensions"]:
            for meta_outcome in self.map_meta["outcomes"]:
                column = meta_outcome["column"]
                if column in EXCLUDED_MAP_OUTCOMES:
                    continue
                good = groups[groups[column].notna()]
                for (neuron, contact), unit in good.groupby(["session_id", "gesture"]):
                    self.points[(neuron, contact, column, meta_dimension["key"])] = (
                        unit[meta_dimension["column"]].to_numpy(float),
                        unit[column].to_numpy(float),
                    )
        self.rows = {}
        for part, table, fits in (("firing", self.firing, self.firing_fits), ("map", self.map, self.map_fits)):
            fits_by_key = {key: frame for key, frame in fits.groupby(_KEY, sort=False)}
            for row in table.to_dict("records"):
                key = tuple(row[column] for column in _KEY)
                self.rows[key] = {"part": part, "row": row, "fits": fits_by_key[key]}
        self.phrases = self.firing_meta["sentences"]["behaviour_phrases"]
        self.dimension_info = {item["key"]: item for item in self.firing_meta["dimensions"]}

    def prediction(self, key: tuple) -> float | None:
        entry = self.rows[key]
        row = entry["row"]
        if not row["is_scored"]:
            return None
        return float(row["best_shape_held_out_r2"] if entry["part"] == "firing" else row[self.map_score.summary_column])

    def level(self, key: tuple) -> str:
        row = self.rows[key]["row"]
        if not row["is_scored"]:
            return _NOT_COMPUTABLE
        if row["best_shape_is_flat"]:
            return _FLAT
        score = self.prediction(key)
        if score < 0:
            return _BELOW
        return _BANDS[sum(score >= edge for edge in _EDGES)]

    def closest(self, key: tuple) -> tuple[str, float, float, float]:
        """Return the non-flat shape with the highest fit among those scored, its fit and two predictions.

        Firing has one prediction, returned twice.
        """
        entry = self.rows[key]
        fits = entry["fits"]
        first, second = ("held_out_r2_mean", "held_out_r2_mean") if entry["part"] == "firing" else (
            "prediction_training_average", "prediction_overall_average",
        )
        others = fits[(fits["shape"] != _FLAT) & fits["fitted_r2"].notna() & fits[first].notna()]
        best = others.loc[others["fitted_r2"].idxmax()]
        return str(best["shape"]), float(best["fitted_r2"]), float(best[first]), float(best[second])


def curve_at(entry_fits: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    fit = entry_fits[entry_fits["is_named_shape"]].iloc[0]
    shape = next(item for item in CURVE_SHAPES if item.name == fit["shape"])
    parameters = [float(fit[f"parameter_{name}"]) for name in shape.parameter_names]
    with np.errstate(over="ignore", invalid="ignore"):
        return shape.raw_function(np.asarray(x, dtype=float), *parameters)


def fill_share(image: np.ndarray, box: list[float], color: str) -> float:
    """Return the share of a box's inner pixels that have exactly this colour, within rounding."""
    left, top, right, bottom = (int(round(value)) for value in box)
    inner = image[top + 3 : bottom - 3, left + 3 : right - 3, :3]
    if inner.size == 0:
        raise ValueError(f"Empty box {box}")
    return float(np.mean(np.all(np.abs(inner - np.array(to_rgb(color))) < 0.02, axis=2)))


def has_color(image: np.ndarray, box: list[float], color: str, tolerance: float = 0.04) -> bool:
    left, top, right, bottom = (int(round(value)) for value in box)
    inner = image[top : bottom, left : right, :3]
    return bool(np.any(np.all(np.abs(inner - np.array(to_rgb(color))) < tolerance, axis=2)))


def check_texts(checks: Checks, texts: list[str], where: str) -> None:
    for text in texts:
        checks.that(_FORBIDDEN.search(text) is None, "no internal label or forbidden word on a figure", f"{where}: {text!r}")


def check_panel(checks: Checks, raw: Raw, panel: dict, image: np.ndarray, where: str) -> None:
    key = (panel["neuron"], panel["contact_type"], panel["outcome"], panel["dimension"])
    entry = raw.rows[key]
    row = entry["row"]
    part = entry["part"]
    word = "touches" if part == "firing" else "groups"
    n_expected = int(row["n_touches"] if part == "firing" else row["n_groups"])
    level = raw.level(key)
    lines = panel["lines"]
    checks.that(panel["foot"][0] == f"n = {n_expected} {word}", "printed n", f"{where} {key} {panel['foot'][0]}")
    checks.that(fill_share(image, panel["chip_box"], _FILLS[level]) >= _MIN_FILL_SHARE, "panel square has the colour of its level, in pixels", f"{where} {key} {level}")
    if level == _NOT_COMPUTABLE:
        checks.that(lines[0] == "no result" and n_expected == 0 and panel["n_scatter"] == 0, "not computable shown as no result, n 0", f"{where} {key}")
        checks.that(key[0] == "ST13-02" and "mid_band" in key[2], "only ST13-02 mid band is not computable", key)
        joined = " ".join(lines[1:])
        checks.that(row["reason"].split(": ", 1)[1] == joined, "not computable states the table's reason", f"{key} {joined!r}")
        return

    phrase = raw.phrases[row["words"]].format(dimension=raw.dimension_info[key[3]]["label"])
    checks.that(lines[0] == phrase, "words match the table's behaviour words", f"{where} {key} {lines[0]!r}")
    prediction = raw.prediction(key)
    joined = " ".join(lines[1:])
    if part == "map":
        training = prediction_text(float(row["best_shape_prediction_training_average"]))
        overall = prediction_text(float(row["best_shape_prediction_overall_average"]))
    if row["best_shape_is_flat"]:
        shape, fit, closest_first, closest_second = raw.closest(key)
        if part == "map":
            expected = (
                f"predicts {training}% against the training average, {overall}% against the overall average; "
                f"{_NOUNS[shape]} fits {text_of(fit)}% of its own groups and predicts "
                f"{prediction_text(closest_first)}% and {prediction_text(closest_second)}% on the same two scores"
            )
        else:
            expected = (
                f"predicts {prediction_text(prediction)}%; {_NOUNS[shape]} fits {text_of(fit)}% of its own touches "
                f"and predicts {prediction_text(closest_first)}%"
            )
        checks.that(joined == expected, "flat wording, scores and closest curve", f"{where} {key} {joined!r} != {expected!r}")
        checks.that(float(np.ptp(panel["curve_y"])) == 0.0, "named flat drawn flat", key)
    elif part == "map":
        expected = (
            f"fits {text_of(float(row['best_shape_fitted_r2']))}% of its own groups "
            f"predicts {training}% against the training average and {overall}% against the overall average"
        )
        checks.that(joined == expected, "map panel prints fit and both predictions by name", f"{where} {key} {joined!r} != {expected!r}")
    else:
        checks.that(lines[1] == f"fits {text_of(float(row['best_shape_fitted_r2']))}% of its own {word}", "printed fit", f"{where} {key} {lines[1]}")
        checks.that(lines[2] == f"predicts {prediction_text(prediction)}% on unseen {word}", "printed prediction", f"{where} {key} {lines[2]}")
    raw_numbers = [float(item) for item in _NEGATIVE_PERCENT.findall(joined.replace(f"{_BELOW_LOWEST_TEXT}%", ""))]
    checks.that(all(item <= 100.0 for item in raw_numbers), "no raw number below −100% on a panel", f"{where} {key} {joined!r}")

    x, y = raw.points[key]
    checks.that(panel["n_scatter"] == x.size == n_expected, "points drawn equal table n", f"{key} {panel['n_scatter']} {x.size} {n_expected}")
    checks.that(
        math.isclose(panel["scatter_sum_x"], float(x.sum()), rel_tol=1e-9) and math.isclose(panel["scatter_sum_y"], float(y.sum()), rel_tol=1e-9, abs_tol=1e-9),
        "points drawn are the source table's points", key,
    )
    checks.that(panel["top_hist_total"] == n_expected and panel["right_hist_total"] == n_expected, "both histograms hold every point", key)
    predicted = curve_at(entry["fits"], x)
    r2 = 1.0 - float(np.sum((y - predicted) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    checks.that(abs(r2 - float(row["best_shape_fitted_r2"])) < _NUMERIC_TOLERANCE, "curve parameters reproduce the stored fit on the points", f"{key} {r2}")
    drawn = np.array(panel["curve_y"])
    checks.that(np.allclose(drawn, curve_at(entry["fits"], np.array(panel["curve_x"])), rtol=1e-9, atol=1e-9), "drawn line is the named curve", key)
    y_low, y_high = panel["y_limits"]
    checks.that(y_low <= y.min() and y.max() <= y_high and y_low <= drawn.min() and drawn.max() <= y_high, "axes hold all points and the whole curve", key)
    x_low, x_high = panel["x_limits"]
    checks.that(x_low <= x.min() and x.max() <= x_high, "axes hold all x", key)

    decimals = raw.dimension_info[key[3]]["range_decimals"]
    unit = raw.dimension_info[key[3]]["unit"]
    if row["gap_status"] == "gap_found":
        n_gap = int(row["gap_n_touches"] if part == "firing" else row["gap_n_groups"])
        expected_gap = f"few {word} {x_text(row['gap_lower_x'], decimals)}–{x_text(row['gap_upper_x'], decimals)} {unit}: {n_gap} of {n_expected}"
        checks.that(panel["foot"][1] == expected_gap, "printed sparse stretch", f"{key} {panel['foot'][1]!r} {expected_gap!r}")
        checks.that(
            panel["gap"] is not None and abs(panel["gap"][0] - row["gap_lower_x"]) < 1e-9 and abs(panel["gap"][1] - row["gap_upper_x"]) < 1e-9,
            "sparse band drawn at the table's limits", key,
        )
    else:
        checks.that(row["gap_status"] == "no_gap", "gap status known", key)
        checks.that(panel["gap"] is None and panel["foot"][1] == f"no sparse stretch of {word}", "no band and says so", key)


def check_result_a(checks: Checks, raw: Raw, manifest_dir: Path) -> dict:
    grids = sorted(manifest_dir.glob(f"*_all_{_N_OUTCOMES}_outcomes.json"))
    pages = sorted(path for path in manifest_dir.glob("*.json") if "_page" in path.name)
    checks.that(len(grids) == 22, "22 grids", len(grids))
    checks.that(len(pages) == 22 * _N_PAGES, "pages per neuron × contact type", len(pages))
    seen = set()
    grid_panels = {}
    below_shown = 0
    for path in grids:
        content = json.load(open(path, encoding="utf-8"))
        image = imread(content["figure"])
        checks.that(image.shape[1] == 1900, "456 pt wide at 300 dpi", path.name)
        for panel in content["panels"]:
            key = (panel["neuron"], panel["contact_type"], panel["outcome"], panel["dimension"])
            checks.that(key not in seen, "each curve set once among the grids", key)
            seen.add(key)
            check_panel(checks, raw, panel, image, path.name)
            below_shown += raw.level(key) == _BELOW
            grid_panels[key] = {name: value for name, value in panel.items() if name != "chip_box"}
        checks.that(len(content["panels"]) == _N_OUTCOMES * 3, "13 outcomes × 3 dimensions per grid", path.name)
        checks.that(content["map_score"] == raw.map_score.key, "figure belongs to this version", path.name)
        check_texts(checks, content["texts"], path.name)
        joined = "\n".join(content["texts"])
        for needed in (
            "Per touch: firing outcomes", "Per group: map outcomes", "describes the touches", "not directly comparable", _BELOW, _NOT_COMPUTABLE,
            f"Colours and bands of map outcomes use the prediction {raw.map_score.words}",
        ):
            checks.that(needed in joined, f"grid states: {needed}", path.name)
    checks.that(seen == set(raw.rows) and len(seen) == _N_CURVE_SETS, "grids hold all 858 curve sets", len(seen))
    checks.that(not any(key[2] in EXCLUDED_MAP_OUTCOMES for key in seen), "no ignored outcome is drawn", "")
    page_keys = Counter()
    for path in pages:
        content = json.load(open(path, encoding="utf-8"))
        image = imread(content["figure"])
        checks.that(image.shape[1] == 1900, "456 pt wide at 300 dpi", path.name)
        for panel in content["panels"]:
            key = (panel["neuron"], panel["contact_type"], panel["outcome"], panel["dimension"])
            page_keys[key] += 1
            checks.that(
                {name: value for name, value in panel.items() if name != "chip_box"} == grid_panels[key],
                "page panel equal to the grid's panel", f"{path.name} {key}",
            )
            level = raw.level(key)
            checks.that(fill_share(image, panel["chip_box"], _FILLS[level]) >= _MIN_FILL_SHARE, "page square has its level's colour, in pixels", f"{path.name} {key}")
        check_texts(checks, content["texts"], path.name)
        checks.that(
            f"Colours and bands of map outcomes use the prediction {raw.map_score.words}" in "\n".join(content["texts"]),
            "page states which score sets its colours", path.name,
        )
    checks.that(set(page_keys) == set(raw.rows) and set(page_keys.values()) == {1}, "pages hold each curve set exactly once", len(page_keys))
    return {"below_0_panels": below_shown}


def _normalised(raw: Raw, key: tuple, n: int) -> tuple[np.ndarray, np.ndarray]:
    row = raw.rows[key]["row"]
    grid = np.linspace(row["x_percentile_lower"], row["x_percentile_upper"], n)
    values = curve_at(raw.rows[key]["fits"], grid)
    span = np.ptp(values)
    return np.linspace(0, 1, n), (values - values.min()) / span if span > 0 else np.full(n, 0.5)


def check_grid_figure(checks: Checks, raw: Raw, path: Path, tallies: dict) -> None:
    content = json.load(open(path, encoding="utf-8"))
    image = imread(content["figure"])
    checks.that(image.shape[1] == 1900, "456 pt wide at 300 dpi", path.name)
    expected = {key for key in raw.rows if key[1] in content["contact_types"]}
    seen = {(c["neuron"], c["contact_type"], c["outcome"], c["dimension"]) for c in content["cells"]}
    checks.that(seen == expected and len(content["cells"]) == len(expected), "figure holds every curve set once", path.name)
    counts = Counter()
    for cell in content["cells"]:
        key = (cell["neuron"], cell["contact_type"], cell["outcome"], cell["dimension"])
        level = raw.level(key)
        counts[(raw.rows[key]["part"], level)] += 1
        if content["design"] == "curves":
            checks.that(fill_share(image, cell["box"], _FILLS[level]) >= _MIN_FILL_SHARE, "square has the colour of its level, in pixels", f"{path.name} {key} {level}")
            if level != _NOT_COMPUTABLE:
                px, py = _normalised(raw, key, len(cell["curve_x"]))
                checks.that(np.allclose(py, cell["curve_y"], atol=1e-9), "square's curve is the named curve", key)
        else:
            if level == _NOT_COMPUTABLE:
                checks.that(cell["icon"] is None, "not computable has no icon", key)
                continue
            row = raw.rows[key]["row"]
            checks.that(cell["icon"] == row["words"], "icon is the table's words", key)
            checks.that(cell["line_color"].lower() == _LINE_COLORS[level].lower() and cell["line_width"] == _LINE_WIDTHS[level], "icon colour and weight follow its level", f"{key} {level}")
            if level in ("10–25%", "25–50%", "over 50%"):
                checks.that(has_color(image, cell["box"], _LINE_COLORS[level]), "icon's colour is in the PNG", f"{path.name} {key}")
    check_texts(checks, [text for text in content["texts"]], path.name)
    joined = "\n".join(content["texts"])
    checks.that(content["map_score"] == raw.map_score.key, "figure belongs to this version", path.name)
    checks.that(f"Colours and bands of map outcomes use the prediction {raw.map_score.words}" in joined, "figure states which score sets its colours", path.name)
    checks.that("not directly comparable" in joined, "figure separates per touch and per group in words", path.name)
    scores = [raw.prediction(key) for key in raw.rows if raw.rows[key]["part"] == "map" and raw.rows[key]["row"]["best_shape_is_flat"]]
    lowest, highest = text_of(min(scores)), text_of(max(scores))
    wanted = f"it scores {lowest}%" if lowest == highest else f"{lowest}% to {highest}%"
    checks.that(wanted in joined, "printed flat scores", f"{path.name} {wanted}")
    n_below = sum(raw.level(key) == _BELOW for key in raw.rows)
    checks.that((n_below == 0) == ("none on this score" in joined.replace("\n", " ")), "legend says so when below 0 is empty", f"{path.name} {n_below}")
    n_no_change = sum(1 for key in raw.rows if raw.rows[key]["row"]["is_scored"] and str(raw.rows[key]["row"]["words"]).startswith("no change"))
    if content["design"] == "curves":
        checks.that(f"({n_no_change} curve sets)" in joined, "printed count of no-change curve sets", path.name)
    tallies[path.stem] = dict(sorted((f"{part} {level}", n) for (part, level), n in counts.items()))


def check_triangles(checks: Checks, raw: Raw, path: Path) -> None:
    content = json.load(open(path, encoding="utf-8"))
    check_texts(checks, content["texts"], path.name)
    joined = "\n".join(content["texts"])
    checks.that("below 0" in joined and "count as 0" in joined, "figure states how below 0 enters", path.name)
    checks.that(content["map_score"] == raw.map_score.key, "figure belongs to this version", path.name)
    checks.that(f"Colours and bands of map outcomes use the prediction {raw.map_score.words}" in joined, "figure states which score sets its colours", path.name)
    placed = set()
    for triangle in content["triangles"]:
        contact = triangle["contact_type"]
        expected_points = {}
        n_zero = n_nc = n_below = n_flat = 0
        neurons = sorted({key[0] for key in raw.rows})
        for neuron in neurons:
            for outcome in triangle["outcomes"]:
                keys = [(neuron, contact, outcome, dimension) for dimension in ("velocity", "depth", "area")]
                levels = [raw.level(key) for key in keys]
                if all(level == _NOT_COMPUTABLE for level in levels):
                    n_nc += 1
                    continue
                n_below += levels.count(_BELOW)
                n_flat += levels.count(_FLAT)
                strengths = np.array([0.0 if level == _FLAT else max(raw.prediction(key), 0.0) for key, level in zip(keys, levels)])
                if strengths.sum() <= 0:
                    n_zero += 1
                    continue
                share = strengths / strengths.sum()
                expected_points[(neuron, outcome)] = (
                    share[2] + 0.5 * share[0],
                    share[0] * math.sqrt(3) / 2,
                    _BANDS[sum(strengths.max() >= edge for edge in _EDGES)],
                )
        total = len(neurons) * len(triangle["outcomes"])
        checks.that(triangle["n_drawn"] + n_zero + n_nc == total, "drawn, left out and not computable sum to all", f"{path.name} {contact}")
        checks.that(
            (triangle["n_drawn"], triangle["n_all_zero"], triangle["n_not_computable"], triangle["n_below_zero"], triangle["n_flat"])
            == (len(expected_points), n_zero, n_nc, n_below, n_flat),
            "triangle counts equal the tables", f"{path.name} {contact} {triangle['outcomes'][:2]}",
        )
        for point in triangle["points"]:
            ideal = expected_points[(point["neuron"], point["outcome"])]
            checks.that(abs(point["x"] - ideal[0]) < 1e-9 and abs(point["y"] - ideal[1]) < 1e-9 and point["band"] == ideal[2], "point at its shares, in its band", f"{path.name} {point}")
            placed.add((point["neuron"], contact, point["outcome"]))
        printed = " | ".join(triangle["lines"])
        checks.that(
            (f"{len(expected_points)} drawn" in printed or f"{len(expected_points)} of 11 drawn" in printed)
            and (n_nc == 0 or f"{n_nc} not computable" in printed)
            and (n_zero == 0 or f"{n_zero} left out" in printed),
            "printed counts under the triangle", f"{path.name} {printed}",
        )
    n_triangles = len(content["triangles"])
    checks.that(n_triangles in (6, _N_OUTCOMES, 2 * _N_OUTCOMES), "6, 13 or 26 triangles", n_triangles)


def check_quoted_examples(checks: Checks, raw: Raw, manifest_dir: Path) -> None:
    """Numbers quoted by the decisions, read back from the drawn text."""
    tap = json.load(open(manifest_dir / f"P15_ST16-02_tap_all_{_N_OUTCOMES}_outcomes.json", encoding="utf-8"))
    panel = next(item for item in tap["panels"] if item["outcome"] == "mean_core_firing" and item["dimension"] == "area")
    checks.that(
        " ".join(panel["lines"][1:]) == "predicts 0.0%; a quadratic fits 82.3% of its own touches and predicts −39.7%" and panel["foot"][0] == "n = 8 touches",
        "quoted example: ST16-02 × tap, flat firing", panel["lines"],
    )
    stroke = json.load(open(manifest_dir / f"P15_ST16-03_stroke_all_{_N_OUTCOMES}_outcomes.json", encoding="utf-8"))
    panel = next(item for item in stroke["panels"] if item["outcome"] == "coverage_mm2" and item["dimension"] == "area")
    checks.that(
        " ".join(panel["lines"][1:]) == (SETTINGS.two_scores_example_panel or "fits 64.0% of its own groups predicts 71.6% against the training average and 56.2% against the overall average")
        and panel["foot"][0] == "n = 51 groups",
        "quoted example: ST16-03 × stroke coverage on area", panel["lines"],
    )


def _count_highest(raw: Raw) -> int:
    """Count, apart from the figure code and the tally, curve sets holding the highest prediction among non-flat ones."""
    best: dict[tuple, float] = {}
    n_wins: Counter = Counter()
    for key, entry in raw.rows.items():
        if entry["part"] != "map" or not entry["row"]["is_scored"] or entry["row"]["best_shape_is_flat"]:
            continue
        unit = (key[0], key[1], key[2])
        score = raw.prediction(key)
        if unit not in best or score > best[unit]:
            best[unit] = score
            n_wins[unit] = 1
        elif score == best[unit]:
            n_wins[unit] += 1
    return sum(n_wins.values())


def main(arguments: list[str]) -> int:
    if len(arguments) != 1 or arguments[0] not in MAP_SCORES:
        raise ValueError(f"Name one version from {sorted(MAP_SCORES)}, got {arguments}")
    map_score = MAP_SCORES[arguments[0]]
    # ---------------- Configuration ----------------
    top = SETTINGS.root
    # -----------------------------------------------
    root = top / map_score.key
    raw = Raw(SETTINGS.firing_dir, SETTINGS.map_dir, map_score)
    checks = Checks()
    manifest_a = root / "checks" / "drawn" / "result_A"
    manifest_b = root / "checks" / "drawn" / "result_B"
    summary_a = check_result_a(checks, raw, manifest_a)
    check_quoted_examples(checks, raw, manifest_a)
    tallies: dict = {}
    for stem in ("P02_v1_stacked", "P02_v2_tap", "P02_v2_stroke", "P04_v1_stacked", "P04_v2_tap", "P04_v2_stroke"):
        check_grid_figure(checks, raw, manifest_b / f"{stem}.json", tallies)
    for stem in ("P11_v1_three_rows", "P11_v2_per_outcome", "P02_v3_stacked", "P02_v3_stacked_by_category", "P02_v3_stacked_transposed"):
        check_triangles(checks, raw, manifest_b / f"{stem}.json")
    for stem in ("P02_v3_stacked", "P02_v3_stacked_by_category", "P02_v3_stacked_transposed"):
        check_grid_figure(checks, raw, manifest_b / f"{stem}.json", tallies)

    readme = (top / "README.md").read_text(encoding="utf-8")
    top_index = (top / "index.html").read_text(encoding="utf-8")
    proposals = (root / "result_B" / "proposals.md").read_text(encoding="utf-8")
    index_a = (root / "result_A" / "index.html").read_text(encoding="utf-8")
    index_b = (root / "result_B" / "index.html").read_text(encoding="utf-8")
    level_totals = Counter(raw.level(key) + " " + raw.rows[key]["part"] for key in raw.rows)
    for part, word, document in (("firing", "Per touch", readme), ("map", "Per group", readme), ("firing", "Per touch", proposals), ("map", "Per group", proposals)):
        for level in (_NOT_COMPUTABLE, _FLAT, _BELOW, *_BANDS):
            checks.that(f"{level} {level_totals.get(level + ' ' + part, 0)}" in document, "documents print the tally of levels", f"{part} {level}")
    tally = pd.read_csv(SETTINGS.map_dir / "tally.csv", encoding="utf-8")
    tally = tally[~tally["outcome"].isin(EXCLUDED_MAP_OUTCOMES)].reset_index(drop=True)
    counts = tally["n_highest_among_non_flat_training_average"]
    n_recomputed = _count_highest(raw)
    checks.that(n_recomputed == int(counts.sum()), "highest-dimension counts recomputed from the summary equal the tally", (n_recomputed, int(counts.sum())))
    checks.that(counts.equals(tally["n_highest_among_non_flat_overall_average"]), "highest-dimension counts identical under both scores", "")
    checks.that(
        tally["highest_among_non_flat_neurons_training_average"].fillna("").equals(tally["highest_among_non_flat_neurons_overall_average"].fillna("")),
        "highest-dimension neurons identical under both scores", "",
    )
    for document in (readme, proposals):
        checks.that(f"identical under both scores ({int(counts.sum())} across the map rows)" in document, "documents state the identical counts", "")
        checks.that("nearer the truth" in document and "read low" in document, "documents state the simulation result", "")
    for page in (index_a, index_b, top_index):
        checks.that("#f7f1e3" in page, "index page has the beige background", "")
        checks.that(not re.search(r"(src|href)=\"https?:", page) and "http://" not in page and "https://" not in page, "index page has no external resource", "")
    checks.that(_IGNORED_WORD.search(top_index) is None, "selector page never names the ignored outcomes", "")
    for page in (index_a, index_b, proposals):
        checks.that(_IGNORED_WORD.search(page) is None, "score folder's pages never name the ignored outcomes", "")
    for path in sorted(root.rglob("*")):
        if path.is_file() and "all_16_outcomes" in path.name:
            checks.failures.append(f"Stale file from the 16-outcome build: {path}")
        if path.suffix.lower() in (".svg", ".eps"):
            checks.failures.append(f"Final-export file present at prototype stage: {path}")
    n_documents_checked = 0
    for document, name in ((readme, "README.md"), (proposals, "proposals.md")):
        n_documents_checked += 1
        checks.that(_FORBIDDEN_DOCUMENT.search(document) is None, "no forbidden word in a document", name)

    lines = [
        "Scripted claim check of the figures of all 13 outcomes",
        f"Version: {map_score.key}. Colours and bands from {map_score.summary_column} ({map_score.words}).",
        f"Curve sets in the below-0 band: {sum(raw.level(key) == _BELOW for key in raw.rows)}.",
        f"Checks passed: {sum(checks.passed.values())}. Failures: {len(checks.failures)}.",
        f"Below-0 panels across the 22 grids: {summary_a['below_0_panels']}.",
        "",
        "Passed, by check:",
    ]
    lines.extend(f"  {count:7d}  {name}" for name, count in sorted(checks.passed.items()))
    lines.extend(["", "Levels per figure:"])
    lines.extend(f"  {stem}: {tally}" for stem, tally in tallies.items())
    lines.extend(["", "Failures:"])
    lines.extend(f"  {failure}" for failure in checks.failures[:200])
    report = "\n".join(lines) + "\n"
    (root / "checks" / "claim_check_report.txt").write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines[:5]))
    print("\n".join(f"  {failure}" for failure in checks.failures[:25]))
    return 1 if checks.failures else 0


_FORBIDDEN_DOCUMENT = re.compile(r"\b(cells?|leaks?|leakage)\b", re.IGNORECASE)

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
