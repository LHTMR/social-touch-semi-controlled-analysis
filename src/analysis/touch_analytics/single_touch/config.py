"""Typed configuration of the single-touch table builder, read from configs/single_touch_table.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.touch_analytics.single_touch.validity import INVALID_REASONS

DEPTH_AREA_RULES = ("contact_rows",)
VALIDITY_RULES = ("depth_area_velocity_above_zero",)
CONTACT_TYPES = ("tap", "stroke")


@dataclass(frozen=True)
class TapFallSpeedConfig:
    fps: float
    cutoff_hz: float
    filter_order: int
    max_velocity_mm_s: float
    max_acceleration_mm_s2: float


@dataclass(frozen=True)
class StrokeContactSpeedConfig:
    linkage_mm: float
    min_group_points: int
    min_genuine_contact_frames: int


@dataclass(frozen=True)
class NormalConfig:
    radius_mm: float
    min_points: int
    min_second_sd_mm: float


@dataclass(frozen=True)
class FrozenTouchList:
    path: Path
    carried_columns: tuple[str, ...]


@dataclass(frozen=True)
class ExcludedTouch:
    touch_id: str
    reason: str


@dataclass(frozen=True)
class Expected:
    touches: dict
    valid_by_neuron_and_contact_type: dict
    valid_total: int
    invalid_by_reason: dict      # contact type -> reason -> number of invalid single touches (first reason of each), complete runs only


@dataclass(frozen=True)
class Export:
    name: str
    file: str
    neurons: tuple[str, ...]
    valid_only: bool
    columns: tuple[str, ...]


@dataclass(frozen=True)
class SingleTouchTableConfig:
    data_root: str
    series_dir: str
    summary_dir: str
    kinect_dir: str
    neurons: tuple[str, ...]
    tap_gesture_types: tuple[str, ...]
    stroke_gesture_types: tuple[str, ...]
    depth_area_mean_rows: str
    validity_rule: str
    tap_fall_speed: TapFallSpeedConfig
    stroke_contact_speed: StrokeContactSpeedConfig
    normal: NormalConfig
    frozen_touch_list: FrozenTouchList
    excluded_single_touches: tuple[ExcludedTouch, ...]
    expected: Expected
    exports: tuple[Export, ...]


def _keys(node: Any, expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def _str(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v:
        raise ValueError(f"{where} must be a non-empty string")
    return v


def _strs(v: Any, where: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
        raise ValueError(f"{where} must be a non-empty list of strings")
    if len(set(v)) != len(v):
        raise ValueError(f"{where} holds a duplicate")
    return tuple(str(x) for x in v)


def _num(v: Any, where: str, positive: bool = True) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{where} must be a number")
    if positive and not v > 0:
        raise ValueError(f"{where} must be above 0")
    return float(v)


def _int(v: Any, where: str, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}")
    return int(v)


def _counts(node: Any, where: str) -> dict:
    _keys(node, set(CONTACT_TYPES), where)
    return {k: _int(node[k], f"{where}.{k}", 0) for k in CONTACT_TYPES}


def parse_config(raw: Mapping[str, Any]) -> SingleTouchTableConfig:
    _keys(raw, {"data_root", "series_dir", "summary_dir", "kinect_dir", "neurons", "tap_gesture_types", "stroke_gesture_types",
                "depth_area_mean_rows", "validity_rule", "tap_fall_speed", "stroke_contact_speed", "normal", "frozen_touch_list",
                "excluded_single_touches", "expected", "exports"}, "single_touch_table")
    if raw["depth_area_mean_rows"] not in DEPTH_AREA_RULES:
        raise ValueError(f"depth_area_mean_rows must be one of {DEPTH_AREA_RULES}, got {raw['depth_area_mean_rows']!r}")
    if raw["validity_rule"] not in VALIDITY_RULES:
        raise ValueError(f"validity_rule must be one of {VALIDITY_RULES}, got {raw['validity_rule']!r}")
    neurons = _strs(raw["neurons"], "neurons")
    tap_types = _strs(raw["tap_gesture_types"], "tap_gesture_types")
    stroke_types = _strs(raw["stroke_gesture_types"], "stroke_gesture_types")
    if set(tap_types) & set(stroke_types):
        raise ValueError("a gesture type is listed as tap and as stroke")
    t = raw["tap_fall_speed"]
    _keys(t, {"fps", "cutoff_hz", "filter_order", "max_velocity_mm_s", "max_acceleration_mm_s2"}, "tap_fall_speed")
    tap = TapFallSpeedConfig(_num(t["fps"], "tap_fall_speed.fps"), _num(t["cutoff_hz"], "tap_fall_speed.cutoff_hz"),
                             _int(t["filter_order"], "tap_fall_speed.filter_order", 1), _num(t["max_velocity_mm_s"], "tap_fall_speed.max_velocity_mm_s"),
                             _num(t["max_acceleration_mm_s2"], "tap_fall_speed.max_acceleration_mm_s2"))
    if tap.cutoff_hz >= tap.fps / 2:
        raise ValueError("tap_fall_speed.cutoff_hz must be below half of fps")
    s = raw["stroke_contact_speed"]
    _keys(s, {"linkage_mm", "min_group_points", "min_genuine_contact_frames"}, "stroke_contact_speed")
    stroke = StrokeContactSpeedConfig(_num(s["linkage_mm"], "stroke_contact_speed.linkage_mm"), _int(s["min_group_points"], "stroke_contact_speed.min_group_points", 1),
                                      _int(s["min_genuine_contact_frames"], "stroke_contact_speed.min_genuine_contact_frames", 1))
    n = raw["normal"]
    _keys(n, {"radius_mm", "min_points", "min_second_sd_mm"}, "normal")
    normal = NormalConfig(_num(n["radius_mm"], "normal.radius_mm"), _int(n["min_points"], "normal.min_points", 3), _num(n["min_second_sd_mm"], "normal.min_second_sd_mm"))
    f = raw["frozen_touch_list"]
    _keys(f, {"path", "carried_columns"}, "frozen_touch_list")
    frozen = FrozenTouchList(Path(_str(f["path"], "frozen_touch_list.path")), _strs(f["carried_columns"], "frozen_touch_list.carried_columns"))
    ex_raw = raw["excluded_single_touches"]
    if not isinstance(ex_raw, list):
        raise ValueError("excluded_single_touches must be a list")
    excluded = []
    for i, x in enumerate(ex_raw):
        _keys(x, {"touch_id", "reason"}, f"excluded_single_touches[{i}]")
        excluded.append(ExcludedTouch(_str(x["touch_id"], f"excluded_single_touches[{i}].touch_id"), _str(x["reason"], f"excluded_single_touches[{i}].reason")))
    if len({x.touch_id for x in excluded}) != len(excluded):
        raise ValueError("excluded_single_touches holds a duplicate touch_id")
    e = raw["expected"]
    _keys(e, {"touches", "valid_by_neuron_and_contact_type", "valid_total", "invalid_by_reason"}, "expected")
    inv = e["invalid_by_reason"]
    _keys(inv, set(CONTACT_TYPES), "expected.invalid_by_reason")
    invalid = {g: {} for g in CONTACT_TYPES}
    for g in CONTACT_TYPES:
        _keys(inv[g], set(INVALID_REASONS), f"expected.invalid_by_reason.{g}")
        invalid[g] = {r: _int(inv[g][r], f"expected.invalid_by_reason.{g}.{r}", 0) for r in INVALID_REASONS}
    vb = e["valid_by_neuron_and_contact_type"]
    if not isinstance(vb, Mapping):
        raise ValueError("expected.valid_by_neuron_and_contact_type must be a mapping")
    for k in vb:
        if k not in neurons:
            raise ValueError(f"expected.valid_by_neuron_and_contact_type names unknown neuron {k!r}")
    expected = Expected(_counts(e["touches"], "expected.touches"), {k: _counts(v, f"expected.valid_by_neuron_and_contact_type.{k}") for k, v in vb.items()},
                        _int(e["valid_total"], "expected.valid_total", 1), invalid)
    ex = raw["exports"]
    if not isinstance(ex, list) or not ex:
        raise ValueError("exports must be a non-empty list")
    exports = []
    for i, x in enumerate(ex):
        _keys(x, {"name", "file", "neurons", "valid_only", "columns"}, f"exports[{i}]")
        if not isinstance(x["valid_only"], bool):
            raise ValueError(f"exports[{i}].valid_only must be true or false")
        ns = _strs(x["neurons"], f"exports[{i}].neurons")
        if not set(ns) <= set(neurons):
            raise ValueError(f"exports[{i}].neurons names unknown neurons {sorted(set(ns) - set(neurons))}")
        exports.append(Export(_str(x["name"], f"exports[{i}].name"), _str(x["file"], f"exports[{i}].file"), ns, x["valid_only"], _strs(x["columns"], f"exports[{i}].columns")))
    if len({x.file for x in exports}) != len(exports) or len({x.name for x in exports}) != len(exports):
        raise ValueError("exports hold a duplicate name or file")
    return SingleTouchTableConfig(_str(raw["data_root"], "data_root"), _str(raw["series_dir"], "series_dir"), _str(raw["summary_dir"], "summary_dir"),
                                  _str(raw["kinect_dir"], "kinect_dir"), neurons, tap_types, stroke_types, raw["depth_area_mean_rows"], raw["validity_rule"],
                                  tap, stroke, normal, frozen, tuple(excluded), expected, tuple(exports))


def load_config(path: str | Path) -> SingleTouchTableConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")))
