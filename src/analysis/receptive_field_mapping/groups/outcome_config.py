"""Typed configuration of the group outcomes, read from configs/group_outcomes.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or an empty value raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.global_rf.config import GlobalRfConfig, load_config as load_global_config


@dataclass(frozen=True)
class SingleTouchMapFiles:
    sandbox_cache_dir: Path
    file_by_source: Mapping[str, str]
    array_prefix: str
    reprocessed_file: str
    reprocessed_array_prefix: str


@dataclass(frozen=True)
class RawMaxIffSource:
    table_column: str
    reprocessed_vertex_file: str
    reprocessed_column: str


@dataclass(frozen=True)
class GroupOutcomesConfig:
    global_rf: GlobalRfConfig
    unrestricted_start_units: Mapping[str, str]       # unit -> reason (LEGACY, phase 1 only)
    maps: SingleTouchMapFiles
    raw_max: RawMaxIffSource


def _keys(node: Any, expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def _text(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return v


def parse_config(raw: Mapping[str, Any], base_dir: Path) -> GroupOutcomesConfig:
    _keys(raw, {"shared_configs", "unrestricted_start_units", "single_touch_maps", "raw_max_iff"}, "group_outcomes")
    _keys(raw["shared_configs"], {"global_rf"}, "shared_configs")
    units = raw["unrestricted_start_units"]
    if not isinstance(units, list):
        raise ValueError("unrestricted_start_units must be a list (possibly empty)")
    declared: dict[str, str] = {}
    for i, e in enumerate(units):
        _keys(e, {"unit", "reason"}, f"unrestricted_start_units[{i}]")
        u = _text(e["unit"], f"unrestricted_start_units[{i}].unit")
        if u in declared:
            raise ValueError(f"unit {u!r} listed twice in unrestricted_start_units")
        declared[u] = _text(e["reason"], f"unrestricted_start_units[{i}].reason")
    m = raw["single_touch_maps"]
    _keys(m, {"sandbox_cache_dir", "file_by_source", "array_prefix", "reprocessed"}, "single_touch_maps")
    fbs = m["file_by_source"]
    if not isinstance(fbs, Mapping) or not fbs:
        raise ValueError("single_touch_maps.file_by_source must be a non-empty mapping")
    rep = m["reprocessed"]
    _keys(rep, {"file", "array_prefix"}, "single_touch_maps.reprocessed")
    r = raw["raw_max_iff"]
    _keys(r, {"table_column", "reprocessed_vertex_file", "reprocessed_column"}, "raw_max_iff")
    return GroupOutcomesConfig(
        global_rf=load_global_config(base_dir / _text(raw["shared_configs"]["global_rf"], "shared_configs.global_rf")),
        unrestricted_start_units=declared,
        maps=SingleTouchMapFiles(Path(_text(m["sandbox_cache_dir"], "single_touch_maps.sandbox_cache_dir")),
                                 {str(k): _text(v, f"single_touch_maps.file_by_source.{k}") for k, v in fbs.items()},
                                 _text(m["array_prefix"], "single_touch_maps.array_prefix"), _text(rep["file"], "reprocessed.file"),
                                 _text(rep["array_prefix"], "reprocessed.array_prefix")),
        raw_max=RawMaxIffSource(_text(r["table_column"], "raw_max_iff.table_column"), _text(r["reprocessed_vertex_file"], "raw_max_iff.reprocessed_vertex_file"),
                                _text(r["reprocessed_column"], "raw_max_iff.reprocessed_column")),
    )


def load_config(path: str | Path) -> GroupOutcomesConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")), p.parent)
