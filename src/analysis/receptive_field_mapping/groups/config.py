"""Typed configuration of the groups-of-5 search, read from configs/groups_search.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups import search

SEED_RULE = "sha256_first8_big_endian"


@dataclass(frozen=True)
class FrozenInputs:
    frozen_table_old: Path
    frozen_table_st1801: Path
    reprocessed_neuron: str
    expected_valid_old_table: int
    expected_valid_st1801: Mapping[str, int]
    expected_units: int
    expected_valid_total: int


@dataclass(frozen=True)
class GroupsSearchConfig:
    group_size: int
    spread_velocity_mm_s: float
    spread_depth_mm: float
    spread_log10_area: float
    search_steps: int
    seed_rule: str
    inputs: FrozenInputs

    @property
    def spread_limits(self) -> tuple[float, float, float]:
        """(velocity mm/s, depth mm, log10 area), the column order of the feature matrix."""
        return (self.spread_velocity_mm_s, self.spread_depth_mm, self.spread_log10_area)


def _keys(node: Mapping[str, Any], expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def _int(v: Any, where: str, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}, got {v!r}")
    return v


def _pos_float(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f"{where} must be a positive number, got {v!r}")
    return float(v)


def parse_config(raw: Mapping[str, Any]) -> GroupsSearchConfig:
    _keys(raw, {"group_size", "spread_limits", "search_steps", "seed_rule", "inputs"}, "groups_search")
    size = _int(raw["group_size"], "group_size", 2)
    if size != search.N:
        raise ValueError(f"group_size {size} differs from the group size of the search code ({search.N})")
    lim = raw["spread_limits"]
    _keys(lim, {"velocity_mm_s", "depth_mm", "log10_area"}, "spread_limits")
    if raw["seed_rule"] != SEED_RULE:
        raise ValueError(f"seed_rule must be {SEED_RULE!r}, got {raw['seed_rule']!r}")
    inp = raw["inputs"]
    _keys(inp, {"frozen_table_old", "frozen_table_st1801", "reprocessed_neuron", "expected_valid_old_table", "expected_valid_st1801",
                "expected_units", "expected_valid_total"}, "inputs")
    st = inp["expected_valid_st1801"]
    _keys(st, {"tap", "stroke"}, "inputs.expected_valid_st1801")
    for key in ("frozen_table_old", "frozen_table_st1801", "reprocessed_neuron"):
        if not isinstance(inp[key], str) or not inp[key]:
            raise ValueError(f"inputs.{key} must be a non-empty string")
    return GroupsSearchConfig(
        group_size=size,
        spread_velocity_mm_s=_pos_float(lim["velocity_mm_s"], "spread_limits.velocity_mm_s"),
        spread_depth_mm=_pos_float(lim["depth_mm"], "spread_limits.depth_mm"),
        spread_log10_area=_pos_float(lim["log10_area"], "spread_limits.log10_area"),
        search_steps=_int(raw["search_steps"], "search_steps", 1),
        seed_rule=raw["seed_rule"],
        inputs=FrozenInputs(
            frozen_table_old=Path(inp["frozen_table_old"]),
            frozen_table_st1801=Path(inp["frozen_table_st1801"]),
            reprocessed_neuron=inp["reprocessed_neuron"],
            expected_valid_old_table=_int(inp["expected_valid_old_table"], "inputs.expected_valid_old_table", 1),
            expected_valid_st1801={k: _int(st[k], f"inputs.expected_valid_st1801.{k}", 1) for k in ("tap", "stroke")},
            expected_units=_int(inp["expected_units"], "inputs.expected_units", 1),
            expected_valid_total=_int(inp["expected_valid_total"], "inputs.expected_valid_total", 1),
        ),
    )


def load_config(path: str | Path) -> GroupsSearchConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    raw = YAML(typ="rt").load(p.read_text(encoding="utf-8"))
    return parse_config(raw)
