"""Typed configuration of the groups-of-5 search, read from configs/groups_search.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups import search

SEED_RULE = "sha256_first8_big_endian"
TABLE_SOURCE_FROZEN = "frozen_2026_11_19"   # LEGACY: the two frozen tables of the 2026-11-19 run (kept for the phase-1 equivalence tests, configs/legacy/)
TABLE_SOURCE_REPO = "repo_built"            # the single-touch table the repo's own table stage wrote (touch_table_all.csv, valid column)
TABLE_SOURCES = (TABLE_SOURCE_FROZEN, TABLE_SOURCE_REPO)


@dataclass(frozen=True)
class FrozenInputs:
    """Where the single touches of the units come from.

    table_source frozen_2026_11_19: the two frozen tables (frozen_table_old, frozen_table_st1801 and their expected counts are set, expected_valid_by_unit is empty).
    table_source repo_built: touch_table_all.csv of the table stage (repo_table, set by the stage once the output folder is known; the frozen fields are None);
    expected_valid_by_unit holds the valid single touches of every unit, a unit present in the table must equal its entry.
    """
    table_source: str
    reprocessed_neuron: str
    frozen_table_old: Path | None
    frozen_table_st1801: Path | None
    expected_valid_old_table: int | None
    expected_valid_st1801: Mapping[str, int] | None
    expected_units: int
    expected_valid_total: int
    expected_valid_by_unit: Mapping[str, int]
    repo_table: Path | None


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


def _parse_inputs(inp: Mapping[str, Any]) -> FrozenInputs:
    if not isinstance(inp, Mapping) or inp.get("table_source") not in TABLE_SOURCES:
        raise ValueError(f"inputs.table_source must be one of {TABLE_SOURCES}")
    source = inp["table_source"]
    if not isinstance(inp.get("reprocessed_neuron"), str) or not inp["reprocessed_neuron"]:
        raise ValueError("inputs.reprocessed_neuron must be a non-empty string")
    if source == TABLE_SOURCE_FROZEN:
        _keys(inp, {"table_source", "frozen_table_old", "frozen_table_st1801", "reprocessed_neuron", "expected_valid_old_table", "expected_valid_st1801",
                    "expected_units", "expected_valid_total"}, "inputs")
        st = inp["expected_valid_st1801"]
        _keys(st, {"tap", "stroke"}, "inputs.expected_valid_st1801")
        for key in ("frozen_table_old", "frozen_table_st1801"):
            if not isinstance(inp[key], str) or not inp[key]:
                raise ValueError(f"inputs.{key} must be a non-empty string")
        return FrozenInputs(
            table_source=source, reprocessed_neuron=inp["reprocessed_neuron"],
            frozen_table_old=resolve_under_data_root(inp["frozen_table_old"]), frozen_table_st1801=resolve_under_data_root(inp["frozen_table_st1801"]),
            expected_valid_old_table=_int(inp["expected_valid_old_table"], "inputs.expected_valid_old_table", 1),
            expected_valid_st1801={k: _int(st[k], f"inputs.expected_valid_st1801.{k}", 1) for k in ("tap", "stroke")},
            expected_units=_int(inp["expected_units"], "inputs.expected_units", 1),
            expected_valid_total=_int(inp["expected_valid_total"], "inputs.expected_valid_total", 1),
            expected_valid_by_unit={}, repo_table=None)
    _keys(inp, {"table_source", "reprocessed_neuron", "expected_valid_by_unit"}, "inputs")
    by_unit = inp["expected_valid_by_unit"]
    if not isinstance(by_unit, Mapping) or not by_unit:
        raise ValueError("inputs.expected_valid_by_unit must be a non-empty mapping of unit -> valid single touches")
    counts = {}
    for unit, n in by_unit.items():
        if not isinstance(unit, str) or len(unit.split()) != 2 or unit.split()[1] not in ("tap", "stroke"):
            raise ValueError(f"inputs.expected_valid_by_unit: {unit!r} is not a unit label like 'ST13-01 tap'")
        counts[unit] = _int(n, f"inputs.expected_valid_by_unit.{unit}", 1)
    return FrozenInputs(table_source=source, reprocessed_neuron=inp["reprocessed_neuron"], frozen_table_old=None, frozen_table_st1801=None,
                        expected_valid_old_table=None, expected_valid_st1801=None, expected_units=len(counts), expected_valid_total=sum(counts.values()),
                        expected_valid_by_unit=counts, repo_table=None)


def with_repo_table(cfg: GroupsSearchConfig, table: Path) -> GroupsSearchConfig:
    """The config with the table of the repo's table stage (only for table_source repo_built; the frozen variant has no use for it)."""
    if cfg.inputs.table_source != TABLE_SOURCE_REPO:
        raise ValueError(f"with_repo_table: inputs.table_source is {cfg.inputs.table_source!r}, not {TABLE_SOURCE_REPO!r}")
    return replace(cfg, inputs=replace(cfg.inputs, repo_table=Path(table)))


def parse_config(raw: Mapping[str, Any]) -> GroupsSearchConfig:
    _keys(raw, {"group_size", "spread_limits", "search_steps", "seed_rule", "inputs"}, "groups_search")
    size = _int(raw["group_size"], "group_size", 2)
    if size != search.N:
        raise ValueError(f"group_size {size} differs from the group size of the search code ({search.N})")
    lim = raw["spread_limits"]
    _keys(lim, {"velocity_mm_s", "depth_mm", "log10_area"}, "spread_limits")
    if raw["seed_rule"] != SEED_RULE:
        raise ValueError(f"seed_rule must be {SEED_RULE!r}, got {raw['seed_rule']!r}")
    inputs = _parse_inputs(raw["inputs"])
    return GroupsSearchConfig(
        group_size=size,
        spread_velocity_mm_s=_pos_float(lim["velocity_mm_s"], "spread_limits.velocity_mm_s"),
        spread_depth_mm=_pos_float(lim["depth_mm"], "spread_limits.depth_mm"),
        spread_log10_area=_pos_float(lim["log10_area"], "spread_limits.log10_area"),
        search_steps=_int(raw["search_steps"], "search_steps", 1),
        seed_rule=raw["seed_rule"],
        inputs=inputs,
    )


def load_config(path: str | Path) -> GroupsSearchConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    raw = YAML(typ="rt").load(p.read_text(encoding="utf-8"))
    return parse_config(raw)
