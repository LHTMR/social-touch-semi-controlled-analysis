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
class GroupOutcomesConfig:
    global_rf: GlobalRfConfig
    no_small_outline_units: Mapping[str, str]       # unit -> reason: the unit has no small-contact outline, so its groups have no reference outline
    groups_per_job: int                             # groups of one unit per worker job (speed only: every group is computed alone, the numbers do not depend on it)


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
    _keys(raw, {"shared_configs", "no_small_outline_units", "groups_per_job"}, "group_outcomes")
    _keys(raw["shared_configs"], {"global_rf"}, "shared_configs")
    units = raw["no_small_outline_units"]
    if not isinstance(units, list):
        raise ValueError("no_small_outline_units must be a list (possibly empty)")
    declared: dict[str, str] = {}
    for i, e in enumerate(units):
        _keys(e, {"unit", "reason"}, f"no_small_outline_units[{i}]")
        u = _text(e["unit"], f"no_small_outline_units[{i}].unit")
        if u in declared:
            raise ValueError(f"unit {u!r} listed twice in no_small_outline_units")
        declared[u] = _text(e["reason"], f"no_small_outline_units[{i}].reason")
    per_job = raw["groups_per_job"]
    if isinstance(per_job, bool) or not isinstance(per_job, int) or per_job < 1:
        raise ValueError(f"groups_per_job must be an integer >= 1, got {per_job!r}")
    return GroupOutcomesConfig(
        global_rf=load_global_config(base_dir / _text(raw["shared_configs"]["global_rf"], "shared_configs.global_rf")),
        no_small_outline_units=declared,
        groups_per_job=per_job,
    )


def load_config(path: str | Path) -> GroupOutcomesConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")), p.parent)
