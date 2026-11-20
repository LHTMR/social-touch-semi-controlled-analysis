"""Typed configuration of the global receptive field per neuron x contact type (small / large contact halves), read from configs/global_rf.yaml
(ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
The single-touch sources and the area-curve parameters are NOT repeated here: the file names the group-map config that holds them, so the unit
outlines and the group outlines can never use different parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups.config import GroupsSearchConfig, load_config as load_search_config
from analysis.receptive_field_mapping.groups.map_config import GroupMapConfig, load_config as load_map_config


@dataclass(frozen=True)
class LegacyRoundedShareRule:
    """LEGACY (plan phase 1 only, removed in phase 2): a vertex pressed by fewer than max(1, round(share_pct / 100 * n)) of the n single touches of a half is blanked.

    This is the rule of the repo function rf_population_heatmap.compute_threshold_from_ratio (Python round, half to even) that the 2026-11-19
    global maps went through. It is kept here as an explicit value so that the phase-2 deletion of the repo function does not touch this code.
    """
    share_pct: int

    def __post_init__(self) -> None:
        if isinstance(self.share_pct, bool) or not isinstance(self.share_pct, int) or not 0 < self.share_pct <= 100:
            raise ValueError(f"coverage share_pct must be an integer in (0, 100], got {self.share_pct!r}")

    def threshold(self, n: int) -> int:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        return max(1, round(float(self.share_pct) / 100 * n))


@dataclass(frozen=True)
class GlobalRfConfig:
    split_threshold_mm2: float       # small: touch area < threshold, large: >= threshold
    min_single_touches: int          # a half needs at least this many single touches to get an outline
    coverage: LegacyRoundedShareRule
    maps: GroupMapConfig             # single-touch sources and area-curve parameters (shared with the group maps)
    search: GroupsSearchConfig       # frozen single-touch tables (Phase 1 inputs)


def _keys(node: Any, expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def parse_config(raw: Mapping[str, Any], base_dir: Path) -> GlobalRfConfig:
    _keys(raw, {"split", "coverage", "shared_configs"}, "global_rf")
    sp = raw["split"]
    _keys(sp, {"threshold_mm2", "min_single_touches"}, "split")
    thr, mn = sp["threshold_mm2"], sp["min_single_touches"]
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not thr > 0:
        raise ValueError(f"split.threshold_mm2 must be a positive number, got {thr!r}")
    if isinstance(mn, bool) or not isinstance(mn, int) or mn < 1:
        raise ValueError(f"split.min_single_touches must be an integer >= 1, got {mn!r}")
    cov = raw["coverage"]
    _keys(cov, {"legacy_share_pct", "rounding"}, "coverage")
    if cov["rounding"] != "round":
        raise ValueError(f"coverage.rounding must be 'round' (the rule of the 2026-11-19 global maps), got {cov['rounding']!r}")
    sh = raw["shared_configs"]
    _keys(sh, {"group_maps", "groups_search"}, "shared_configs")
    for k, v in sh.items():
        if not isinstance(v, str) or not v:
            raise ValueError(f"shared_configs.{k} must be a non-empty file name")
    return GlobalRfConfig(split_threshold_mm2=float(thr), min_single_touches=mn, coverage=LegacyRoundedShareRule(cov["legacy_share_pct"]),
                          maps=load_map_config(base_dir / sh["group_maps"]), search=load_search_config(base_dir / sh["groups_search"]))


def load_config(path: str | Path) -> GlobalRfConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")), p.parent)
