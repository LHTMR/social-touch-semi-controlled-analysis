"""Typed configuration of the group-map layer, read from configs/groups_maps.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups.group_map import LegacyCoverageRule
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams

AREA_CURVE_KEYS = {"sigma_mm", "level_method", "n_r", "sat_frac", "cens_frac", "flat_ratio", "min_foot_mm", "sigma_r_mm", "min_seg_mm",
                   "n_sat_probe", "prom_frac", "prom_noise_k", "min_peak_area_mm2", "fill_holes", "multi_peak"}


@dataclass(frozen=True)
class SingleTouchSource:
    """One rfb results cache folder (holds _touch/ and _sessions/) and the neurons it serves."""
    results_dir: Path
    neurons: tuple[str, ...]


@dataclass(frozen=True)
class GroupMapConfig:
    coverage: LegacyCoverageRule
    sources: tuple[SingleTouchSource, ...]
    area_curve: AreaCurveParams
    memoise_interpolation: bool

    def results_dir_of(self, neuron: str) -> Path:
        for s in self.sources:
            if neuron in s.neurons:
                return s.results_dir
        raise ValueError(f"no single-touch source serves neuron {neuron!r}")


def _keys(node: Any, expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def parse_config(raw: Mapping[str, Any]) -> GroupMapConfig:
    _keys(raw, {"coverage", "single_touch_sources", "area_curve", "performance"}, "groups_maps")
    cov = raw["coverage"]
    _keys(cov, {"legacy_share_pct", "rounding"}, "coverage")
    rule = LegacyCoverageRule(share_pct=cov["legacy_share_pct"], rounding=cov["rounding"])
    srcs = raw["single_touch_sources"]
    if not isinstance(srcs, list) or not srcs:
        raise ValueError("single_touch_sources must be a non-empty list")
    sources, seen = [], set()
    for i, s in enumerate(srcs):
        _keys(s, {"results_dir", "neurons"}, f"single_touch_sources[{i}]")
        if not isinstance(s["results_dir"], str) or not s["results_dir"]:
            raise ValueError(f"single_touch_sources[{i}].results_dir must be a non-empty string")
        if not isinstance(s["neurons"], list) or not s["neurons"] or not all(isinstance(n, str) and n for n in s["neurons"]):
            raise ValueError(f"single_touch_sources[{i}].neurons must be a non-empty list of neuron names")
        dup = seen & set(s["neurons"])
        if dup:
            raise ValueError(f"neurons served by two sources: {sorted(dup)}")
        seen |= set(s["neurons"])
        sources.append(SingleTouchSource(Path(s["results_dir"]), tuple(str(n) for n in s["neurons"])))
    ac = raw["area_curve"]
    _keys(ac, AREA_CURVE_KEYS, "area_curve")
    perf = raw["performance"]
    _keys(perf, {"memoise_interpolation"}, "performance")
    if not isinstance(perf["memoise_interpolation"], bool):
        raise ValueError("performance.memoise_interpolation must be true or false")
    return GroupMapConfig(coverage=rule, sources=tuple(sources), area_curve=AreaCurveParams(**{k: ac[k] for k in AREA_CURVE_KEYS}),
                          memoise_interpolation=perf["memoise_interpolation"])


def load_config(path: str | Path) -> GroupMapConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")))
