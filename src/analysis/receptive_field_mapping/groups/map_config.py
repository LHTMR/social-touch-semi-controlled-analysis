"""Typed configuration of the group-map layer, read from configs/groups_maps.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups.single_touch_inputs import SingleTouchInputs
from analysis.receptive_field_mapping.metrics.rf_area_curve_boundary import AreaCurveParams
from utils.pipeline.coverage_guard import reject_coverage_keys

AREA_CURVE_KEYS = {"sigma_mm", "level_method", "n_r", "sat_frac", "cens_frac", "flat_ratio", "min_foot_mm", "sigma_r_mm", "min_seg_mm",
                   "n_sat_probe", "prom_frac", "prom_noise_k", "min_peak_area_mm2", "fill_holes", "multi_peak"}


@dataclass(frozen=True)
class GroupMapConfig:
    inputs: SingleTouchInputs
    area_curve: AreaCurveParams
    memoise_interpolation: bool



def _keys(node: Any, expected: set[str], where: str) -> None:
    if not isinstance(node, Mapping):
        raise ValueError(f"{where} must be a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


INPUT_KEYS = {"data_root", "store_dir", "population_cache_dir", "population_cache_suffix", "geometry_dir", "geometry_method", "max_slim_to_raw_distance_mm"}


def _resolve_data_root(value: Any) -> Path:
    """'auto' = _vendor.path_tools.get_project_data_root() (resolved once, at load time, in the main process); anything else is a folder."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("single_touch_inputs.data_root must be 'auto' or a folder")
    if value == "auto":
        from _vendor.path_tools import get_project_data_root
        root = get_project_data_root()
        if root is None:
            raise FileNotFoundError("get_project_data_root() returned no folder")
    else:
        root = Path(value)
    if not Path(root).is_dir():
        raise FileNotFoundError(f"data root {root} is not a folder")
    return Path(root)


def parse_inputs(node: Any) -> SingleTouchInputs:
    _keys(node, INPUT_KEYS, "single_touch_inputs")
    for k in INPUT_KEYS - {"data_root", "max_slim_to_raw_distance_mm"}:
        if not isinstance(node[k], str) or not node[k]:
            raise ValueError(f"single_touch_inputs.{k} must be a non-empty string")
    d = node["max_slim_to_raw_distance_mm"]
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not d > 0:
        raise ValueError(f"single_touch_inputs.max_slim_to_raw_distance_mm must be a positive number, got {d!r}")
    return SingleTouchInputs(data_root=_resolve_data_root(node["data_root"]), store_dir=node["store_dir"], population_cache_dir=node["population_cache_dir"],
                             population_cache_suffix=node["population_cache_suffix"], geometry_dir=node["geometry_dir"], geometry_method=node["geometry_method"],
                             max_slim_to_raw_distance_mm=float(d))


def parse_config(raw: Mapping[str, Any]) -> GroupMapConfig:
    reject_coverage_keys(raw, "groups_maps", extra_keys=("coverage",))
    _keys(raw, {"single_touch_inputs", "area_curve", "performance"}, "groups_maps")
    inputs = parse_inputs(raw["single_touch_inputs"])
    ac = raw["area_curve"]
    _keys(ac, AREA_CURVE_KEYS, "area_curve")
    perf = raw["performance"]
    _keys(perf, {"memoise_interpolation"}, "performance")
    if not isinstance(perf["memoise_interpolation"], bool):
        raise ValueError("performance.memoise_interpolation must be true or false")
    return GroupMapConfig(inputs=inputs, area_curve=AreaCurveParams(**{k: ac[k] for k in AREA_CURVE_KEYS}),
                          memoise_interpolation=perf["memoise_interpolation"])


def load_config(path: str | Path) -> GroupMapConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")))
