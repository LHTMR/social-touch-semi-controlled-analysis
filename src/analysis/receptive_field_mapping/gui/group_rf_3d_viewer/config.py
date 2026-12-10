"""Typed settings of the 3-D groups-of-5 viewer, read from configs/group_rf_3d_viewer.yaml (ruamel.yaml round-trip). Strict: no defaults."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_data_root_setting, resolve_under_data_root
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.pipeline.compute_limits import ComputeLimits, limits_from_mapping

SOURCE_COMPUTED = "computed"
SOURCE_RUN_FOLDER = "run_folder"
ZONES = ("core", "mid", "foot")

_TOP_KEYS = {"feature_outcomes_config", "data_root", "legacy_coverage_dir", "preview_coverage_percent", "source_25", "run_folder",
             "zone_firing_columns", "compute", "cpu_affinity_mask", "drawing"}
_DRAWING_KEYS = {"line_offset_mm", "line_width_px", "colormap", "nan_colour", "colour_0", "colour_25", "colour_pressed", "colour_reference_foot", "background"}


@dataclass(frozen=True)
class Drawing:
    line_offset_mm: float
    line_width_px: int
    colormap: str
    nan_colour: str
    colour_0: str
    colour_25: str
    colour_pressed: str
    colour_reference_foot: str
    background: str


@dataclass(frozen=True)
class ViewerConfig:
    feature_outcomes_config: Path
    data_root: Path
    cache_dir: Path
    legacy_coverage_dir: Path
    coverage_percent: int
    source_25: str
    global_rf_suffix: str
    outcomes_suffix: str
    zone_firing_columns: Mapping[str, str]
    compute: ComputeLimits
    cpu_affinity_mask: int
    drawing: Drawing


def _exact(mapping: Any, keys: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(mapping).__name__}")
    missing, unknown = sorted(keys - set(mapping)), sorted(set(mapping) - keys)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    return mapping


def load_viewer_config(path: str | Path, cache_dir: str | Path) -> ViewerConfig:
    """cache_dir (where the per-unit precomputation is kept, outside the repository) is an argument, not a config key: the committed config names no such folder."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    raw = _exact(YAML(typ="rt").load(p.read_text(encoding="utf-8")), _TOP_KEYS, str(p))

    def rel(value: Any, key: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{p}: {key} must be a non-empty string")
        q = Path(value)
        return q if q.is_absolute() else (p.parent / q).resolve()

    pct = raw["preview_coverage_percent"]
    if isinstance(pct, bool) or not isinstance(pct, int) or not 1 <= pct <= 100:
        raise ValueError(f"{p}: preview_coverage_percent must be an integer in 1..100, got {pct!r}")
    source = raw["source_25"]
    if source not in (SOURCE_COMPUTED, SOURCE_RUN_FOLDER):
        raise ValueError(f"{p}: source_25 must be '{SOURCE_COMPUTED}' or '{SOURCE_RUN_FOLDER}', got {source!r}")
    rf = _exact(raw["run_folder"], {"global_rf_suffix", "outcomes_suffix"}, f"{p}: run_folder")
    for k in ("global_rf_suffix", "outcomes_suffix"):
        if not isinstance(rf[k], str) or not rf[k]:
            raise ValueError(f"{p}: run_folder.{k} must be a non-empty string")
    zc = _exact(raw["zone_firing_columns"], set(ZONES), f"{p}: zone_firing_columns")
    mask = raw["cpu_affinity_mask"]
    if isinstance(mask, bool) or not isinstance(mask, int) or mask < 1:
        raise ValueError(f"{p}: cpu_affinity_mask must be a positive integer bit mask, got {mask!r}")
    d = _exact(raw["drawing"], _DRAWING_KEYS, f"{p}: drawing")
    offset, width = d["line_offset_mm"], d["line_width_px"]
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or offset < 0:
        raise ValueError(f"{p}: drawing.line_offset_mm must be a number >= 0, got {offset!r}")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError(f"{p}: drawing.line_width_px must be an integer >= 1, got {width!r}")
    drawing = Drawing(line_offset_mm=float(offset), line_width_px=int(width), colormap=str(d["colormap"]), nan_colour=str(d["nan_colour"]),
                      colour_0=str(d["colour_0"]), colour_25=str(d["colour_25"]), colour_pressed=str(d["colour_pressed"]),
                      colour_reference_foot=str(d["colour_reference_foot"]), background=str(d["background"]))
    return ViewerConfig(feature_outcomes_config=rel(raw["feature_outcomes_config"], "feature_outcomes_config"), data_root=resolve_data_root_setting(str(raw["data_root"])),
                        cache_dir=Path(cache_dir), legacy_coverage_dir=rel(raw["legacy_coverage_dir"], "legacy_coverage_dir"),
                        coverage_percent=int(pct), source_25=source, global_rf_suffix=rf["global_rf_suffix"], outcomes_suffix=rf["outcomes_suffix"],
                        zone_firing_columns={z: str(zc[z]) for z in ZONES}, compute=limits_from_mapping(raw["compute"]), cpu_affinity_mask=int(mask), drawing=drawing)
