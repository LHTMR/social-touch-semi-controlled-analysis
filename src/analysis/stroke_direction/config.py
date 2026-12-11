"""Configuration of the stroke-direction hotspot analysis: one YAML file (ruamel.yaml round trip), validated, no defaults."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stroke_direction_hotspot.yaml"


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    """Load and validate the YAML; raises on a missing key or an inconsistent neuron table."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"stroke-direction config not found: {path}")
    cfg = _plain(YAML(typ="rt").load(path.read_text(encoding="utf8")))
    for sec, keys in {
        "inputs": ["touch_table", "prepared_sessions_dir", "single_touch_store_dir", "population_cache_dir", "population_cache_suffix", "geometry_dir", "geometry_method",
                   "max_slim_to_raw_distance_mm", "old_direction_labels"],
        "selection": ["small_contact_mm2", "min_stroke_length_mm", "min_cos_to_axis", "max_hotspot_ties", "min_axis_strokes", "min_old_label_strokes", "min_old_label_agreement",
                      "min_strokes_per_direction"],
        "statistics": ["seed", "confidence", "label_shuffle", "bootstrap", "location_control"],
        "figure": ["proximal_color", "distal_color", "proximal_marker", "distal_marker", "marker_size_pt", "pair_distance_pt", "points_per_x_unit", "violin_peak_width",
                   "violin_alpha", "visible_range_mm", "arrow_ticks_mm", "arrow_extension_mm", "figsize_in", "band_color", "zero_line", "star_height_pt", "star_spacing_pt", "star_line_width",
                   "label_font_pt", "label_alignment_tolerance_pt", "label_check_dpi", "dpi", "grid"],
    }.items():
        if sec not in cfg:
            raise ValueError(f"{path}: section {sec!r} missing")
        miss = [k for k in keys if k not in cfg[sec]]
        if miss:
            raise ValueError(f"{path}: {sec} is missing {miss}")
    for k in ("neurons", "type_colors"):
        if k not in cfg:
            raise ValueError(f"{path}: {k!r} missing")
    ids = [n["id"] for n in cfg["neurons"]]
    labels = [n["label"] for n in cfg["neurons"]]
    if len(set(ids)) != len(ids) or len(set(labels)) != len(labels):
        raise ValueError("neuron ids or labels are not unique")
    for n in cfg["neurons"]:
        if n["type"] not in cfg["type_colors"] or not n["session"].endswith(n["id"]):
            raise ValueError(f"neuron entry inconsistent: {n}")
    if sorted(int(l[1:]) for l in labels) != list(range(1, len(labels) + 1)):
        raise ValueError(f"neuron labels must be N1..N{len(labels)}: {labels}")
    return cfg


@dataclass(frozen=True)
class Neurons:
    """Neuron table of the config, ordered N1..Nk."""
    ids: tuple
    label: dict
    type: dict
    session: dict
    color: dict

    @property
    def type_order(self) -> tuple:
        """Neuron types in order of first appearance along the neurons N1..Nk (the legend order of figure 1)."""
        seen = []
        for n in self.ids:
            if self.type[n] not in seen:
                seen.append(self.type[n])
        return tuple(seen)

    @classmethod
    def from_config(cls, cfg: dict) -> "Neurons":
        rows = sorted(cfg["neurons"], key=lambda n: int(n["label"][1:]))
        return cls(tuple(n["id"] for n in rows), {n["id"]: n["label"] for n in rows}, {n["id"]: n["type"] for n in rows},
                   {n["id"]: n["session"] for n in rows}, {n["id"]: cfg["type_colors"][n["type"]] for n in rows})
