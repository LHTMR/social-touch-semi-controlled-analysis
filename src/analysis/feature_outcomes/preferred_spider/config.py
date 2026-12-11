"""Typed settings of the preferred-versus-not-preferred figure, read from configs/preferred_vs_unpreferred_spider.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or an out-of-range value raises. There are no defaults. Paths of the config are absolute or relative to the
project data root (analysis.pipeline.data_root_paths).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config as load_feature_outcomes_config
from analysis.pipeline.data_root_paths import resolve_under_data_root


@dataclass(frozen=True)
class SpiderConfig:
    path: Path
    feature_outcomes: FeatureOutcomesConfig   # neuron types, expected groups per unit, output suffix of the run the tables come from
    group_outcomes_csv: Path
    groups_csv: Path
    output_folder: Path
    figure_name: str
    table_name: str
    caption_name: str
    neuron_labels: Mapping[str, str]          # N1..N11 -> neuron id
    outcome_column: str
    outcome_title: str
    share: float
    min_groups: int
    min_finite_groups: int
    width_mm: float
    dpi: int
    few_groups_below: int
    expected_few_group_units: tuple[str, ...]


def _keys(node: Any, expected: set[str], where: str) -> None:
    if not hasattr(node, "keys"):
        raise ValueError(f"{where}: expected a mapping")
    got = set(node.keys())
    if got != expected:
        raise ValueError(f"{where}: missing keys {sorted(expected - got)}, unknown keys {sorted(got - expected)}")


def _text(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where}: expected a non-empty string")
    return str(v)


def _int(v: Any, where: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"{where}: expected an integer >= {lo}, got {v!r}")
    return int(v)


def _num(v: Any, where: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo < v <= hi:
        raise ValueError(f"{where}: expected a number in ({lo}, {hi}], got {v!r}")
    return float(v)


def parse_config(raw: Mapping[str, Any], path: Path) -> SpiderConfig:
    _keys(raw, {"feature_outcomes_config", "inputs", "outputs", "neuron_labels", "outcome", "selection", "figure"}, "preferred_vs_unpreferred_spider")
    fo_path = path.parent / _text(raw["feature_outcomes_config"], "feature_outcomes_config")
    fo = load_feature_outcomes_config(fo_path)
    _keys(raw["inputs"], {"group_outcomes", "groups"}, "inputs")
    _keys(raw["outputs"], {"folder", "figure", "table", "caption"}, "outputs")
    labels = raw["neuron_labels"]
    _keys(labels, {f"N{i}" for i in range(1, 12)}, "neuron_labels")
    ids = {k: _text(labels[k], f"neuron_labels.{k}") for k in sorted(labels.keys(), key=lambda s: int(s[1:]))}
    if set(ids.values()) != set(fo.neuron_types):
        raise ValueError("neuron_labels name other neurons than neuron_types of the feature-outcomes config")
    if len(set(ids.values())) != len(ids):
        raise ValueError("neuron_labels lists a neuron twice")
    _keys(raw["outcome"], {"column", "title"}, "outcome")
    sel = raw["selection"]
    _keys(sel, {"share", "min_groups", "min_finite_groups"}, "selection")
    fig = raw["figure"]
    _keys(fig, {"width_mm", "dpi", "few_groups_below", "expected_few_group_units"}, "figure")
    few = tuple(_text(u, "figure.expected_few_group_units[]") for u in fig["expected_few_group_units"])
    if not set(few) <= set(fo.expected.units):
        raise ValueError("figure.expected_few_group_units names units that are not in expected.units")
    out_dir = resolve_under_data_root(_text(raw["outputs"]["folder"], "outputs.folder"))
    return SpiderConfig(
        path=path, feature_outcomes=fo,
        group_outcomes_csv=resolve_under_data_root(_text(raw["inputs"]["group_outcomes"], "inputs.group_outcomes")),
        groups_csv=resolve_under_data_root(_text(raw["inputs"]["groups"], "inputs.groups")),
        output_folder=out_dir, figure_name=_text(raw["outputs"]["figure"], "outputs.figure"), table_name=_text(raw["outputs"]["table"], "outputs.table"),
        caption_name=_text(raw["outputs"]["caption"], "outputs.caption"), neuron_labels=ids,
        outcome_column=_text(raw["outcome"]["column"], "outcome.column"), outcome_title=_text(raw["outcome"]["title"], "outcome.title"),
        share=_num(sel["share"], "selection.share", 0.0, 0.5), min_groups=_int(sel["min_groups"], "selection.min_groups", 1),
        min_finite_groups=_int(sel["min_finite_groups"], "selection.min_finite_groups", 2),
        width_mm=_num(fig["width_mm"], "figure.width_mm", 0.0, 1000.0), dpi=_int(fig["dpi"], "figure.dpi", 72),
        few_groups_below=_int(fig["few_groups_below"], "figure.few_groups_below", 1), expected_few_group_units=few)


def load_config(path: str | Path) -> SpiderConfig:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    return parse_config(YAML(typ="rt").load(p.read_text(encoding="utf-8")), p)
