"""Typed configuration of the feature-outcome chain, read from configs/feature_outcomes.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.pipeline.compute_limits import ComputeLimits, limits_from_mapping
from utils.pipeline.coverage_guard import reject_coverage_keys

SUB_CONFIGS = ("single_touch_table", "global_rf", "groups_search", "groups_maps", "group_outcomes", "equation_search")


@dataclass(frozen=True)
class Scope:
    units: tuple[str, ...]
    is_complete: bool              # True: every unit of expected.units and every shuffle of the equation search
    chance_shuffles: int
    output_suffix: str

    @property
    def neurons(self) -> tuple[str, ...]:
        return tuple(sorted({u.split()[0] for u in self.units}))


@dataclass(frozen=True)
class DeclaredUnit:
    unit: str
    reason: str


@dataclass(frozen=True)
class DeclaredFit:
    unit: str
    outcome: str
    reason: str


@dataclass(frozen=True)
class DeclaredSkip:
    unit: str
    outcome: str
    shuffle: int          # -1 = the real fit
    count: int
    reason: str


@dataclass(frozen=True)
class Expected:
    units: tuple[str, ...]
    groups_per_unit: Mapping[str, int]
    no_small_outline_units: tuple[DeclaredUnit, ...]
    large_start_uncovered_units: tuple[DeclaredUnit, ...]   # units whose large-contact half has no outline: its start cell (centre of the small core) has no value under the coverage rule
    outline_free_outcomes: tuple[str, ...]          # outcome columns that need no outline; every other outcome of a no-small-outline unit is blank and not fitted
    excluded_fits: tuple[DeclaredFit, ...]
    skipped_grid_points: tuple[DeclaredSkip, ...]

    def excluded_pairs(self, outcome_columns: list[str]) -> set[tuple[str, str]]:
        """(unit, outcome) pairs that are not fitted: the declared exclusions plus every outline outcome of every unit without a small-contact outline."""
        free = set(self.outline_free_outcomes)
        unknown = free - set(outcome_columns)
        if unknown:
            raise ValueError(f"expected.outline_free_outcomes names unknown outcomes: {sorted(unknown)}")
        derived = {(d.unit, o) for d in self.no_small_outline_units for o in outcome_columns if o not in free}
        return {(e.unit, e.outcome) for e in self.excluded_fits} | derived


@dataclass(frozen=True)
class VerifyConfig:
    determinism_rerun_units: int
    refit_count: int
    refit_tolerance: float


@dataclass(frozen=True)
class PageConfig:
    title: str
    forbidden_visible_words: tuple[str, ...]


@dataclass(frozen=True)
class FeatureOutcomesConfig:
    path: Path
    sub_config_paths: Mapping[str, Path]
    scope: Scope
    compute: ComputeLimits
    neuron_types: Mapping[str, str]
    expected: Expected
    verify: VerifyConfig
    page: PageConfig
    text_sha256: str               # of this file's text, part of the input keys of the cheap stages

    def sub_config_text(self, name: str) -> str:
        return self.sub_config_paths[name].read_text(encoding="utf-8")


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


def _int(v: Any, where: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"{where} must be an integer >= {lo}, got {v!r}")
    return v


def _list(v: Any, where: str) -> list:
    if not isinstance(v, list):
        raise ValueError(f"{where} must be a list (possibly empty)")
    return v


def parse_config(raw: Mapping[str, Any], path: Path, text: str) -> FeatureOutcomesConfig:
    reject_coverage_keys(raw, "feature_outcomes", extra_keys=("coverage",))
    _keys(raw, {"configs", "scope", "compute", "neuron_types", "expected", "verify", "page"}, "feature_outcomes")
    _keys(raw["configs"], set(SUB_CONFIGS), "configs")
    subs = {k: (path.parent / _text(raw["configs"][k], f"configs.{k}")) for k in SUB_CONFIGS}
    for k, p in subs.items():
        if not p.is_file():
            raise FileNotFoundError(f"configs.{k}: {p}")
    ex = raw["expected"]
    _keys(ex, {"units", "groups_per_unit", "no_small_outline_units", "large_start_uncovered_units", "outline_free_outcomes", "excluded_fits", "skipped_grid_points"}, "expected")
    units = tuple(_text(u, "expected.units[]") for u in _list(ex["units"], "expected.units"))
    if len(units) == 0 or len(set(units)) != len(units) or list(units) != sorted(units):
        raise ValueError("expected.units must be a non-empty sorted list without duplicates")
    gpu = ex["groups_per_unit"]
    _keys(gpu, set(units), "expected.groups_per_unit")
    groups = {u: _int(gpu[u], f"expected.groups_per_unit.{u}", 1) for u in units}
    declared_units = []
    for i, d in enumerate(_list(ex["no_small_outline_units"], "expected.no_small_outline_units")):
        _keys(d, {"unit", "reason"}, f"expected.no_small_outline_units[{i}]")
        if d["unit"] not in units:
            raise ValueError(f"expected.no_small_outline_units[{i}]: unit {d['unit']!r} is not in expected.units")
        declared_units.append(DeclaredUnit(d["unit"], _text(d["reason"], "reason")))
    if len({d.unit for d in declared_units}) != len(declared_units):
        raise ValueError("expected.no_small_outline_units lists a unit twice")
    uncovered = []
    for i, d in enumerate(_list(ex["large_start_uncovered_units"], "expected.large_start_uncovered_units")):
        _keys(d, {"unit", "reason"}, f"expected.large_start_uncovered_units[{i}]")
        if d["unit"] not in units:
            raise ValueError(f"expected.large_start_uncovered_units[{i}]: unit {d['unit']!r} is not in expected.units")
        uncovered.append(DeclaredUnit(d["unit"], _text(d["reason"], "reason")))
    if len({d.unit for d in uncovered}) != len(uncovered):
        raise ValueError("expected.large_start_uncovered_units lists a unit twice")
    free = tuple(_text(c, "expected.outline_free_outcomes[]") for c in _list(ex["outline_free_outcomes"], "expected.outline_free_outcomes"))
    if len(set(free)) != len(free):
        raise ValueError("expected.outline_free_outcomes lists an outcome twice")
    excluded = []
    for i, d in enumerate(_list(ex["excluded_fits"], "expected.excluded_fits")):
        _keys(d, {"unit", "outcome", "reason"}, f"expected.excluded_fits[{i}]")
        excluded.append(DeclaredFit(_text(d["unit"], "unit"), _text(d["outcome"], "outcome"), _text(d["reason"], "reason")))
    skipped = []
    for i, d in enumerate(_list(ex["skipped_grid_points"], "expected.skipped_grid_points")):
        _keys(d, {"unit", "outcome", "shuffle", "count", "reason"}, f"expected.skipped_grid_points[{i}]")
        skipped.append(DeclaredSkip(_text(d["unit"], "unit"), _text(d["outcome"], "outcome"), _int(d["shuffle"], "shuffle", -1), _int(d["count"], "count", 1),
                                    _text(d["reason"], "reason")))
    sc = raw["scope"]
    _keys(sc, {"units", "chance_shuffles", "output_suffix"}, "scope")
    if sc["units"] == "all":
        scope_units, complete = units, True
    else:
        lst = _list(sc["units"], "scope.units")
        if not lst or any(not isinstance(u, str) for u in lst) or len(set(lst)) != len(lst):
            raise ValueError("scope.units must be 'all' or a non-empty list of distinct units")
        unknown = sorted(set(lst) - set(units))
        if unknown:
            raise ValueError(f"scope.units names units that are not in expected.units: {unknown}")
        scope_units, complete = tuple(sorted(lst)), set(lst) == set(units)
    suffix = sc["output_suffix"]
    if not isinstance(suffix, str) or (suffix and not suffix.replace("_", "").replace("-", "").isalnum()):
        raise ValueError(f"scope.output_suffix must be a string of letters, digits, '_' and '-', got {suffix!r}")
    if not complete and suffix == "":
        raise ValueError("a partial run (scope.units is not all of expected.units) needs a non-empty scope.output_suffix so that it never mixes with the full run")
    types = raw["neuron_types"]
    neurons = {u.split()[0] for u in units}
    _keys(types, neurons, "neuron_types")
    vf = raw["verify"]
    _keys(vf, {"determinism_rerun_units", "refit_count", "refit_tolerance"}, "verify")
    tol = vf["refit_tolerance"]
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 < tol < 1:
        raise ValueError("verify.refit_tolerance must be a number in (0, 1)")
    pg = raw["page"]
    _keys(pg, {"title", "forbidden_visible_words"}, "page")
    words = tuple(_text(w, "page.forbidden_visible_words[]") for w in _list(pg["forbidden_visible_words"], "page.forbidden_visible_words"))
    return FeatureOutcomesConfig(
        path=path, sub_config_paths=subs,
        scope=Scope(units=scope_units, is_complete=complete, chance_shuffles=_int(sc["chance_shuffles"], "scope.chance_shuffles", 1), output_suffix=suffix),
        compute=limits_from_mapping(raw["compute"]), neuron_types={n: _text(types[n], f"neuron_types.{n}") for n in sorted(neurons)},
        expected=Expected(units, groups, tuple(declared_units), tuple(uncovered), free, tuple(excluded), tuple(skipped)),
        verify=VerifyConfig(_int(vf["determinism_rerun_units"], "verify.determinism_rerun_units", 1), _int(vf["refit_count"], "verify.refit_count", 1), float(tol)),
        page=PageConfig(_text(pg["title"], "page.title"), words), text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())


def load_config(path: str | Path) -> FeatureOutcomesConfig:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    text = p.read_text(encoding="utf-8")
    return parse_config(YAML(typ="rt").load(text), p, text)
