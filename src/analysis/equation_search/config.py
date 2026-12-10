"""Typed configuration of the equation search, read from configs/equation_search.yaml (ruamel.yaml round-trip mode).

Strict: a missing key, an unknown key, a wrong type or a value outside its range raises. There are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from analysis.equation_search import shapes as sh

PRODUCTION_SHAPES = ("flat", "linear", "log", "quadratic", "quadratic_log", "power", "bell", "bell_log", "sigmoid", "sigmoid_log")


@dataclass(frozen=True)
class GridsConfig:
    power_points: int
    power_exponent_range: tuple[float, float]
    centre_points: int
    width_points: int
    width_range_factors: tuple[float, float]
    quadratic_angle_steps: int


@dataclass(frozen=True)
class FeatureSpec:
    column: str
    name: str
    unit: str


@dataclass(frozen=True)
class OutcomeSpec:
    column: str
    name: str
    unit: str


@dataclass(frozen=True)
class NotEstimable:
    unit: str
    input_index: int
    reason: str


@dataclass(frozen=True)
class CvConfig:
    seed: int
    parts: int
    repeats: int
    loo_below: int


@dataclass(frozen=True)
class TiersConfig:
    a_below: int      # fewer used groups than this: descriptive only
    b_below: int      # fewer than this: tier B, otherwise tier C


@dataclass(frozen=True)
class SelectionConfig:
    sweeps: int
    relative_tie_tolerance: float
    maxfev_fold: int          # Nelder-Mead evaluations when numbers are re-tuned inside a training fold
    maxfev_candidate: int     # refinement of a grid-chosen candidate
    maxfev_base: int          # refinement of the chosen singles before the pair step
    maxfev_final: int         # refinement of the final equation
    maxfev_nested_final: int  # refinement of the equation selected inside a nested training part
    maxfev_bootstrap: int     # refit on a bootstrap sample


@dataclass(frozen=True)
class NestedConfig:
    outer_parts: int
    repeats_tier_b: int
    repeats_tier_c: int
    seed_tag: int            # second element of the outer-split seed list
    inner_seed_stride: int   # inner split seed = seed + stride * (repeat + 1)


@dataclass(frozen=True)
class DescribeConfig:
    n_perm: int
    n_boot: int
    depth_area_high: float   # |rho| above this: depth-area block reported


@dataclass(frozen=True)
class GpConfig:
    restarts: int
    length_scale_bounds: tuple[float, float]
    noise_bounds: tuple[float, float]
    noise_start: float
    constant_bounds: tuple[float, float]
    gap: float               # CV R2 gap above which the GP ceiling counts as clearly better
    bound_low_tol: float
    bound_high_tol: float


@dataclass(frozen=True)
class BootstrapConfig:
    n_boot: int
    seed_tag: int
    min_refits: int
    warn_fraction: float


@dataclass(frozen=True)
class ChanceTestConfig:
    n_shuffles: int
    seed_tag: int


@dataclass(frozen=True)
class EquationSearchConfig:
    shapes: tuple[str, ...]
    active: sh.ActiveShapes
    family: str
    link: str
    max_pair_terms: int
    grids: GridsConfig
    cv: CvConfig
    tiers: TiersConfig
    selection: SelectionConfig
    nested: NestedConfig
    describe: DescribeConfig
    gp: GpConfig
    bootstrap: BootstrapConfig
    chance_test: ChanceTestConfig
    features: tuple[FeatureSpec, ...]
    outcomes: tuple[OutcomeSpec, ...]
    not_estimable: tuple[NotEstimable, ...]


def _only(m: Mapping[str, Any], keys: tuple[str, ...], where: str) -> None:
    if not isinstance(m, Mapping):
        raise ValueError(f"{where}: expected a mapping")
    missing = [k for k in keys if k not in m]
    extra = [k for k in m if k not in keys]
    if missing or extra:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {extra}")


def _int(m, k, where, lo=None):
    v = m[k]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{where}.{k}: expected an integer, got {v!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{where}.{k}: must be >= {lo}, got {v}")
    return int(v)


def _float(m, k, where):
    v = m[k]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{where}.{k}: expected a number, got {v!r}")
    return float(v)


def _pair(m, k, where):
    v = m[k]
    if len(v) != 2:
        raise ValueError(f"{where}.{k}: expected two numbers")
    a, b = float(v[0]), float(v[1])
    if not a < b:
        raise ValueError(f"{where}.{k}: first must be below second")
    return (a, b)


def parse_config(raw: Mapping[str, Any]) -> EquationSearchConfig:
    _only(raw, ("shapes", "family", "link", "max_pair_terms", "grids", "cv", "tiers", "selection", "nested", "describe",
                "gp", "bootstrap", "chance_test", "features", "outcomes", "not_estimable"), "equation_search")
    shapes = tuple(str(s) for s in raw["shapes"])
    if shapes != PRODUCTION_SHAPES:
        raise ValueError(f"shapes must be exactly {list(PRODUCTION_SHAPES)} (flat plus nine, no hinge); got {list(shapes)}")
    if raw["family"] != "gamma" or raw["link"] != "log":
        raise ValueError("family must be gamma and link must be log")
    if raw["max_pair_terms"] != 1:
        raise ValueError("max_pair_terms must be 1")
    g = raw["grids"]
    _only(g, ("power_points", "power_exponent_range", "centre_points", "width_points", "width_range_factors", "quadratic_angle_steps"), "grids")
    grids = GridsConfig(_int(g, "power_points", "grids", 2), _pair(g, "power_exponent_range", "grids"), _int(g, "centre_points", "grids", 2),
                        _int(g, "width_points", "grids", 2), _pair(g, "width_range_factors", "grids"), _int(g, "quadratic_angle_steps", "grids", 2))
    c = raw["cv"]
    _only(c, ("seed", "parts", "repeats", "loo_below"), "cv")
    cv = CvConfig(_int(c, "seed", "cv"), _int(c, "parts", "cv", 2), _int(c, "repeats", "cv", 1), _int(c, "loo_below", "cv", 0))
    t = raw["tiers"]
    _only(t, ("a_below", "b_below"), "tiers")
    tiers = TiersConfig(_int(t, "a_below", "tiers", 1), _int(t, "b_below", "tiers", 1))
    if not tiers.a_below < tiers.b_below:
        raise ValueError("tiers.a_below must be below tiers.b_below")
    s = raw["selection"]
    keys = ("sweeps", "relative_tie_tolerance", "maxfev_fold", "maxfev_candidate", "maxfev_base", "maxfev_final", "maxfev_nested_final", "maxfev_bootstrap")
    _only(s, keys, "selection")
    selection = SelectionConfig(_int(s, "sweeps", "selection", 1), _float(s, "relative_tie_tolerance", "selection"),
                                *(_int(s, k, "selection", 1) for k in keys[2:]))
    n = raw["nested"]
    _only(n, ("outer_parts", "repeats_tier_b", "repeats_tier_c", "seed_tag", "inner_seed_stride"), "nested")
    nested = NestedConfig(*(_int(n, k, "nested", 1) for k in ("outer_parts", "repeats_tier_b", "repeats_tier_c", "seed_tag", "inner_seed_stride")))
    d = raw["describe"]
    _only(d, ("n_perm", "n_boot", "depth_area_high"), "describe")
    describe = DescribeConfig(_int(d, "n_perm", "describe", 1), _int(d, "n_boot", "describe", 1), _float(d, "depth_area_high", "describe"))
    q = raw["gp"]
    _only(q, ("restarts", "length_scale_bounds", "noise_bounds", "noise_start", "constant_bounds", "gap", "bound_low_tol", "bound_high_tol"), "gp")
    gp = GpConfig(_int(q, "restarts", "gp", 0), _pair(q, "length_scale_bounds", "gp"), _pair(q, "noise_bounds", "gp"), _float(q, "noise_start", "gp"),
                  _pair(q, "constant_bounds", "gp"), _float(q, "gap", "gp"), _float(q, "bound_low_tol", "gp"), _float(q, "bound_high_tol", "gp"))
    b = raw["bootstrap"]
    _only(b, ("n_boot", "seed_tag", "min_refits", "warn_fraction"), "bootstrap")
    boot = BootstrapConfig(_int(b, "n_boot", "bootstrap", 1), _int(b, "seed_tag", "bootstrap"), _int(b, "min_refits", "bootstrap", 1), _float(b, "warn_fraction", "bootstrap"))
    ct = raw["chance_test"]
    _only(ct, ("n_shuffles", "seed_tag"), "chance_test")
    chance = ChanceTestConfig(_int(ct, "n_shuffles", "chance_test", 1), _int(ct, "seed_tag", "chance_test"))
    feats = []
    for f in raw["features"]:
        _only(f, ("column", "name", "unit"), "features[]")
        feats.append(FeatureSpec(str(f["column"]), str(f["name"]), str(f["unit"])))
    if [f.name for f in feats] != ["velocity", "depth", "area"]:
        raise ValueError("features must be velocity, depth, area in this order")
    outs = []
    for o in raw["outcomes"]:
        _only(o, ("column", "name", "unit"), "outcomes[]")
        outs.append(OutcomeSpec(str(o["column"]), str(o["name"]), str(o["unit"])))
    ne = []
    for e in raw["not_estimable"]:
        _only(e, ("unit", "input_index", "reason"), "not_estimable[]")
        ne.append(NotEstimable(str(e["unit"]), _int(e, "input_index", "not_estimable[]", 0), str(e["reason"])))
    return EquationSearchConfig(shapes, sh.active_shapes(shapes), "gamma", "log", 1, grids, cv, tiers, selection, nested, describe, gp, boot,
                                chance, tuple(feats), tuple(outs), tuple(ne))


def load_config(path: str | Path) -> EquationSearchConfig:
    yaml = YAML(typ="rt")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.load(fh)
    return parse_config(raw)
