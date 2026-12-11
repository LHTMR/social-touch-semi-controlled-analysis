"""Unit tests of the deterministic group search (spread checks, disjointness, seed derivation, determinism, config strictness)."""
from __future__ import annotations

import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import pytest
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups import config as C
from analysis.receptive_field_mapping.groups import search as K

LIMITS = (50.0, 3.8, 0.22)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "groups_search.yaml"


def synthetic_unit(seed: int, n: int = 60) -> np.ndarray:
    r = np.random.default_rng(seed)
    return np.column_stack([r.uniform(10, 200, n), r.uniform(1, 12, n), r.uniform(1.3, 2.4, n)])


def test_unit_seed_is_sha256_first_8_bytes_big_endian():
    expected = int.from_bytes(hashlib.sha256(b"ST13-01|tap").digest()[:8], "big")
    assert K.unit_seed("ST13-01", "tap") == expected
    assert K.unit_seed("ST13-01", "tap") != K.unit_seed("ST13-01", "stroke")
    assert K.unit_seed("ST13-01", "tap") != K.unit_seed("ST13-02", "tap")


def test_validate_accepts_disjoint_groups_within_limits():
    P = np.zeros((10, 3))
    P[5:, 0] = 1000.0
    assert K.validate([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], P, LIMITS) == 10


@pytest.mark.parametrize("axis,limit", [(0, 50.0), (1, 3.8), (2, 0.22)])
def test_validate_rejects_spread_over_limit_on_each_axis(axis, limit):
    P = np.zeros((5, 3))
    P[4, axis] = limit - 0.01
    K.validate([[0, 1, 2, 3, 4]], P, LIMITS)
    P[4, axis] = limit + 0.01
    with pytest.raises(AssertionError, match="range"):
        K.validate([[0, 1, 2, 3, 4]], P, LIMITS)


def test_validate_rejects_overlap_and_wrong_size_and_duplicates():
    P = np.zeros((12, 3))
    with pytest.raises(AssertionError, match="overlap"):
        K.validate([[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]], P, LIMITS)
    with pytest.raises(AssertionError, match="group size"):
        K.validate([[0, 1, 2, 3]], P, LIMITS)
    with pytest.raises(AssertionError, match="group size"):
        K.validate([[0, 1, 2, 3, 3]], P, LIMITS)


def test_adjacency_uses_every_axis_and_has_empty_diagonal():
    P = np.array([[0.0, 0.0, 0.0], [49.0, 3.7, 0.21], [51.0, 0.0, 0.0], [0.0, 3.9, 0.0], [0.0, 0.0, 0.23]])
    A = K.adjacency(P, LIMITS)
    assert A[0, 1] and A[1, 0]
    assert not A[0, 2] and not A[0, 3] and not A[0, 4]
    assert not A.diagonal().any()


def test_search_unit_groups_are_valid_disjoint_and_deterministic():
    P = synthetic_unit(1)
    g1, info1 = K.search_unit(P, LIMITS, "ST00-01", "tap", 300)
    K.validate(g1, P, LIMITS)
    assert info1["seed"] == K.unit_seed("ST00-01", "tap") and info1["iterations"] == 300
    assert len(g1) <= info1["bound"]
    # different global generator states and numpy seeds must not change the result
    random.seed(12345)
    np.random.seed(54321)
    g2, info2 = K.search_unit(P, LIMITS, "ST00-01", "tap", 300)
    assert g1 == g2 and info1["trajectory"] == info2["trajectory"]
    # another unit name gives another seed (the walk may still end on the same count)
    _, info3 = K.search_unit(P, LIMITS, "ST00-02", "tap", 300)
    assert info3["seed"] != info1["seed"]


def test_local_search_prefix_property_of_trajectory():
    """A smaller budget is a prefix of a longer run: the trajectory of 100 steps is a prefix of the trajectory of 400 steps."""
    P = synthetic_unit(2, n=80)
    short = K.search_unit(P, LIMITS, "ST00-03", "stroke", 100)[1]["trajectory"]
    long = K.search_unit(P, LIMITS, "ST00-03", "stroke", 400)[1]["trajectory"]
    assert long[:len(short)] == short


def test_local_search_rejects_bad_iterations():
    P = synthetic_unit(3, n=20)
    A = K.adjacency(P, LIMITS)
    with pytest.raises(ValueError, match="iterations"):
        K.local_search(A, K.bitmasks(A), [], 4, -1, 1)


def _raw() -> dict:
    return YAML(typ="rt").load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_config_loads_with_production_values():
    cfg = C.load_config(CONFIG_PATH)
    assert cfg.group_size == 5 and cfg.search_steps == 50000
    assert cfg.spread_limits == LIMITS


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("search_steps"), "missing keys"),
    (lambda r: r.update(extra=1), "unknown keys"),
    (lambda r: r.update(group_size=4), "group size"),
    (lambda r: r.update(search_steps=0), "search_steps"),
    (lambda r: r.update(seed_rule="clock"), "seed_rule"),
    (lambda r: r["spread_limits"].update(depth_mm=-1.0), "depth_mm"),
])
def test_config_rejects_bad_values(mutate, match):
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        C.parse_config(raw)
