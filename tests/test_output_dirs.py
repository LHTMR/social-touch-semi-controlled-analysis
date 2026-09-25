"""Tests for the ``4_analysis/`` layout contract in ``analysis.pipeline.output_dirs``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import analysis.pipeline.output_dirs as od
from analysis.pipeline.output_dirs import (
    ANALYSIS_ROOT,
    GROUPS,
    LAYOUT,
    SPATIAL_SET_CAMERA,
    VIEWER_GROUP,
    analysed_dir,
)

DOMAIN_PREFIXES = ("touch_", "spatial_", "stimulus_", "cross_")

# Documented exceptions (plan "Folder <-> node mapping" table).
SHORT_NAME_EXCEPTIONS = {"4_cross/10_cluster_rf"}
GROUP_DOMAIN_EXCEPTIONS = {"4_cross/10_tuning_rf_metrics"}

ALLOWED_GROUPS_BY_DOMAIN = {
    "touch_": {"0_foundation"},
    "spatial_": {"1_manual_settings", "2_spatial"},
    "stimulus_": {"3_stimulus"},
    "cross_": {"4_cross"},
}

STAGE_ROWS = [e for e in LAYOUT if e.group != VIEWER_GROUP]
VIEWER_ROWS = [e for e in LAYOUT if e.group == VIEWER_GROUP]


def _strip_domain(node: str) -> str:
    for prefix in DOMAIN_PREFIXES:
        if node.startswith(prefix):
            return node[len(prefix):]
    raise AssertionError(f"node {node!r} has no known domain prefix")


def _domain(node: str) -> str:
    for prefix in DOMAIN_PREFIXES:
        if node.startswith(prefix):
            return prefix
    raise AssertionError(f"node {node!r} has no known domain prefix")


def test_constants_unique():
    values = [e.path for e in LAYOUT]
    assert len(values) == len(set(values))
    constants = [e.constant for e in LAYOUT]
    assert len(constants) == len(set(constants))


def test_every_row_has_a_matching_module_constant():
    for entry in LAYOUT:
        assert getattr(od, entry.constant) == entry.path


def test_constant_shape():
    pattern = re.compile(r"^[0-4]_[a-z_]+/\d{2}_[a-z_]+$")
    for entry in STAGE_ROWS:
        value = getattr(od, entry.constant)
        assert pattern.match(value), value
        assert value == f"{entry.group}/{entry.order:02d}_{entry.name}"
    for entry in VIEWER_ROWS:
        value = getattr(od, entry.constant)
        assert entry.order is None
        assert value == f"{VIEWER_GROUP}/{entry.name}"


def test_short_name_matches_node():
    for entry in STAGE_ROWS:
        if entry.path in SHORT_NAME_EXCEPTIONS:
            assert all(_strip_domain(n) != entry.name for n in entry.nodes)
            continue
        stripped = {_strip_domain(n) for n in entry.nodes}
        assert entry.name in stripped, (entry.path, entry.nodes)


def test_short_name_example_row():
    row = next(e for e in LAYOUT if e.constant == "SPATIAL_BUILD_RESPONSE_FIELDS")
    assert (row.group, row.order, row.name, row.nodes) == (
        "2_spatial", 40, "build_response_fields", ("spatial_build_response_fields",),
    )


def test_group_matches_domain():
    for entry in STAGE_ROWS:
        domain = _domain(entry.nodes[0])
        if entry.path in GROUP_DOMAIN_EXCEPTIONS:
            assert entry.group not in ALLOWED_GROUPS_BY_DOMAIN[domain]
            continue
        assert entry.group in ALLOWED_GROUPS_BY_DOMAIN[domain], (entry.path, domain)


def test_nodes_unique():
    nodes = [n for e in LAYOUT for n in e.nodes]
    assert len(nodes) == len(set(nodes))


def test_viewer_rows_have_no_nodes():
    assert VIEWER_ROWS
    for entry in VIEWER_ROWS:
        assert entry.nodes == ()


def test_no_full_node_name_in_paths():
    nodes = [n for e in LAYOUT for n in e.nodes]
    for entry in LAYOUT:
        for node in nodes:
            assert node not in entry.path, (node, entry.path)


def test_groups_fixed():
    assert set(GROUPS) == {
        "0_foundation", "1_manual_settings", "2_spatial",
        "3_stimulus", "4_cross", "9_viewer",
    }
    assert {e.group for e in LAYOUT} == set(GROUPS)


def test_no_unsafe_paths():
    for entry in LAYOUT:
        assert ".." not in entry.path
        assert not entry.path.startswith("/")


def test_analysed_dir_joins():
    assert analysed_dir(Path("X"), SPATIAL_SET_CAMERA) == Path(
        "X/4_analysis/1_manual_settings/10_set_camera"
    )
    assert analysed_dir(Path("X"), SPATIAL_SET_CAMERA).parts[1] == ANALYSIS_ROOT


@pytest.mark.parametrize(
    "rel", ["spatial_slim_uv", "spatial_set_camera", "2_spatial", "", "../x"],
)
def test_analysed_dir_rejects_unknown(tmp_path, rel):
    with pytest.raises(ValueError):
        analysed_dir(tmp_path, rel)


def test_removed_names_are_gone():
    assert not hasattr(od, "SPATIAL_SLIM_UV")
    assert not hasattr(od, "RENAME_MAPPING")
