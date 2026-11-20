"""configs/feature_outcomes.yaml and its smoke twin: strict loading, no defaults, partial runs labelled."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.feature_outcomes import config as FC

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SRC = Path(__file__).resolve().parents[1] / "src" / "analysis" / "feature_outcomes"


def raw(name="feature_outcomes.yaml"):
    return YAML(typ="rt").load((CONFIGS / name).read_text(encoding="utf-8"))


def parse(r, name="feature_outcomes.yaml"):
    return FC.parse_config(r, CONFIGS / name, "x")


def test_production_config_covers_all_units_and_has_no_suffix():
    c = FC.load_config(CONFIGS / "feature_outcomes.yaml")
    assert c.scope.is_complete and c.scope.units == c.expected.units and len(c.expected.units) == 22
    assert c.scope.output_suffix == "" and c.scope.chance_shuffles == 19
    assert c.compute.max_workers <= 12
    assert sum(c.expected.groups_per_unit.values()) == 1365
    assert [d.unit for d in c.expected.no_small_outline_units] == ["ST16-03 tap"] and c.expected.outline_free_outcomes == ("own__max_iff_raw_hz",)
    assert c.expected.excluded_fits == () and c.expected.skipped_grid_points == ()
    cols = [x["column"] for x in YAML(typ="rt").load((CONFIGS / "equation_search.yaml").read_text(encoding="utf-8"))["outcomes"]]
    excluded = c.expected.excluded_pairs(cols)
    assert len(excluded) == 6 and {u for u, _ in excluded} == {"ST16-03 tap"} and "own__max_iff_raw_hz" not in {o for _, o in excluded}
    assert 22 * len(cols) - len(excluded) == 148
    assert set(c.sub_config_paths) == set(FC.SUB_CONFIGS)


def test_smoke_config_is_partial_and_separated_by_suffix():
    c = FC.load_config(CONFIGS / "feature_outcomes_smoke.yaml")
    assert not c.scope.is_complete and c.scope.units == ("ST13-03 stroke", "ST16-03 tap", "ST18-01 tap")
    assert c.scope.output_suffix == "_smoke" and c.scope.chance_shuffles == 1
    assert c.scope.neurons == ("ST13-03", "ST16-03", "ST18-01")


def test_a_partial_run_without_a_suffix_raises():
    r = raw("feature_outcomes_smoke.yaml")
    r["scope"]["output_suffix"] = ""
    with pytest.raises(ValueError, match="output_suffix"):
        parse(r, "feature_outcomes_smoke.yaml")


@pytest.mark.parametrize("section", ["configs", "scope", "compute", "neuron_types", "expected", "verify", "page"])
def test_a_missing_section_raises(section):
    r = copy.deepcopy(raw())
    del r[section]
    with pytest.raises(ValueError, match="missing keys"):
        parse(r)


def test_an_unknown_key_raises():
    r = raw()
    r["scope"]["surprise"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        parse(r)


def test_worker_cap_above_twelve_raises():
    r = raw()
    r["compute"]["max_workers"] = 13
    with pytest.raises(ValueError, match="max_workers"):
        parse(r)


def test_unknown_scope_unit_raises():
    r = raw("feature_outcomes_smoke.yaml")
    r["scope"]["units"] = ["ST99-99 tap"]
    with pytest.raises(ValueError, match="not in expected.units"):
        parse(r, "feature_outcomes_smoke.yaml")


def test_declared_unit_outside_expected_units_raises():
    r = raw()
    r["expected"]["no_small_outline_units"][0]["unit"] = "ST99-99 tap"
    with pytest.raises(ValueError, match="not in expected.units"):
        parse(r)


def test_group_counts_must_cover_exactly_the_units():
    r = raw()
    del r["expected"]["groups_per_unit"]["ST13-01 tap"]
    with pytest.raises(ValueError, match="groups_per_unit"):
        parse(r)


def test_a_missing_sub_config_file_raises():
    r = raw()
    r["configs"]["equation_search"] = "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        parse(r)


def test_yaml_is_read_with_ruamel_only():
    for p in SRC.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "import yaml" not in text and "from yaml" not in text, p
        assert "safe_load" not in text, p
