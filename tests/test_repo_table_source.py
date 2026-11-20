"""The units are read from the single-touch table of the repo's own table stage (inputs.table_source repo_built, plan phase 3); the frozen 2026-11-19 tables
stay available only through the pinned legacy config."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups.config import (TABLE_SOURCE_FROZEN, TABLE_SOURCE_REPO, load_config, parse_config, with_repo_table)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PRODUCTION = CONFIGS / "groups_search.yaml"
LEGACY = CONFIGS / "legacy" / "groups_search_2026-11-19.yaml"


def raw(path: Path) -> dict:
    return YAML(typ="rt").load(path.read_text(encoding="utf-8"))


def test_production_config_reads_the_repo_table_and_the_legacy_config_the_frozen_tables():
    prod, legacy = load_config(PRODUCTION), load_config(LEGACY)
    assert prod.inputs.table_source == TABLE_SOURCE_REPO and prod.inputs.frozen_table_old is None and prod.inputs.repo_table is None
    assert prod.inputs.expected_units == 22 and prod.inputs.expected_valid_total == 7145 == sum(prod.inputs.expected_valid_by_unit.values())
    assert legacy.inputs.table_source == TABLE_SOURCE_FROZEN and legacy.inputs.frozen_table_old.name == "touch_table_depth_along_normal_7145.csv"
    assert legacy.inputs.expected_valid_total == 7145 and legacy.inputs.expected_valid_by_unit == {}
    assert prod.spread_limits == legacy.spread_limits and prod.search_steps == legacy.search_steps    # only the input source differs


@pytest.mark.parametrize("mutate", [
    lambda r: r["inputs"].update(table_source="somewhere"),
    lambda r: r["inputs"].pop("expected_valid_by_unit"),
    lambda r: r["inputs"].update(frozen_table_old="x.csv"),                                  # a frozen key in the repo variant
    lambda r: r["inputs"].update(expected_valid_by_unit={}),
    lambda r: r["inputs"].update(expected_valid_by_unit={"ST13-01 wave": 3}),
    lambda r: r["inputs"].update(expected_valid_by_unit={"ST13-01 tap": 0}),
    lambda r: r["inputs"].update(reprocessed_neuron=""),
])
def test_repo_variant_of_the_config_raises_on_bad_input(mutate):
    r = raw(PRODUCTION)
    mutate(r)
    with pytest.raises(ValueError):
        parse_config(r)


def test_frozen_variant_raises_without_its_frozen_keys():
    r = raw(LEGACY)
    r["inputs"].pop("frozen_table_old")
    with pytest.raises(ValueError):
        parse_config(r)


def table_rows() -> pd.DataFrame:
    rows = []
    def add(neuron, contact, n_valid, n_invalid=0):
        for i in range(n_valid + n_invalid):
            ok = i < n_valid
            rows.append(dict(touch_id=f"{neuron}_{contact}_{i}", neuron_id=neuron, contact_type=contact, touch=i,
                             tap_fall_speed=10.0 + i if contact == "tap" and ok else (np.nan if contact == "tap" else np.nan),
                             stroke_contact_speed=20.0 + i if contact == "stroke" and ok else np.nan,
                             touch_depth_along_normal=1.0 if ok else np.nan, touch_area=100.0 if ok else np.nan, valid=ok))
    add("ST13-01", "tap", 3, 1)
    add("ST13-01", "stroke", 2)
    add("ST18-01", "tap", 2, 2)
    return pd.DataFrame(rows)


def repo_cfg(tmp_path, table: pd.DataFrame, counts: dict):
    r = raw(PRODUCTION)
    r["inputs"]["expected_valid_by_unit"] = counts
    path = tmp_path / "touch_table_all.csv"
    table.to_csv(path, index=False)
    return with_repo_table(parse_config(r), path)


def test_unit_tables_hold_the_valid_single_touches_of_the_present_units_with_the_file_position_as_row(tmp_path):
    cfg = repo_cfg(tmp_path, table_rows(), {"ST13-01 tap": 3, "ST13-01 stroke": 2, "ST18-01 tap": 2, "ST18-01 stroke": 4})
    tabs = FI.unit_tables(cfg)
    assert list(tabs) == ["ST13-01 stroke", "ST13-01 tap", "ST18-01 tap"]                   # sorted; the absent unit ST18-01 stroke is not made up
    assert {u: (s, len(d)) for u, (s, d) in tabs.items()} == {"ST13-01 stroke": ("old", 2), "ST13-01 tap": ("old", 3), "ST18-01 tap": ("new", 2)}
    assert tabs["ST13-01 tap"][1].row.tolist() == [0, 1, 2]                                  # the invalid single touch (position 3) is not a row of the unit
    assert tabs["ST18-01 tap"][1].row.tolist() == [6, 7]                                      # position in the whole file, invalid single touches included


def test_unit_tables_raise_when_a_unit_count_differs_or_a_unit_is_not_expected(tmp_path):
    with pytest.raises(ValueError, match="ST13-01 tap: 3 valid single touches in the table, expected 4"):
        FI.unit_tables(repo_cfg(tmp_path, table_rows(), {"ST13-01 tap": 4, "ST13-01 stroke": 2, "ST18-01 tap": 2}))
    with pytest.raises(ValueError, match="not in inputs.expected_valid_by_unit"):
        FI.unit_tables(repo_cfg(tmp_path, table_rows(), {"ST13-01 tap": 3, "ST13-01 stroke": 2}))


def test_repo_table_must_be_set_and_flagged_valid_rows_must_be_above_zero(tmp_path):
    r = raw(PRODUCTION)
    with pytest.raises(ValueError, match="no repo_table"):
        FI.unit_tables(parse_config(r))
    bad = table_rows()
    bad.loc[0, "touch_area"] = 0.0                                                            # flagged valid, area not above 0
    with pytest.raises(ValueError, match="not above 0"):
        FI.unit_tables(repo_cfg(tmp_path, bad, {"ST13-01 tap": 3, "ST13-01 stroke": 2, "ST18-01 tap": 2}))


def test_with_repo_table_refuses_the_frozen_variant():
    with pytest.raises(ValueError, match="not 'repo_built'"):
        with_repo_table(load_config(LEGACY), Path("x.csv"))
