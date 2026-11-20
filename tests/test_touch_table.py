"""The input table loads only when it matches every declared expectation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.touch_response_curves.touch_table import (
    TouchTableExpectation,
    XColumnExpectation,
    load_no_contact_touches,
    load_touch_table,
    sha256_of_file,
)


def small_table() -> pd.DataFrame:
    """Two neurons × two contact types, 3 touches each: 12 touches."""
    rows = []
    for neuron in ("N1", "N2"):
        for contact_type in ("tap", "stroke"):
            for index in range(3):
                rows.append(
                    {
                        "touch_id": f"{neuron}_{contact_type}_{index}",
                        "neuron_id": neuron,
                        "contact_type": contact_type,
                        "speed": 10.0 + index,
                        "firing": 5.0 + index,
                    }
                )
    table = pd.DataFrame(rows)
    table.loc[0, "firing"] = np.nan
    table.loc[1, "speed"] = -2.0
    table.loc[2, "speed"] = np.nan
    return table


def expectation_of(path: Path, **changes) -> TouchTableExpectation:
    values = dict(
        sha256=sha256_of_file(path),
        n_touches=12,
        n_neurons=2,
        contact_types=("tap", "stroke"),
        touch_id_column="touch_id",
        neuron_column="neuron_id",
        contact_type_column="contact_type",
        blank_counts_per_outcome={"firing": 1},
        x_columns=(
            XColumnExpectation("tap", "speed", n_blank=1, n_non_positive=1),
            XColumnExpectation("stroke", "speed", n_blank=0, n_non_positive=0),
        ),
        n_no_contact_touches=1,
    )
    values.update(changes)
    return TouchTableExpectation(**values)


def written(table: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "touches.csv"
    table.to_csv(path, index=False)
    return path


def test_valid_table_loads_and_keeps_blanks_blank(tmp_path):
    path = written(small_table(), tmp_path)
    table = load_touch_table(path, expectation_of(path))
    assert len(table) == 12
    assert table["firing"].isna().sum() == 1


def test_raises_on_different_file_hash(tmp_path):
    path = written(small_table(), tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_touch_table(path, expectation_of(path, sha256="0" * 64))


def test_raises_on_missing_file(tmp_path):
    path = written(small_table(), tmp_path)
    expectation = expectation_of(path)
    with pytest.raises(FileNotFoundError):
        load_touch_table(tmp_path / "absent.csv", expectation)


def test_raises_on_duplicate_touch_id(tmp_path):
    table = small_table()
    table.loc[5, "touch_id"] = table.loc[4, "touch_id"]
    path = written(table, tmp_path)
    with pytest.raises(ValueError, match="duplicate touch ids"):
        load_touch_table(path, expectation_of(path))


def test_raises_on_wrong_touch_count(tmp_path):
    path = written(small_table(), tmp_path)
    with pytest.raises(ValueError, match="13"):
        load_touch_table(path, expectation_of(path, n_touches=13))


def test_raises_on_missing_column(tmp_path):
    path = written(small_table().drop(columns="firing"), tmp_path)
    with pytest.raises(ValueError, match="missing columns"):
        load_touch_table(path, expectation_of(path))


def test_raises_on_wrong_neuron_count(tmp_path):
    path = written(small_table(), tmp_path)
    with pytest.raises(ValueError, match="neurons"):
        load_touch_table(path, expectation_of(path, n_neurons=3))


def test_raises_when_a_neuron_lacks_a_contact_type(tmp_path):
    table = small_table()
    table.loc[(table.neuron_id == "N2") & (table.contact_type == "stroke"), "contact_type"] = "tap"
    path = written(table, tmp_path)
    expectation = expectation_of(
        path,
        x_columns=(XColumnExpectation("tap", "speed", n_blank=1, n_non_positive=1),),
    )
    with pytest.raises(ValueError, match="combinations"):
        load_touch_table(path, expectation)


def test_raises_on_wrong_blank_outcome_count(tmp_path):
    path = written(small_table(), tmp_path)
    with pytest.raises(ValueError, match="blanks"):
        load_touch_table(path, expectation_of(path, blank_counts_per_outcome={"firing": 2}))


def test_raises_on_negative_firing(tmp_path):
    table = small_table()
    table.loc[3, "firing"] = -1.0
    path = written(table, tmp_path)
    with pytest.raises(ValueError, match="negative firing"):
        load_touch_table(path, expectation_of(path))


def test_raises_on_wrong_non_positive_x_count(tmp_path):
    table = small_table()
    table.loc[6, "speed"] = 0.0  # A stroke, where no value at or below 0 is expected.
    path = written(table, tmp_path)
    with pytest.raises(ValueError, match="<= 0"):
        load_touch_table(path, expectation_of(path))


def test_raises_on_infinite_x(tmp_path):
    table = small_table()
    table.loc[6, "speed"] = np.inf
    path = written(table, tmp_path)
    with pytest.raises(ValueError, match="infinite"):
        load_touch_table(path, expectation_of(path))


def no_contact_file(tmp_path: Path, touch_ids: list[str]) -> Path:
    path = tmp_path / "no_contact.csv"
    pd.DataFrame(
        {
            "touch_id": touch_ids,
            "neuron_id": "N1",
            "contact_type": "tap",
            "reason": "no contact detected",
        }
    ).to_csv(path, index=False)
    return path


def test_no_contact_touches_load_when_absent_from_the_table(tmp_path):
    path = written(small_table(), tmp_path)
    expectation = expectation_of(path)
    table = load_touch_table(path, expectation)
    listed = load_no_contact_touches(no_contact_file(tmp_path, ["N1_tap_99"]), table, expectation)
    assert list(listed["touch_id"]) == ["N1_tap_99"]


def test_no_contact_touches_raise_on_overlap_with_the_table(tmp_path):
    path = written(small_table(), tmp_path)
    expectation = expectation_of(path)
    table = load_touch_table(path, expectation)
    with pytest.raises(ValueError, match="also present"):
        load_no_contact_touches(no_contact_file(tmp_path, ["N1_tap_0"]), table, expectation)


def test_no_contact_touches_raise_on_wrong_count(tmp_path):
    path = written(small_table(), tmp_path)
    expectation = expectation_of(path)
    table = load_touch_table(path, expectation)
    with pytest.raises(ValueError, match="expected 1"):
        load_no_contact_touches(no_contact_file(tmp_path, ["a", "b"]), table, expectation)
