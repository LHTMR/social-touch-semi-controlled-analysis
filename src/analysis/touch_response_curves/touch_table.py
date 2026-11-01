"""Load and validate the frozen per-touch input table of the touch response curves.

Any mismatch with the declared expectation raises: this table is the single input of the
stage, and a wrong table must never reach a fit. Blank values are read as NaN. A blank
outcome means the touch pressed no skin in that region, and it stays blank (never 0).

This module must not know about shapes, scoring or figures.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class XColumnExpectation:
    """Expected blank and non-positive touch counts of one x column in one contact type."""

    contact_type: str
    column: str
    n_blank: int
    n_non_positive: int


@dataclass(frozen=True)
class TouchTableExpectation:
    """What the input table must hold. All values are supplied by the caller."""

    sha256: str
    n_touches: int
    n_neurons: int
    contact_types: tuple[str, ...]
    touch_id_column: str
    neuron_column: str
    contact_type_column: str
    blank_counts_per_outcome: Mapping[str, int]
    x_columns: tuple[XColumnExpectation, ...]
    n_no_contact_touches: int

    @property
    def required_columns(self) -> tuple[str, ...]:
        names = [self.touch_id_column, self.neuron_column, self.contact_type_column]
        names.extend(self.blank_counts_per_outcome)
        names.extend(entry.column for entry in self.x_columns)
        return tuple(dict.fromkeys(names))


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes as lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raise_unless_columns_present(table: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; present: {list(table.columns)}")


def _raise_unless_neurons_and_contact_types_complete(
    table: pd.DataFrame, expectation: TouchTableExpectation, path: Path
) -> None:
    found_contact_types = set(table[expectation.contact_type_column].unique())
    if found_contact_types != set(expectation.contact_types):
        raise ValueError(
            f"{path}: contact types {sorted(map(str, found_contact_types))}, "
            f"expected {sorted(expectation.contact_types)}"
        )
    n_neurons = table[expectation.neuron_column].nunique()
    if n_neurons != expectation.n_neurons:
        raise ValueError(f"{path}: {n_neurons} neurons, expected {expectation.n_neurons}")
    combinations = table[[expectation.neuron_column, expectation.contact_type_column]].drop_duplicates()
    expected_combinations = expectation.n_neurons * len(expectation.contact_types)
    if len(combinations) != expected_combinations:
        raise ValueError(
            f"{path}: {len(combinations)} neuron x contact type combinations, "
            f"expected {expected_combinations}"
        )


def _raise_unless_outcomes_match(table: pd.DataFrame, expectation: TouchTableExpectation, path: Path) -> None:
    for column, expected_blank in expectation.blank_counts_per_outcome.items():
        values = table[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"{path}: outcome column {column} is not numeric ({values.dtype})")
        n_blank = int(values.isna().sum())
        if n_blank != expected_blank:
            raise ValueError(f"{path}: {column} has {n_blank} blanks, expected {expected_blank}")
        if np.isinf(values.dropna()).any():
            raise ValueError(f"{path}: {column} holds infinite values")
        if (values.dropna() < 0).any():
            raise ValueError(f"{path}: {column} holds negative firing values")


def _raise_unless_x_columns_match(table: pd.DataFrame, expectation: TouchTableExpectation, path: Path) -> None:
    for entry in expectation.x_columns:
        values = table.loc[table[expectation.contact_type_column] == entry.contact_type, entry.column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"{path}: x column {entry.column} is not numeric ({values.dtype})")
        n_blank = int(values.isna().sum())
        if n_blank != entry.n_blank:
            raise ValueError(
                f"{path}: {entry.column} in {entry.contact_type} has {n_blank} blanks, "
                f"expected {entry.n_blank}"
            )
        if np.isinf(values.dropna()).any():
            raise ValueError(f"{path}: {entry.column} in {entry.contact_type} holds infinite values")
        n_non_positive = int((values.dropna() <= 0).sum())
        if n_non_positive != entry.n_non_positive:
            raise ValueError(
                f"{path}: {entry.column} in {entry.contact_type} has {n_non_positive} values <= 0, "
                f"expected {entry.n_non_positive}"
            )


def load_touch_table(path: Path, expectation: TouchTableExpectation) -> pd.DataFrame:
    """Return the validated table, or raise on any mismatch with the expectation.

    Checks, in order: file exists, SHA-256, columns, touch count, unique touch ids,
    neuron and contact type completeness, outcome blanks, x blanks and non-positive x.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Touch table not found: {path}")
    found_hash = sha256_of_file(path)
    if found_hash != expectation.sha256:
        raise ValueError(f"{path}: SHA-256 {found_hash}, expected {expectation.sha256}")

    table = pd.read_csv(path)
    _raise_unless_columns_present(table, expectation.required_columns, path)
    if len(table) != expectation.n_touches:
        raise ValueError(f"{path}: {len(table)} touches, expected {expectation.n_touches}")
    duplicated = table.loc[table[expectation.touch_id_column].duplicated(), expectation.touch_id_column]
    if not duplicated.empty:
        raise ValueError(f"{path}: duplicate touch ids {sorted(duplicated.unique())[:10]}")
    _raise_unless_neurons_and_contact_types_complete(table, expectation, path)
    _raise_unless_outcomes_match(table, expectation, path)
    _raise_unless_x_columns_match(table, expectation, path)
    return table


def load_no_contact_touches(path: Path, table: pd.DataFrame, expectation: TouchTableExpectation) -> pd.DataFrame:
    """Return the touches with no contact, raising unless they are as expected.

    They must have the expected count, unique ids, and none of them may sit in the table.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No-contact touch list not found: {path}")
    no_contact = pd.read_csv(path)
    columns = (
        expectation.touch_id_column,
        expectation.neuron_column,
        expectation.contact_type_column,
        "reason",
    )
    _raise_unless_columns_present(no_contact, columns, path)
    if len(no_contact) != expectation.n_no_contact_touches:
        raise ValueError(f"{path}: {len(no_contact)} touches, expected {expectation.n_no_contact_touches}")
    ids = no_contact[expectation.touch_id_column]
    if ids.duplicated().any():
        raise ValueError(f"{path}: duplicate touch ids")
    overlap = sorted(set(ids) & set(table[expectation.touch_id_column]))
    if overlap:
        raise ValueError(f"{path}: no-contact touches also present in the table: {overlap}")
    return no_contact
