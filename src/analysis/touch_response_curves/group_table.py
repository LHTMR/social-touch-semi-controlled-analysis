"""Load and validate the frozen table of touch groups and their map outcomes.

One row is one group: a box of similar touches of one neuron × contact type, with its member
touches, the medians of its touches on the three dimensions, and its receptive-field map
outcomes. Boxes keep their overlapping placement, so two groups can share touches, within a
grid and across the three grids. Which groups share touches is read from the member lists.

Any mismatch with the declared expectation raises. A blank outcome is absent for that group
and stays blank, while a 0 is a real value and stays 0.

This module must not know about shapes, scoring or figures.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.touch_response_curves.touch_table import sha256_of_file

_MEDIAN_RELATIVE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class GroupTableExpectation:
    """What the group table must hold. All values are supplied by the caller."""

    sha256: str
    n_groups: int
    n_neurons: int
    contact_types: tuple[str, ...]
    group_key_column: str
    neuron_column: str
    contact_type_column: str
    members_column: str
    n_touches_column: str
    outcome_status_prefix: str
    blank_counts_per_outcome: Mapping[str, int]
    x_columns: tuple[str, ...]

    @property
    def required_columns(self) -> tuple[str, ...]:
        names = [
            self.group_key_column,
            self.neuron_column,
            self.contact_type_column,
            self.members_column,
            self.n_touches_column,
            *self.x_columns,
        ]
        for outcome in self.blank_counts_per_outcome:
            names.extend((outcome, f"{self.outcome_status_prefix}{outcome}"))
        return tuple(names)


@dataclass(frozen=True)
class TouchColumns:
    """The touch table's columns needed to recompute a group's medians."""

    neuron: str
    contact_type: str
    touch: str
    # Per x column of the group table: the touch column for each contact type.
    x_by_contact_type: Mapping[str, Mapping[str, str]]


def parse_members(text: str, context: str) -> tuple[int, ...]:
    """Return a group's member touches from its space-separated list, or raise if malformed."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{context}: empty member list")
    members = tuple(int(part) for part in text.split())
    if len(set(members)) != len(members):
        raise ValueError(f"{context}: a touch appears twice in the member list")
    return members


def members_of_groups(groups: pd.DataFrame, expectation: GroupTableExpectation) -> list[tuple[int, ...]]:
    """Return each row's member touches, in the table's row order."""
    return [
        parse_members(text, str(key))
        for text, key in zip(groups[expectation.members_column], groups[expectation.group_key_column])
    ]


def overlap_matrix(members: list[tuple[int, ...]]) -> np.ndarray:
    """Return a groups × groups boolean matrix: do these two groups share at least one touch?

    The diagonal is True, since a non-empty group shares its touches with itself.
    """
    if not members:
        raise ValueError("No groups to compare")
    position_of_touch = {touch: index for index, touch in enumerate(sorted({t for group in members for t in group}))}
    incidence = np.zeros((len(members), len(position_of_touch)), dtype=np.int32)
    for index, group in enumerate(members):
        if not group:
            raise ValueError(f"Group at row {index} has no members")
        incidence[index, [position_of_touch[touch] for touch in group]] = 1
    return (incidence @ incidence.T) > 0


def _raise_unless_units_complete(table: pd.DataFrame, expectation: GroupTableExpectation, path: Path) -> None:
    found = set(table[expectation.contact_type_column].unique())
    if found != set(expectation.contact_types):
        raise ValueError(f"{path}: contact types {sorted(map(str, found))}, expected {sorted(expectation.contact_types)}")
    n_neurons = table[expectation.neuron_column].nunique()
    if n_neurons != expectation.n_neurons:
        raise ValueError(f"{path}: {n_neurons} neurons, expected {expectation.n_neurons}")
    units = table[[expectation.neuron_column, expectation.contact_type_column]].drop_duplicates()
    if len(units) != expectation.n_neurons * len(expectation.contact_types):
        raise ValueError(f"{path}: {len(units)} neuron × contact types present")


def _raise_unless_outcomes_match(table: pd.DataFrame, expectation: GroupTableExpectation, path: Path) -> None:
    """A blank must have a status saying why, and a value must have status ok."""
    for column, expected_blank in expectation.blank_counts_per_outcome.items():
        values = table[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"{path}: outcome {column} is not numeric ({values.dtype})")
        if np.isinf(values.dropna()).any():
            raise ValueError(f"{path}: outcome {column} holds infinite values")
        if (values.dropna() < 0).any():
            raise ValueError(f"{path}: outcome {column} holds negative values")
        n_blank = int(values.isna().sum())
        if n_blank != expected_blank:
            raise ValueError(f"{path}: {column} has {n_blank} blanks, expected {expected_blank}")
        is_ok = table[f"{expectation.outcome_status_prefix}{column}"] == "ok"
        if (values.isna() & is_ok).any() or (values.notna() & ~is_ok).any():
            raise ValueError(f"{path}: {column} disagrees with its status column")


def _raise_unless_x_columns_valid(table: pd.DataFrame, expectation: GroupTableExpectation, path: Path) -> None:
    for column in expectation.x_columns:
        values = table[column]
        if not pd.api.types.is_numeric_dtype(values) or not np.all(np.isfinite(values)) or (values <= 0).any():
            raise ValueError(f"{path}: every group must have a finite {column} above 0")


def _raise_unless_members_consistent(table: pd.DataFrame, expectation: GroupTableExpectation, path: Path) -> None:
    members = members_of_groups(table, expectation)
    sizes = np.array([len(group) for group in members])
    if not np.array_equal(sizes, table[expectation.n_touches_column].to_numpy()):
        raise ValueError(f"{path}: {expectation.n_touches_column} disagrees with the member lists")
    frame = pd.DataFrame(
        {
            "neuron": table[expectation.neuron_column].to_numpy(),
            "contact": table[expectation.contact_type_column].to_numpy(),
            "members": [frozenset(group) for group in members],
        }
    )
    if frame.duplicated().any():
        raise ValueError(f"{path}: {int(frame.duplicated().sum())} groups repeat another group's member set")


def load_group_table(path: Path, expectation: GroupTableExpectation) -> pd.DataFrame:
    """Return the validated group table, or raise on any mismatch with the expectation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Group table not found: {path}")
    found_hash = sha256_of_file(path)
    if found_hash != expectation.sha256:
        raise ValueError(f"{path}: SHA-256 {found_hash}, expected {expectation.sha256}")
    table = pd.read_csv(path)
    missing = [name for name in expectation.required_columns if name not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if len(table) != expectation.n_groups:
        raise ValueError(f"{path}: {len(table)} groups, expected {expectation.n_groups}")
    if table[expectation.group_key_column].duplicated().any():
        raise ValueError(f"{path}: group keys are not unique")
    _raise_unless_units_complete(table, expectation, path)
    _raise_unless_outcomes_match(table, expectation, path)
    _raise_unless_x_columns_valid(table, expectation, path)
    _raise_unless_members_consistent(table, expectation, path)
    return table


def load_touches_of_groups(path: Path, sha256: str, columns: TouchColumns) -> pd.DataFrame:
    """Return the touch table indexed by neuron, contact type and touch number, hash checked."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Touch table not found: {path}")
    found_hash = sha256_of_file(path)
    if found_hash != sha256:
        raise ValueError(f"{path}: SHA-256 {found_hash}, expected {sha256}")
    touches = pd.read_csv(path).set_index([columns.neuron, columns.contact_type, columns.touch]).sort_index()
    if touches.index.duplicated().any():
        raise ValueError(f"{path}: a neuron × contact type holds a touch number twice")
    return touches


def values_of_members(
    touches: pd.DataFrame, neuron: str, contact_type: str, members: tuple[int, ...], column: str
) -> np.ndarray:
    """Return one touch column for a group's members, or raise if a member is unknown."""
    index = [(neuron, contact_type, touch) for touch in members]
    return touches.loc[index, column].to_numpy(dtype=float)


def raise_unless_groups_match_touches(
    groups: pd.DataFrame, touches: pd.DataFrame, expectation: GroupTableExpectation, columns: TouchColumns
) -> None:
    """Raise unless each group's medians recompute from its members and every touch is in a group."""
    members = members_of_groups(groups, expectation)
    seen: set[tuple[str, str, int]] = set()
    for row_index, group in enumerate(members):
        row = groups.iloc[row_index]
        neuron = row[expectation.neuron_column]
        contact_type = row[expectation.contact_type_column]
        seen.update((neuron, contact_type, touch) for touch in group)
        for x_column, per_contact in columns.x_by_contact_type.items():
            values = values_of_members(touches, neuron, contact_type, group, per_contact[contact_type])
            median = float(np.median(values))
            if not np.isclose(median, row[x_column], rtol=_MEDIAN_RELATIVE_TOLERANCE, atol=0.0):
                raise ValueError(
                    f"Group {row[expectation.group_key_column]}: {x_column} is {row[x_column]}, "
                    f"its members give {median}"
                )
    not_in_a_group = set(touches.index) - seen
    if not_in_a_group:
        raise ValueError(f"{len(not_in_a_group)} touches are in no group, first {sorted(not_in_a_group)[0]}")
