"""Loader of the neuron metadata: unit type, participant and recording site.

Three files describe the units; none of them is written by the pipeline:

* ``semicontrol_unit-name_to_unit-type.csv`` — ``Unit_name``, ``Unit_type``.
  Its conduction-velocity column holds one literature value per class and is
  not read: it carries nothing beyond the type.
* ``MNG-DataSummary.xlsx`` (sheet ``Sheet1``) — the type in the first, unnamed
  column, ``unit name`` and ``contact position`` (the site: thumb, purlicue, ...).
  A unit spans one row per touch paradigm and the site is typed on one of them.
* ``Descriptive_stats_Participants_Afferents.xlsx`` (sheet ``Afferents``) —
  ``Unit_name``, ``Unit_type``, ``Location``, ``Nerve``, one row per recording.

The unit type must be the same in all three; a disagreement raises. The two site
columns use different vocabularies (``thumb`` against ``Digit I``) and are both
returned, never merged.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

UNIT_TYPES: tuple[str, ...] = ("SAI", "SAII", "Field", "HFA", "CT")

UNIT_TYPE_CSV_COLUMNS: tuple[str, ...] = (
    "Unit_name", "Unit_type", "conduction_velocity (m/s)", "electrode_endorgan_distance (cm)",
)
NEURON_SUMMARY_SHEET = "Sheet1"
AFFERENTS_SHEET = "Afferents"

NEURON_TABLE_COLUMNS: tuple[str, ...] = (
    "session_id", "unit_name", "participant", "unit_type", "site", "site_afferents_sheet", "nerve",
)

_SESSION_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_((ST\d+)-\d+)$")


def unit_name_and_participant(session_id: str) -> tuple[str, str]:
    """``'2022-06-14_ST13-01'`` -> ``('ST13-01', 'ST13')``."""
    match = _SESSION_PATTERN.match(session_id)
    if match is None:
        raise ValueError(
            f"Session id {session_id!r} does not follow '<yyyy-mm-dd>_ST<participant>-<unit>'."
        )
    return match.group(1), match.group(2)


def _single_value(values: pd.Series, what: str) -> str:
    """The one distinct non-missing value of *values*, as a stripped string."""
    distinct = sorted({str(v).strip() for v in values.dropna()})
    if len(distinct) != 1:
        raise ValueError(f"{what}: expected exactly one value, found {distinct}.")
    return distinct[0]


def _read_unit_type_csv(path: Path) -> pd.Series:
    table = pd.read_csv(path)
    if tuple(table.columns) != UNIT_TYPE_CSV_COLUMNS:
        raise ValueError(f"{path}: columns {list(table.columns)}, expected {list(UNIT_TYPE_CSV_COLUMNS)}.")
    if table[["Unit_name", "Unit_type"]].isna().any().any() or table["Unit_name"].duplicated().any():
        raise ValueError(f"{path}: Unit_name must be unique and neither column may be missing.")
    return table.set_index(table["Unit_name"].str.strip())["Unit_type"].str.strip()


def _read_neuron_summary(path: Path) -> pd.DataFrame:
    table = pd.read_excel(path, sheet_name=NEURON_SUMMARY_SHEET)
    type_column = table.columns[0]
    if not str(type_column).startswith("Unnamed"):
        raise ValueError(
            f"{path}: the first column of {NEURON_SUMMARY_SHEET!r} is {type_column!r}; the unit type "
            f"is expected in a first column without a header."
        )
    for column in ("unit name", "contact position"):
        if column not in table.columns:
            raise ValueError(f"{path}: sheet {NEURON_SUMMARY_SHEET!r} has no column {column!r}.")
    table = table.rename(columns={type_column: "unit_type"})
    table["unit name"] = table["unit name"].astype("string").str.strip()
    return table


def _read_afferents(path: Path) -> pd.DataFrame:
    table = pd.read_excel(path, sheet_name=AFFERENTS_SHEET)
    for column in ("Unit_name", "Unit_type", "Location", "Nerve"):
        if column not in table.columns:
            raise ValueError(f"{path}: sheet {AFFERENTS_SHEET!r} has no column {column!r}.")
    table["Unit_name"] = table["Unit_name"].astype("string").str.strip()
    return table


def load_neuron_table(
    unit_type_csv_path: Path,
    neuron_summary_xlsx_path: Path,
    afferents_xlsx_path: Path,
    session_ids: tuple[str, ...],
) -> pd.DataFrame:
    """One row per session of *session_ids*: type, participant and site.

    Raises when a unit is absent from a file, when a file gives it more than one
    type, site or nerve, when the three files disagree on its type, or when the
    type is not one of :data:`UNIT_TYPES`.
    """
    paths = {
        "unit-type CSV": Path(unit_type_csv_path),
        "neuron summary": Path(neuron_summary_xlsx_path),
        "afferents sheet": Path(afferents_xlsx_path),
    }
    for what, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{what} not found: {path}")
    if len(session_ids) == 0 or len(set(session_ids)) != len(session_ids):
        raise ValueError(f"session_ids must be non-empty and unique, got {session_ids}.")

    csv_types = _read_unit_type_csv(paths["unit-type CSV"])
    summary = _read_neuron_summary(paths["neuron summary"])
    afferents = _read_afferents(paths["afferents sheet"])

    rows = []
    for session_id in session_ids:
        unit, participant = unit_name_and_participant(session_id)
        if unit not in csv_types.index:
            raise ValueError(f"{paths['unit-type CSV']}: unit {unit!r} ({session_id}) is absent.")
        summary_rows = summary[summary["unit name"] == unit]
        afferent_rows = afferents[afferents["Unit_name"] == unit]
        if len(summary_rows) == 0:
            raise ValueError(f"{paths['neuron summary']}: unit {unit!r} ({session_id}) is absent.")
        if len(afferent_rows) == 0:
            raise ValueError(f"{paths['afferents sheet']}: unit {unit!r} ({session_id}) is absent.")
        types = {
            "unit-type CSV": str(csv_types[unit]),
            "neuron summary": _single_value(
                summary_rows["unit_type"], f"{paths['neuron summary']} type of {unit}"),
            "afferents sheet": _single_value(
                afferent_rows["Unit_type"], f"{paths['afferents sheet']} Unit_type of {unit}"),
        }
        if len(set(types.values())) != 1:
            raise ValueError(f"Unit {unit!r} ({session_id}): the metadata files disagree on its type: {types}.")
        unit_type = types["unit-type CSV"]
        if unit_type not in UNIT_TYPES:
            raise ValueError(f"Unit {unit!r} ({session_id}): type {unit_type!r} is not one of {UNIT_TYPES}.")
        rows.append({
            "session_id": session_id,
            "unit_name": unit,
            "participant": participant,
            "unit_type": unit_type,
            "site": _single_value(
                summary_rows["contact position"], f"{paths['neuron summary']} contact position of {unit}"),
            "site_afferents_sheet": _single_value(
                afferent_rows["Location"], f"{paths['afferents sheet']} Location of {unit}"),
            "nerve": _single_value(afferent_rows["Nerve"], f"{paths['afferents sheet']} Nerve of {unit}"),
        })

    table = pd.DataFrame(rows, columns=list(NEURON_TABLE_COLUMNS))
    if len(table) != len(session_ids) or table.isna().any().any() or table["unit_name"].duplicated().any():
        raise ValueError("Neuron table must hold one complete row per session and one session per unit.")
    logger.info(
        "[RF drivers] neuron table: %d units, types %s, sites %s.",
        len(table), table["unit_type"].value_counts().to_dict(), table["site"].value_counts().to_dict(),
    )
    return table
