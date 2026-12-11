"""Each neuron's category, read from the study's neuron table and from the session data, and compared.

A label for the figures' rows and nothing more. A neuron the two sources disagree on, or that one of
them lacks, gets a category of its own saying so, in place of a guess.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.rendering.neuron_type_colors import (
    NEURON_TYPE_COLORS,
    NEURON_TYPE_ORDER,
    parse_neuron_summary_xlsx,
)
from analysis.touch_response_curves.presentation import NEUTRAL_MID

CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs" / "legacy" / "touch_response_neuron_categories.yaml"
SOURCES_DISAGREE = "sources disagree"
NO_CATEGORY = "no category"
_CONTACT_TYPES_IN_PICKLES = ("tap", "stroke")


def compare_sources(from_table: str | None, from_sessions: Sequence[str]) -> str:
    """Return the category both sources give, or say that they disagree or that one has none."""
    if from_table is None or not from_sessions:
        return NO_CATEGORY
    if set(from_sessions) != {from_table}:
        return SOURCES_DISAGREE
    return from_table


@lru_cache(maxsize=1)
def _read_sources(config_path: Path) -> tuple[Mapping[str, str], Path]:
    with open(config_path, encoding="utf-8") as handle:
        config = YAML(typ="safe").load(handle)
    return parse_neuron_summary_xlsx(resolve_under_data_root(config["neuron_summary_xlsx"])), resolve_under_data_root(config["session_pickles_dir"])


@lru_cache(maxsize=32)
def _session_categories(folder: Path, neuron: str) -> tuple[str, ...]:
    found = []
    for contact_type in _CONTACT_TYPES_IN_PICKLES:
        path = folder / f"{neuron}_{contact_type}_session.pkl"
        if path.is_file():
            with open(path, "rb") as handle:
                found.append(str(pickle.load(handle)["unit_type"]).strip())
    return tuple(found)


def categories_of(neurons: Sequence[str], config_path: Path = CONFIG_PATH) -> dict[str, str]:
    """Return each neuron's category. A missing config or table raises; a missing neuron is labelled."""
    table, folder = _read_sources(config_path)
    return {neuron: compare_sources(table.get(neuron), _session_categories(folder, neuron)) for neuron in neurons}


def category_colour(category: str) -> str:
    """Return the project's colour of a category, or grey for one saying the sources fall short. Others raise."""
    if category in (SOURCES_DISAGREE, NO_CATEGORY):
        return NEUTRAL_MID
    return NEURON_TYPE_COLORS[category]


def categories_in_order(categories: Mapping[str, str]) -> list[tuple[str, int]]:
    """Return each category present with its count, in the project's order, the labelled gaps last."""
    values = list(categories.values())
    order = [*NEURON_TYPE_ORDER, SOURCES_DISAGREE, NO_CATEGORY]
    unknown = sorted(set(values) - set(order))
    if unknown:
        raise ValueError(f"Categories with no colour: {unknown}")
    return [(category, values.count(category)) for category in order if category in values]


def short_name(neuron: str) -> str:
    """Return a neuron's name without its leading ST, or raise if it has none."""
    if not neuron.startswith("ST"):
        raise ValueError(f"{neuron} does not start with ST")
    return neuron[2:]
