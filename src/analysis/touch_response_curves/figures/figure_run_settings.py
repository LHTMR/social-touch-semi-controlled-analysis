"""Which finished runs the all-outcomes figures read and where they are drawn.

With no environment variable set, the values below are those of the current build, so it is unchanged. Set
TOUCH_RESPONSE_FIGURE_SETTINGS to a yaml file to draw another run into another folder: every key of ``Settings`` is then required and
an unknown key raises. An environment variable, because the figure modules read these at import, and worker processes inherit it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

ENVIRONMENT_VARIABLE = "TOUCH_RESPONSE_FIGURE_SETTINGS"
_CROSS = Path(r"4_analysed\4_cross")


@dataclass(frozen=True)
class Settings:
    firing_dir: Path
    map_dir: Path
    root: Path
    # Outcomes the map tables hold, and whether they include the outcomes the figures ignore.
    n_table_map_outcomes: int
    tables_hold_excluded_outcomes: bool
    n_not_computable: int
    # Replace README and proposals lines. Blank keeps the current build's wording.
    readme_opening: str
    proposals_not_computable_line: str
    readme_not_computable_line: str
    # A paragraph at the top of the selector page. Blank writes none.
    page_note: str
    # The worked example of the two scores and a note on the simulation, when this run differs from the current one. Blank keeps the current text.
    two_scores_example: str
    two_scores_example_panel: str
    simulation_note: str


_CURRENT = Settings(
    firing_dir=_CROSS / "10_touch_response_curves_valid",
    map_dir=_CROSS / "10_touch_response_curves_map_outcomes",
    root=Path(r"../../../../../GitHub/touch_projects/figure_review_2026-10-05\touch_response_curves_gallery_2026-11-02\all_16_outcomes"),
    n_table_map_outcomes=9,
    tables_hold_excluded_outcomes=True,
    n_not_computable=12,
    readme_opening="",
    proposals_not_computable_line="",
    readme_not_computable_line="",
    page_note="",
    two_scores_example="",
    two_scores_example_panel="",
    simulation_note="",
)


def _read_settings(path: Path) -> Settings:
    from ruamel.yaml import YAML

    with open(path, encoding="utf-8") as handle:
        raw = dict(YAML(typ="safe").load(handle))
    names = {item.name for item in fields(Settings)}
    if set(raw) != names:
        raise ValueError(f"{path}: keys differ from the settings by {sorted(set(raw) ^ names)}")
    for key in ("firing_dir", "map_dir", "root"):
        raw[key] = Path(raw[key])
    return Settings(**raw)


_path = os.environ.get(ENVIRONMENT_VARIABLE)
SETTINGS = _read_settings(Path(_path)) if _path else _CURRENT
