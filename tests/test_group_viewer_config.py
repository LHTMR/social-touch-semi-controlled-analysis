"""configs/group_viewer_contact_speed.yaml: the production viewer config (new velocity, paths relative to --inputs-root). The window is never opened here."""
from __future__ import annotations

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.touch_response_curves.gui.group_data import read_viewer_config
from analysis.touch_response_curves.retired_velocity import raise_if_retired_velocity

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "group_viewer_contact_speed.yaml"


def raw():
    return YAML(typ="rt").load(CONFIG.read_text(encoding="utf-8"))


def test_uses_the_new_velocity_columns_and_no_retired_name():
    y = raw()
    assert dict(y["touch_table"]["velocity_column"]) == {"tap": "tap_fall_speed", "stroke": "stroke_contact_speed"}
    raise_if_retired_velocity(y, "viewer config")


def test_every_input_path_is_relative_to_the_inputs_root():
    y = raw()
    paths = [*y["input"].values(), y["results"]["results_dir"], *y["fixed_perimeters"].values()]
    assert len(paths) == 7
    for p in paths:
        assert not Path(str(p)).is_absolute() and ":" not in str(p), p


def test_missing_inputs_root_or_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a folder"):
        read_viewer_config(CONFIG, tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_viewer_config(CONFIG, tmp_path)


def test_unknown_or_missing_result_key_raises(tmp_path):
    y = raw()
    del y["results"]["cm_dir"]
    p = tmp_path / "v.yaml"
    with open(p, "w", encoding="utf-8") as fh:
        YAML(typ="rt").dump(y, fh)
    with pytest.raises(ValueError, match="results"):
        read_viewer_config(p, tmp_path)
