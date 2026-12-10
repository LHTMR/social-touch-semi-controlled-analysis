"""No production config, script or module may name the retired velocity fields (plan phase 5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis.touch_response_curves.curve_config import parse_curves_config
from analysis.touch_response_curves.group_curve_config import parse_group_curves_config
from analysis.touch_response_curves.gui.group_data import read_viewer_config
from analysis.touch_response_curves.figures.touch_labels_vs_measured import read_config
from analysis.touch_response_curves.retired_velocity import RETIRED_VELOCITY_FIELDS, raise_if_retired_velocity

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_MODULE = REPO_ROOT / "src" / "analysis" / "touch_response_curves" / "retired_velocity.py"
LEGACY_DIR = REPO_ROOT / "configs" / "legacy"


def _production_files() -> list[Path]:
    files = [p for p in (REPO_ROOT / "configs").glob("*.yaml")]
    files += [p for p in (REPO_ROOT / "src").rglob("*.py") if p != GUARD_MODULE]
    files += list((REPO_ROOT / "scripts").glob("*.py"))
    return files


@pytest.mark.parametrize("name", sorted(RETIRED_VELOCITY_FIELDS))
def test_no_production_file_names_a_retired_velocity_field(name):
    offenders = [str(p) for p in _production_files() if name in p.read_text(encoding="utf-8")]
    assert not offenders, f"{name} still named in: {offenders}"


RETIRED_HEADER, SANDBOX_HEADER = "# RETIRED velocity", "# LEGACY (plan phase 6b"


def _retired_legacy_configs() -> list[Path]:
    return sorted(p for p in LEGACY_DIR.glob("touch_*.yaml") if p.read_text(encoding="utf-8").startswith(RETIRED_HEADER))


def test_retired_configs_live_in_legacy_with_a_retired_header():
    legacy = sorted(LEGACY_DIR.glob("touch_*.yaml"))
    assert len(_retired_legacy_configs()) == 6                      # the configs of the retired velocity (plan phase 5)
    others = [p for p in legacy if p not in _retired_legacy_configs()]
    assert len(others) == 10                                        # the sandbox-bound baseline configs moved in plan phase 6b
    for path in others:
        assert path.read_text(encoding="utf-8").startswith(SANDBOX_HEADER), path


def test_guard_raises_on_nested_retired_names():
    with pytest.raises(ValueError, match="tap_approach_w100"):
        raise_if_retired_velocity({"a": [{"columns": {"tap": "tap_approach_w100"}}]}, "x")
    with pytest.raises(ValueError, match="stroke_tangential"):
        raise_if_retired_velocity({"stroke_tangential": 1}, "x")
    raise_if_retired_velocity({"columns": {"tap": "tap_fall_speed", "stroke": "stroke_contact_speed"}}, "x")


@pytest.mark.parametrize("path", sorted(p for p in LEGACY_DIR.glob("touch_response_*curves*.yaml") if p.read_text(encoding="utf-8").startswith("# RETIRED velocity")))
def test_legacy_configs_are_refused_by_the_config_readers(path):
    from ruamel.yaml import YAML

    raw = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    if "group_viewer" in path.name:
        with pytest.raises(ValueError, match="retired velocity"):
            read_viewer_config(path, LEGACY_DIR)
    elif "group_curves" in path.name:
        with pytest.raises(ValueError, match="retired velocity"):
            parse_group_curves_config(raw)
    else:
        with pytest.raises(ValueError, match="retired velocity"):
            parse_curves_config(raw)


def test_legacy_labels_config_is_refused():
    with pytest.raises(ValueError, match="retired velocity"):
        read_config(LEGACY_DIR / "touch_labels_vs_measured.yaml")
