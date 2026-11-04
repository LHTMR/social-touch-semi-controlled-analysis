"""New depth is named in every catalogue and in the DAG; old depth keeps its entries.

``contact_depth_along_normal`` sits beside ``contact_depth``. The six catalogue
sites name it, the DAG has new groups and its own grid limit, and the existing
groups, tuning entries and limit are pinned to their old content so their figures
stay comparable. Pressure stays computed from old depth.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from ruamel.yaml import YAML

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.receptive_field_mapping.gui.touch_population_explorer import (  # noqa: E402
    _feature_unit,
)
from analysis.receptive_field_mapping.pipelines.rf_touch_feature_radar_pipeline import (  # noqa: E402
    _DISPLAY_NAMES as RADAR_DISPLAY_NAMES,
    _resolve_radar_columns,
)
from analysis.receptive_field_mapping.rendering.rf_response_tuning_renderer import (  # noqa: E402
    _display_id,
)
from analysis.touch_analytics.clustering_pipeline import DATA_TYPE_TO_COLUMNS  # noqa: E402
from utils.gui.analysis_runner_gui._feature_catalog import DATA_TYPES  # noqa: E402
from utils.gui.analysis_runner_gui.grid_group_dialog import _parse_feature_key  # noqa: E402
from utils.gui.analysis_runner_gui.task_detail_panel import _CHECKLIST_UNIVERSES  # noqa: E402

_DAG_YAML = Path(__file__).parent.parent / "configs" / "analyse_workflow_processing_dag.yaml"

NEW = "contact_depth_along_normal"
NEW_MEAN = f"{NEW}_mean"
NEW_GROUP = "canonical_iff_depth_along_normal"
NEW_LABEL = "Depth along normal (mm)"
OLD_LABEL = "Depth (mm)"


@pytest.fixture(scope="module")
def tasks() -> dict:
    with open(_DAG_YAML, "r", encoding="utf-8") as f:
        return YAML(typ="rt").load(f)["tasks"]


class TestCatalogueSites:
    def test_feature_catalog_names_new_depth_beside_old(self):
        assert NEW in DATA_TYPES
        assert "contact_depth" in DATA_TYPES

    def test_cluster_data_type_maps_to_its_own_column(self):
        assert DATA_TYPE_TO_COLUMNS[NEW] == [NEW]
        assert DATA_TYPE_TO_COLUMNS["contact_depth"] == ["contact_depth"]

    def test_radar_label(self):
        assert RADAR_DISPLAY_NAMES[NEW] == NEW_LABEL
        assert RADAR_DISPLAY_NAMES["contact_depth"] == OLD_LABEL

    def test_population_explorer_unit(self):
        assert _feature_unit(NEW_MEAN) == "mm"
        assert _feature_unit(f"{NEW}_mean_during_iff") == "mm"
        assert _feature_unit("contact_depth_mean") == "mm"

    def test_task_panel_keeps_new_depth_selectable(self):
        universe = _CHECKLIST_UNIVERSES["tuning_features"]
        assert NEW_MEAN in universe
        assert "contact_depth_mean" in universe

    def test_tuning_label(self):
        assert _display_id(NEW_MEAN) == NEW_LABEL
        assert _display_id("contact_depth_mean") == OLD_LABEL

    def test_labels_omit_the_word_overlap(self):
        for label in (RADAR_DISPLAY_NAMES[NEW], _display_id(NEW_MEAN)):
            assert "overlap" not in label.lower()

    def test_grid_dialog_parses_new_depth_as_itself_not_as_old_depth(self):
        assert _parse_feature_key(NEW_MEAN, DATA_TYPES) == (NEW, "mean")
        assert _parse_feature_key("contact_depth_mean", DATA_TYPES) == ("contact_depth", "mean")


class TestRadarResolution:
    def test_the_new_group_resolves_to_new_depth_with_its_label(self, tasks):
        spec = tasks["stimulus_render_radar"]["options"]["radar_groups"][NEW_GROUP]
        frame = pd.DataFrame(columns=[
            "contact_area_mean_during_iff",
            f"{NEW}_mean_during_iff",
            "contact_depth_mean_during_iff",
            "hand_velocity_amplitude_mean_during_iff",
        ])
        columns, labels = _resolve_radar_columns(frame, spec["features"])
        assert columns == [
            "contact_area_mean_during_iff",
            f"{NEW}_mean_during_iff",
            "hand_velocity_amplitude_mean_during_iff",
        ]
        assert labels[1] == NEW_LABEL

    def test_a_summary_without_new_depth_raises(self, tasks):
        spec = tasks["stimulus_render_radar"]["options"]["radar_groups"][NEW_GROUP]
        frame = pd.DataFrame(columns=[
            "contact_area_mean_during_iff",
            "hand_velocity_amplitude_mean_during_iff",
        ])
        with pytest.raises(ValueError, match=f"{NEW}_mean_during_iff"):
            _resolve_radar_columns(frame, spec["features"])


class TestDagGroups:
    def test_radar_new_group(self, tasks):
        group = tasks["stimulus_render_radar"]["options"]["radar_groups"][NEW_GROUP]
        assert group["enabled"] is True
        assert {k: list(v) for k, v in group["features"].items()} == {
            "contact_area": ["mean_during_iff"],
            NEW: ["mean_during_iff"],
            "hand_velocity_amplitude": ["mean_during_iff"],
        }

    def test_comparison_new_group_keeps_pressure(self, tasks):
        group = tasks["stimulus_compare_sessions"]["options"]["comparison_groups"][NEW_GROUP]
        assert group["enabled"] is True
        assert {k: list(v) for k, v in group["features"].items()} == {
            "contact_area": ["mean_during_iff"],
            NEW: ["mean_during_iff"],
            "hand_velocity_amplitude": ["mean_during_iff"],
            "pressure": ["mean_during_iff"],
        }

    def test_the_comparison_group_says_pressure_stays_on_old_depth(self):
        text = _DAG_YAML.read_text(encoding="utf-8")
        assert "# Pressure stays computed from old depth (contact_depth)" in text

    def test_existing_radar_group_is_unchanged(self, tasks):
        group = tasks["stimulus_render_radar"]["options"]["radar_groups"]["canonical_iff"]
        assert {k: list(v) for k, v in group["features"].items()} == {
            "contact_area": ["mean_during_iff"],
            "contact_depth": ["mean_during_iff"],
            "hand_velocity_amplitude": ["mean_during_iff"],
        }

    def test_existing_comparison_group_is_unchanged(self, tasks):
        group = tasks["stimulus_compare_sessions"]["options"]["comparison_groups"]["canonical_iff"]
        assert {k: list(v) for k, v in group["features"].items()} == {
            "contact_area": ["mean_during_iff"],
            "contact_depth": ["mean_during_iff"],
            "hand_velocity_amplitude": ["mean_during_iff"],
            "pressure": ["mean_during_iff"],
        }


class TestDagTuning:
    def test_tuning_features_add_new_depth_and_keep_the_rest(self, tasks):
        assert list(tasks["stimulus_response_tuning"]["options"]["tuning_features"]) == [
            "contact_area_mean",
            "pressure_mean",
            "hand_velocity_amplitude_mean",
            "contact_depth_mean",
            NEW_MEAN,
        ]

    def test_count_category_matches_old_depth(self, tasks):
        category = tasks["stimulus_response_tuning"]["options"]["count_category_by"]
        assert category[NEW_MEAN] == "force_metadata"
        assert category["contact_depth_mean"] == "force_metadata"

    def test_secondary_colour_is_velocity_and_old_pairs_are_unchanged(self, tasks):
        secondary = tasks["stimulus_response_tuning"]["options"]["secondary_color_by"]
        assert dict(secondary) == {
            "hand_velocity_amplitude_mean": "contact_depth_mean",
            "contact_depth_mean": "hand_velocity_amplitude_mean",
            NEW_MEAN: "hand_velocity_amplitude_mean",
        }


class TestDagGridLimit:
    @staticmethod
    def _grid_groups(tasks) -> dict:
        return tasks["cross_map_feature_grid"]["options"]["grid_groups"]

    def test_old_depth_limit_keeps_its_values(self, tasks):
        limit = self._grid_groups(tasks)["velocity_depth_2d"]["features"]["contact_depth_mean"]
        assert dict(limit) == {"min": 0.0, "max": 10.0, "step": 0.1, "span": 0.2}

    def test_new_depth_has_its_own_limit(self, tasks):
        features = self._grid_groups(tasks)["velocity_depth_along_normal_2d"]["features"]
        assert dict(features[NEW_MEAN]) == {"min": 0.0, "max": 40.0, "step": 0.4, "span": 0.8}
        assert "contact_depth_mean" not in features

    def test_the_two_limits_have_the_same_number_of_steps(self, tasks):
        groups = self._grid_groups(tasks)
        old = groups["velocity_depth_2d"]["features"]["contact_depth_mean"]
        new = groups["velocity_depth_along_normal_2d"]["features"][NEW_MEAN]
        assert (old["max"] - old["min"]) / old["step"] == pytest.approx(100)
        assert (new["max"] - new["min"]) / new["step"] == pytest.approx(100)

    def test_velocity_axis_and_group_settings_match_the_old_group(self, tasks):
        groups = self._grid_groups(tasks)
        old, new = groups["velocity_depth_2d"], groups["velocity_depth_along_normal_2d"]
        velocity = "hand_velocity_amplitude_mean"
        assert dict(new["features"][velocity]) == dict(old["features"][velocity])
        for key in ("enabled", "neuron_mode", "per_gesture_type",
                    "vertex_threshold_ratio", "compute_baseline"):
            assert new[key] == old[key]

    def test_the_grid_task_stays_disabled(self, tasks):
        assert tasks["cross_map_feature_grid"]["enabled"] is False


def test_preparation_comment_counts_six_columns():
    text = _DAG_YAML.read_text(encoding="utf-8")
    assert "do NOT interpolate those six" in text
    assert "those five within touches" not in text
