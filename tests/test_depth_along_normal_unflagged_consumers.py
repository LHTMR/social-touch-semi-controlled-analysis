"""Consumers select ``contact_depth_along_normal_unflagged`` by naming it in a config.

The six catalogue sites name it, no default group does, and a radar, comparison or
tuning config that names it runs on summaries holding an empty value for a touch with
every row excluded. Figures showing depth along the normal state the rigid-model
caveat; figures on old depth stay as they were. Synthetic files in ``tmp_path`` only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from ruamel.yaml import YAML

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.pipeline.output_dirs import (  # noqa: E402
    STIMULUS_EXTRACT_FEATURES,
    analysed_dir,
)
from analysis.receptive_field_mapping.gui.touch_population_explorer import (  # noqa: E402
    _feature_unit,
)
from analysis.receptive_field_mapping.pipelines import (  # noqa: E402
    rf_response_tuning_pipeline,
)
from analysis.receptive_field_mapping.pipelines.rf_response_tuning_pipeline import (  # noqa: E402
    run_response_tuning,
)
from analysis.receptive_field_mapping.pipelines.rf_stimulus_session_comparison_pipeline import (  # noqa: E402
    run_stimulus_session_comparison,
)
from analysis.receptive_field_mapping.pipelines.rf_touch_feature_radar_pipeline import (  # noqa: E402
    _DISPLAY_NAMES as RADAR_DISPLAY_NAMES,
    _compute_gesture_stats,
    run_touch_feature_radar,
)
from analysis.receptive_field_mapping.rendering.depth_along_normal_caveat import (  # noqa: E402
    DEPTH_ALONG_NORMAL_CAVEAT,
    add_depth_along_normal_caveat,
)
from analysis.receptive_field_mapping.rendering.neuron_type_colors import (  # noqa: E402
    SessionColorScheme,
)
from analysis.receptive_field_mapping.rendering.rf_cross_neuron_renderer import (  # noqa: E402
    render_cross_neuron_comparison,
)
from analysis.receptive_field_mapping.rendering.rf_response_tuning_renderer import (  # noqa: E402
    _display_id,
    render_overlay_raw_dots,
    render_overlay_tuning_curve,
    render_session_raw_dots,
    render_session_tuning_curve,
)
from analysis.receptive_field_mapping.rendering.rf_spatial_tuning_renderer import (  # noqa: E402
    render_overlay_spatial_tuning,
    render_session_spatial_tuning,
)
from analysis.receptive_field_mapping.rendering.rf_stimulus_session_comparison_renderer import (  # noqa: E402
    render_feature_session_comparison,
    render_feature_summary_grid,
)
from analysis.receptive_field_mapping.rendering.rf_touch_feature_radar_renderer import (  # noqa: E402
    render_gesture_radar,
)
from analysis.touch_analytics.clustering_pipeline import (  # noqa: E402
    DATA_TYPE_TO_COLUMNS,
    _select_feature_columns,
)
from utils.gui.analysis_runner_gui._feature_catalog import DATA_TYPES  # noqa: E402
from utils.gui.analysis_runner_gui.grid_group_dialog import _parse_feature_key  # noqa: E402
from utils.gui.analysis_runner_gui.task_detail_panel import _CHECKLIST_UNIVERSES  # noqa: E402

_DAG_YAML = Path(__file__).parent.parent / "configs" / "analyse_workflow_processing_dag.yaml"

NEW = "contact_depth_along_normal"
UNFLAGGED = f"{NEW}_unflagged"
UNFLAGGED_MEAN = f"{UNFLAGGED}_mean"
LABEL = "Depth along normal, flagged ignored (mm)"
SESSIONS = ("2022-06-14_ST13-01", "2022-06-15_ST14-02")
GESTURES = ("tap", "stroke_proximal", "stroke_distal")
RIGID = "overlap between rigid models"


# --- the six catalogue sites -----------------------------------------------

def test_cluster_data_type():
    assert DATA_TYPE_TO_COLUMNS[UNFLAGGED] == [UNFLAGGED]


def test_feature_catalog():
    assert UNFLAGGED in DATA_TYPES


def test_radar_label():
    assert RADAR_DISPLAY_NAMES[UNFLAGGED] == LABEL
    assert RADAR_DISPLAY_NAMES[NEW] == "Depth along normal (mm)"


def test_tuning_label():
    assert _display_id(UNFLAGGED_MEAN) == LABEL
    assert _display_id(f"{NEW}_mean") == "Depth along normal (mm)"


def test_explorer_unit():
    assert _feature_unit(UNFLAGGED_MEAN) == "mm"
    assert _feature_unit(f"{UNFLAGGED}_mean_during_iff") == "mm"


def test_task_panel_offers_it():
    assert UNFLAGGED_MEAN in _CHECKLIST_UNIVERSES["tuning_features"]


def test_grid_dialog_parses_it_as_itself():
    assert _parse_feature_key(UNFLAGGED_MEAN, DATA_TYPES) == (UNFLAGGED, "mean")
    assert _parse_feature_key(f"{NEW}_mean", DATA_TYPES) == (NEW, "mean")


# --- no default group names it ---------------------------------------------

def test_the_shipped_dag_does_not_name_it():
    assert "unflagged" not in _DAG_YAML.read_text(encoding="utf-8")
    with open(_DAG_YAML, "r", encoding="utf-8") as f:
        preparation = YAML(typ="rt").load(f)["tasks"]["touch_prepare_sessions"]["options"]["preparation"]
    assert set(preparation) == {"contact_from_1khz"}


# --- a config naming it runs -----------------------------------------------

def _summary(session_index: int) -> pd.DataFrame:
    """Twelve touches, four per gesture. Touch 1 of each session has every row excluded."""
    n = 12
    depth = 2.0 + session_index + np.arange(n) * 0.5
    unflagged = depth.copy()
    unflagged[0] = np.nan
    return pd.DataFrame({
        "block_order_id": ["02"] * n,
        "trial_id": [1] * n,
        "single_touch_id": np.arange(1, n + 1),
        "session_id": [SESSIONS[session_index]] * n,
        "gesture_type": [GESTURES[i % 3] for i in range(n)],
        "contact_area_mean": 10.0 + np.arange(n),
        "contact_depth_mean": 1.0 + np.arange(n) * 0.2,
        f"{NEW}_mean": depth,
        UNFLAGGED_MEAN: unflagged,
        "hand_velocity_amplitude_mean": 20.0 + np.arange(n),
        "Nerve_freq_mean": 5.0 + np.arange(n),
    })


def _database(tmp_path: Path) -> list[tuple[Path, Path]]:
    folder = analysed_dir(tmp_path, STIMULUS_EXTRACT_FEATURES) / "mean"
    folder.mkdir(parents=True)
    configs = []
    for index, session in enumerate(SESSIONS):
        _summary(index).to_csv(folder / f"{session}_semicontrolled_touch_summary.csv", index=False)
        configs.append((tmp_path / f"{session}_semicontrolled_aggregated_session.csv", tmp_path))
    return configs


_NAMING_IT = {
    "enabled": True,
    "features": {
        "contact_area": ["mean"],
        UNFLAGGED: ["mean"],
        "hand_velocity_amplitude": ["mean"],
    },
}


@pytest.fixture
def seen_texts(monkeypatch) -> dict[str, list[str]]:
    """Every saved figure's figure-level text, by file name."""
    seen: dict[str, list[str]] = {}
    real_savefig = Figure.savefig

    def recording_savefig(self, fname, *args, **kwargs):
        seen[Path(fname).name] = [text.get_text() for text in self.texts]
        return real_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", recording_savefig)
    return seen


def test_radar_config_naming_it_renders(tmp_path, seen_texts):
    run_touch_feature_radar(_database(tmp_path), {"named": _NAMING_IT}, tmp_path / "radar")
    session = SESSIONS[0]
    png = tmp_path / "radar" / "named" / "session" / session / f"{session}_radar_all.png"
    assert png.stat().st_size > 0
    assert DEPTH_ALONG_NORMAL_CAVEAT in seen_texts[png.name]


def test_radar_median_leaves_the_empty_touch_out():
    raw = np.array([[np.nan], [2.0], [4.0]])
    stats = _compute_gesture_stats(raw / 4.0, raw, np.array(["tap", "tap", "tap"]))
    assert stats["tap"]["raw_medians"][0] == pytest.approx(3.0)


def test_comparison_config_naming_it_renders_and_keeps_the_empty_cell(tmp_path, seen_texts):
    run_stimulus_session_comparison(_database(tmp_path), {"named": _NAMING_IT}, tmp_path / "cmp")
    pooled = pd.read_csv(tmp_path / "cmp" / "named" / "pooled_feature_summary.csv")
    assert pooled[UNFLAGGED_MEAN].isna().sum() == 2
    assert pooled[f"{NEW}_mean"].isna().sum() == 0
    png = f"{UNFLAGGED_MEAN}_session_comparison.png"
    assert (tmp_path / "cmp" / "named" / "all" / png).stat().st_size > 0
    assert DEPTH_ALONG_NORMAL_CAVEAT in seen_texts[png]
    assert DEPTH_ALONG_NORMAL_CAVEAT in seen_texts["all_feature_grid.png"]


def _scheme(session_ids, xlsx_path) -> SessionColorScheme:
    assert xlsx_path.is_file()
    return SessionColorScheme(
        session_color={sid: "#cc79a7" for sid in session_ids},
        session_neuron_type={sid: "SA1" for sid in session_ids},
        type_color={"SA1": "#cc79a7"},
    )


@pytest.mark.parametrize("binning_strategy", ["sliding_window", "raw_dots"])
def test_tuning_config_naming_it_renders(tmp_path, seen_texts, monkeypatch, binning_strategy):
    monkeypatch.setattr(rf_response_tuning_pipeline, "build_session_color_scheme", _scheme)
    xlsx = tmp_path / "summary.xlsx"
    xlsx.write_bytes(b"")
    run_response_tuning(
        _database(tmp_path),
        {
            "tuning_features": [UNFLAGGED_MEAN],
            "response_metric": "iff_mean",
            "n_bins": 4,
            "clip_percentile": 0.0,
            "binning_strategy": binning_strategy,
            "neuron_summary_xlsx": str(xlsx),
        },
        tmp_path / "tuning",
        metadata_dirs={},
    )
    assert seen_texts, "no figure was saved"
    assert all(DEPTH_ALONG_NORMAL_CAVEAT in texts for texts in seen_texts.values())


def test_cluster_group_naming_it_selects_its_column_alone():
    columns = _select_feature_columns(_summary(0), {"features": {UNFLAGGED: ["mean"]}})
    assert columns == [UNFLAGGED_MEAN]


# --- the caveat ------------------------------------------------------------

def _texts(fig: Figure) -> list[str]:
    return [text.get_text() for text in fig.texts]


def test_the_caveat_states_rigid_models_and_not_pressing():
    assert RIGID in DEPTH_ALONG_NORMAL_CAVEAT
    assert "not how far the skin was pressed" in DEPTH_ALONG_NORMAL_CAVEAT


@pytest.mark.parametrize("name", [
    "Depth along normal (mm)", LABEL, f"{NEW}_mean", UNFLAGGED_MEAN, f"{NEW}_mean_during_iff",
])
def test_the_caveat_is_added_for_each_way_of_naming_it(name):
    fig = Figure()
    add_depth_along_normal_caveat(fig, ["Contact Area (mm²)", name])
    assert _texts(fig) == [DEPTH_ALONG_NORMAL_CAVEAT]


@pytest.mark.parametrize("names", [
    ["Depth (mm)"], ["contact_depth_mean", "pressure_mean"], ["contact_depth_mean", ""], [],
])
def test_any_other_figure_is_left_alone(names):
    fig = Figure()
    add_depth_along_normal_caveat(fig, names)
    assert _texts(fig) == []


def test_the_caveat_sits_under_everything_drawn():
    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot()
    ax.set_xlabel("x")
    bottom_before = fig.get_tightbbox().y0
    add_depth_along_normal_caveat(fig, [LABEL])
    box = fig.texts[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    assert box.y1 < bottom_before
    assert fig.get_tightbbox().y0 <= box.y0


def _radar(tmp_path: Path, labels: list[str]) -> None:
    three = np.array([0.2, 0.5, 0.8])
    render_gesture_radar(labels, three, three, three, "t", "#ffffff", tmp_path / "a.png", three, three)


def _comparison(tmp_path: Path, column: str, label: str) -> None:
    render_feature_session_comparison(
        _summary(0).assign(session_id=SESSIONS[0]), column, label, [SESSIONS[0]],
        {SESSIONS[0]: (0.5, 0.5, 0.5, 1.0)}, "box_strip", tmp_path / "a.png",
    )


def _grid(tmp_path: Path, column: str, label: str) -> None:
    render_feature_summary_grid(
        _summary(0).assign(session_id=SESSIONS[0]), [column], [label], [SESSIONS[0]],
        {SESSIONS[0]: (0.5, 0.5, 0.5, 1.0)}, "box_strip", tmp_path / "a.png",
    )


def _session_curve(tmp_path: Path, column: str) -> None:
    centers = np.array([1.0, 2.0, 3.0])
    render_session_tuning_curve(
        centers, np.array([1.0, np.nan, 3.0]), np.array([2, 0, 2]), column, "S", "all",
        tmp_path / "a.png", (0.0, 5.0), 5.0,
    )


def _overlay_curve(tmp_path: Path, column: str) -> None:
    centers = np.array([1.0, 2.0, 3.0])
    values = np.array([1.0, 2.0, 3.0])
    render_overlay_tuning_curve(
        {"S": (centers, values, values)}, column, "all", tmp_path / "a.png", (0.0, 5.0),
        {"S": "#ffffff"},
    )


def _session_dots(tmp_path: Path, column: str, secondary: str = "") -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    render_session_raw_dots(
        values, values, column, "S", "all", tmp_path / "a.png", (0.0, 5.0),
        secondary_label=secondary,
    )


def _overlay_dots(tmp_path: Path, column: str) -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    render_overlay_raw_dots(
        {"S": (values, values, None)}, column, "all", tmp_path / "a.png", (0.0, 5.0),
        {"S": "#ffffff"},
    )


def _cross_neuron(tmp_path: Path, label: str) -> None:
    render_cross_neuron_comparison(
        {"SA1": [1.0, 2.0], "HFA": [2.0, 3.0]}, "m", tmp_path / "a.png", ylabel=label,
    )


_BINS = [
    {"bin_center": float(i), "area_mm2": 1.0 + i, "circularity": 0.5, "pca_aspect_ratio": 1.0 + i,
     "pca_orientation_deg": 10.0 + i}
    for i in range(4)
]


def _session_spatial(tmp_path: Path, column: str) -> None:
    render_session_spatial_tuning("S", _BINS, column, "all", tmp_path / "a.png")


def _overlay_spatial(tmp_path: Path, column: str) -> None:
    render_overlay_spatial_tuning(
        {"S": _BINS}, column, "all", tmp_path / "a.png", session_colors={"S": "#ffffff"},
    )


_NEW_MEAN = f"{NEW}_mean"
_NEW_LABEL = "Depth along normal (mm)"
_OLD_MEAN = "contact_depth_mean"
_OLD_LABEL = "Depth (mm)"
_RADAR_REST = ["Contact Area (mm²)", "Hand Velocity (mm/s)"]

_RENDERERS = [
    ("radar", lambda p: _radar(p, [*_RADAR_REST, _NEW_LABEL]), lambda p: _radar(p, [*_RADAR_REST, _OLD_LABEL])),
    ("comparison", lambda p: _comparison(p, _NEW_MEAN, _NEW_LABEL), lambda p: _comparison(p, _OLD_MEAN, _OLD_LABEL)),
    ("grid", lambda p: _grid(p, _NEW_MEAN, _NEW_LABEL), lambda p: _grid(p, _OLD_MEAN, _OLD_LABEL)),
    ("cross_neuron", lambda p: _cross_neuron(p, _NEW_LABEL), lambda p: _cross_neuron(p, _OLD_LABEL)),
    ("session_curve", lambda p: _session_curve(p, _NEW_MEAN), lambda p: _session_curve(p, _OLD_MEAN)),
    ("overlay_curve", lambda p: _overlay_curve(p, _NEW_MEAN), lambda p: _overlay_curve(p, _OLD_MEAN)),
    ("session_dots", lambda p: _session_dots(p, _NEW_MEAN), lambda p: _session_dots(p, _OLD_MEAN)),
    ("overlay_dots", lambda p: _overlay_dots(p, _NEW_MEAN), lambda p: _overlay_dots(p, _OLD_MEAN)),
    ("session_spatial", lambda p: _session_spatial(p, _NEW_MEAN), lambda p: _session_spatial(p, _OLD_MEAN)),
    ("overlay_spatial", lambda p: _overlay_spatial(p, _NEW_MEAN), lambda p: _overlay_spatial(p, _OLD_MEAN)),
]


@pytest.mark.parametrize("name, on_new_depth, on_old_depth", _RENDERERS, ids=[r[0] for r in _RENDERERS])
def test_each_renderer_states_the_caveat_on_new_depth_only(tmp_path, seen_texts, name, on_new_depth, on_old_depth):
    on_new_depth(tmp_path)
    assert DEPTH_ALONG_NORMAL_CAVEAT in seen_texts["a.png"], name
    seen_texts.clear()
    on_old_depth(tmp_path)
    assert DEPTH_ALONG_NORMAL_CAVEAT not in seen_texts["a.png"], name


def test_new_depth_as_the_colour_of_old_depth_dots_also_states_it(tmp_path, seen_texts):
    _session_dots(tmp_path, _OLD_MEAN, secondary=_NEW_MEAN)
    assert DEPTH_ALONG_NORMAL_CAVEAT in seen_texts["a.png"]


def test_label_keeps_the_overlap_statement_to_the_caveat():
    assert "overlap" not in LABEL.lower()
