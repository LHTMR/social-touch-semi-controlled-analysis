"""Touch Playback Explorer refinements: contact trimming, the per-touch RF map, arrow-key navigation and the info panel.

Data-free tests build synthetic single touches; the window tests instantiate the real window offscreen. The N6 test compares the viewer's per-touch
map with ``single_touch_rf_mean_depthw.npz`` written by the ``spatial_map_single_touch`` stage (skipped when the project data drive is absent).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from analysis.pipeline.data_root_paths import project_data_root

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).parent))

from analysis.receptive_field_mapping.data.touch_playback_data import (  # noqa: E402
    PlaybackData,
    PlaybackSessionData,
    TouchEvent,
)
from analysis.receptive_field_mapping.data.touch_playback_info import (  # noqa: E402
    NoContactError,
    SingleTouchInfo,
    contact_frame_range,
    info_text,
    load_neuron_labels,
    touch_key,
    touch_rf_map,
    trim_touch_to_contact,
)
from rf_accumulator_fixtures import WORKED_EXAMPLE_N_VERTICES, worked_example_touch  # noqa: E402

ALPHA = 1.0
TABLE_TYPES = ("tap", "stroke_distal", "stroke_proximal")  # tap_gesture_types + stroke_gesture_types of configs/single_touch_table.yaml


def _padded(touch: TouchEvent, lead: int, trail: int, *, block="01", trial=1, tid=1) -> TouchEvent:
    """*touch* with *lead* / *trail* contact-free frames (empty arrays, a neuron value on each) around it."""
    def empty():
        return np.empty(0, dtype=np.float64)

    def pad_list(lst, empty_item):
        return [empty_item() for _ in range(lead)] + list(lst) + [empty_item() for _ in range(trail)]

    return TouchEvent(
        block_order_id=block, trial_id=trial, single_touch_id=tid, gesture_type=touch.gesture_type,
        frame_contact_pts=pad_list(touch.frame_contact_pts, lambda: np.empty((0, 3))),
        frame_vertex_indices=pad_list(touch.frame_vertex_indices, lambda: np.empty(0, dtype=np.int64)),
        frame_depths=pad_list(touch.frame_depths, empty),
        frame_is_measured=pad_list(touch.frame_is_measured, lambda: np.empty(0, dtype=bool)),
        frame_spikes=np.concatenate([np.ones(lead, bool), touch.frame_spikes, np.ones(trail, bool)]),
        frame_iff=np.concatenate([np.full(lead, 9.0), touch.frame_iff, np.full(trail, 9.0)]),
    )


def _info(touch: TouchEvent, *, valid=True, contact_type="stroke", rows=3, frames=1) -> SingleTouchInfo:
    return SingleTouchInfo(
        touch_id=f"ST14-04_{contact_type}_{touch.single_touch_id}", neuron_label="N6", contact_type=contact_type, speed_label=3.0,
        area_label="one finger tip", depth_label="light", type_label=contact_type, velocity_mm_s=42.5, depth_mm=2.25, area_mm2=180.0,
        n_contact_rows=rows, n_contact_frames=frames, valid=valid,
    )


class TestTrimToContact:
    def test_range_is_first_to_last_frame_with_contact_points(self):
        t = _padded(worked_example_touch(), lead=4, trail=7)
        assert contact_frame_range(t) == (4, 4 + 3 - 1)

    def test_trimmed_touch_has_only_contact_frames_and_all_fields_aligned(self):
        base = worked_example_touch()
        tr = trim_touch_to_contact(_padded(base, 4, 7))
        n = len(base.frame_vertex_indices)
        for field in (tr.frame_vertex_indices, tr.frame_depths, tr.frame_contact_pts, tr.frame_is_measured, tr.frame_spikes, tr.frame_iff):
            assert len(field) == n
        assert all(len(v) > 0 for v in tr.frame_vertex_indices)
        np.testing.assert_array_equal(tr.frame_iff, base.frame_iff)
        np.testing.assert_array_equal(tr.frame_spikes, base.frame_spikes)

    def test_a_gap_inside_the_touch_is_kept(self):
        base = worked_example_touch()
        n = len(base.frame_vertex_indices)
        gappy = _padded(base, 2, 2)
        gappy.frame_vertex_indices[2 + 1] = np.empty(0, dtype=np.int64)
        gappy.frame_depths[2 + 1] = np.empty(0)
        gappy.frame_contact_pts[2 + 1] = np.empty((0, 3))
        gappy.frame_is_measured[2 + 1] = np.empty(0, dtype=bool)
        assert len(trim_touch_to_contact(gappy).frame_vertex_indices) == n

    def test_a_touch_without_any_contact_frame_raises(self):
        base = worked_example_touch()
        none = _padded(base, 5, 0)
        for i in range(5, 5 + len(base.frame_vertex_indices)):
            none.frame_vertex_indices[i] = np.empty(0, dtype=np.int64)
            none.frame_depths[i] = np.empty(0)
            none.frame_contact_pts[i] = np.empty((0, 3))
            none.frame_is_measured[i] = np.empty(0, dtype=bool)
        with pytest.raises(NoContactError, match="no contact frame"):
            trim_touch_to_contact(none)


class TestRfMap:
    def test_map_is_the_pipeline_mean_depthw_and_trimming_does_not_change_it(self):
        from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import _compute_touch_rf

        base = worked_example_touch()
        full = _padded(base, 4, 7)
        m_full = touch_rf_map(full, WORKED_EXAMPLE_N_VERTICES, ALPHA)
        m_trim = touch_rf_map(trim_touch_to_contact(full), WORKED_EXAMPLE_N_VERTICES, ALPHA)
        np.testing.assert_array_equal(m_full, m_trim)
        pairs = _compute_touch_rf(base, WORKED_EXAMPLE_N_VERTICES, "iff", ALPHA).mean_pairs
        expected = np.full(WORKED_EXAMPLE_N_VERTICES, np.nan)
        for i, v in pairs:
            expected[i] = v
        np.testing.assert_array_equal(m_full, expected)
        assert np.isfinite(m_full).any()


class TestInfoText:
    def test_text_has_labels_measured_values_validity_and_duration(self):
        t = worked_example_touch()
        text = info_text(_info(t), t, 3, np.array([np.nan, 12.0]))
        for needle in ("N6", "velocity label: 3.0", "depth label: light", "area label: one finger tip", "42.5 mm/s", "2.25 mm", "180.0 mm\u00b2",
                       "valid (depth, area and velocity all > 0): yes", "3 contact frames", "3 rows".replace("3 rows", "3 contact rows"), "12.0 Hz"):
            assert needle in text, needle

    def test_invalid_and_no_contact_are_stated(self):
        t = worked_example_touch()
        text = info_text(_info(t, valid=False), t, None, None)
        assert "NO" in text.split("valid (depth, area and velocity all > 0): ")[1].splitlines()[0]
        assert "NO CONTACT FRAME" in text

    def test_tap_names_fall_speed_and_stroke_names_contact_speed(self):
        t = worked_example_touch()
        assert "tap fall speed" in info_text(_info(t, contact_type="tap"), t, 3, None)
        assert "stroke contact speed" in info_text(_info(t, contact_type="stroke"), t, 3, None)


def _labels_yaml(mapping):
    return "neuron_labels:" + chr(10) + "".join(f"  {k}: {v}" + chr(10) for k, v in mapping.items())


def _unlisted_info(touch: TouchEvent) -> SingleTouchInfo:
    return SingleTouchInfo(
        touch_id="ST14-04_stroke_unknown_1-1-9", neuron_label="N6", contact_type="stroke_unknown", speed_label=3.0, area_label="one finger tip",
        depth_label="light", type_label="stroke", velocity_mm_s=float("nan"), depth_mm=float("nan"), area_mm2=float("nan"), n_contact_rows=0,
        n_contact_frames=0, valid=False, in_table=False, gesture_type="stroke_unknown",
    )


class TestNotInTheAnalysis:
    def test_text_flags_the_touch_and_shows_no_measured_values(self):
        t = worked_example_touch()
        text = info_text(_unlisted_info(t), t, 3, None)
        assert text.splitlines()[0] == "NOT IN THE ANALYSIS: stroke direction unknown"
        assert "velocity label: 3.0" in text and "area label: one finger tip" in text
        assert "not measured in the analysis table" in text and "mm/s" not in text and "mm²" not in text and "valid (depth" not in text

    def _tables(self, tmp_path, extra_series_rows):
        table = pd.DataFrame([dict(
            touch_id="ST14-04_stroke_1", neuron_id="ST14-04", contact_type="stroke", touch=1, block_order_id="01", trial_id=1, single_touch_id=1,
            touch_depth=2.0, touch_depth_along_normal=2.0, touch_area=100.0, n_contact_rows=5, n_contact_frames=2, tap_fall_speed=np.nan,
            stroke_contact_speed=20.0, valid=True,
        )])
        table.to_csv(tmp_path / "t.csv", index=False)
        rows = [(1, 1, 1, "stroke_distal")] + extra_series_rows
        pd.DataFrame([dict(block_order_id="01", trial_id=a, single_touch_id=b, speed_metadata=3.0, contact_area_metadata="one finger tip",
                           force_metadata="light", type_metadata="stroke", gesture_type=g) for a, _, b, g in rows for _ in range(2)]
                     ).to_csv(tmp_path / "s.csv", index=False)
        return tmp_path / "s.csv", tmp_path / "t.csv"

    def test_loader_flags_a_type_outside_the_table_scope(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [(1, 1, 2, "stroke_unknown")])
        infos = load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={})
        assert infos[(1, 1, 1)].in_table and infos[(1, 1, 1)].valid
        flagged = infos[(1, 1, 2)]
        assert not flagged.in_table and flagged.gesture_type == "stroke_unknown" and flagged.speed_label == 3.0

    def test_loader_still_raises_for_an_in_scope_type_missing_from_the_table(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [(1, 1, 3, "stroke_proximal")])
        with pytest.raises(ValueError, match="not in the single-touch table"):
            load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={})

    def test_configured_exclusion_is_flagged_with_its_reason(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [(1, 1, 3, "stroke_proximal")])
        infos = load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={(1, 1, 3): ("ST14-04_stroke_7", "kept out by phase 4")})
        flagged = infos[(1, 1, 3)]
        assert not flagged.in_table and flagged.touch_id == "ST14-04_stroke_7" and flagged.speed_label == 3.0
        t0 = worked_example_touch()
        text = info_text(flagged, t0, 3, None)
        assert text.splitlines()[0] == "NOT IN THE ANALYSIS: excluded by configuration - kept out by phase 4"
        assert "not measured in the analysis table" in text and "mm/s" not in text

    def test_excluded_touch_that_is_in_the_table_raises(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [])
        with pytest.raises(ValueError, match="excluded by configuration but is in the single-touch table"):
            load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={(1, 1, 1): ("ST14-04_stroke_1", "x")})

    def test_excluded_touch_missing_from_the_series_raises(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [])
        with pytest.raises(ValueError, match="no rows for the excluded single touch"):
            load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={(1, 1, 9): ("ST14-04_stroke_9", "x")})

    def test_other_missing_in_scope_touch_still_raises_beside_an_exclusion(self, tmp_path):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        s, t = self._tables(tmp_path, [(1, 1, 3, "stroke_proximal"), (1, 1, 4, "stroke_proximal")])
        with pytest.raises(ValueError, match="not in the single-touch table"):
            load_touch_infos("2022-06-15_ST14-04", s, t, "N6", TABLE_TYPES, excluded={(1, 1, 3): ("ST14-04_stroke_7", "x")})

    def test_excluded_keys_use_the_table_builders_mapping(self):
        from analysis.receptive_field_mapping.data.touch_playback_info import excluded_keys_of_session
        from analysis.touch_analytics.single_touch.config import load_config

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "single_touch_table.yaml")
        from analysis.touch_analytics.single_touch.session_io import resolve_data_root

        try:
            series = resolve_data_root(cfg) / cfg.series_dir / "2022-06-22_ST18-01_series_augmented.csv"
        except FileNotFoundError:
            pytest.skip("F: data not available")
        if not series.exists():
            pytest.skip("F: data not available")
        assert excluded_keys_of_session(cfg, "2022-06-22_ST18-01", series) == {
            (13, 8, 111): ("ST18-01_stroke_1254", cfg.excluded_single_touches[0].reason)}

    def test_window_plays_a_flagged_touch_and_arrows_reach_it(self, qapp, monkeypatch):
        from PyQt5.QtWidgets import QApplication
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
        data, infos = _long_data(n_repeat=5)
        first = data.touches_by_block_trial[("01", 1)][0]
        extra = _padded(worked_example_touch(), 2, 2, block="01", trial=1, tid=2)
        extra.gesture_type = "stroke_unknown"
        data.touches_by_block_trial[("01", 1)].append(extra)
        infos[touch_key(extra)] = _unlisted_info(extra)
        win = module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})
        win.show()
        for _ in range(5):
            QApplication.processEvents()
        assert win._info_label.styleSheet() == ""
        win.step_single_touch(1)
        assert win._full_touch.single_touch_id == 2 and win._current_touch is not None
        assert win._info_label.text().startswith("NOT IN THE ANALYSIS: stroke direction unknown")
        assert "background" in win._info_label.styleSheet()
        assert len(win._timeline.iff_line.get_xdata()) == 3 and np.isfinite(win._rf_map).any()
        win.step_single_touch(-1)
        assert win._info_label.styleSheet() == ""
        win.close()

    def test_a_missing_touch_still_raises(self, qapp, monkeypatch):
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
        data, infos = _long_data(n_repeat=2)
        with pytest.raises(ValueError, match="missing from the single-touch table"):
            module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": {}})


class TestNeuronLabels:
    def test_requires_exactly_n1_to_n11(self, tmp_path):
        good = {f"N{k}": f"ST{k:02d}" for k in range(1, 12)}
        p = tmp_path / "m.yaml"
        p.write_text(_labels_yaml(good))
        assert load_neuron_labels(p)["ST06"] == "N6"
        del good["N3"]
        p.write_text(_labels_yaml(good))
        with pytest.raises(ValueError):
            load_neuron_labels(p)


# ----------------------------------------------------------------------
# The window, offscreen
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _playback_data() -> tuple[PlaybackData, dict]:
    n = WORKED_EXAMPLE_N_VERTICES
    rng = np.random.default_rng(1)
    base = worked_example_touch()
    touches = {
        ("01", 1): [_padded(base, 4, 7, block="01", trial=1, tid=1), _padded(base, 2, 1, block="01", trial=1, tid=2)],
        ("01", 2): [_padded(base, 0, 0, block="01", trial=2, tid=3)],
        ("02", 1): [_padded(base, 3, 3, block="02", trial=1, tid=1)],
    }
    # a touch without any contact frame in the middle of the session
    dead = _padded(base, 6, 0, block="02", trial=1, tid=2)
    for i in range(len(dead.frame_vertex_indices)):
        dead.frame_vertex_indices[i] = np.empty(0, dtype=np.int64)
        dead.frame_depths[i] = np.empty(0)
        dead.frame_contact_pts[i] = np.empty((0, 3))
        dead.frame_is_measured[i] = np.empty(0, dtype=bool)
    touches[("02", 1)].append(dead)
    data = PlaybackData(
        session_data=PlaybackSessionData(forearm_vertices=rng.normal(size=(n, 3)), forearm_vertex_colors=None),
        block_order_ids=["01", "02"],
        trial_ids_by_block={"01": [1, 2], "02": [1]},
        touches_by_block_trial=touches,
        depth_field_provenance=[],
    )
    infos = {touch_key(te): _info(te) for lst in touches.values() for te in lst}
    return data, infos


def _offscreen_plotter_class():
    """Stand-in for ``pyvistaqt.QtInteractor``: a real off-screen PyVista plotter plus a plain QWidget as its ``interactor``.

    ``QtInteractor`` needs a native window handle, which Qt's offscreen platform does not give (VTK overflows the stack initialising it).
    Everything the window does to its plotters (meshes, scalar bars, cameras, text, render) still runs against real PyVista.
    """
    import pyvista as pv
    from PyQt5.QtWidgets import QWidget

    class OffscreenPlotter(pv.Plotter):
        def __init__(self, parent=None):
            super().__init__(off_screen=True)
            self.interactor = QWidget(parent)

    return OffscreenPlotter


@pytest.fixture
def window(qapp, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from analysis.receptive_field_mapping.gui import touch_playback_explorer as module
    from analysis.receptive_field_mapping.gui.touch_playback_explorer import TouchPlaybackExplorer

    monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
    data, infos = _playback_data()
    win = TouchPlaybackExplorer(
        data, depth_weight_alpha=ALPHA, sessions=[("N6 (test)", data)], touch_infos={"N6 (test)": infos}, title="Touch Playback Explorer - N6",
    )
    win.show()
    for _ in range(5):
        QApplication.processEvents()
    yield win
    win.close()
    QApplication.processEvents()


class TestWindow:
    def test_three_views_exist_and_the_map_view_has_an_hz_colour_bar(self, window):
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import RF_MAP_SCALAR_BAR_TITLE

        assert window._plotter_left is not None and window._plotter_right is not None and window._plotter_map is not None
        assert RF_MAP_SCALAR_BAR_TITLE in window._plotter_map.scalar_bars
        assert "(Hz)" in RF_MAP_SCALAR_BAR_TITLE

    def test_first_touch_is_trimmed_to_its_contact_frames(self, window):
        n = len(worked_example_touch().frame_vertex_indices)
        assert len(window._full_touch.frame_vertex_indices) == n + 4 + 7
        assert len(window._current_touch.frame_spikes) == n
        assert window._frame_slider.maximum() == n - 1
        assert all(len(v) > 0 for v in window._current_touch.frame_vertex_indices)
        assert window._frame_label.text() == f"Frame: 1 / {n}"

    def test_map_view_holds_the_pipeline_map_of_the_touch(self, window):
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import RF_MAP_SCALARS_NAME

        expected = touch_rf_map(window._full_touch, WORKED_EXAMPLE_N_VERTICES, ALPHA)
        np.testing.assert_array_equal(np.asarray(window._forearm_cloud_map[RF_MAP_SCALARS_NAME]), expected)
        assert window._rf_map_actor.mapper.scalar_range == (0.0, float(np.nanmax(expected)))

    def test_arrow_keys_step_through_the_session_whichever_widget_has_the_focus(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        def now():
            t = window._full_touch
            return (t.block_order_id, t.trial_id, t.single_touch_id)

        assert now() == ("01", 1, 1)
        window._frame_slider.setFocus()
        QTest.keyClick(window._frame_slider, Qt.Key_Right)
        assert now() == ("01", 1, 2)
        assert window._touch_combo.currentIndex() == 1
        window._speed_combo.setFocus()
        QTest.keyClick(window._speed_combo, Qt.Key_Right)
        assert now() == ("01", 2, 3)  # across trials: trial and touch combos refilled
        assert window._trial_combo.currentText() == "Trial 2" and window._touch_combo.count() == 1
        QTest.keyClick(window._block_combo, Qt.Key_Right)
        assert now() == ("02", 1, 1)  # across blocks
        assert window._block_combo.currentText() == "Block 02"
        QTest.keyClick(window._plotter_left.interactor, Qt.Key_Left)
        assert now() == ("01", 2, 3)
        assert window._block_combo.currentText() == "Block 01" and window._trial_combo.currentText() == "Trial 2"

    def test_arrow_keys_stop_at_the_ends_and_update_all_views(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import RF_MAP_SCALARS_NAME

        QTest.keyClick(window._frame_slider, Qt.Key_Left)  # first touch: nothing before it
        assert window._full_touch.single_touch_id == 1 and window._full_touch.block_order_id == "01"
        QTest.keyClick(window._frame_slider, Qt.Key_Right)
        assert len(window._current_touch.frame_spikes) == 3
        assert window._frame_slider.value() == 0 and window._frame_slider.maximum() == 2
        expected = touch_rf_map(window._full_touch, WORKED_EXAMPLE_N_VERTICES, ALPHA)
        np.testing.assert_array_equal(np.asarray(window._forearm_cloud_map[RF_MAP_SCALARS_NAME]), expected)
        assert "single touch 2" in window._info_label.text()

    def test_slider_still_moves_with_up_down_page_keys_and_the_mouse_api(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        QTest.keyClick(window._frame_slider, Qt.Key_Up)
        assert window._frame_slider.value() == 1
        assert window._full_touch.single_touch_id == 1
        window._frame_slider.setValue(2)
        assert window._frame_label.text().startswith("Frame: 3 /")

    def test_info_panel_shows_labels_measured_values_validity_and_duration(self, window):
        text = window._info_label.text()
        for needle in ("N6", "velocity label: 3.0", "depth label: light", "area label: one finger tip", "42.5 mm/s", "2.25 mm", "valid", "3 contact frames"):
            assert needle in text, needle

    def test_a_touch_without_contact_is_reported_not_played(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        for _ in range(4):  # (01,1,1) -> (01,1,2) -> (01,2,3) -> (02,1,1) -> (02,1,2) = the dead one
            QTest.keyClick(window._frame_slider, Qt.Key_Right)
        assert window._full_touch.single_touch_id == 2 and window._full_touch.block_order_id == "02"
        assert window._current_touch is None
        assert not window._frame_slider.isEnabled()
        assert "no contact frame" in window._info_label.text() and "NO CONTACT FRAME" in window._info_label.text()
        QTest.keyClick(window._frame_slider, Qt.Key_Left)  # navigation works out of it
        assert window._current_touch is not None

    def test_window_requires_an_info_for_every_single_touch(self, qapp, monkeypatch):
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import TouchPlaybackExplorer

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())

        data, infos = _playback_data()
        infos.pop(next(iter(infos)))
        with pytest.raises(ValueError, match="missing from the single-touch table"):
            TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})


def _long_data(n_repeat=40, gap_at=None):
    """One single touch of ``3 * n_repeat`` contact frames (the worked example repeated), optionally with one empty frame inside."""
    base = worked_example_touch()
    frames = lambda lst: [x.copy() for _ in range(n_repeat) for x in lst]
    te = TouchEvent(
        block_order_id="01", trial_id=1, single_touch_id=1, gesture_type="stroke_proximal",
        frame_contact_pts=frames(base.frame_contact_pts), frame_vertex_indices=frames(base.frame_vertex_indices),
        frame_depths=frames(base.frame_depths), frame_is_measured=frames(base.frame_is_measured),
        frame_spikes=np.tile(base.frame_spikes, n_repeat), frame_iff=np.tile(base.frame_iff, n_repeat),
    )
    if gap_at is not None:
        te.frame_vertex_indices[gap_at] = np.empty(0, dtype=np.int64)
        te.frame_depths[gap_at] = np.empty(0)
        te.frame_contact_pts[gap_at] = np.empty((0, 3))
        te.frame_is_measured[gap_at] = np.empty(0, dtype=bool)
    data = PlaybackData(
        session_data=PlaybackSessionData(forearm_vertices=np.random.default_rng(2).normal(size=(WORKED_EXAMPLE_N_VERTICES, 3)), forearm_vertex_colors=None),
        block_order_ids=["01"], trial_ids_by_block={"01": [1]}, touches_by_block_trial={("01", 1): [te]}, depth_field_provenance=[],
    )
    return data, {touch_key(te): _info(te)}


@pytest.fixture
def long_window(qapp, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from analysis.receptive_field_mapping.gui import touch_playback_explorer as module

    monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
    data, infos = _long_data(gap_at=50)
    win = module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})
    win.show()
    for _ in range(5):
        QApplication.processEvents()
    yield win
    win.close()
    QApplication.processEvents()


class TestTimelineSeries:
    def test_depth_at_kinect_frames_only_and_iff_at_every_row(self):
        from analysis.receptive_field_mapping.data.touch_playback_info import timeline_series

        t = trim_touch_to_contact(_padded(worked_example_touch(), 3, 3))
        t.frame_is_measured[1] = np.zeros(len(t.frame_is_measured[1]), dtype=bool)  # frame 1 interpolated
        td, depth, ti, iff = timeline_series(t)
        np.testing.assert_array_equal(td, [0, 2])
        np.testing.assert_array_equal(ti, [0, 1, 2])
        np.testing.assert_array_equal(iff, t.frame_iff)  # verbatim, not re-derived
        np.testing.assert_allclose(depth[0], -t.frame_depths[0].min())  # deepest penetration of the frame


class TestRowsAndTimeline:
    def test_two_rows_with_a_four_to_one_ratio_spanning_the_full_width(self, window):
        from PyQt5.QtCore import Qt

        rows = window._rows
        assert rows.orientation() == Qt.Vertical and rows.count() == 2
        assert rows.widget(1) is window._timeline
        s0, s1 = rows.sizes()
        assert s0 / (s0 + s1) == pytest.approx(0.8, abs=0.03)
        from PyQt5.QtWidgets import QApplication

        window.resize(window.width() + 300, window.height() + 400)  # the ratio is kept on resize
        for _ in range(3):
            QApplication.processEvents()
        s0, s1 = rows.sizes()
        assert s0 / (s0 + s1) == pytest.approx(0.8, abs=0.03)

    def test_plot_has_two_y_axes_with_units_matching_colours_and_a_legend(self, window):
        from analysis.receptive_field_mapping.gui.touch_timeline_plot import DEPTH_COLOR, IFF_COLOR

        tl = window._timeline
        assert tl.ax_depth.get_ylabel().endswith("(mm)") and tl.ax_iff.get_ylabel().endswith("(Hz)")
        assert tl.ax_depth.yaxis.label.get_color() == DEPTH_COLOR and tl.ax_iff.yaxis.label.get_color() == IFF_COLOR
        assert tl.ax_depth.get_shared_x_axes().joined(tl.ax_depth, tl.ax_iff)
        assert tl.legend is not None and len(tl.legend.get_texts()) == 2
        assert tl.frame_line.get_color() == "red"

    def test_x_range_is_the_trimmed_window_and_red_line_follows_the_frame(self, window):
        tl = window._timeline
        n = len(window._current_touch.frame_spikes)
        assert tl.ax_depth.get_xlim() == (0.0, float(n - 1))
        assert list(tl.iff_line.get_xdata()) == list(range(n))
        assert list(tl.frame_line.get_xdata()) == [0.0, 0.0]
        window._frame_slider.setValue(2)
        assert list(tl.frame_line.get_xdata()) == [2.0, 2.0]
        window._render_frame(1)
        assert list(tl.frame_line.get_xdata()) == [1.0, 1.0]
        window.step_single_touch(1)  # new single touch: replot, line back at 0, x range follows its own window
        assert tl.ax_depth.get_xlim() == (0.0, float(len(window._current_touch.frame_spikes) - 1))
        assert list(tl.frame_line.get_xdata()) == [0.0, 0.0]

    def test_a_per_frame_move_does_not_replot(self, window):
        tl = window._timeline
        draws = []
        tl.canvas.mpl_connect("draw_event", lambda e: draws.append(1))
        window._render_frame(1)
        window._render_frame(2)
        assert draws == []

    def test_no_contact_touch_blanks_the_plot(self, window):
        for _ in range(4):
            window.step_single_touch(1)
        assert window._current_touch is None
        assert len(window._timeline.iff_line.get_xdata()) == 0


class TestTimelineYLimits:
    def test_axis_limits_margin_and_explicit_ranges(self):
        from analysis.receptive_field_mapping.gui.touch_timeline_plot import axis_limits

        lo, hi = axis_limits(np.array([2.0, 4.0, 3.0]))
        assert (lo, hi) == pytest.approx((1.9, 4.1))  # 5 % of the range 2 on each side
        assert axis_limits(np.array([0.0, 0.0])) == (0.0, 1.0)  # all zero: 0..1
        assert axis_limits(np.array([5.0, 5.0])) == (4.0, 6.0)  # constant c: c +- 1
        assert axis_limits(np.array([])) == (0.0, 1.0)

    def test_limits_follow_each_single_touch_and_stay_while_the_red_line_moves(self, qapp, monkeypatch):
        from PyQt5.QtWidgets import QApplication
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module
        from analysis.receptive_field_mapping.gui.touch_timeline_plot import axis_limits

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
        data, infos = _playback_data()
        # make the second touch of block 01 / trial 1 a much stronger one: deeper and higher IFF
        strong = data.touches_by_block_trial[("01", 1)][1]
        strong.frame_depths = [d * 3.0 for d in strong.frame_depths]
        strong.frame_iff = strong.frame_iff * 10.0
        win = module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})
        win.show()
        for _ in range(5):
            QApplication.processEvents()
        tl = win._timeline

        def expected():
            td, depth, ti, iff = __import__("analysis.receptive_field_mapping.data.touch_playback_info", fromlist=["x"]).timeline_series(win._current_touch)
            return axis_limits(depth), axis_limits(iff)

        first = (tl.ax_depth.get_ylim(), tl.ax_iff.get_ylim())
        assert [*first[0], *first[1]] == pytest.approx([*expected()[0], *expected()[1]], rel=1e-9)
        win._render_frame(1)
        assert (tl.ax_depth.get_ylim(), tl.ax_iff.get_ylim()) == first  # fixed while playing
        win.step_single_touch(1)
        second = (tl.ax_depth.get_ylim(), tl.ax_iff.get_ylim())
        assert [*second[0], *second[1]] == pytest.approx([*expected()[0], *expected()[1]], rel=1e-9)
        assert second[0][1] > 2.5 * first[0][1] and second[1][1] > 5 * first[1][1]
        win.close()


class TestNoRecreationPerFrame:
    def test_contact_actor_and_scalar_bar_survive_100_frames_including_a_gap(self, long_window):
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import DEPTH_SCALAR_BAR_TITLE

        w = long_window
        pl = w._plotter_left
        w._render_frame(0)
        actor, cloud, bar = w._contact_actor, w._contact_cloud, pl.scalar_bars[DEPTH_SCALAR_BAR_TITLE]
        saw_hidden = False
        for i in range(1, 101):
            w._render_frame(i)
            assert w._contact_actor is actor and w._contact_cloud is cloud
            assert pl.scalar_bars[DEPTH_SCALAR_BAR_TITLE] is bar
            assert bar.GetVisibility()
            if i == 50:
                saw_hidden = not actor.GetVisibility()
            else:
                assert actor.GetVisibility()
        assert saw_hidden  # the gap frame hides the actor; no dummy point
        assert cloud.n_points == len(w._current_touch.frame_contact_pts[100])
        assert actor.mapper.scalar_range == w._depth_clim


class TestLogScale:
    def test_display_scalars_zero_below_range_nan_kept_positive_floored(self):
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import log_color_range, log_display_scalars

        lo, hi = log_color_range(5.0, 200.0)
        assert (lo, hi) == (5.0, 200.0)
        assert log_color_range(50.0, 200.0)[0] == 20.0  # at least one decade
        assert log_color_range(None, 200.0)[0] == 0.2
        out = log_display_scalars(np.array([np.nan, 0.0, 1.0, 5.0, 100.0]), 5.0)
        assert np.isnan(out[0]) and out[1] == 0.5 and out[1] < 5.0 and out[2] == 5.0 and out[3] == 5.0 and out[4] == 100.0
        with pytest.raises(ValueError):
            log_display_scalars(np.array([-1.0]), 5.0)

    def test_toggle_switches_the_mapping_with_hz_ticks_title_zero_colour_and_legend(self, window):
        import vtk
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import (
            IFF_BAR_TITLE_LINEAR, IFF_BAR_TITLE_LOG, ZERO_HZ_COLOR,
        )
        import matplotlib.colors as mcolors

        pl = window._plotter_right
        assert IFF_BAR_TITLE_LINEAR in pl.scalar_bars
        assert window._heat_actor.mapper.lookup_table.GetScale() == vtk.VTK_SCALE_LINEAR
        window._scale_combo.setCurrentIndex(1)
        assert window._log_scale and IFF_BAR_TITLE_LOG in pl.scalar_bars and IFF_BAR_TITLE_LINEAR not in pl.scalar_bars
        assert "log scale" in IFF_BAR_TITLE_LOG and "(Hz)" in IFF_BAR_TITLE_LOG
        lut = window._heat_actor.mapper.lookup_table
        assert lut.GetScale() == vtk.VTK_SCALE_LOG10
        lo, hi = window._heat_actor.mapper.scalar_range  # in Hz, positive
        assert 0 < lo <= hi / 10 and hi == window._session_max_iff
        assert lut.GetUseBelowRangeColor()
        np.testing.assert_allclose(lut.GetBelowRangeColor()[:3], mcolors.to_rgb(ZERO_HZ_COLOR), atol=1e-6)
        assert "legend" in pl.renderer.actors or pl._legend is not None if hasattr(pl, "_legend") else True
        # kept across frames and single-touch changes
        window._render_frame(2)
        window.step_single_touch(1)
        assert window._log_active() and window._heat_actor.mapper.lookup_table.GetScale() == vtk.VTK_SCALE_LOG10
        window._scale_combo.setCurrentIndex(0)
        assert window._heat_actor.mapper.lookup_table.GetScale() == vtk.VTK_SCALE_LINEAR and IFF_BAR_TITLE_LINEAR in pl.scalar_bars

    def test_log_is_for_the_iff_mode_only(self, window):
        window._scale_combo.setCurrentIndex(1)
        window._heatmap_mode_combo.setCurrentIndex(0)  # spike density
        assert not window._scale_combo.isEnabled() and not window._log_active()


class TestRealTimePlayback:
    def test_speed_one_is_real_time_and_the_accumulated_map_includes_skipped_rows(self, qapp, monkeypatch):
        import time
        from PyQt5.QtWidgets import QApplication
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module
        from analysis.receptive_field_mapping.gui.touch_playback_explorer import replay_touch_frames

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
        data, infos = _long_data(n_repeat=200)  # 600 contact frames = 600 ms
        win = module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})
        win.show()
        for _ in range(5):
            QApplication.processEvents()
        n = len(win._current_touch.frame_spikes)
        assert win._speed() == 1.0 and "real time" in win._speed_combo.currentText()
        rendered = []
        orig = win._render_frame
        win._render_frame = lambda i: (rendered.append(i), orig(i))[1]
        t0 = time.perf_counter()
        win._play()
        while win._timer.isActive():
            QApplication.processEvents()
        wall_ms = (time.perf_counter() - t0) * 1000
        assert n <= wall_ms <= n + 400, wall_ms  # N ms of data take about N ms (plus at most a few ticks)
        assert rendered[-1] == n - 1 and len(rendered) < n  # rows were skipped, the last one never dropped
        want_iff, want_spike = replay_touch_frames(win._current_touch, n, WORKED_EXAMPLE_N_VERTICES, ALPHA)
        np.testing.assert_allclose(win._iff_accum.value_sum, want_iff.value_sum)
        np.testing.assert_array_equal(win._iff_accum.point_count, want_iff.point_count)
        np.testing.assert_allclose(win._spike_accum.value_sum, want_spike.value_sum)
        assert list(win._timeline.frame_line.get_xdata()) == [n - 1.0, n - 1.0]
        win.close()


class TestSpace:
    def test_space_toggles_play_and_stop_whichever_widget_has_focus_and_does_not_click_buttons(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QSignalSpy, QTest

        spy = QSignalSpy(window._stop_btn.clicked)
        window._stop_btn.setFocus()
        assert not window._timer.isActive()
        QTest.keyClick(window._stop_btn, Qt.Key_Space)
        assert window._timer.isActive()
        QTest.keyClick(window._speed_combo, Qt.Key_Space)
        assert not window._timer.isActive()
        assert len(spy) == 0  # the focused button never saw the key
        QTest.keyClick(window._plotter_left.interactor, Qt.Key_Space)
        assert window._timer.isActive()
        window._stop()

    def test_resumes_from_the_next_frame_and_restarts_at_the_end(self, window):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        window._render_frame(1)
        QTest.keyClick(window._frame_slider, Qt.Key_Space)
        assert window._current_frame == 2 and window._timer.isActive()
        window._stop()
        window._render_frame(len(window._current_touch.frame_spikes) - 1)
        QTest.keyClick(window._frame_slider, Qt.Key_Space)
        assert window._timer.isActive() and window._current_frame == 0
        window._stop()


# ----------------------------------------------------------------------
# N6: the viewer's map equals the stored one
# ----------------------------------------------------------------------

_ROOT = project_data_root()
_SID = "2022-06-15_ST14-04"
_N6_NEEDS = [
    _ROOT / "4_analysed" / "0_foundation" / "20_compute_series" / f"{_SID}_series_augmented.csv",
    _ROOT / "4_analysed" / "2_spatial" / "10_map_single_touch" / _SID / "single_touch_rf_mean_depthw.npz",
    _ROOT / "4_analysed" / "0_foundation" / "30_build_touch_table_cov25_final" / "touch_table_all.csv",
]


@pytest.mark.skipif(not all(p.exists() for p in _N6_NEEDS), reason="N6 project data (F: drive) not available")
class TestN6:
    @pytest.fixture(scope="module")
    def n6(self):
        from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply
        from analysis.receptive_field_mapping.data.touch_playback_data import load_playback_data

        merged = _ROOT / "3_merged" / _SID
        csv = _N6_NEEDS[0]
        data = load_playback_data(csv, resolve_forearm_ply(merged, _SID), depth_blocks_dir=merged / "blocks_manually_aligned", session_id=_SID)
        return data, csv

    def test_viewer_map_equals_stored_mean_depthw_for_every_touch_that_has_one(self, n6):
        from analysis.receptive_field_mapping.data.single_touch_rf_store import load_touch_rfs

        data, _ = n6
        n_verts = len(data.session_data.forearm_vertices)
        session_dir = _N6_NEEDS[1].parent
        touches = [te for bid in data.block_order_ids for tid in data.trial_ids_by_block[bid] for te in data.touches_by_block_trial[(bid, tid)]]
        rng = np.random.default_rng(0)
        picks = [touches[0], touches[-1]] + [touches[i] for i in rng.choice(len(touches), 10, replace=False)]
        stored = load_touch_rfs(session_dir, "mean", "depthw", [touch_key(t) for t in picks])
        for te in picks:
            rf = stored[touch_key(te)]
            try:
                played = trim_touch_to_contact(te)
            except NoContactError:
                assert len(rf.vertex_index) == 0
                continue
            viewer = touch_rf_map(played, n_verts, ALPHA)
            expected = np.full(n_verts, np.nan)
            expected[rf.vertex_index] = rf.value
            np.testing.assert_array_equal(np.isfinite(viewer), np.isfinite(expected), err_msg=str(touch_key(te)))
            np.testing.assert_allclose(viewer, expected, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=str(touch_key(te)))

    def test_trimmed_range_lies_inside_the_feature_table_contact_rows_extent_plus_margin(self, n6):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        data, csv = n6
        infos = load_touch_infos(_SID, csv, _N6_NEEDS[2], "N6", TABLE_TYPES, excluded={})
        for bid in data.block_order_ids:
            for tid in data.trial_ids_by_block[bid]:
                for te in data.touches_by_block_trial[(bid, tid)]:
                    info = infos[touch_key(te)]
                    if info.n_contact_rows == 0:
                        with pytest.raises(NoContactError):
                            contact_frame_range(te)
                        continue
                    first, last = contact_frame_range(te)
                    assert last - first + 1 >= info.n_contact_rows  # depth-field range contains every contact_area > 0 row

    def test_infos_cover_every_touch_with_labels_and_measured_values(self, n6):
        from analysis.receptive_field_mapping.data.touch_playback_info import load_touch_infos

        data, csv = n6
        infos = load_touch_infos(_SID, csv, _N6_NEEDS[2], "N6", TABLE_TYPES, excluded={})
        table = pd.read_csv(_N6_NEEDS[2])
        table = table[table.neuron_id == "ST14-04"]
        assert len(infos) == len(table) == 135
        for bid in data.block_order_ids:
            for tid in data.trial_ids_by_block[bid]:
                for te in data.touches_by_block_trial[(bid, tid)]:
                    i = infos[touch_key(te)]
                    assert i.neuron_label == "N6" and i.contact_type in ("tap", "stroke")
                    if i.valid:
                        assert i.velocity_mm_s > 0 and i.depth_mm > 0 and i.area_mm2 > 0


class TestCacheWriteEquivalence:
    def test_array_by_array_cache_equals_the_one_shot_savez_content(self, tmp_path):
        """The cache written array by array holds exactly the keys, dtypes, shapes and values the old concatenate + ``np.savez_compressed`` write did."""
        from analysis.receptive_field_mapping.data import touch_playback_data as tpd

        data, _ = _playback_data()
        csv = tmp_path / "s_series_augmented.csv"
        csv.write_text("x\n")
        tpd._save_playback_cache(csv, data)
        new = np.load(tpd._playback_cache_path(csv), allow_pickle=False)

        touches = tpd._all_touches(data)
        counts = np.array([len(v) for t in touches for v in t.frame_vertex_indices], dtype=np.int64)
        ref = dict(
            cache_schema_version=np.array(tpd.PLAYBACK_CACHE_SCHEMA_VERSION, dtype=np.int64),
            touch_keys=np.array([[t.trial_id, t.single_touch_id] for t in touches], dtype=np.int64).reshape(len(touches), 2),
            touch_block_ids=np.array([t.block_order_id for t in touches], dtype=str),
            gesture_types=np.array([t.gesture_type for t in touches], dtype=str),
            frame_spikes_data=np.concatenate([t.frame_spikes for t in touches]).astype(bool),
            frame_spikes_counts=np.array([len(t.frame_spikes) for t in touches], dtype=np.int64),
            frame_iff_data=np.concatenate([t.frame_iff for t in touches]).astype(np.float64),
            cp_counts=counts,
            cp_pts=np.concatenate([np.asarray(p, dtype=np.float64).reshape(len(p), 3) for t in touches for p in t.frame_contact_pts if len(p)]).astype(np.float32),
            cp_vtx=np.concatenate([np.asarray(v, dtype=np.int64) for t in touches for v in t.frame_vertex_indices if len(v)]).astype(np.int32),
            cp_depth=np.concatenate([np.asarray(d, dtype=np.float64) for t in touches for d in t.frame_depths if len(d)]).astype(np.float64),
            cp_measured=np.concatenate([np.asarray(m, dtype=bool) for t in touches for m in t.frame_is_measured if len(m)]).astype(bool),
            forearm_vertices=data.session_data.forearm_vertices,
        )
        old_path = tmp_path / "old.npz"
        np.savez_compressed(old_path, **ref)
        old = np.load(old_path, allow_pickle=False)
        for key in old.files:
            assert key in new.files, key
            assert new[key].dtype == old[key].dtype and new[key].shape == old[key].shape, key
            np.testing.assert_array_equal(new[key], old[key], err_msg=key)
        assert set(new.files) - set(old.files) == {
            "depth_provenance_block_files", "depth_provenance_sidecar_paths", "depth_provenance_spaces"}


def _skin_patch(seed, radius=40.0, half_angle_deg=40.0, length=120.0):
    """A convex skin patch (arc of a cylinder) rotated and moved at random: (vertices sorted from the centre outwards, outward direction at its centre, long axis)."""
    rng = np.random.default_rng(seed)
    angles = np.deg2rad(np.linspace(-half_angle_deg, half_angle_deg, 25))
    along = np.linspace(-length / 2, length / 2, 40)
    a, z = np.meshgrid(angles, along)
    pts = np.column_stack([radius * np.cos(a).ravel(), radius * np.sin(a).ravel(), z.ravel()])      # outward at the centre = +x, long axis = z
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.linalg.det(q)
    pts = pts @ q.T + rng.normal(scale=300.0, size=3)
    order = np.argsort(np.linalg.norm((pts - pts.mean(axis=0)), axis=1))
    return pts[order], q @ np.array([1.0, 0.0, 0.0]), q @ np.array([0.0, 0.0, 1.0])


class TestDefaultCamera:
    @pytest.mark.parametrize("seed", range(6))
    def test_outward_view_points_to_the_outward_side_for_any_orientation(self, seed):
        from analysis.receptive_field_mapping.data.touch_playback_info import outward_view

        verts, outward, axis = _skin_patch(seed)
        normal, up, alignment = outward_view(verts, np.arange(200))
        assert float(normal @ outward) > 0.95 and alignment > 0.95
        assert abs(float(up @ normal)) < 1e-9 and abs(float(up @ axis)) > 0.99

    def test_flat_scan_has_no_outward_side(self):
        from analysis.receptive_field_mapping.data.touch_playback_info import outward_view

        xy = np.random.default_rng(0).uniform(-50, 50, size=(500, 2))
        with pytest.raises(ValueError, match="no convex curvature"):
            outward_view(np.column_stack([xy, np.zeros(500)]), np.arange(50))

    def test_too_few_touched_vertices_raise(self):
        from analysis.receptive_field_mapping.data.touch_playback_info import outward_view

        with pytest.raises(ValueError, match="at least 3"):
            outward_view(_skin_patch(0)[0], np.array([1, 2]))

    @pytest.mark.parametrize("seed", [0, 3])
    def test_all_three_views_start_on_the_outward_side(self, qapp, monkeypatch, seed):
        from PyQt5.QtWidgets import QApplication
        from analysis.receptive_field_mapping.gui import touch_playback_explorer as module

        monkeypatch.setattr(module, "QtInteractor", _offscreen_plotter_class())
        data, infos = _long_data(n_repeat=3)
        verts, outward, _ = _skin_patch(seed)
        data.session_data.forearm_vertices = verts       # the worked example touches vertices 0..6: the patch centre
        win = module.TouchPlaybackExplorer(data, depth_weight_alpha=ALPHA, sessions=[("s", data)], touch_infos={"s": infos})
        win.show()
        QApplication.processEvents()
        try:
            for plotter in (win._plotter_left, win._plotter_right, win._plotter_map):
                look = np.array(plotter.camera.position) - np.array(plotter.camera.focal_point)
                assert float(look @ outward) / np.linalg.norm(look) > 0.9
        finally:
            win.close()
            QApplication.processEvents()
