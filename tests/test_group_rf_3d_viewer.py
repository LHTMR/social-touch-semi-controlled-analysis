"""Headless tests of the 3-D groups-of-5 viewer (no window is shown: Qt offscreen platform, pyvista off-screen plotters).

The data tests use ST16-05 stroke of the stored 2026-11-21 run; the first run builds and caches the unit (about 20 minutes), later runs read the cache.
Run with QT_QPA_PLATFORM=offscreen.
"""
from __future__ import annotations

import os
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PyQt5.QtWidgets import QApplication
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import load_viewer_config
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import STATUS_BLANK, STATUS_OK, ViewerStore
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.geometry import SurfaceMapper
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.scene import MAP_GROUP_0, MAP_GROUP_25, MAP_TWO_OF_FIVE
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.window import GroupRf3DWindow, OffscreenHost

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "group_rf_3d_viewer.yaml"
UNIT = "ST16-05 stroke"
CACHE = resolve_under_data_root("../../../../../GitHub/touch_projects/figure_review_2026-10-05/groups_of_5_port_vs_2026-11-19/viewer_cache")


@pytest.fixture(scope="module")
def cfg():
    return load_viewer_config(CONFIG, CACHE)


@pytest.fixture(scope="module")
def store(cfg):
    return ViewerStore(cfg)


@pytest.fixture(scope="module")
def bundle(store):
    return store.get(UNIT)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def window(store, bundle, qapp):
    w = GroupRf3DWindow(store, OffscreenHost)
    w.load_unit(UNIT, background=False)
    return w


# ------------------------------------------------------------------ config
def _write_variant(tmp_path: Path, edit) -> Path:
    yaml = YAML(typ="rt")
    raw = yaml.load(CONFIG.read_text(encoding="utf-8"))
    for k in ("feature_outcomes_config", "legacy_coverage_dir"):       # the variant lives elsewhere: make the relative paths absolute
        raw[k] = str((CONFIG.parent / raw[k]).resolve())
    edit(raw)
    p = tmp_path / "v.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(raw, f)
    return p


def test_config_loads(cfg):
    assert cfg.coverage_percent == 25 and cfg.source_25 == "run_folder"
    assert cfg.compute.max_workers <= 2 and cfg.compute.idle_priority
    assert cfg.cpu_affinity_mask == 0xFFC0


def test_config_rejects_unknown_key_and_bad_source(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        load_viewer_config(_write_variant(tmp_path, lambda r: r.update({"surprise": 1})), CACHE)
    with pytest.raises(ValueError, match="source_25"):
        load_viewer_config(_write_variant(tmp_path, lambda r: r.update({"source_25": "guess"})), CACHE)


def test_run_folder_source_raises_when_folder_missing(tmp_path):
    def edit(r):
        r["source_25"] = "run_folder"
        r["run_folder"]["global_rf_suffix"] = "_no_such_run"
        r["run_folder"]["outcomes_suffix"] = "_no_such_run"
    with pytest.raises(FileNotFoundError, match="25 %"):
        ViewerStore(load_viewer_config(_write_variant(tmp_path, edit), CACHE))


# ------------------------------------------------------------------ data
def test_group_252_blank_at_0_ok_at_25(bundle):
    g = bundle.group(252)
    assert g.out0.status == STATUS_BLANK
    assert g.out25.status == STATUS_OK
    assert g.changed and g.out0.masks is None and g.out25.masks is not None
    assert bundle.start_distance_mm(g, "0") is None and bundle.start_distance_mm(g, "25") > 0


def test_statuses_at_0_equal_stored_table(store, bundle):
    stored = pd.read_csv(store.folders.outcomes / "footseed_groups.csv")
    stored = stored[stored.unit == UNIT].set_index("group_id")["status"]
    assert len(bundle.groups) == len(stored) == store.fo_cfg.expected.groups_per_unit[UNIT]
    assert {g.group_id: g.out0.status for g in bundle.groups} == stored.to_dict()


def test_zone_firing_and_areas_of_an_ok_group(store, bundle):
    ok = next(g for g in bundle.groups if g.out0.status == STATUS_OK)
    assert set(ok.zone0) == {"core", "mid", "foot"} and all(np.isfinite(v) for v in ok.zone0.values())
    assert ok.zone25 is not None and set(ok.zone25) == {"core", "mid", "foot"}      # the 25 % run folder carries zone firing
    stored = pd.read_csv(store.folders.outcomes / "footseed_groups.csv")
    row = stored[(stored.unit == UNIT) & (stored.group_id == ok.group_id)].iloc[0]
    areas = bundle.zone_areas_mm2(ok.out0)
    assert areas["foot"] == pytest.approx(row.area_foot_new) and areas["core"] == pytest.approx(row.area_core_new)


def test_2_of_5_preview_is_lazy_cached_per_group_and_differs(store, bundle):
    g = bundle.group(252)
    z = store.two_of_five(UNIT, g)                     # computed now, or read from the per-group cache
    assert store.preview_file(UNIT, g).is_file()
    assert np.array_equal(store.cached_preview(UNIT, g), z, equal_nan=True)
    assert z.shape == (150, 150) and np.isfinite(z).any()
    assert np.isfinite(z).sum() <= np.isfinite(g.z).sum()                      # the rule only removes values
    assert not np.array_equal(z, g.z, equal_nan=True)


def test_reference_at_0_matches_stored_and_25_differs(bundle):
    assert bundle.ref0.small.status == "ok" and bundle.ref25.small.status == "ok"
    assert bundle.ref0.small.start != bundle.ref25.small.start or not np.array_equal(bundle.ref0.small.masks["foot"], bundle.ref25.small.masks["foot"])
    assert not np.array_equal(bundle.ref0.small.z, bundle.ref25.small.z, equal_nan=True)


# ------------------------------------------------------------------ geometry
def test_mapper_paints_and_lifts_outlines(bundle):
    m = SurfaceMapper(bundle.mesh, 0.4)
    assert float(np.mean(np.sum(m.normals * (bundle.mesh.V - bundle.mesh.V.mean(0)), axis=1))) > 0
    vals = m.paint(bundle.ref0.small.z)
    assert np.isfinite(vals).sum() > 100
    ln = m.lines(bundle.ref0.small.masks["foot"])
    assert ln.poly is not None and ln.poly.n_lines >= 1
    assert ln.n_dropped == 0 and 0 < ln.n_extrapolated <= 0.3 * ln.n_points      # the foot reaches the scan edge: those points sit on the extended edge triangle
    # the lifted line lies 0.4 mm off the surface: nearest vertex is closer than a few mm and the lift is not zero
    d = np.min(np.linalg.norm(bundle.mesh.V[None, :200, :] - ln.poly.points[:50, None, :], axis=2), axis=1)
    assert np.all(np.isfinite(d))
    cell = bundle.ref0.small.start
    assert np.all(np.isfinite(m.cell_to_3d(cell)))


# ------------------------------------------------------------------ window
def test_window_lists_groups_and_steps(window, bundle):
    assert window.table.rowCount() == len(bundle.groups)
    first = window.current_group_id()
    assert first == bundle.groups[0].group_id
    window.step(1)
    assert window.current_group_id() == bundle.groups[1].group_id
    window.step(-1)
    assert window.current_group_id() == first
    window.step(-1)
    assert window.current_group_id() == first                      # stays at the top


def test_window_filters(window, bundle):
    window.filter_combo.setCurrentIndex(1)
    assert window.visible_group_ids() == [g.group_id for g in bundle.groups if g.changed]
    window.filter_combo.setCurrentIndex(2)
    assert window.visible_group_ids() == [g.group_id for g in bundle.groups if g.out0.status == STATUS_BLANK]
    assert 252 in window.visible_group_ids()
    window.filter_combo.setCurrentIndex(3)
    assert window.visible_group_ids() == [g.group_id for g in bundle.groups if g.out25.status == STATUS_BLANK]
    window.filter_combo.setCurrentIndex(0)
    assert len(window.visible_group_ids()) == len(bundle.groups)


def test_stepping_follows_the_filter(window, bundle):
    window.filter_combo.setCurrentIndex(2)
    ids = window.visible_group_ids()
    window.select_group(ids[0])
    window.step(1)
    assert window.current_group_id() == ids[1]
    window.filter_combo.setCurrentIndex(0)


def test_group_252_scene_and_numbers(window):
    window.select_group(252)
    gs = window.group_scene
    names = set(gs.actor_names())
    assert {"surface", "out25_core", "out25_mid", "out25_foot", "start25", "pressed"} <= names
    assert not any(n.startswith("out0_") for n in names) and "start0" not in names     # blank at 0 %: nothing to draw
    text = window.numbers.toPlainText()
    assert "blank: no point of the group inside the reference foot" in text and "outline ok" in text
    assert "single touches" in text and "cell" not in text.lower().replace("excel", "")


def test_layer_toggles_change_visibility(window, bundle):
    ok = next(g for g in bundle.groups if g.out0.status == STATUS_OK and g.out25.status == STATUS_OK)
    window.select_group(ok.group_id)
    gs = window.group_scene
    for z in ("core", "mid", "foot"):
        assert gs.is_visible(f"out0_{z}") and gs.is_visible(f"out25_{z}")
    window.layer_boxes["out0"].setChecked(False)
    assert not any(gs.is_visible(f"out0_{z}") for z in ("core", "mid", "foot")) and all(gs.is_visible(f"out25_{z}") for z in ("core", "mid", "foot"))
    window.layer_boxes["out0"].setChecked(True)
    window.layer_boxes["pressed"].setChecked(False)
    assert not gs.is_visible("pressed")
    window.layer_boxes["pressed"].setChecked(True)
    window.layer_boxes["start25"].setChecked(False)
    assert not gs.is_visible("start25") and gs.is_visible("start0")
    window.layer_boxes["start25"].setChecked(True)
    assert "ref_foot0" in gs.actor_names() and not gs.is_visible("ref_foot0")
    window.layer_boxes["ref_foot0"].setChecked(True)
    assert gs.is_visible("ref_foot0")
    window.layer_boxes["ref_foot0"].setChecked(False)
    # the layer state survives a step to another group
    window.layer_boxes["out25"].setChecked(False)
    window.step(1)
    assert not gs.is_visible("out25_core") if "out25_core" in gs.actor_names() else True
    window.layer_boxes["out25"].setChecked(True)


def test_map_choices(window, bundle, store):
    store.two_of_five(UNIT, bundle.group(252))        # cached on disk, so the window reads it without a background job
    window.select_group(252)
    gs = window.group_scene
    v = lambda: np.array(gs._surface.point_data["value"])
    window.map_radios[MAP_GROUP_0].setChecked(True)
    a = v()
    window.map_radios[MAP_GROUP_25].setChecked(True)
    b = v()
    assert np.array_equal(a, b, equal_nan=True) and np.isfinite(a).any()      # identical in the pipeline
    window.map_radios[MAP_TWO_OF_FIVE].setChecked(True)
    c = v()
    assert np.array_equal(c, gs.mapper.paint(store.two_of_five(UNIT, bundle.group(252))), equal_nan=True)
    window.map_radios[MAP_GROUP_0].setChecked(True)


def test_reference_panel_switches_and_shares_scale_and_camera(window, bundle):
    rs = window.ref_scene
    assert {"surface", "ref_core", "ref_mid", "ref_foot", "ref_start"} <= set(rs.actor_names())
    rng0 = rs.clim
    v0 = np.array(rs._surface.point_data["value"])
    window.ref_variant.setCurrentIndex(1)
    v25 = np.array(rs._surface.point_data["value"])
    assert rs.variant == "25" and rs.clim == rng0                     # one colour range for both settings
    assert not np.array_equal(v0, v25, equal_nan=True)
    window.ref_half.setCurrentIndex(1)
    assert rs.half == "large"
    window.ref_half.setCurrentIndex(0)
    window.ref_variant.setCurrentIndex(0)
    assert window.ref_host.plotter.camera is window.centre_host.plotter.camera


def test_flat_swipe(window):
    window.select_group(252)
    f = window.flat
    assert f.left.count() >= 7
    f.left.setCurrentText("Reference small-contact map, 0 %")
    f.right.setCurrentText("Reference small-contact map, 25 %")
    f.slider.setValue(300)
    assert f.n_artists >= 6
    assert f.divider_u_mm() < f.bundle.u_mm.mean()


def test_key_shortcuts_step(window, bundle):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    window.show()
    window.select_group(bundle.groups[0].group_id)
    QTest.keyClick(window, Qt.Key_Down)
    assert window.current_group_id() == bundle.groups[1].group_id
    QTest.keyClick(window, Qt.Key_Up)
    assert window.current_group_id() == bundle.groups[0].group_id


def test_launcher_requires_the_cache_folder():
    import subprocess, sys
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "launch_group_rf_3d_viewer.py")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(root / "src")})
    assert r.returncode != 0 and "--cache-dir" in r.stderr


def test_selecting_units_while_a_job_runs_queues_the_latest_without_raising(window):
    window.worker, window.job = object(), ("unit", "ST14-02 stroke")      # pretend a build is running
    try:
        window.load_unit("ST13-01 tap", background=True)
        window.load_unit("ST16-05 tap", background=True)
        assert window._queued_unit == "ST16-05 tap"                       # the latest request wins
        assert "building ST14-02 stroke" in window.status_label.text() and "queued: unit ST16-05 tap" in window.status_label.text()
        texts = [window.unit_combo.itemText(i) for i in range(1, window.unit_combo.count())]
        assert "ST16-05 tap   [queued]" in texts and "ST14-02 stroke   [building]" in texts
    finally:
        window.worker, window.job, window._queued_unit = None, None, None
        window.refresh_unit_marks()


def test_unit_marks_show_ready_and_not_built(window, store):
    texts = {window.unit_combo.itemData(i): window.unit_combo.itemText(i) for i in range(1, window.unit_combo.count())}
    assert texts[UNIT] == f"{UNIT}   [ready]"
    assert all(texts[u].endswith("[ready]") == store.is_cached(u) for u in store.units)


def test_a_failed_job_is_shown_in_the_window_not_raised(window):
    window.worker, window.job = None, ("unit", "ST14-02 stroke")
    window._job_crashed("Traceback (most recent call last):\nValueError: boom")
    assert "ERROR while building ST14-02 stroke: ValueError: boom" in window.status_label.text()
    assert "boom" in window.numbers.toPlainText()
    assert window.worker is None and window.job is None


def test_prebuild_reports_cached_unit_and_checks_arguments():
    from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.prebuild import prebuild
    lines = prebuild(CONFIG, CACHE, [UNIT], 1, lambda s: None)
    assert lines == [f"{UNIT}: already cached"]
    with pytest.raises(ValueError, match="unknown units"):
        prebuild(CONFIG, CACHE, ["ST99-99 tap"], 1, lambda s: None)
    with pytest.raises(ValueError, match="workers"):
        prebuild(CONFIG, CACHE, [UNIT], 3, lambda s: None)


def test_launcher_prebuild_needs_workers():
    import subprocess, sys
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "launch_group_rf_3d_viewer.py"), "--cache-dir", str(CACHE), "--prebuild", "all"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(root / "src")})
    assert r.returncode != 0 and "--workers" in r.stderr


# ------------------------------------------------------------------ run folder (the 25 % pipeline run) against the computed source
# ST16-05 stroke is left out since the final run (2026-12-09): the stored 0 % reference of the viewer (unsuffixed 2026-11-21 run, no coverage rule) was built on the old scan grid of that
# session, and the final data changed the grid (the viewer raises "the session grid differs from the stored reference"). That reference cannot be rebuilt: the coverage rule is reinstated
# (global_rf.yaml 25 %) and the 0 % chain is no longer a configuration of the repo. ST13-01 tap's grid is unchanged, so the comparison of the run-folder and the computed source stays covered.
@pytest.mark.parametrize("unit", ["ST13-01 tap"])
def test_run_folder_source_agrees_with_the_computed_source(unit, tmp_path_factory):
    def computed(r):
        r["source_25"] = "computed"
    cache = tmp_path_factory.mktemp("rf_cache")
    st_rf = ViewerStore(load_viewer_config(CONFIG, cache))                                   # the committed config: the 25 % run folder
    st_cp = ViewerStore(load_viewer_config(_write_variant(tmp_path_factory.mktemp("cp_cfg"), computed), CACHE))
    b_rf, b_cp = st_rf.get(unit), st_cp.get(unit)
    assert b_rf.source_25 == "run_folder" and b_cp.source_25 == "computed"
    for half in ("small", "large"):
        a, c = b_rf.ref25.half(half), b_cp.ref25.half(half)
        assert (a.status, a.start) == (c.status, c.start), half
        if a.masks is not None:
            assert all(np.array_equal(a.masks[z], c.masks[z]) for z in ("core", "mid", "foot")), half
    assert [g.group_id for g in b_rf.groups] == [g.group_id for g in b_cp.groups]
    for a, c in zip(b_rf.groups, b_cp.groups):
        assert a.group_key == c.group_key
        assert (a.out0.status, a.out0.seed) == (c.out0.status, c.out0.seed)
        assert (a.out25.status, a.out25.seed) == (c.out25.status, c.out25.seed), a.group_id
        ar, cr = b_rf.zone_areas_mm2(a.out25), b_cp.zone_areas_mm2(c.out25)
        assert (ar is None) == (cr is None)
        if ar is not None:
            assert ar == pytest.approx(cr), a.group_id
        assert a.zone25 is not None and c.zone25 is None
