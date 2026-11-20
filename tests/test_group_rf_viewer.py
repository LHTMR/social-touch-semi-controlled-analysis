"""Group receptive field viewer, offscreen, on the groups the run has already finished.

Needs the run's folders named in configs/touch_response_curves_group_viewer.yaml; it only reads them. A small copy of
some of their files, in a temporary folder, stands in for the states the real run may no longer be in: a group not
computed yet, a failed map, a corrupt file.
"""
from __future__ import annotations

import dataclasses
import os
import pickle
import shutil
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["SystemRoot"], "Fonts"))

import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from ruamel.yaml import YAML

from analysis.touch_response_curves.gui.group_data import (
    LEVELS,
    OUTCOME_NAMES,
    GroupState,
    GroupStore,
    MapReadError,
    derive_outcomes,
    read_cm_file,
    read_map_file,
    read_viewer_config,
)
from analysis.touch_response_curves.gui.group_window import GroupRfViewer

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "touch_response_curves_group_viewer.yaml"
UNIT = ("ST13-01", "stroke")  # finished, with its outcome table written


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def config():
    return read_viewer_config(CONFIG)


@pytest.fixture(scope="module")
def store(config):
    return GroupStore(config)


@pytest.fixture()
def window(app, store):
    w = GroupRfViewer(store)
    w.show()
    w.set_unit(*UNIT, "velocityxdepth")
    yield w
    w.close()


def _small_results(tmp_path: Path, store: GroupStore, n_maps: int = 5):
    """A results folder holding the references of UNIT and the pickles of its largest and single-touch groups."""
    root = tmp_path / "results"
    for sub in ("_cache", "_cache_cm", "_partial", "references_valid_touches"):
        (root / sub).mkdir(parents=True)
    src = store.config.results_dir
    for suffix in ("session", "ref"):
        name = f"{UNIT[0]}_{UNIT[1]}_{suffix}.pkl"
        shutil.copy2(src / "references_valid_touches" / name, root / "references_valid_touches" / name)
    groups = sorted(store.unit_groups[UNIT], key=lambda g: -g.n_touches)
    chosen = groups[:n_maps - 1] + [next(g for g in groups if g.n_touches == 1)]
    for g in chosen:
        shutil.copy2(store.map_path(g), root / "_cache" / f"{g.key}.pkl")
        shutil.copy2(store.cm_path(g), root / "_cache_cm" / f"{g.cm_key}.pkl")
    return root, chosen, [g for g in groups if g not in chosen]


def _store_on(config, root: Path) -> GroupStore:
    return GroupStore(dataclasses.replace(config, results_dir=root))


def _click_cell(app, w: GroupRfViewer, cell) -> None:
    """A real mouse click on the canvas, at the pixel of the cell's centre."""
    app.processEvents()
    w.canvas_grid.draw()
    x, y = w.grid_ax.transData.transform(cell)
    ratio = w.canvas_grid.device_pixel_ratio
    pos = QPoint(int(round(x / ratio)), int(round(w.canvas_grid.height() - y / ratio)))
    QTest.mouseClick(w.canvas_grid, Qt.LeftButton, Qt.NoModifier, pos)
    app.processEvents()


def _segments(ax, gid: str) -> np.ndarray:
    segs = [np.stack([ln.get_xydata()[:-1], ln.get_xydata()[1:]], axis=1) for ln in ax.lines if ln.get_gid() == gid]
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def _raster(segs: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Which grid centres the drawn lines enclose: even-odd rule, a ray towards +u, independent of how lines are cut."""
    x1, y1, x2, y2 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    out = np.zeros((len(u), len(v)), bool)
    for jv, py in enumerate(v):
        crosses = (y1 > py) != (y2 > py)
        if crosses.any():
            xc = x1[crosses] + (py - y1[crosses]) * (x2[crosses] - x1[crosses]) / (y2[crosses] - y1[crosses])
            out[:, jv] = ((u[:, None] < xc).sum(axis=1) % 2) == 1
    return out


# ------------------------------------------------------------------------------------------------ loading
def test_config_rejects_unknown_key(tmp_path):
    y = YAML(typ="rt")
    with open(CONFIG, encoding="utf-8") as f:
        data = y.load(f)
    data["display"]["surprise"] = 1
    bad = tmp_path / "bad.yaml"
    with open(bad, "w", encoding="utf-8") as f:
        y.dump(data, f)
    with pytest.raises(ValueError, match="display"):
        read_viewer_config(bad)


def test_on_screen_section_names_the_depth_and_shows_the_note(app, tmp_path, config):
    y = YAML(typ="rt")
    with open(CONFIG, encoding="utf-8") as f:
        data = y.load(f)
    assert config.depth_label == "depth" and config.note == ""
    data["on_screen"] = {"depth_label": "another depth", "note": "A note on this run."}
    good = tmp_path / "good.yaml"
    with open(good, "w", encoding="utf-8") as f:
        y.dump(data, f)
    named = read_viewer_config(good)
    w = GroupRfViewer(GroupStore(named))
    w.set_unit(*UNIT, "velocityxdepth")
    assert w.lb_note.text() == "A note on this run."
    assert w.grid_ax.get_ylabel().startswith("another depth (mm)")
    assert "another depth" in w.grid_ax.get_title()
    assert w.select_cell(*max(w.model.cells, key=lambda c: w.model.cells[c].n_touches))
    assert "another depth" in w.text.toPlainText()
    w.close()
    data["on_screen"] = {"depth_label": "another depth"}
    with open(good, "w", encoding="utf-8") as f:
        y.dump(data, f)
    with pytest.raises(ValueError, match="on_screen"):
        read_viewer_config(good)


def test_groups_and_boxes_load(store):
    assert len(store.groups) == 6166
    assert len(store.units()) == 22
    counts = store.counts(UNIT)
    assert counts[GroupState.COMPUTED] + counts[GroupState.FAILED] == len(store.unit_groups[UNIT])


def test_box_ranges_hold_exactly_the_group_members(store):
    """Each box of the grid holds what the axes say it holds: |value - centre| <= h, up to rounding."""
    table = store._touches[UNIT]
    members = np.unique(np.concatenate([g.members for g in store.unit_groups[UNIT]]))
    t = table.loc[members]
    for pair in ("velocityxdepth", "velocityxarea", "depthxarea"):
        m = store.grid(*UNIT, pair)
        for i in range(m.x.n):
            for j in range(m.y.n):
                inside = t[(np.abs(t[m.x.name] - m.x.centre(i)) <= m.x.h + 1e-9)
                           & (np.abs(t[m.y.name] - m.y.centre(j)) <= m.y.h + 1e-9)].index
                g = m.cells.get((i, j))
                assert set(inside) == (set(g.members.tolist()) if g else set()), (pair, i, j)


def test_viewer_outcomes_equal_the_run_csv(store, config):
    """The formulas applied before a neuron x contact type's CSV exists give the CSV's numbers, exactly."""
    ctx = store.unit_context(*UNIT)
    for g in store.unit_groups[UNIT]:
        csv_row = store.outcomes_ready(g)
        assert csv_row is not None and csv_row.source == "run CSV"
        rec = read_map_file(store.map_path(g), config.method_name)
        got = derive_outcomes(rec, read_cm_file(store.cm_path(g)), ctx.reference, ctx.geometry, config.method_name)
        np.testing.assert_array_equal([got.values[k] for k in OUTCOME_NAMES], [csv_row.values[k] for k in OUTCOME_NAMES])
        assert got.statuses == csv_row.statuses and got.status == csv_row.status and got.reason == csv_row.reason


def test_medians_equal_a_direct_computation(store):
    g = max(store.unit_groups[UNIT], key=lambda g: g.n_touches)
    t = pd.read_csv(store.config.touch_table_csv, low_memory=False)
    t = t[(t.neuron_id == UNIT[0]) & (t.contact_type == UNIT[1]) & t.touch.isin(g.members)]
    med = store.medians(g)
    assert med["depth"] == pytest.approx(t.touch_depth.median())
    assert med["area"] == pytest.approx(t.touch_area.median())
    assert med["velocity"] == pytest.approx(t.stroke_tangential.median())


def test_unknown_pickle_raises(tmp_path, store, config):
    root, _, _ = _small_results(tmp_path, store)
    (root / "_cache" / "ST13-01_stroke_0000000000000000.pkl").write_bytes(b"x")
    with pytest.raises(ValueError, match="match no group"):
        _store_on(config, root)


# ------------------------------------------------------------------------------------------------ the grid
def test_click_selects_the_right_group(app, window, store):
    m = window.model
    cell = max(m.cells, key=lambda c: m.cells[c].n_touches)
    _click_cell(app, window, cell)
    assert window.selected_cell == cell
    g = window.selected_group
    assert g is m.cells[cell] and m.label(*cell) in g.labels
    assert window.panel_kind == "map"
    text = window.text.toPlainText()
    assert m.label(*cell) in text and f"Touches: {g.n_touches}" in text
    assert f"exactly the same touches: {len(g.labels) - 1}" in text
    for name in OUTCOME_NAMES:
        assert name in text
    assert window._sel_rects[0].get_visible() and window._sel_rects[0].get_xy() == (cell[0] - .5, cell[1] - .5)


def test_empty_box_is_not_selectable(app, window):
    m = window.model
    empty = next((i, j) for i in range(m.x.n) for j in range(m.y.n) if (i, j) not in m.cells)
    _click_cell(app, window, empty)
    assert window.selected_cell is None
    assert not window.select_cell(*empty)


def test_arrow_keys_move_between_neighbours(app, window):
    m = window.model
    start = next(c for c in sorted(m.cells) if (c[0] + 1, c[1]) in m.cells)
    window.select_cell(*start)
    QTest.keyClick(window, Qt.Key_Right)
    assert window.selected_cell == (start[0] + 1, start[1])
    QTest.keyClick(window, Qt.Key_Left)
    assert window.selected_cell == start
    window.cb_pair.setFocus()  # the keys move boxes wherever the focus is, and do not change the combo box
    index = window.cb_pair.currentIndex()
    QTest.keyClick(window.cb_pair, Qt.Key_Right)
    assert window.selected_cell == (start[0] + 1, start[1]) and window.cb_pair.currentIndex() == index


def test_grid_colour_from_outcome_and_csv(app, window, store):
    window.set_value("area_foot_mm2")
    window.wait_for_outcomes()
    m = window.model
    for (i, j), g in m.cells.items():
        assert window.grid_table.values[j, i] == store.outcomes_ready(g).values["area_foot_mm2"]
    window.set_value("n_touches")


# ------------------------------------------------------------------------------------------------ states
def test_not_computed_cell_then_refresh(app, tmp_path, store, config):
    root, _, missing = _small_results(tmp_path, store)
    live = _store_on(config, root)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        g = next(x for x in missing if w.model.cell_of_group(x) is not None)
        cell = w.model.cell_of_group(g)
        assert live.state(g) is GroupState.NOT_COMPUTED
        assert cell in w.grid_table.not_computed
        w.select_cell(*cell)
        assert w.panel_kind == "not_computed"
        assert "not computed yet" in w.text.toPlainText()
        assert f"Touches: {g.n_touches}" in w.text.toPlainText()
        # The run finishes this group: Refresh picks it up, keeps the selection, and shows the map.
        shutil.copy2(store.map_path(g), root / "_cache" / f"{g.key}.pkl")
        shutil.copy2(store.cm_path(g), root / "_cache_cm" / f"{g.cm_key}.pkl")
        w.refresh()
        assert live.state(g) is GroupState.COMPUTED and cell not in w.grid_table.not_computed
        assert w.selected_cell == cell and w.panel_kind == "map"
        assert "viewer, from the pickles" in w.text.toPlainText()
    finally:
        w.close()


def test_outcome_colours_while_the_run_is_going(app, tmp_path, store, config):
    """No CSV yet: finished groups get their colour from the background read, the others stay marked."""
    root, chosen, _ = _small_results(tmp_path, store)
    live = _store_on(config, root)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        w.set_value("foot_dice")
        w.wait_for_outcomes()
        real = store.outcomes_ready
        for c, g in w.model.cells.items():
            if g in chosen:
                assert w.grid_table.values[c[1], c[0]] == real(g).values["foot_dice"]
            else:
                assert c in w.grid_table.not_computed and np.isnan(w.grid_table.values[c[1], c[0]])
    finally:
        w.close()


def test_failed_map_display(app, tmp_path, store, config):
    root, chosen, missing = _small_results(tmp_path, store)
    g = next(x for x in missing if any(lab.startswith("velocityxdepth") for lab in x.labels))
    df = pd.read_csv(store.config.results_dir / "_partial" / f"{UNIT[0]}_{UNIT[1]}.csv", keep_default_na=False,
                     na_values=[""])
    reason = "island_tie: ValueError: components tie for the largest size"
    df["reason"] = df["reason"].astype(object)  # all blank in the real file, so read as float
    df.loc[df.key == g.key, "status"] = "failed"
    df.loc[df.key == g.key, "reason"] = reason
    df.to_csv(root / "_partial" / f"{UNIT[0]}_{UNIT[1]}.csv", index=False)
    live = _store_on(config, root)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        cell = w.model.cell_of_group(g)
        assert live.state(g) is GroupState.FAILED and cell in w.grid_table.failed
        w.select_cell(*cell)
        assert w.panel_kind == "failed"
        text = w.text.toPlainText()
        assert "failed" in text and reason in text and f"Touches: {g.n_touches}" in text
        panel_text = " ".join(t.get_text() for t in w.map_axes[0].texts)
        assert "MAP FAILED" in panel_text and reason in panel_text
        assert not w.map_axes[0].images  # no substitute map
        # The CSV says ok but the file is not there: an explicit error, not "not computed yet".
        other = next(x for x in missing if x is not g and w.model.cell_of_group(x) is not None)
        assert live.state(other) is GroupState.INCONSISTENT
        w.select_cell(*w.model.cell_of_group(other))
        assert w.panel_kind == "error" and "INCONSISTENT" in " ".join(t.get_text() for t in w.map_axes[0].texts)
    finally:
        w.close()


@pytest.mark.parametrize("content", [b"", b"not a pickle at all"])
def test_corrupt_map_shows_an_error_then_recovers(app, tmp_path, store, config, content):
    """A half-written or corrupt pickle: red error with the path, nothing cached, the next read works."""
    root, chosen, _ = _small_results(tmp_path, store)
    live = _store_on(config, root)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        g = next(x for x in chosen if w.model.cell_of_group(x) is not None)
        (root / "_cache" / f"{g.key}.pkl").write_bytes(content)
        w.select_cell(*w.model.cell_of_group(g))
        assert w.panel_kind == "error"
        assert "MAP CANNOT BE SHOWN" in " ".join(t.get_text() for t in w.map_axes[0].texts)
        assert not w.map_axes[0].images
        assert "file cannot be read" in w.text.toPlainText()
        shutil.copy2(store.map_path(g), root / "_cache" / f"{g.key}.pkl")
        w.refresh()
        assert w.panel_kind == "map"
    finally:
        w.close()


def test_corrupt_reference_shows_an_error(app, tmp_path, store, config):
    root, _, _ = _small_results(tmp_path, store)
    (root / "references_valid_touches" / f"{UNIT[0]}_{UNIT[1]}_ref.pkl").write_bytes(b"broken")
    live = _store_on(config, root)
    with pytest.raises(MapReadError):
        live.unit_context(*UNIT)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        assert "REFERENCE CANNOT BE SHOWN" in " ".join(t.get_text() for t in w.map_axes[1].texts)
        assert not w.map_axes[1].images
    finally:
        w.close()


def test_area_curve_failure_shows_map_without_perimeters(app, tmp_path, store, config):
    root, chosen, _ = _small_results(tmp_path, store)
    live = _store_on(config, root)
    w = GroupRfViewer(live)
    w.show()
    try:
        w.set_unit(*UNIT, "velocityxdepth")
        g = next(x for x in chosen if w.model.cell_of_group(x) is not None)
        path = root / "_cache" / f"{g.key}.pkl"
        with open(path, "rb") as f:
            o = pickle.load(f)
        o["results"][config.method_name] = dict(status="failed", error="no foot found")
        with open(path, "wb") as f:
            pickle.dump(o, f)
        w.select_cell(*w.model.cell_of_group(g))
        ax = w.map_axes[0]
        assert w.panel_kind == "map" and ax.images and not [ln for ln in ax.lines if ln.get_gid()]
        assert "no foot found" in " ".join(t.get_text() for t in ax.texts)
        assert "no foot found" in w.text.toPlainText() and "area_curve_failed" in w.text.toPlainText()
    finally:
        w.close()


# ------------------------------------------------------------------------------------------------ perimeters and view
def test_drawn_perimeters_are_the_masks_in_the_file(app, window, store, config):
    """Both panels, every level: the cells that the drawn lines enclose are exactly the stored mask."""
    m = window.model
    cells = [max(m.cells, key=lambda c: m.cells[c].n_touches),
             next(c for c, g in m.cells.items() if g.n_touches == 1)]
    ctx = store.unit_context(*UNIT)
    for cell in cells:
        window.select_cell(*cell)
        rec = read_map_file(store.map_path(m.cells[cell]), config.method_name)
        assert window.panel_kind == "map"
        for ax, record in zip(window.map_axes, (rec, ctx.reference)):
            for L in LEVELS:
                segs = _segments(ax, f"perimeter:{L}")
                assert len(segs) > 0
                np.testing.assert_array_equal(_raster(segs, ctx.geometry.u_mm, ctx.geometry.v_mm), record.masks[L])


@pytest.mark.parametrize("neuron", ["ST13-02", "ST18-01", "ST14-01"])
def test_fixed_perimeters_are_the_stored_masks(app, window, store, neuron):
    """Toggle on: new solid and old dashed trace the npz masks; areas and Dice printed are the change table's."""
    window.set_unit(neuron, "stroke", "velocityxdepth")
    window.ck_fixed.setChecked(True)
    try:
        ctx = store.unit_context(neuron, "stroke")
        ax = window.map_axes[1]
        geo = ctx.geometry
        for L in LEVELS:
            np.testing.assert_array_equal(_raster(_segments(ax, f"fixed_new:{L}"), geo.u_mm, geo.v_mm), ctx.fixed.new[L])
            np.testing.assert_array_equal(_raster(_segments(ax, f"fixed_old:{L}"), geo.u_mm, geo.v_mm), ctx.fixed.old[L])
            assert all(ln.get_linestyle() == "-" for ln in ax.lines if ln.get_gid() == f"fixed_new:{L}")
            assert all(ln.get_linestyle() != "-" for ln in ax.lines if ln.get_gid() == f"fixed_old:{L}")
            assert not _segments(ax, f"perimeter:{L}").size  # the contact type's own are replaced, not mixed in
        text = window.text.toPlainText()
        for col in ("core", "mid", "foot"):
            assert f"{ctx.fixed.change[f'{col}_area_new_mm2']:.1f}" in text
            assert f"{ctx.fixed.change[f'{col}_dice']:.3f}" in text
    finally:
        window.ck_fixed.setChecked(False)


def test_fixed_perimeter_cases_named_in_the_request(store):
    st1302 = store.unit_context("ST13-02", "stroke").fixed
    np.testing.assert_array_equal(st1302.new["core"], st1302.new["mid"])
    assert st1302.change["ring_mid_area_new_mm2"] == 0
    st1801 = store.unit_context("ST18-01", "stroke").fixed
    assert round(st1801.change["foot_area_old_mm2"]) == 1173 and round(st1801.change["foot_area_new_mm2"]) == 222


def test_empty_mid_band_is_stated(app, window, store):
    window.set_unit("ST13-02", "stroke", "velocityxdepth")
    window.ck_fixed.setChecked(True)
    try:
        assert "new core equals new mid, so the new mid band is empty" in window.text.toPlainText()
    finally:
        window.ck_fixed.setChecked(False)


def test_same_coordinates_for_every_group_and_the_toggle(app, window):
    m = window.model
    views = set()
    for cell in sorted(m.cells)[:6]:
        window.select_cell(*cell)
        for ax in window.map_axes:
            views.add((ax.get_xlim(), ax.get_ylim()))
    window.ck_fixed.setChecked(True)
    window.ck_fixed.setChecked(False)
    views.add((window.map_axes[0].get_xlim(), window.map_axes[0].get_ylim()))
    assert len(views) == 1


def test_every_finished_map_of_the_unit_fits_the_view(store, config):
    """The view is fixed before all maps exist, and check_in_view raises for a map outside it. None is."""
    from analysis.touch_response_curves.gui.group_data import check_in_view

    ctx = store.unit_context(*UNIT)
    for g in store.unit_groups[UNIT]:
        check_in_view(read_map_file(store.map_path(g), config.method_name), ctx.geometry, g.key)


def test_fixed_colour_scale_is_the_same_for_every_group(app, window, store):
    window.cb_scale.setCurrentText("Fixed: reference map's 1st–99.5th pct")
    try:
        m = window.model
        cells = sorted(m.cells)[:3]
        clims = set()
        for cell in cells:
            window.select_cell(*cell)
            clims.update(tuple(ax.images[0].get_clim()) for ax in window.map_axes)
        assert len(clims) == 1
    finally:
        window.cb_scale.setCurrentIndex(0)


def test_single_touch_group_looks_like_any_other(app, window, store):
    m = window.model
    cell = next(c for c, g in m.cells.items() if g.n_touches == 1)
    window.select_cell(*cell)
    assert window.panel_kind == "map" and "Touches: 1" in window.text.toPlainText()
    assert _segments(window.map_axes[0], "perimeter:foot").size > 0
