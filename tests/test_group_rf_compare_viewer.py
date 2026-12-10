"""Side-by-side group viewer, offscreen, on small made-up runs written to a temporary folder. No real data is needed."""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["SystemRoot"], "Fonts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

from analysis.touch_response_curves.gui.group_compare import (  # noqa: E402
    check_stores_comparable,
    difference_map,
    link_group,
    link_sentences,
    read_compare_config,
)
from analysis.touch_response_curves.gui.group_compare_window import GroupCompareViewer  # noqa: E402
from analysis.touch_response_curves.gui.group_data import Group, GroupStore, MapRecord  # noqa: E402

HASH_KEY = "testkey"
SHAPE = (20, 20)
# Boxes: group members by "<i>:<j>" on velocityxdepth. A touch sits in one box per grid here.
OLD = {"0:0": [1, 2, 3, 4, 5, 6, 7, 8, 9], "1:1": [10, 11, 12]}
NEW = {"0:0": [1, 2, 3, 4, 5, 6, 7, 20], "0:1": [8, 10], "0:2": [9], "1:1": [11, 12]}
AREA_BOXES = {"0:0": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20]}


def _pack(mask: np.ndarray):
    return np.packbits(mask.ravel()), mask.shape


def _map_file(path: Path, n: int, value: float) -> None:
    z = np.full(SHAPE, value, dtype=np.float32)
    valid = np.zeros(SHAPE, bool)
    valid[2:18, 2:18] = True
    mask = np.zeros(SHAPE, bool)
    mask[8:12, 8:12] = True
    result = dict(status="ok", error="", peaks=[(10, 10)], masks={L: _pack(mask) for L in ("core", "mid", "foot")},
                  invalid=_pack(np.zeros(SHAPE, bool)))
    with open(path, "wb") as fh:
        pickle.dump(dict(n=n, map=z, valid=_pack(valid), results={"area_curve": result}), fh)


def _hash(members) -> str:
    return hashlib.sha1(np.array(sorted(members), dtype=np.int64).tobytes() + HASH_KEY.encode() + b"sub").hexdigest()[:16]


def _run(root: Path, name: str, boxes: dict, depth_tmin: float, shared: Path) -> Path:
    folder = root / name
    for sub in ("_cache", "_cache_cm", "_partial", "references_valid_touches"):
        (folder / sub).mkdir(parents=True)
    rows = []
    groups = [(sorted(m), [f"velocityxdepth:{b}"]) for b, m in boxes.items()]
    groups.append((sorted(AREA_BOXES["0:0"]), ["velocityxarea:0:0"]))
    for set_id, (members, labels) in enumerate(groups):
        rows.append(dict(neuron_id="N1", contact_type="tap", set_id=set_id, n_touches=len(members), n_boxes=len(labels),
                         labels=" ".join(labels), members=" ".join(map(str, members))))
        _map_file(folder / "_cache" / f"N1_tap_{_hash(members)}.pkl", len(members), value=float(len(members)))
    pd.DataFrame(rows).to_csv(folder / "groups.csv", index=False)
    pd.DataFrame([dict(neuron_id="N1", contact_type="tap", axis="velocity", tmin=0.0, tmax=30.0, n=3, h=5.0),
                  dict(neuron_id="N1", contact_type="tap", axis="depth", tmin=depth_tmin, tmax=depth_tmin + 2.0, n=5, h=0.5),
                  dict(neuron_id="N1", contact_type="tap", axis="area", tmin=0.0, tmax=100.0, n=3, h=50.0)]).to_csv(folder / "axes.csv", index=False)
    touches = sorted({t for m in boxes.values() for t in m})
    pd.DataFrame(dict(touch_id=[f"N1_tap_{t}" for t in touches], neuron_id="N1", contact_type="tap", touch=touches,
                      speed=np.arange(1.0, len(touches) + 1), depth_col=2.0, area_col=30.0)).to_csv(folder / "touches.csv", index=False)
    for kind in ("ref", "session"):
        (folder / "references_valid_touches" / f"N1_tap_{kind}.pkl").write_bytes((shared / f"{kind}.pkl").read_bytes())
    config = dict(
        input=dict(groups_csv=str(folder / "groups.csv"), axes_csv=str(folder / "axes.csv"), touch_table_csv=str(folder / "touches.csv")),
        results=dict(results_dir=str(folder), references_dir="references_valid_touches", cm_dir="_cache_cm"),
        fixed_perimeters=dict(new_masks_npz=str(shared / "masks.npz"), old_masks_npz=str(shared / "masks.npz"), change_csv=str(shared / "change.csv")),
        method=dict(name="area_curve", hash_key=HASH_KEY),
        expected=dict(n_groups=len(groups), n_neuron_contact_types=1),
        touch_table=dict(velocity_column=dict(tap="speed"), depth_column="depth_col", area_column="area_col"),
        display=dict(map_cache_size=8, unit_cache_size=2, map_margin_mm=1.0, map_colormap="inferno", grid_colormap="viridis",
                     manual_scale_hz=[0.0, 10.0], perimeter_colours=dict(core="#ff0000", mid="#ffffff", foot="#00ffff"), window_size=[1200, 800]))
    path = root / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as fh:
        YAML().dump(config, fh)
    return path


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture()
def compare(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    u, v = np.meshgrid(np.arange(20.0), np.arange(20.0), indexing="ij")
    with open(shared / "session.pkl", "wb") as fh:
        pickle.dump(dict(uv_to_mm=1.0, grid_u=u, grid_v=v, cell_mm=(1.0, 1.0), extent_mm=(0.0, 19.0, 0.0, 19.0),
                         vertex=dict(heatmap_pre_threshold=np.ones(4), uv=np.array([[2.0, 2.0], [17.0, 2.0], [2.0, 17.0], [17.0, 17.0]]))), fh)
    _map_file(shared / "ref.pkl", 13, value=5.0)
    mask = np.zeros(SHAPE, bool)
    mask[8:12, 8:12] = True
    np.savez(shared / "masks.npz", **{f"N1__all__{L}": mask for L in ("core", "mid", "foot")})
    row = dict(neuron_id="N1")
    for name in ("core", "mid", "foot"):
        row |= {f"{name}_area_old_mm2": 16.0, f"{name}_area_new_mm2": 16.0, f"{name}_dice": 1.0}
    for name in ("ring_mid", "ring_foot"):
        row |= {f"{name}_area_old_mm2": 0.0, f"{name}_area_new_mm2": 0.0, f"{name}_dice": np.nan}
    pd.DataFrame([row]).to_csv(shared / "change.csv", index=False)
    # OLD lacks touch 20, so the runs must not hold different touches: it is added on the old side.
    old_boxes = {**OLD, "2:2": [20]}
    left, right = _run(tmp_path, "old", old_boxes, 0.0, shared), _run(tmp_path, "new", NEW, 3.0, shared)
    path = tmp_path / "compare.yaml"
    with open(path, "w", encoding="utf-8") as fh:
        YAML().dump(dict(left=dict(label="Old", axis_label="old depth", viewer_config=str(left)),
                         right=[dict(label="New", axis_label="new depth", viewer_config=str(right))],
                         note="A note.", changed_axis="depth", shared_axes=["velocity", "area"],
                         cell_values=["n_touches", "area_core_mm2"], difference_colormap="RdBu_r"), fh)
    return read_compare_config(path, tmp_path)


def _window(compare) -> GroupCompareViewer:
    return GroupCompareViewer(compare, GroupStore(compare.left.config), {compare.right[0].label: GroupStore(compare.right[0].config)})


def _group(name: str, members, labels) -> Group:
    return Group("N1", "tap", 0, np.array(members, dtype=np.int64), tuple(labels), name, name + "cm")


def test_link_takes_the_group_sharing_the_most_and_lists_the_rest():
    clicked = _group("c", [1, 2, 3, 4, 5, 6, 7, 8, 9], ["p:0:0"])
    others = [_group("a", [1, 2, 3, 4, 5, 6, 7, 20], ["p:0:0"]), _group("b", [8, 10], ["p:0:1"]), _group("c2", [9], ["p:0:2"]),
              _group("x", list(range(1, 10)), ["other:0:0"])]
    link = link_group(clicked, others, "p")
    assert link.partner.key == "a"
    assert link.shared == (1, 2, 3, 4, 5, 6, 7)
    # Both hold one clicked touch: the smaller group first.
    assert [(g.key, t) for g, t in link.rest] == [("c2", (9,)), ("b", (8,))]
    assert link.in_no_group == ()
    assert not link.same_touches
    lines = link_sentences(link, "New", {"a": "A", "b": "B", "c2": "C"})
    assert "shared 7 of 9 touches" in lines[0]
    assert "1 of them not in the clicked group" in lines[1] and "different groups" in lines[1]
    assert any("(1 touch)" in line and "9." in line for line in lines)


def test_link_says_when_the_touch_lists_are_equal():
    members = [1, 2, 3]
    link = link_group(_group("c", members, ["p:0:0"]), [_group("a", members, ["p:5:5"])], "p")
    assert link.same_touches
    assert "the same touch list" in link_sentences(link, "New", {"a": "A"})[1]


def test_link_ties_go_to_the_smallest_group_and_are_stated():
    link = link_group(_group("c", [1, 2], ["p:0:0"]), [_group("big", [1, 2, 3], ["p:0:0"]), _group("small", [1, 2], ["p:0:1"])], "p")
    assert link.partner.key == "small" and link.n_tied == 1
    assert any("1 other group shares as many" in s for s in link_sentences(link, "New", {"small": "S"}))


def test_link_with_no_shared_touch_has_no_partner():
    link = link_group(_group("c", [1, 2], ["p:0:0"]), [_group("a", [3], ["p:0:0"])], "p")
    assert link.partner is None and link.in_no_group == (1, 2)


def test_difference_map_only_where_both_have_data_and_only_on_one_grid():
    a = MapRecord(1, np.array([[3.0, 1.0]]), np.array([[True, True]]), "ok", "", None, None, None)
    b = MapRecord(1, np.array([[1.0, 1.0]]), np.array([[True, False]]), "ok", "", None, None, None)
    assert np.array_equal(difference_map(a, b), np.array([[2.0, np.nan]]), equal_nan=True)
    wrong = MapRecord(1, np.zeros((2, 2)), np.ones((2, 2), bool), "ok", "", None, None, None)
    with pytest.raises(ValueError, match="share a grid"):
        difference_map(a, wrong)


def test_config_rejects_an_unknown_key(tmp_path, compare):
    bad = tmp_path / "bad.yaml"
    bad.write_text("left: {}\nright: []\nsurprise: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_compare_config(bad, tmp_path)


def test_stores_with_other_shared_boxes_raise(compare, tmp_path):
    left = GroupStore(compare.left.config)
    right = GroupStore(compare.right[0].config)
    with pytest.raises(ValueError, match="both changed and shared"):
        check_stores_comparable(left, right, "depth", ("depth", "area"))
    with pytest.raises(ValueError, match="boxes differ"):
        check_stores_comparable(left, right, "velocity", ("depth",))


def test_click_links_the_other_pane_with_the_count_from_the_members(app, compare):
    w = _window(compare)
    w.cb_pair.setCurrentIndex(w.cb_pair.findData("velocityxdepth"))
    w.show()
    app.processEvents()
    pane = w.panes[0]
    x, y = pane.ax.transData.transform((0, 0))
    MouseEvent("button_press_event", pane.canvas, x, y, 1)._process()
    assert w.clicked_index == 0 and w.panes[0].cell == (0, 0)
    assert w.panes[1].cell == (0, 0) and w.panes[1].group.n_touches == len(NEW["0:0"])
    assert len(w.link.shared) == len(set(OLD["0:0"]) & set(NEW["0:0"])) == 7
    text = w.text.toPlainText()
    assert "shared 7 of 9 touches" in text and "different groups" in text
    assert "shared 7 of 9" in w.map_axes[1].get_title()
    w.close()


def test_both_panes_share_their_colour_scales_and_name_their_depth(app, compare):
    w = _window(compare)
    w.cb_pair.setCurrentIndex(w.cb_pair.findData("velocityxdepth"))
    assert w.select_cell(1, 0, 0)
    a, b = w.panes
    assert a.ax.images[0].norm is b.ax.images[0].norm
    assert a.ax.get_ylabel().startswith("old depth") and b.ax.get_ylabel().startswith("new depth")
    assert w.map_axes[0].images[0].get_clim() == w.map_axes[1].images[0].get_clim()
    assert "A note." in w.lb_note.text() and "velocity and area" in w.lb_same.text()
    # Left has 8 touches at this link, right 8: the difference is taken only over cells observed on both sides.
    expected = a.store.load_map(a.group).map.astype(float)[2:18, 2:18] - b.store.load_map(b.group).map.astype(float)[2:18, 2:18]
    assert np.array_equal(w.diff_values[2:18, 2:18], expected)
    assert np.isnan(w.diff_values[0, 0])
    w.close()


def test_empty_box_changes_nothing(app, compare):
    w = _window(compare)
    w.cb_pair.setCurrentIndex(w.cb_pair.findData("velocityxdepth"))
    assert w.select_cell(0, 2, 0) is False
    assert w.link is None and w.panes[0].group is None
    w.close()
