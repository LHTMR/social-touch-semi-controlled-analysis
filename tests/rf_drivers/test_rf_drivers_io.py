"""The ``analysis.rf_drivers.io`` loaders on synthetic files: they read what was
written, and they raise on every departure from the schema, the units or the counts.

The real-data counterparts are at the end and are skipped unless
``RF_DRIVERS_CONFIG`` is set.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.io.mesh import load_session_mesh
from analysis.rf_drivers.io.neuron_table import (
    NEURON_TABLE_COLUMNS, load_neuron_table, unit_name_and_participant,
)
from analysis.rf_drivers.io.response_fields import load_response_fields
from analysis.rf_drivers.io.touch_maps import load_single_touch_maps
from analysis.rf_drivers.io.touch_table import TOUCH_TABLE_COLUMNS, load_touch_table

KEYS = ["block_order_id", "trial_id", "single_touch_id"]
REAL_SESSIONS = load_config(DEFAULT_CONFIG_PATH).session_ids


# ----------------------------------------------------------------- call helpers
def mesh_kwargs(config, sid, n_raw):
    r = config.plausible_ranges
    return dict(session_id=sid, expected_n_raw_vertices=n_raw,
                clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
                mesh_extent_range_mm=r.mesh_extent_mm, mesh_edge_median_range_mm=r.mesh_edge_median_mm)


def maps_kwargs(config, sid):
    return dict(session_id=sid, iff_metric=config.iff_metric, expected_rf_estimator=config.expected_rf_estimator,
                expected_depth_weight_alpha=config.expected_depth_weight_alpha,
                expected_neuron_mode=config.expected_neuron_mode,
                expected_n_touches=config.expected_n_touches(sid), value_range=config.plausible_ranges.iff_hz)


def table_kwargs(config, sid):
    r = config.plausible_ranges
    return dict(session_id=sid, expected_n_touches=config.expected_n_touches(sid),
                contact_depth_range_mm=r.contact_depth_mm, contact_area_range_mm2=r.contact_area_mm2,
                hand_speed_range_mm_s=r.hand_speed_mm_s, iff_range_hz=r.iff_hz,
                touch_duration_range_s=r.touch_duration_s)


def load_maps(config, sid):
    return load_single_touch_maps(config.single_touch_maps_npz(sid), config.single_touch_summary_json(sid),
                                  **maps_kwargs(config, sid))


def load_mesh(config, sid):
    return load_session_mesh(config.slim_uv_npz(sid), config.raw_vertices_npy(sid),
                             **mesh_kwargs(config, sid, load_maps(config, sid).n_vertices))


def rewrite_npz(source: Path, target: Path, change) -> Path:
    """Copy *source* to *target* after ``change(arrays)`` edited the dict of its arrays."""
    with np.load(source, allow_pickle=True) as npz:
        arrays = {key: npz[key] for key in npz.keys()}
    change(arrays)
    np.savez(target, **arrays)
    return target


def as_object(value) -> np.ndarray:
    """A pickled-dict NPZ entry, as ``np.savez`` stores a dict."""
    wrapped = np.empty((), dtype=object)
    wrapped[()] = value
    return wrapped


# ----------------------------------------------------------------- mesh
def test_mesh_loads_and_links_clean_to_raw(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        mesh = load_mesh(config, spec.session_id)
        assert mesh.n_vertices == mesh.n_raw_vertices > 400 and mesh.mesh_method == "bpa"
        assert np.array_equal(mesh.raw_vertices[mesh.clean_to_raw], mesh.vertices)
        assert mesh.clean_to_raw_distance_mm.max() == 0.0
        assert not np.array_equal(mesh.clean_to_raw, np.arange(mesh.n_vertices))     # ids really differ
        assert mesh.uv.shape == (mesh.n_vertices, 2) and mesh.faces.dtype == np.int64
        # vertex areas sum to the surface area; on the plane that is the area of the disc
        assert mesh.vertex_area_mm2.sum() == pytest.approx(mesh.surface.face_area.sum())
        distance = mesh.geodesic_distance_to_boundary_mm()
        assert np.all(distance[mesh.boundary_vertex_mask] == 0) and distance.max() > 8.0
    plane = load_mesh(config, specs[0].session_id)
    assert plane.vertex_area_mm2.sum() == pytest.approx(np.pi * 24.0 ** 2, rel=0.1)
    centre = int(np.argmin(np.linalg.norm(plane.uv, axis=1)))
    assert plane.geodesic_distance_to_boundary_mm()[centre] == pytest.approx(24.0, rel=0.15)


def test_mesh_fail_fast(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    sid = specs[0].session_id
    slim, raw = config.slim_uv_npz(sid), config.raw_vertices_npy(sid)
    n_raw = len(np.load(raw))
    kw = mesh_kwargs(config, sid, n_raw)

    with pytest.raises(FileNotFoundError):
        load_session_mesh(tmp_path / "absent.npz", raw, **kw)
    with pytest.raises(ValueError, match="footprints were computed on"):
        load_session_mesh(slim, raw, **{**kw, "expected_n_raw_vertices": n_raw + 1})
    with pytest.raises(ValueError, match="largest mesh extent"):
        load_session_mesh(slim, raw, **{**kw, "mesh_extent_range_mm": (100.0, 400.0)})
    with pytest.raises(ValueError, match="median mesh edge length"):
        load_session_mesh(slim, raw, **{**kw, "mesh_edge_median_range_mm": (0.01, 0.1)})

    def drop(key):
        return lambda arrays: arrays.pop(key)

    with pytest.raises(ValueError, match=r"Missing \['uv'\]"):
        load_session_mesh(rewrite_npz(slim, tmp_path / "no_uv.npz", drop("uv")), raw, **kw)
    with pytest.raises(ValueError, match=r"unknown \['extra'\]"):
        load_session_mesh(
            rewrite_npz(slim, tmp_path / "extra.npz", lambda a: a.update(extra=np.zeros(1))), raw, **kw)
    with pytest.raises(ValueError, match="mesh_method"):
        load_session_mesh(
            rewrite_npz(slim, tmp_path / "method.npz", lambda a: a.update(mesh_method=np.array("poisson"))),
            raw, **kw)
    with pytest.raises(ValueError, match="sha256"):
        load_session_mesh(
            rewrite_npz(slim, tmp_path / "hash.npz", lambda a: a.update(ply_hash=np.array("abc"))), raw, **kw)
    with pytest.raises(ValueError, match="uv must be finite"):
        load_session_mesh(
            rewrite_npz(slim, tmp_path / "uv.npz", lambda a: a.update(uv=a["uv"][:-1])), raw, **kw)

    def two_sheets(arrays):
        n = len(arrays["V"])
        arrays["V"] = np.vstack([arrays["V"], arrays["V"] + [0.0, 0.0, 3.0]])
        arrays["F"] = np.vstack([arrays["F"], arrays["F"] + n]).astype(np.int32)
        arrays["uv"] = np.vstack([arrays["uv"], arrays["uv"]])

    with pytest.raises(ValueError, match="2 connected components"):
        load_session_mesh(rewrite_npz(slim, tmp_path / "two.npz", two_sheets), raw, **kw)

    def with_hole(arrays):
        centre = int(np.argmin(np.linalg.norm(arrays["uv"], axis=1)))
        arrays["F"] = arrays["F"][~np.any(arrays["F"] == centre, axis=1)]

    with pytest.raises(ValueError, match="belong to no face"):
        load_session_mesh(rewrite_npz(slim, tmp_path / "hole.npz", with_hole), raw, **kw)

    shifted = tmp_path / "shifted.npy"
    np.save(shifted, np.load(raw) + [0.0, 0.0, 20.0])
    with pytest.raises(ValueError, match="not the same surface"):
        load_session_mesh(slim, shifted, **kw)
    as_float32 = tmp_path / "float32.npy"
    np.save(as_float32, np.load(raw).astype(np.float32))
    with pytest.raises(ValueError, match="expected finite float64"):
        load_session_mesh(slim, as_float32, **kw)


# ----------------------------------------------------------------- per-touch footprints
def test_touch_maps_load(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        sid = spec.session_id
        maps = load_maps(config, sid)
        assert maps.n_touches == config.expected_n_touches(sid) == 19
        assert maps.rf_estimator == SINGLE_TOUCH_RF_ESTIMATOR and maps.depth_weight_alpha == 1.0
        assert maps.indptr[0] == 0 and maps.indptr[-1] == len(maps.values) == len(maps.vertex_ids)
        assert int((maps.footprint_sizes == 0).sum()) == 2                        # the two no-contact touches
        assert np.array_equal(np.bincount(maps.touch_index_of_entry, minlength=19), maps.footprint_sizes)
        assert maps.n_penetrating_frames.dtype == np.int64 and maps.n_penetrating_frames.min() >= 1
        assert np.all(maps.weight_sum <= maps.n_penetrating_frames + 1e-9)
        assert np.all(maps.n_eff <= maps.n_penetrating_frames + 1e-9)
        assert len(np.unique(maps.touch_keys, axis=0)) == 19
        first = maps.touch_slice(0)
        assert len(np.unique(maps.vertex_ids[first])) == first.stop - first.start > 0
        with pytest.raises(ValueError, match="outside"):
            maps.touch_slice(19)
        # the 'max' file has the same footprints and values that are never below the weighted mean
        largest = load_single_touch_maps(
            config.single_touch_maps_npz(sid).with_name("single_touch_rf_maps_max.npz"),
            config.single_touch_summary_json(sid), **{**maps_kwargs(config, sid), "iff_metric": "max"})
        assert np.array_equal(largest.vertex_ids, maps.vertex_ids)
        assert np.all(largest.values >= maps.values - 1e-9)


def test_touch_maps_fail_fast(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    sid = specs[0].session_id
    npz, summary = config.single_touch_maps_npz(sid), config.single_touch_summary_json(sid)
    kw = maps_kwargs(config, sid)

    with pytest.raises(FileNotFoundError):
        load_single_touch_maps(tmp_path / "absent.npz", summary, **kw)
    with pytest.raises(ValueError, match="iff_metric"):
        load_single_touch_maps(npz, summary, **{**kw, "iff_metric": "median"})
    with pytest.raises(ValueError, match="not this code base's estimator"):
        load_single_touch_maps(npz, summary, **{**kw, "expected_rf_estimator": "mean_over_weights"})
    with pytest.raises(ValueError, match="depth_weight_alpha"):
        load_single_touch_maps(npz, summary, **{**kw, "expected_depth_weight_alpha": 0.0})
    with pytest.raises(ValueError, match="neuron_mode"):
        load_single_touch_maps(npz, summary, **{**kw, "expected_neuron_mode": "spike"})
    with pytest.raises(ValueError, match="n_touches"):
        load_single_touch_maps(npz, summary, **{**kw, "expected_n_touches": 18})
    with pytest.raises(ValueError, match="outside"):
        load_single_touch_maps(npz, summary, **{**kw, "value_range": (0.0, 1.0)})

    def load_changed(name, change):
        return load_single_touch_maps(rewrite_npz(npz, tmp_path / f"{name}.npz", change), summary, **kw)

    def edit_first_pair(key, pair_change):
        def change(arrays):
            mapping = dict(arrays[key].item())
            pairs = list(mapping[0])
            pair_change(pairs)
            mapping[0] = pairs
            arrays[key] = as_object(mapping)
        return change

    with pytest.raises(ValueError, match="Missing"):
        load_changed("no_estimator", lambda a: a.pop("rf_estimator"))
    with pytest.raises(ValueError, match="unknown"):
        load_changed("extra", lambda a: a.update(rf_extra=np.zeros(1)))
    with pytest.raises(ValueError, match="was written by single-touch estimator"):
        load_changed("estimator", lambda a: a.update(rf_estimator=np.array("weight_sum_normalised_mean")))
    with pytest.raises(ValueError, match="vertex id outside"):
        load_changed("vertex", edit_first_pair("rf_data", lambda p: p.__setitem__(0, (10 ** 7, p[0][1]))))
    with pytest.raises(ValueError, match="listed twice"):
        load_changed("twice", edit_first_pair("rf_data", lambda p: p.__setitem__(1, p[0])))
    with pytest.raises(ValueError, match="non-finite"):
        load_changed("nan", edit_first_pair("rf_data", lambda p: p.__setitem__(0, (p[0][0], float("nan")))))
    with pytest.raises(ValueError, match="not vertex-aligned"):
        load_changed("aligned", edit_first_pair("rf_weight_sum", lambda p: p.pop()))
    with pytest.raises(ValueError, match="integers >= 1"):
        load_changed("npen", edit_first_pair("rf_n_penetrating_frames", lambda p: p.__setitem__(0, (p[0][0], 0))))
    with pytest.raises(ValueError, match="rf_weight_sum must lie"):
        load_changed("weight", edit_first_pair("rf_weight_sum", lambda p: p.__setitem__(0, (p[0][0], 1e6))))

    def drop_touch(arrays):
        mapping = dict(arrays["rf_data"].item())
        mapping.pop(3)
        arrays["rf_data"] = as_object(mapping)

    with pytest.raises(ValueError, match="rows are not exactly"):
        load_changed("rows", drop_touch)

    def collide(arrays):
        mapping = dict(arrays["touch_id_map"].item())
        (key_a, row_a), (key_b, _) = list(mapping.items())[:2]
        mapping[key_b] = row_a
        arrays["touch_id_map"] = as_object(mapping)

    with pytest.raises(ValueError, match="not a unique row"):
        load_changed("collide", collide)

    def summary_with(name, **changes):
        content = json.loads(summary.read_text(encoding="utf-8"))
        for key, value in changes.items():
            if value is None:
                content.pop(key)
            else:
                content[key] = value
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    with pytest.raises(ValueError, match="missing key"):
        load_single_touch_maps(npz, summary_with("no_n", n_vertices=None), **kw)
    with pytest.raises(ValueError, match="session_id"):
        load_single_touch_maps(npz, summary_with("sid", session_id="2030-01-01_ST00-00"), **kw)
    with pytest.raises(ValueError, match="rf_estimator"):
        load_single_touch_maps(npz, summary_with("est", rf_estimator="other"), **kw)
    with pytest.raises(ValueError, match="vertex id outside"):
        load_single_touch_maps(npz, summary_with("small", n_vertices=10), **kw)


# ----------------------------------------------------------------- stored RF maps
def test_response_fields_load(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        sid = spec.session_id
        stored = load_response_fields(config.response_fields_npz(sid), session_id=sid,
                                      expected_n_touches_all=19, value_range=config.plausible_ranges.iff_hz)
        assert stored.gestures == ("all", "stroke", "tap", "stroke_proximal", "stroke_distal")
        assert stored.n_touches == {"all": 19, "stroke": 13, "tap": 6, "stroke_proximal": 7, "stroke_distal": 6}
        defined = stored.has_estimate("all")
        assert 0 < defined.sum() < len(defined)
        assert np.array_equal(defined, stored.unique_count["all"] > 0)
        assert np.all(stored.has_estimate("stroke") <= defined)
        with pytest.raises(ValueError, match="no stored map"):
            stored.has_estimate("pinch")


def test_response_fields_fail_fast(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    sid = specs[0].session_id
    npz = config.response_fields_npz(sid)
    kw = dict(session_id=sid, expected_n_touches_all=19, value_range=config.plausible_ranges.iff_hz)

    def load_changed(name, change, **overrides):
        return load_response_fields(rewrite_npz(npz, tmp_path / f"{name}.npz", change), **{**kw, **overrides})

    with pytest.raises(FileNotFoundError):
        load_response_fields(tmp_path / "absent.npz", **kw)
    with pytest.raises(ValueError, match="expected 20"):
        load_response_fields(npz, **{**kw, "expected_n_touches_all": 20})
    with pytest.raises(ValueError, match="holds session"):
        load_response_fields(npz, **{**kw, "session_id": specs[1].session_id})
    with pytest.raises(ValueError, match="outside"):
        load_response_fields(npz, **{**kw, "value_range": (0.0, 1.0)})
    with pytest.raises(ValueError, match="Missing"):
        load_changed("no_count", lambda a: a.pop("unique_count_tap"))
    with pytest.raises(ValueError, match="unknown"):
        load_changed("extra", lambda a: a.update(heatmap_all=a["heatmap_pre_threshold_all"]))
    with pytest.raises(ValueError, match="missing key"):
        load_changed("no_mesh", lambda a: a.pop("forearm_V"))
    with pytest.raises(ValueError, match="canonical order"):
        load_changed("order", lambda a: a.update(
            gesture_types=np.array(["tap", "all", "stroke", "stroke_proximal", "stroke_distal"], dtype=object)))

    def value_without_touch(arrays):
        heatmap = arrays["heatmap_pre_threshold_all"].copy()
        heatmap[np.flatnonzero(np.isnan(heatmap))[0]] = 5.0
        arrays["heatmap_pre_threshold_all"] = heatmap

    with pytest.raises(ValueError, match="although no touch contacted them"):
        load_changed("ghost", value_without_touch)
    with pytest.raises(ValueError, match="more touches than 'all'"):
        load_changed("subset", lambda a: a.update(n_touches_tap=np.int64(25),
                                                  unique_count_tap=a["unique_count_tap"]))
    with pytest.raises(ValueError, match="must be float64"):
        load_changed("dtype", lambda a: a.update(
            heatmap_pre_threshold_all=a["heatmap_pre_threshold_all"].astype(np.float32)))
    with pytest.raises(ValueError, match="outside \\[0, n_touches"):
        load_changed("count", lambda a: a.update(unique_count_all=a["unique_count_all"] + 100))


# ----------------------------------------------------------------- per-touch table
def test_touch_table_load(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        sid = spec.session_id
        table = load_touch_table(config.series_csv(sid), **table_kwargs(config, sid))
        assert tuple(table.columns) == TOUCH_TABLE_COLUMNS and len(table) == 19
        assert not table.duplicated(KEYS).any()
        assert table.groupby(["block_order_id", "trial_id"]).ngroups == 4
        assert table["gesture"].value_counts().to_dict() == {"stroke": 13, "tap": 6}
        # instruction labels and speed are those of the trial
        slow = table[(table.block_order_id == 1) & (table.trial_id == 1)]
        assert len(slow) == 4 and set(slow.speed_instructed_cm_s) == {3.0}
        assert set(slow.contactor_instructed) == {"one finger tip"} and set(slow.force_instructed) == {"light"}
        assert np.allclose(slow.hand_speed_mm_s_mean, 40.0) and np.allclose(slow.hand_speed_mm_s_contact, 40.0)
        assert np.all(slow.n_contact_rows == 500) and np.allclose(slow.contact_duration_s, 0.5)
        assert np.all(slow.n_rows == 540) and np.allclose(slow.duration_s, 0.539)
        # the deepest vertex is the one nearest the contactor centre, at most about one pitch away
        assert np.all(slow.contact_depth_mm_contact > 4.4) and np.all(slow.contact_depth_mm_contact <= 5.0)
        # contactor radius 4 mm: at most pi * 16 = 50 mm^2 pressed in
        assert np.all(slow.contact_area_mm2_contact < 60.0) and np.all(slow.contact_area_mm2_contact > 25.0)
        # the tracker drops depth on about 5 % of the contact rows
        assert np.all(slow.n_depth_rows < slow.n_contact_rows) and np.all(slow.n_depth_rows > 440)
        # the two no-contact touches are flagged and carry no contact mean
        absent = table[~table.has_contact]
        assert len(absent) == 2 and not absent.has_depth.any() and np.all(absent.n_contact_rows == 0)
        assert absent[["hand_speed_mm_s_contact", "contact_depth_mm_contact",
                       "contact_area_mm2_contact"]].isna().all().all()
        assert table.loc[table.has_contact, "contact_depth_mm_contact"].notna().all()
        assert np.all(table.iff_max_hz >= table.iff_mean_hz) and table.spike_count.dtype == np.int64
        # same touches as the per-touch footprints, and the empty footprints are the no-contact touches
        maps = load_maps(config, sid)
        assert set(map(tuple, table[KEYS].to_numpy().tolist())) == set(map(tuple, maps.touch_keys.tolist()))
        empty = set(map(tuple, maps.touch_keys[maps.footprint_sizes == 0].tolist()))
        assert empty == set(map(tuple, absent[KEYS].to_numpy().tolist()))


def test_touch_table_fail_fast(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    sid = specs[0].session_id
    source = config.series_csv(sid)
    kw = table_kwargs(config, sid)
    series = pd.read_csv(source)

    def load_changed(name, change, **overrides):
        changed = series.copy()
        changed = change(changed)
        path = tmp_path / f"{name}.csv"
        changed.to_csv(path, index=False)
        return load_touch_table(path, **{**kw, **overrides})

    def set_cell(column, value, row=30):
        def change(frame):
            frame[column] = frame[column].astype(object) if isinstance(value, str) else frame[column]
            frame.loc[row, column] = value
            return frame
        return change

    with pytest.raises(FileNotFoundError):
        load_touch_table(tmp_path / "absent.csv", **kw)
    with pytest.raises(ValueError, match="expected 20"):
        load_touch_table(source, **{**kw, "expected_n_touches": 20})
    with pytest.raises(ValueError, match="contact_depth on contact rows"):
        load_touch_table(source, **{**kw, "contact_depth_range_mm": (0.0, 1.0)})
    with pytest.raises(ValueError, match="contact_area on contact rows"):
        load_touch_table(source, **{**kw, "contact_area_range_mm2": (0.0, 1.0)})
    with pytest.raises(ValueError, match="hand_velocity_amplitude"):
        load_touch_table(source, **{**kw, "hand_speed_range_mm_s": (0.0, 100.0)})
    with pytest.raises(ValueError, match="Nerve_freq"):
        load_touch_table(source, **{**kw, "iff_range_hz": (0.0, 10.0)})
    with pytest.raises(ValueError, match="touch duration"):
        load_touch_table(source, **{**kw, "touch_duration_range_s": (1.0, 2.0)})
    with pytest.raises(ValueError, match="missing column"):
        load_changed("no_column", lambda f: f.drop(columns=["gesture_type"]))
    with pytest.raises(ValueError, match="'trial_id' has 1 missing"):
        load_changed("nan_key", set_cell("trial_id", np.nan))
    with pytest.raises(ValueError, match="not integer-valued"):
        load_changed("float_key", lambda f: f.assign(trial_id=f.trial_id + 0.5))
    with pytest.raises(ValueError, match="type_metadata: unknown"):
        load_changed("gesture", lambda f: f.assign(type_metadata="pinch"))
    with pytest.raises(ValueError, match="speed_metadata: unknown"):
        load_changed("speed", lambda f: f.assign(speed_metadata=5.0))
    with pytest.raises(ValueError, match="contact_area_metadata: unknown"):
        load_changed("contactor", lambda f: f.assign(contact_area_metadata="palm"))
    with pytest.raises(ValueError, match="force_metadata: unknown"):
        load_changed("force", lambda f: f.assign(force_metadata="hard"))
    with pytest.raises(ValueError, match="contact_detected: unknown"):
        load_changed("contact", set_cell("contact_detected", 2))
    with pytest.raises(ValueError, match="'force_metadata' changes inside 1 touch"):
        load_changed("label", set_cell("force_metadata", "strong"))
    with pytest.raises(ValueError, match="contradicts type_metadata"):
        load_changed("contradiction", lambda f: f.assign(gesture_type="tap"))
    with pytest.raises(ValueError, match="not contiguous 1 kHz"):
        load_changed("gap", lambda f: f.drop(index=range(100, 110)).assign(
            time=lambda g: np.where(g.index < 100, g.time, g.time + 0.5)))
    with pytest.raises(ValueError, match="not missing on the same contact rows"):
        load_changed("area_only", lambda f: f.assign(
            contact_area=np.where(f.index == f.index[f.contact_depth.notna()][0], np.nan, f.contact_area)))


# ----------------------------------------------------------------- neuron metadata
def test_neuron_table_load(synthetic_dataset):
    config, specs = synthetic_dataset
    table = load_neuron_table(config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx,
                              config.session_ids)
    assert tuple(table.columns) == NEURON_TABLE_COLUMNS and len(table) == 3
    assert table["session_id"].tolist() == [s.session_id for s in specs]
    assert table["unit_name"].tolist() == ["ST91-01", "ST91-02", "ST92-01"]
    assert table["participant"].tolist() == ["ST91", "ST91", "ST92"]
    assert table["unit_type"].tolist() == ["SAI", "CT", "SAII"]
    assert table["site"].tolist() == ["thumb", "middle finger", "purlicue"]
    assert table["site_afferents_sheet"].tolist() == ["Digit I", "Digit III", "Hand"]
    assert set(table["nerve"]) == {"Radial"}
    # a subset of the sessions is a subset of the rows
    one = load_neuron_table(config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx,
                            config.session_ids[1:2])
    assert one["unit_type"].tolist() == ["CT"]
    assert unit_name_and_participant("2022-06-14_ST13-01") == ("ST13-01", "ST13")


def test_neuron_table_fail_fast(synthetic_dataset, tmp_path):
    config, _ = synthetic_dataset
    csv, summary, afferents = config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx
    sids = config.session_ids

    with pytest.raises(FileNotFoundError):
        load_neuron_table(tmp_path / "absent.csv", summary, afferents, sids)
    with pytest.raises(ValueError, match="does not follow"):
        load_neuron_table(csv, summary, afferents, ("ST91-01",))
    with pytest.raises(ValueError, match="non-empty and unique"):
        load_neuron_table(csv, summary, afferents, (sids[0], sids[0]))
    with pytest.raises(ValueError, match="is absent"):
        load_neuron_table(csv, summary, afferents, ("2030-01-03_ST93-01",))

    units = pd.read_csv(csv)
    disagreeing = tmp_path / "types.csv"
    units.assign(Unit_type=["SAI", "HFA", "SAII"]).to_csv(disagreeing, index=False)
    with pytest.raises(ValueError, match="disagree on its type"):
        load_neuron_table(disagreeing, summary, afferents, sids)
    renamed = tmp_path / "columns.csv"
    units.rename(columns={"Unit_type": "type"}).to_csv(renamed, index=False)
    with pytest.raises(ValueError, match="columns"):
        load_neuron_table(renamed, summary, afferents, sids)

    def summary_with(name, change):
        path = tmp_path / f"{name}.xlsx"
        shutil.copy(summary, path)
        workbook = load_workbook(path)
        change(workbook["Sheet1"])
        workbook.save(path)
        return path

    # row 2 is the first unit's 'emotion' row (with the site), row 3 its 'semi-controlled' row
    with pytest.raises(ValueError, match="contact position of ST91-01: expected exactly one value"):
        load_neuron_table(csv, summary_with("two_sites", lambda s: s.cell(3, 6, "wrist")), afferents, sids)
    with pytest.raises(ValueError, match="type of ST91-01: expected exactly one value"):
        load_neuron_table(csv, summary_with("two_types", lambda s: s.cell(3, 1, "HFA")), afferents, sids)
    with pytest.raises(ValueError, match="without a header"):
        load_neuron_table(csv, summary_with("header", lambda s: s.cell(1, 1, "type")), afferents, sids)
    with pytest.raises(ValueError, match="no column 'contact position'"):
        load_neuron_table(csv, summary_with("no_site", lambda s: s.cell(1, 6, "position")), afferents, sids)

    unknown_type = tmp_path / "muscle.csv"
    units.assign(Unit_type=["Muscle", "CT", "SAII"]).to_csv(unknown_type, index=False)
    with pytest.raises(ValueError, match="disagree on its type"):
        load_neuron_table(unknown_type, summary, afferents, sids)


# ----------------------------------------------------------------- real data (opt-in)
@pytest.mark.rf_drivers_real_data
@pytest.mark.parametrize("session_id", REAL_SESSIONS)
def test_real_touch_table_matches_the_footprints(real_data_config, session_id):
    """Every touch of the table is in the per-touch file and the reverse; the touches
    with an empty footprint are exactly the touches without a contact row."""
    config = real_data_config
    table = load_touch_table(config.series_csv(session_id), **table_kwargs(config, session_id))
    maps = load_maps(config, session_id)
    assert set(map(tuple, table[KEYS].to_numpy().tolist())) == set(map(tuple, maps.touch_keys.tolist()))
    empty = set(map(tuple, maps.touch_keys[maps.footprint_sizes == 0].tolist()))
    assert empty == set(map(tuple, table.loc[~table.has_contact, KEYS].to_numpy().tolist()))


@pytest.mark.rf_drivers_real_data
def test_real_neuron_table(real_data_config):
    config = real_data_config
    table = load_neuron_table(config.unit_type_csv, config.neuron_summary_xlsx, config.afferents_xlsx,
                              config.session_ids)
    assert len(table) == len(config.session_ids)
    assert table["unit_type"].value_counts().to_dict() == {"SAII": 3, "SAI": 2, "CT": 2, "HFA": 2, "Field": 2}
    assert table["site"].value_counts().to_dict() == {
        "thumb": 5, "purlicue": 2, "back of the hand": 2, "middle finger": 1, "index finger": 1}
    assert table["participant"].nunique() == 4 and set(table["nerve"]) == {"Radial"}
