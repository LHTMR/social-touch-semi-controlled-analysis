"""Single-touch inputs from the repo's own DAG outputs (plan phase 6a): fail-fast behaviour and parity with the frozen sandbox caches of 2026-11-19.

The parity tests (marker equivalence) read the real data root and the sandbox caches; they assert exact equality of R, M, C and the geometry and a float32
tolerance for the basic maps. They run for the neurons named in GROUPS5_PARITY_NEURONS (default ST14-04, ST18-01).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import legacy_coverage as LC
from analysis.receptive_field_mapping.groups import map_config as MC
from analysis.receptive_field_mapping.groups import single_touch_inputs as SI

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "groups_maps.yaml"


def _inputs(tmp_path) -> SI.SingleTouchInputs:
    return SI.SingleTouchInputs(tmp_path, "store", "pop", "_pop.npz", "geo", "radial", 5.0)


def test_unknown_neuron_raises(tmp_path):
    (tmp_path / "store" / "2022-01-01_ST01-01").mkdir(parents=True)
    inp = _inputs(tmp_path)
    assert inp.session_of("ST01-01") == "2022-01-01_ST01-01"
    with pytest.raises(FileNotFoundError, match="0 session folders"):
        inp.session_of("ST99-99")


def test_two_session_folders_for_one_neuron_raise(tmp_path):
    for d in ("2022-01-01_ST01-01", "2022-02-02_ST01-01"):
        (tmp_path / "store" / d).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="2 session folders"):
        _inputs(tmp_path).session_of("ST01-01")


def test_missing_population_cache_raises(tmp_path):
    (tmp_path / "store" / "2022-01-01_ST01-01").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        SI.load_touch_data(_inputs(tmp_path), "ST01-01")


def test_unknown_contact_type_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown contact"):
        SI.load_session(_inputs(tmp_path), "ST01-01", "pinch")


def test_basic_map_needs_four_vertices():
    from scipy import sparse
    td = {"session_id": "S", "n_touches": 2, "R_basic": sparse.csr_matrix(np.array([[1.0, 2.0, 0, 0, 0], [0, 0, 0, 0, 0]]))}
    with pytest.raises(ValueError, match="needs 4"):
        SI.single_touch_basic_map({}, td, 0)
    with pytest.raises(ValueError, match="outside"):
        SI.single_touch_basic_map({}, td, 5)


def _neurons() -> list[str]:
    return os.environ.get("GROUPS5_PARITY_NEURONS", "ST14-04,ST18-01").split(",")


@pytest.mark.equivalence
@pytest.mark.parametrize("neuron", _neurons())
def test_inputs_equal_the_sandbox_caches(neuron):
    inp = MC.load_config(CONFIG_PATH).inputs
    mine, old = SI.load_touch_data(inp, neuron), LC.legacy_load_touch_data(None, neuron)
    assert mine["n_touches"] == old["n_touches"] and np.array_equal(mine["gtypes"], old["gtypes"])
    for k in ("R", "M", "C"):
        assert (mine[k] != old[k]).nnz == 0, f"{neuron}: {k} differs from the sandbox cache"
    for contact in SI.CONTACTS:
        a, b = SI.load_session(inp, neuron, contact), LC.legacy_load_session(None, neuron, contact)
        for k in ("grid_u", "grid_v"):
            assert np.array_equal(a[k], b[k])
        for k in ("uv", "faces", "V"):
            assert np.array_equal(a["vertex"][k], b["vertex"][k])
        assert a["cell_mm"] == tuple(b["cell_mm"])


@pytest.mark.equivalence
@pytest.mark.parametrize("neuron", _neurons())
def test_basic_maps_equal_the_sandbox_caches(neuron):
    inp = MC.load_config(CONFIG_PATH).inputs
    td = SI.load_touch_data(inp, neuron)
    session = SI.load_session(inp, neuron, "tap")
    taps = np.flatnonzero(td["gtypes"] == "tap")
    checked = 0
    for t in taps[:: max(1, len(taps) // 3)][:3]:
        try:
            old = LC.legacy_basic_map(session, td, int(t))
        except ValueError:
            continue                    # not in the sandbox cache (an invalid single touch)
        new = SI.single_touch_basic_map(session, td, int(t))
        assert np.array_equal(np.isnan(new), np.isnan(old))
        f = np.isfinite(old)
        assert np.allclose(new[f].astype(np.float32), old[f], rtol=1e-6, atol=0)
        checked += 1
    assert checked >= 1


# ---------------------------------------------------------------- largest raw IFF per single touch (plan phase 6b)
def _fake_store(monkeypatch, per_touch):
    from analysis.receptive_field_mapping.data.single_touch_rf_store import TouchRF
    monkeypatch.setattr(SI, "load_touch_rfs", lambda folder, stat, weighting, uids: {u: TouchRF(np.array(v[0]), np.array(v[1], float), np.ones(len(v[0]), int)) for u, v in zip(uids, per_touch)})


def test_raw_max_is_the_largest_value_over_vertices_that_reach_the_map(monkeypatch):
    # raw vertices 0..5; the SLIM map reaches raw vertices {0, 1, 2} (nn); single touch 0 has its largest value (50) on vertex 4, which does not reach the map
    _fake_store(monkeypatch, [([0, 2, 4], [10.0, 30.0, 50.0]), ([4, 5], [9.0, 9.0])])
    nn = np.array([0, 1, 2, 2])
    sets = [np.array([0, 2, 4]), np.array([4, 5])]
    means = [np.array([5.0, 20.0, 40.0]), np.array([1.0, 1.0])]
    out = SI._raw_max(Path("x"), [(0, 0, 0), (0, 0, 1)], nn, 6, sets, means, "N")
    assert out[0] == 30.0 and np.isnan(out[1])          # a single touch with no vertex on the map has no value (the outcome stage raises on it)


def test_raw_max_raises_when_max_is_below_mean_or_vertices_differ(monkeypatch):
    nn = np.array([0, 1, 2])
    _fake_store(monkeypatch, [([0, 1], [1.0, 2.0])])
    with pytest.raises(ValueError, match="below the mean"):
        SI._raw_max(Path("x"), [(0, 0, 0)], nn, 3, [np.array([0, 1])], [np.array([5.0, 5.0])], "N")
    with pytest.raises(ValueError, match="different vertices"):
        SI._raw_max(Path("x"), [(0, 0, 0)], nn, 3, [np.array([0, 2])], [np.array([0.0, 0.0])], "N")
    _fake_store(monkeypatch, [([0, 1], [1.0, np.nan])])
    with pytest.raises(ValueError, match="non-finite"):
        SI._raw_max(Path("x"), [(0, 0, 0)], nn, 3, [np.array([0, 1])], [np.array([0.0, 0.0])], "N")


@pytest.mark.equivalence
@pytest.mark.parametrize("neuron", _neurons())
def test_raw_max_equals_the_frozen_column_and_the_reprocess_file(neuron):
    """Old-scan neurons: the own__max_iff_raw_hz column of the frozen 7145 table (bit-identical). ST18-01: the max_iff_all column of the reprocess file."""
    import pandas as pd
    inp = MC.load_config(CONFIG_PATH).inputs
    mine = SI.load_raw_max(inp, neuron)
    if neuron == LC.LEGACY_REPROCESSED_NEURON:
        z = np.load(LC.LEGACY_REPROCESSED_MAP_CACHE / f"vert_{neuron}.npz", allow_pickle=True)
        pert = pd.DataFrame(z["pert"], columns=[str(c) for c in z["pert_cols"]]).set_index("touch")
        idx, want = pert.index.astype(int).to_numpy(), pert["max_iff_all"].to_numpy(float)
    else:
        ref = os.environ.get("GROUPS5_REFERENCE_DIR")
        if not ref:
            pytest.fail("GROUPS5_REFERENCE_DIR is not set")
        t = pd.read_csv(Path(ref).parent / "inputs" / "touch_table_depth_along_normal_7145.csv")
        t = t[t.neuron_id == neuron]
        idx, want = t.touch.to_numpy(int), t.own__max_iff_raw_hz.to_numpy(float)
    got = mine[idx]
    assert np.isfinite(got).all() and len(idx) > 50
    assert np.allclose(got, want, rtol=1e-6, atol=0.0)      # the frozen CSV holds 8 significant digits
