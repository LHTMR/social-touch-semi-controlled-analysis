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
