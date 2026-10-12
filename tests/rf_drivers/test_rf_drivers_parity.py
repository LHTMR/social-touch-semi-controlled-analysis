"""Parity gate: the stored 'all' RF map against the one rebuilt from the per-touch footprints.

Synthetic tests always run. The real-data gate (one test per session) is skipped
unless ``RF_DRIVERS_CONFIG`` names a config file; it reads the experimental data
and writes nothing.
"""
import dataclasses

import numpy as np
import pytest

from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.curvature import Surface
from analysis.rf_drivers.io.mesh import load_session_mesh
from analysis.rf_drivers.io.response_fields import load_response_fields
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps, load_single_touch_maps
from analysis.rf_drivers.parity import (
    compare_all_map, mean_over_touches, require_all_map_parity, run_parity_gate, to_clean_mesh,
)

SHIPPED = load_config(DEFAULT_CONFIG_PATH)


def tiny_maps() -> SingleTouchMaps:
    """Three touches on a six-vertex scan; touch 1 is empty.

    touch 0: vertex 1 -> 10 Hz, vertex 2 -> 20 Hz
    touch 2: vertex 2 -> 40 Hz, vertex 5 -> 0 Hz
    """
    values = np.array([10.0, 20.0, 40.0, 0.0])
    return SingleTouchMaps(
        session_id="2030-01-01_ST91-01", iff_metric="mean", neuron_mode="iff",
        rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR, depth_weight_alpha=1.0, n_vertices=6,
        touch_keys=np.array([[1, 1, 1], [1, 1, 2], [1, 2, 1]]), indptr=np.array([0, 2, 2, 4]),
        vertex_ids=np.array([1, 2, 2, 5]), values=values, n_penetrating_frames=np.array([3, 4, 5, 6]),
        weight_sum=np.array([1.0, 2.0, 3.0, 4.0]), n_eff=np.array([1.0, 2.0, 3.0, 4.0]),
        no_estimate_vertex_touches=0,
    )


def load_session(config, sid):
    r = config.plausible_ranges
    maps = load_single_touch_maps(
        config.single_touch_maps_npz(sid), config.single_touch_summary_json(sid), session_id=sid,
        iff_metric=config.iff_metric, expected_rf_estimator=config.expected_rf_estimator,
        expected_depth_weight_alpha=config.expected_depth_weight_alpha,
        expected_neuron_mode=config.expected_neuron_mode, expected_n_touches=config.expected_n_touches(sid),
        value_range=r.iff_hz)
    mesh = load_session_mesh(
        config.slim_uv_npz(sid), config.raw_vertices_npy(sid), session_id=sid,
        expected_n_raw_vertices=maps.n_vertices, clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
        mesh_extent_range_mm=r.mesh_extent_mm, mesh_edge_median_range_mm=r.mesh_edge_median_mm)
    stored = load_response_fields(config.response_fields_npz(sid), session_id=sid,
                                  expected_n_touches_all=config.expected_n_touches(sid), value_range=r.iff_hz)
    return maps, mesh, stored


TOLERANCES = dict(max_abs_difference_hz=SHIPPED.parity_max_abs_difference_hz,
                  max_definition_mismatch_fraction=SHIPPED.parity_max_definition_mismatch_fraction)


# ----------------------------------------------------------------- mean over touches
def test_mean_over_touches_known_answer():
    """Vertex 2 is in two touches: (20 + 40) / 2 = 30 Hz. The empty touch changes nothing:
    the divisor is the exposure of the vertex, not the number of touches."""
    result = mean_over_touches(tiny_maps(), np.arange(3))
    assert result.exposure.tolist() == [0, 1, 2, 0, 0, 1]
    assert result.defined.tolist() == [False, True, True, False, False, True]
    assert result.values[[1, 2, 5]].tolist() == [10.0, 30.0, 0.0]         # 0 Hz is a value, not "undefined"
    assert np.isnan(result.values[[0, 3, 4]]).all()


def test_mean_over_touches_on_a_subset():
    maps = tiny_maps()
    only_last = mean_over_touches(maps, np.array([2]))
    assert only_last.exposure.tolist() == [0, 0, 1, 0, 0, 1] and only_last.values[2] == 40.0
    first_two = mean_over_touches(maps, np.array([1, 0]))
    assert first_two.exposure.tolist() == [0, 1, 1, 0, 0, 0] and first_two.values[2] == 20.0
    only_empty = mean_over_touches(maps, np.array([1]))
    assert not only_empty.defined.any() and np.isnan(only_empty.values).all()


def test_mean_over_touches_fail_fast():
    maps = tiny_maps()
    for bad, match in ((np.array([], dtype=int), "non-empty"), (np.array([0, 3]), "outside"),
                       (np.array([-1]), "outside"), (np.array([0, 0]), "twice"),
                       (np.array([0.0, 1.0]), "integer"), (np.array([[0, 1]]), "1-D")):
        with pytest.raises(ValueError, match=match):
            mean_over_touches(maps, bad)


# ----------------------------------------------------------------- real data (opt-in)
@pytest.mark.rf_drivers_real_data
@pytest.mark.parametrize("session_id", SHIPPED.session_ids)
def test_real_all_map_parity(real_data_config, session_id):
    """Gate G1: the stored 'all' map of the session is the mean over its touches of the
    stored per-touch values, at every vertex, within the configured tolerance."""
    result = run_parity_gate(real_data_config, session_id)
    print(f"\n{session_id}: max |diff| {result.max_abs_difference_hz:.3e} Hz over {result.n_defined_both} "
          f"vertices; defined only in stored {result.n_defined_only_stored}, only in rebuilt "
          f"{result.n_defined_only_rebuilt} of {result.n_vertices}")
    require_all_map_parity(result)
