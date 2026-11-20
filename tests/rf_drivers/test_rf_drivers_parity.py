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


def test_mean_over_touches_equals_the_pipeline_heatmap(synthetic_dataset):
    """``mean_over_touches`` re-implements ``compute_rf_heatmap`` (not importable from the
    package without the boundary code); the two must give the same map, vertex for vertex."""
    from analysis.receptive_field_mapping.data.rf_population_heatmap import compute_rf_heatmap

    config, specs = synthetic_dataset
    maps, _, _ = load_session(config, specs[1].session_id)
    per_touch_vertices = [maps.vertex_ids[maps.touch_slice(i)] for i in range(maps.n_touches)]
    per_touch_values = [maps.values[maps.touch_slice(i)] for i in range(maps.n_touches)]
    for touch_indices in (np.arange(maps.n_touches), np.arange(0, maps.n_touches, 3)):
        ours = mean_over_touches(maps, touch_indices)
        theirs = compute_rf_heatmap(list(touch_indices), per_touch_vertices, per_touch_values, maps.n_vertices)
        assert np.array_equal(np.isnan(theirs), ~ours.defined)
        assert np.allclose(theirs[ours.defined], ours.values[ours.defined], rtol=0, atol=1e-12)


# ----------------------------------------------------------------- the gate on synthetic sessions
def test_gate_passes_on_every_synthetic_session(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        result = run_parity_gate(config, spec.session_id)
        assert result.passed
        assert result.max_abs_difference_hz <= 1e-12
        assert result.n_defined_only_stored == 0 and result.n_defined_only_rebuilt == 0
        assert result.n_defined_both == result.n_defined_stored == result.n_defined_rebuilt > 100
        assert result.n_touches == 19 and result.max_clean_to_raw_distance_mm == 0.0
        require_all_map_parity(result)
    with pytest.raises(ValueError, match="session_touch_counts"):
        run_parity_gate(config, "2030-01-03_ST93-01")


def test_rebuilt_map_reaches_the_clean_mesh_through_the_raw_ids(synthetic_dataset):
    """The raw scan lists the vertices in another order than the mesh: reading a raw id as a
    mesh id must not pass the gate."""
    config, specs = synthetic_dataset
    maps, mesh, stored = load_session(config, specs[0].session_id)
    raw_map = mean_over_touches(maps, np.arange(maps.n_touches))
    on_mesh = to_clean_mesh(raw_map, mesh)
    assert np.array_equal(on_mesh.defined, stored.has_estimate("all"))
    assert not np.array_equal(raw_map.defined, stored.has_estimate("all"))
    with pytest.raises(ValueError, match="raw scan has"):
        to_clean_mesh(dataclasses.replace(raw_map, values=raw_map.values[:-1]), mesh)


def test_gate_reports_a_value_discrepancy(synthetic_dataset):
    config, specs = synthetic_dataset
    maps, mesh, stored = load_session(config, specs[0].session_id)
    vertex = int(np.flatnonzero(stored.has_estimate("all"))[5])
    heatmap = stored.heatmap_pre_threshold["all"].copy()
    heatmap[vertex] += 1e-6
    off = dataclasses.replace(stored, heatmap_pre_threshold={**stored.heatmap_pre_threshold, "all": heatmap})
    result = compare_all_map(maps, mesh, off, **TOLERANCES)
    assert not result.passed
    assert result.max_abs_difference_hz == pytest.approx(1e-6, rel=1e-3)
    assert result.vertex_of_max_difference == vertex and result.definition_mismatch_fraction == 0.0
    with pytest.raises(ValueError, match=f"at cleaned-mesh vertex {vertex} "):
        require_all_map_parity(result)


def test_gate_reports_a_definition_discrepancy(synthetic_dataset):
    config, specs = synthetic_dataset
    maps, mesh, stored = load_session(config, specs[0].session_id)
    defined = np.flatnonzero(stored.has_estimate("all"))
    n_removed = int(np.ceil(0.01 * mesh.n_vertices))                     # 1 % of the mesh, tolerance 0.5 %
    heatmap = stored.heatmap_pre_threshold["all"].copy()
    heatmap[defined[:n_removed]] = np.nan
    off = dataclasses.replace(stored, heatmap_pre_threshold={**stored.heatmap_pre_threshold, "all": heatmap})
    result = compare_all_map(maps, mesh, off, **TOLERANCES)
    assert not result.passed and result.max_abs_difference_hz == 0.0
    assert result.n_defined_only_rebuilt == n_removed and result.n_defined_only_stored == 0
    # Relative to the vertices that hold a map (review M1): the same count weighs more than against the whole scan.
    assert result.definition_mismatch_fraction == pytest.approx(n_removed / len(defined))
    assert result.definition_mismatch_fraction > n_removed / mesh.n_vertices
    with pytest.raises(ValueError, match=f"in the rebuilt map only at {n_removed}"):
        require_all_map_parity(result)
    # a mismatch inside the tolerance passes, and is still reported
    heatmap = stored.heatmap_pre_threshold["all"].copy()
    heatmap[defined[0]] = np.nan
    near = dataclasses.replace(stored, heatmap_pre_threshold={**stored.heatmap_pre_threshold, "all": heatmap})
    result = compare_all_map(maps, mesh, near, **TOLERANCES)
    assert result.passed and result.n_defined_only_rebuilt == 1


def test_gate_refuses_inputs_that_do_not_belong_together(synthetic_dataset):
    config, specs = synthetic_dataset
    maps, mesh, stored = load_session(config, specs[0].session_id)
    other_maps, _, _ = load_session(config, specs[1].session_id)
    with pytest.raises(ValueError, match="different sessions"):
        compare_all_map(other_maps, mesh, stored, **TOLERANCES)
    with pytest.raises(ValueError, match="built from the 'mean' per-touch file"):
        compare_all_map(dataclasses.replace(maps, iff_metric="max"), mesh, stored, **TOLERANCES)
    moved = dataclasses.replace(mesh, surface=Surface(mesh.vertices + [0.0, 0.0, 1.0], mesh.faces))
    with pytest.raises(ValueError, match="not on the mesh"):
        compare_all_map(maps, moved, stored, **TOLERANCES)
    with pytest.raises(ValueError, match="the per-touch file holds"):
        compare_all_map(maps, mesh, dataclasses.replace(stored, n_touches={**stored.n_touches, "all": 18}),
                        **TOLERANCES)
    with pytest.raises(ValueError, match="footprints index"):
        compare_all_map(dataclasses.replace(maps, n_vertices=maps.n_vertices + 1), mesh, stored, **TOLERANCES)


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
