"""Vertex-context wiring: builder, extraction layer, pipeline + DAG option guards.

The builder turns the stage's loaded inputs (population contacts + per-touch RF
maps from ``single_touch_rf_maps_<metric>.npz``) into per-gesture
``GestureVertexContext``s and checks that the per-touch data reproduces the
param-free fields; these tests drive it with a synthetic session whose raw mesh
IS the SLIM mesh (identity nearest-neighbour map).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.vertex_context import (
    TouchResponseMatrices,
    aggregate_touch_fields,
)
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    BoundaryInputs,
    BoundaryParams,
    PreparedBoundaryData,
)
from analysis.receptive_field_mapping.data.rf_boundary_vertex_context import (
    build_vertex_contexts,
    gesture_touch_indices,
)
from analysis.receptive_field_mapping.metrics.rf_boundary_extraction import (
    extract_session_boundaries,
)
from nested_levels_fixtures import synthetic_session

REPO_ROOT = Path(__file__).resolve().parents[1]
_SESSION = "S_VC"


def _synthetic_stage(seed: int = 0):
    """(inputs, prepared, ctx_all, labels) for a synthetic one-hill session."""
    gu, gv, gz, ctx, _ = synthetic_session(
        [dict(w=10.0, p=4.0, A=40.0, center=(60.0, 60.0))], seed=seed
    )
    t = ctx.touches
    T = t.n_touches_total
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.array(["tap", "stroke_proximal", "stroke_distal"]), size=T)
    R = t.response.tocsr()
    rf_idx = [R.indices[R.indptr[i]:R.indptr[i + 1]].astype(np.int64) for i in range(T)]
    rf_val = [R.data[R.indptr[i]:R.indptr[i + 1]].astype(np.float64) for i in range(T)]
    C = t.contact.tocoo()
    pop = SimpleNamespace(
        touch_triple_keys=np.c_[np.ones(T, int), np.arange(T), np.ones(T, int)],
        forearm_vertices=ctx.slim_V.copy(),
        cp_touch_idx=C.row.astype(np.int64),
        cp_vertex_idx=C.col.astype(np.int64),
        gesture_types=labels.astype(object),
    )
    rf = SimpleNamespace(rf_vertex_indices=rf_idx, rf_values=rf_val)
    inputs = BoundaryInputs(
        session_id=_SESSION, session_output_dir=Path("."), sentinel=Path("x.json"),
        pop_data=pop, rf_data=rf, forearm_uv=ctx.forearm_uv, slim_V=ctx.slim_V,
        slim_faces=ctx.slim_faces, raw_vertex_colors=None, forearm_ply_path=Path("f.ply"),
        input_paths=[],
    )
    results, raw, cnt, grids = {}, {}, {}, {}
    for g in ("all", "tap", "stroke"):
        w = np.zeros(T)
        w[gesture_touch_indices(labels, g)] = 1.0
        pre, c = aggregate_touch_fields(TouchResponseMatrices(t.response, t.response_mask, t.contact, w), w)
        n = int(w.sum())
        results[g] = (pre, n, max(1, round(0.25 * n)))
        raw[g], cnt[g] = pre, c
        grids[g] = (gu, gv, gz)  # the grid itself is not re-checked by the builder
    prepared = PreparedBoundaryData(
        session_id=_SESSION, output_dir=Path("."), sentinel=Path("x.json"),
        forearm_uv=ctx.forearm_uv, slim_faces=ctx.slim_faces, slim_V=ctx.slim_V,
        results=results, per_gesture_grids=grids, per_gesture_slim_raw=raw,
        per_gesture_slim_unique_count=cnt, session_vmax=1.0, session_vmin=0.1,
        min_overlap_pct=25.0, alignment_center=np.zeros(2), alignment_rotation_matrix=np.eye(2),
        alignment_angle_deg=0.0, flip_u=False, slim_vertex_colors=None,
    )
    return inputs, prepared, ctx, labels


def test_gesture_touch_indices():
    labels = np.array(["tap", "stroke_proximal", "stroke_distal", "tap", "stroke_unknown"])
    assert list(gesture_touch_indices(labels, "all")) == [0, 1, 2, 3, 4]
    assert list(gesture_touch_indices(labels, "tap")) == [0, 3]
    assert sorted(gesture_touch_indices(labels, "stroke")) == [1, 2]


def test_builder_reproduces_the_fields_and_exposure_map():
    inputs, prepared, ctx, labels = _synthetic_stage()
    contexts = build_vertex_contexts(inputs, prepared)
    assert list(contexts) == ["all", "tap", "stroke"]
    c = contexts["all"]
    np.testing.assert_allclose(c.count_map, ctx.count_map, atol=1e-9)  # vertices = grid points
    assert c.uv_to_mm == pytest.approx(1.0)
    assert c.cell_mm == pytest.approx(ctx.cell_mm)
    assert c.n_touches == ctx.n_touches
    for g, sub in contexts.items():
        w = sub.touches.touch_weights
        assert int(w.sum()) == prepared.results[g][1]
        pre, cnt = aggregate_touch_fields(sub.touches, w)
        np.testing.assert_array_equal(cnt, prepared.per_gesture_slim_unique_count[g])


def test_builder_raises_when_labels_disagree_with_the_fields():
    inputs, prepared, _, labels = _synthetic_stage()
    relabelled = labels.copy()
    i = int(np.flatnonzero(labels == "tap")[0])
    relabelled[i] = "stroke_distal"  # a touch moved between gestures upstream
    inputs.pop_data.gesture_types = relabelled.astype(object)
    with pytest.raises(ValueError, match="use_manual_stroke_axis"):
        build_vertex_contexts(inputs, prepared)


def test_builder_raises_when_the_field_differs():
    inputs, prepared, _, _ = _synthetic_stage()
    raw = dict(prepared.per_gesture_slim_raw)
    bad = raw["tap"].copy()
    bad[np.flatnonzero(np.isfinite(bad))[0]] += 1.0
    raw["tap"] = bad
    prepared.per_gesture_slim_raw = raw
    with pytest.raises(ValueError, match="pre-threshold"):
        build_vertex_contexts(inputs, prepared)


def test_builder_raises_on_touch_count_mismatch():
    inputs, prepared, _, _ = _synthetic_stage()
    inputs.rf_data.rf_values = inputs.rf_data.rf_values[:-1]
    with pytest.raises(ValueError, match="touches"):
        build_vertex_contexts(inputs, prepared)


# --------------------------------------------------------------------------- extraction
def _params(method: str) -> BoundaryParams:
    return BoundaryParams(neuron_mode="iff", boundary_method=method)


def test_extraction_passes_contexts_to_vertex_methods():
    inputs, prepared, _, _ = _synthetic_stage()
    contexts = build_vertex_contexts(inputs, prepared)
    res = extract_session_boundaries(prepared, _params("nested_levels"), method_params={},
                                     vertex_contexts=contexts)
    contours = res.boundaries["nested_levels"]
    assert set(contours) == {"all", "tap", "stroke"}
    assert contours["all"] is not None and list(contours["all"].levels) == ["core", "mid", "foot"]


def test_extraction_requires_contexts_for_vertex_methods():
    inputs, prepared, _, _ = _synthetic_stage()
    with pytest.raises(ValueError, match="requires per-gesture vertex contexts"):
        extract_session_boundaries(prepared, _params("nested_levels"), method_params={})
    contexts = build_vertex_contexts(inputs, prepared)
    del contexts["tap"]
    with pytest.raises(ValueError, match="no vertex context"):
        extract_session_boundaries(prepared, _params("nested_levels"), method_params={},
                                   vertex_contexts=contexts)


def test_extraction_rejects_contexts_for_grid_methods():
    inputs, prepared, _, _ = _synthetic_stage()
    contexts = build_vertex_contexts(inputs, prepared)
    with pytest.raises(ValueError, match="takes no vertex context"):
        extract_session_boundaries(prepared, _params("inflection"), method_params={},
                                   vertex_contexts=contexts)


def test_extraction_passes_uv_to_mm_to_scale_methods(monkeypatch):
    """area_curve (requires_uv_to_mm) receives the prepared mesh's UV -> mm scale."""
    from analysis.receptive_field_mapping.boundary.registry import get_method

    _, prepared, ctx, _ = _synthetic_stage()
    method = get_method("area_curve")
    seen = []
    original = type(method).compute

    def spy(self, grid_u, grid_v, grid_z, **params):
        seen.append(params["uv_to_mm"])
        return original(self, grid_u, grid_v, grid_z, **params)

    monkeypatch.setattr(type(method), "compute", spy)
    res = extract_session_boundaries(prepared, _params("area_curve"), method_params={})
    assert seen == pytest.approx([ctx.uv_to_mm] * 3)  # one call per gesture, mesh scale
    contours = res.boundaries["area_curve"]
    assert set(contours) == {"all", "tap", "stroke"}
    assert contours["all"] is not None and list(contours["all"].levels) == ["core", "mid", "foot"]


# --------------------------------------------------------------------------- pipeline guard
def _run(tmp_path, method, use_manual_stroke_axis):
    from analysis.receptive_field_mapping.pipelines.rf_population_response_field_pipeline import (
        run_population_response_field_extraction,
    )
    run_population_response_field_extraction(
        [], "iff", tmp_path, boundary_method=method, method_params={},
        contact_depth_field={"blocks_stage_dir": "x"},
        use_manual_stroke_axis=use_manual_stroke_axis,
    )


def test_pipeline_requires_stroke_axis_flag_for_vertex_methods(tmp_path):
    with pytest.raises(ValueError, match="use_manual_stroke_axis must be set"):
        _run(tmp_path, "nested_levels", None)
    _run(tmp_path, "nested_levels", False)  # no session: nothing else to do


def test_pipeline_rejects_stroke_axis_flag_for_grid_methods(tmp_path):
    with pytest.raises(ValueError, match="grid-only"):
        _run(tmp_path, "gradient", True)


# --------------------------------------------------------------------------- DAG option
def _workflow_module():
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analysis_workflow_processing  # noqa: PLC0415 — deliberate late import

    return analysis_workflow_processing


class _Dag:
    def __init__(self, opts):
        self._opts = opts

    def get_task_options(self, name):
        return dict(self._opts)

    def get_parameter(self, name):
        assert name == "contact_depth_field"
        return {"blocks_stage_dir": "blocks_contact_interpolated"}


def _build(method_name, opts):
    from analysis.receptive_field_mapping.boundary.registry import get_method
    wf = _workflow_module()
    node = wf.boundary_method_node_name(method_name)
    return wf._make_boundary_method_params(_Dag(opts), node, get_method(method_name))()


def test_dag_params_carry_stroke_axis_only_for_vertex_methods():
    out = _build("nested_levels", {"use_manual_stroke_axis": True, "nested_z_core": 3.0})
    assert out["use_manual_stroke_axis"] is True
    assert out["method_params"] == {"nested_z_core": 3.0}
    assert "use_manual_stroke_axis" not in _build("inflection", {"use_manual_stroke_axis": True})


def test_dag_params_raise_without_or_with_bad_stroke_axis_flag():
    with pytest.raises(ValueError, match="use_manual_stroke_axis"):
        _build("nested_levels", {})
    with pytest.raises(ValueError, match="true/false"):
        _build("nested_levels", {"use_manual_stroke_axis": "yes"})
