"""The pipeline's default boundary method is ``area_curve`` (wiring test).

Every place that must pick one method without an explicit selection reads
:data:`DEFAULT_BOUNDARY_METHOD`; the method is registered (first), has an enabled
DAG node that the barrier waits on, and the other methods stay selectable.
"""

from __future__ import annotations

from pathlib import Path

from ruamel.yaml import YAML

from analysis.receptive_field_mapping.boundary.registry import all_methods, get_method
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    DEFAULT_BOUNDARY_METHOD,
    BoundaryParams,
)
from analysis.receptive_field_mapping.pipelines.rf_cluster_gui_launchers import (
    surface_viewer_npz_path,
)

_REPO = Path(__file__).parent.parent


def _tasks() -> dict:
    with open(_REPO / "configs" / "analyse_workflow_processing_dag.yaml", encoding="utf-8") as f:
        return YAML(typ="rt").load(f)["tasks"]


def test_default_is_area_curve_and_registered_first():
    assert DEFAULT_BOUNDARY_METHOD == "area_curve"
    assert get_method(DEFAULT_BOUNDARY_METHOD).name == "area_curve"
    names = [m.name for m in all_methods()]
    assert names[0] == DEFAULT_BOUNDARY_METHOD
    # the previous methods stay selectable
    assert {"radial", "gradient", "inflection", "nested_levels"} <= set(names)


def test_boundary_params_default_method():
    assert BoundaryParams(neuron_mode="iff").boundary_method == DEFAULT_BOUNDARY_METHOD


def test_default_primary_level_is_foot():
    spec = {s.key: s for s in get_method(DEFAULT_BOUNDARY_METHOD).params_schema}
    assert spec["area_curve_primary_level"].default == "foot"


def test_default_node_enabled_and_awaited_by_barrier():
    tasks = _tasks()
    node = f"spatial_extract_boundary__{DEFAULT_BOUNDARY_METHOD}"
    assert tasks[node]["enabled"] is True and tasks[node]["bypass"] is False
    assert node in tasks["spatial_extract_boundaries"]["depends_on"]
    assert tasks[node]["options"]["area_curve_primary_level"] == "foot"


def test_surface_viewer_reads_the_default_method_folder(tmp_path):
    p = surface_viewer_npz_path(tmp_path, "mean", "S1")
    assert p.name == "S1_population_response_fields.npz"
    assert p.parent.name == DEFAULT_BOUNDARY_METHOD
    assert p.parent.parent.name == "S1" and p.parent.parent.parent.name == "iff_mean"
