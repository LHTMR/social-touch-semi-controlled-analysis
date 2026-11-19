"""The contour-tuning launcher builds a valid BoundaryParams from the DAG node.

``BoundaryParams`` lost its ``radial_*`` fields when algorithm parameters moved
onto each method's ``params_schema``; the launcher used to pass them anyway
(TypeError on launch). It now keeps only the stage-level fields and checks that
the DAG's radial seeds equal the ``radial`` schema defaults the GUI seeds from.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.boundary.registry import params_schema_of
from analysis.receptive_field_mapping.data.rf_boundary_types import BoundaryParams
from analysis.receptive_field_mapping.pipelines.rf_cluster_gui_launchers import (
    CONTOUR_TUNING_RADIAL_SEED_KEYS,
    contour_tuning_boundary_params,
)

_REPO = Path(__file__).parent.parent


def _dag_defaults() -> dict:
    """The dict ``spatial_tune_rf_contours_flow`` passes, from the checked-in DAG."""
    with open(_REPO / "configs" / "analyse_workflow_processing_dag.yaml", encoding="utf-8") as f:
        opts = YAML(typ="rt").load(f)["tasks"]["spatial_tune_rf_contours"]["options"]
    return {
        "iff_metric": str(opts["iff_metric"]),
        "min_overlap_pct": float(opts["min_overlap_pct"]),
        "median_filter_size": int(opts["median_filter_size"]),
        **{k: float(opts[k]) for k in CONTOUR_TUNING_RADIAL_SEED_KEYS},
    }


def test_checked_in_dag_builds_stage_level_params():
    params = contour_tuning_boundary_params(_dag_defaults())
    assert isinstance(params, BoundaryParams)
    assert params.min_overlap_pct == 25.0
    assert params.median_filter_size == 1
    assert params.iff_metric == "mean"


def test_radial_seeds_match_schema_defaults():
    schema = {s.key: s.default for s in params_schema_of("radial")}
    dag = _dag_defaults()
    for key in CONTOUR_TUNING_RADIAL_SEED_KEYS:
        assert dag[key] == schema[key], key


def test_differing_radial_seed_raises():
    dag = _dag_defaults()
    dag["radial_gauss_sigma"] = dag["radial_gauss_sigma"] + 1.0
    with pytest.raises(ValueError, match="radial_gauss_sigma"):
        contour_tuning_boundary_params(dag)


@pytest.mark.parametrize("key", ["iff_metric", "median_filter_size", "radial_hess_sigma"])
def test_missing_key_raises(key):
    dag = _dag_defaults()
    del dag[key]
    with pytest.raises(KeyError, match=key):
        contour_tuning_boundary_params(dag)
