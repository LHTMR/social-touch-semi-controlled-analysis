"""``spatial_tuning_rf_metrics`` has no default boundary method.

The stage re-extracts one boundary per stimulus bin itself (``gradient`` or
``inflection``). It used to fall back to ``gradient`` silently when the option was
absent at three levels (DAG wiring, flow signature, ``run_spatial_tuning``); an
absent option now raises, and the checked-in DAG sets it explicitly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.pipelines.rf_spatial_tuning_pipeline import (
    run_spatial_tuning,
)

_REPO = Path(__file__).parent.parent


def _options(**extra) -> dict:
    return {"tuning_features": ["contact_depth_mean"], "gesture_subsets": ["all"], **extra}


@pytest.mark.parametrize("extra", [{}, {"boundary_method": None}])
def test_absent_boundary_method_raises(tmp_path, extra):
    with pytest.raises(ValueError, match="boundary_method"):
        run_spatial_tuning([], _options(**extra), tmp_path)


def test_unsupported_boundary_method_raises(tmp_path):
    with pytest.raises(ValueError, match="invalid boundary_method"):
        run_spatial_tuning([], _options(boundary_method="area_curve"), tmp_path)


def test_checked_in_dag_sets_boundary_method():
    with open(_REPO / "configs" / "analyse_workflow_processing_dag.yaml", encoding="utf-8") as f:
        opts = YAML(typ="rt").load(f)["tasks"]["spatial_tuning_rf_metrics"]["options"]
    assert opts["boundary_method"] in ("gradient", "inflection")


def test_wiring_reads_boundary_method_as_required_option():
    source = (_REPO / "scripts" / "analysis_workflow_processing.py").read_text(encoding="utf-8")
    assert '_required_option("spatial_tuning_rf_metrics", "boundary_method")' in source
    assert '.get("boundary_method", "gradient")' not in source
