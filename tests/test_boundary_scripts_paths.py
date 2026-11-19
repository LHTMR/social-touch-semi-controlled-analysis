"""Standalone boundary scripts read the per-method folder layout.

Since the per-method fan-out the grid NPZ lives at
``50_extract_boundaries/iff_<m>/<session>/<method>/<session>_population_response_fields.npz``;
the scripts that document / survey the radial detector used to read the removed
``<session>/<session>_population_response_fields.npz`` path, and ``scan_edge_rfs``
read radial options from the barrier node, which no longer carries them.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from _vendor import DagConfigHandler
from analysis.pipeline.output_dirs import SPATIAL_EXTRACT_BOUNDARIES, analysed_dir

_REPO = Path(__file__).parent.parent


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: the script's @dataclass resolves its own module.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script", ["generate_boundary_workflow_figures", "generate_rf_boundary_detail"])
def test_worked_example_reads_radial_method_folder(tmp_path, script):
    module = _load_script(script)
    sid = module.SESSION
    expected = (
        analysed_dir(tmp_path, SPATIAL_EXTRACT_BOUNDARIES) / "iff_mean" / sid / "radial"
        / f"{sid}_population_response_fields.npz"
    )
    assert module.radial_response_fields_npz(tmp_path) == expected


def _write_session(iff_dir: Path, sid: str, method: str) -> Path:
    path = iff_dir / sid / method / f"{sid}_population_response_fields.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, gesture_types=np.array(["all"], dtype=object))
    return path


def test_scan_discovers_radial_npzs(tmp_path):
    scan = _load_script("scan_edge_rfs")
    a = _write_session(tmp_path, "S-01", "radial")
    b = _write_session(tmp_path, "S-02", "radial")
    assert scan._discover_session_npzs(tmp_path) == [("S-01", a), ("S-02", b)]


def test_scan_raises_on_session_without_radial_npz(tmp_path):
    scan = _load_script("scan_edge_rfs")
    _write_session(tmp_path, "S-01", "radial")
    _write_session(tmp_path, "S-02", "area_curve")
    with pytest.raises(FileNotFoundError, match="S-02"):
        scan._discover_session_npzs(tmp_path)


def test_scan_reads_radial_node_options_from_checked_in_dag():
    scan = _load_script("scan_edge_rfs")
    dag = DagConfigHandler(_REPO / "configs" / "analyse_workflow_processing_dag.yaml")
    opts = scan._global_params_from_dag(dag)
    assert scan._BOUNDARY_TASK == "spatial_extract_boundary__radial"
    assert opts["radial_gauss_sigma"] == 8.0
