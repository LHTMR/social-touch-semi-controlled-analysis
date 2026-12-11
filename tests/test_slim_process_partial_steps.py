"""A failed SLIM UV run still returns the steps completed before the failure.

``run_slim_process`` (the Qt-free body of the GUI worker) must flag the run as
failed with the error text, yet hand back the step snapshots built from the
stages that finished, in pipeline order, so the config GUI can show them.

Synthetic fixtures only: a flat triangulated disk, a hand-written ``rf_data``
NPZ, and the mesh/PLY loaders monkeypatched to return the synthetic vertices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import Delaunay

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import analysis.receptive_field_mapping.surface.forearm_slim_uv as _mod  # noqa: E402
from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR  # noqa: E402
from analysis.receptive_field_mapping.gui.slim_uv_process_worker import (  # noqa: E402
    run_slim_process,
)
from analysis.receptive_field_mapping.surface.slim_uv_config_io import (  # noqa: E402
    make_default_config,
)


@pytest.fixture
def disk_mesh():
    """Flat disk of radius 1: centre + 4 rings x 24 points, Delaunay-triangulated."""
    pts = [np.zeros(2)]
    for r in (0.25, 0.5, 0.75, 1.0):
        ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        pts.extend(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
    pts_2d = np.asarray(pts)
    F = Delaunay(pts_2d).simplices.astype(np.int32)
    V = np.column_stack([pts_2d, np.zeros(len(pts_2d))]).astype(np.float64)
    return V, F


@pytest.fixture
def session(disk_mesh, tmp_path, monkeypatch):
    """PLY + RF NPZ on disk, loaders patched to the synthetic disk."""
    V, F = disk_mesh
    ply_path = tmp_path / "forearm_test.ply"
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(ply_path))
    rf_npz = tmp_path / "single_touch_rf_maps_mean.npz"
    # Touches around the disk centre (vertex 0) so the peak (vertex 0, total 18) is interior.
    rf_data = {0: [(0, 10.0), (1, 5.0)], 1: [(0, 8.0), (13, 5.0)]}
    np.savez(rf_npz, rf_data=rf_data, rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR)

    monkeypatch.setattr(
        _mod, "load_or_build_forearm_mesh",
        lambda path, **kw: trimesh.Trimesh(vertices=V, faces=F, process=False),
    )
    monkeypatch.setattr(_mod, "load_forearm_vertices", lambda path: V)
    config = make_default_config(session_id="synthetic", n_iter=5)
    return ply_path, rf_npz, config


def _labels(steps) -> list[str]:
    return [s.label for s in steps]


def test_flatten_failure_returns_pre_failure_steps(session, monkeypatch):
    ply_path, rf_npz, config = session

    def _raise(*args, **kwargs):
        raise RuntimeError("synthetic SLIM failure\nsecond line")

    monkeypatch.setattr(_mod, "flatten_slim", _raise)
    messages: list[str] = []

    out = run_slim_process(ply_path, rf_npz, config, messages.append)

    assert out["ok"] is False
    assert out["result"] is None
    assert out["failed_stage"] == "SLIM flatten"
    assert out["error"].startswith("RuntimeError: synthetic SLIM failure")
    assert "Traceback" in out["error"]

    labels = _labels(out["steps"])
    assert labels[0] == "Raw point cloud"
    assert labels[1].startswith("Raw mesh")
    # Everything up to the centre overlay; nothing from flattening.
    assert labels[-1] == "Peak-IFF centre + boundary overlay"
    assert len(labels) >= 3
    assert not any("UV" in lab or "Tutte" in lab for lab in labels)
    assert "Error at SLIM flatten" in messages[-1]


def test_boundary_check_failure_keeps_centre_overlay(session, monkeypatch):
    """Centre on the boundary: the overlay showing why is still returned."""
    ply_path, rf_npz, config = session
    # Every touch on an outer-ring vertex (index > 72) -> boundary centre.
    np.savez(
        rf_npz,
        rf_data={0: [(80, 10.0)]},
        rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR,
    )

    out = run_slim_process(ply_path, rf_npz, config, lambda msg: None)

    assert out["ok"] is False
    assert out["failed_stage"] == "centre-on-boundary check"
    assert "boundary vertex" in out["error"]
    assert _labels(out["steps"])[-1] == "Peak-IFF centre + boundary overlay"


def test_mesh_build_failure_returns_no_steps(session, monkeypatch):
    ply_path, rf_npz, config = session
    monkeypatch.setattr(_mod, "load_or_build_forearm_mesh", lambda path, **kw: None)

    out = run_slim_process(ply_path, rf_npz, config, lambda msg: None)

    assert out["ok"] is False
    assert out["failed_stage"] == "mesh build"
    assert out["steps"] == []


def test_partial_step_capture_failure_is_reported(session, monkeypatch):
    """A raise while building the pre-failure steps is reported, not dropped."""
    ply_path, rf_npz, config = session

    def _raise(*args, **kwargs):
        raise RuntimeError("synthetic SLIM failure")

    def _broken_overlay(*args, **kwargs):
        raise KeyError("synthetic capture failure")

    monkeypatch.setattr(_mod, "flatten_slim", _raise)
    monkeypatch.setattr(_mod, "_centre_overlay_step", _broken_overlay)

    out = run_slim_process(ply_path, rf_npz, config, lambda msg: None)

    assert out["ok"] is False
    assert out["steps"] == []
    assert "synthetic SLIM failure" in out["error"]
    assert "building the steps completed before the failure raised KeyError" in out["error"]
    assert "synthetic capture failure" in out["error"]


def test_success_path_unchanged(session):
    ply_path, rf_npz, config = session

    out = run_slim_process(ply_path, rf_npz, config, lambda msg: None)

    assert out["ok"] is True, out["error"]
    assert out["error"] is None
    assert out["failed_stage"] is None
    labels = _labels(out["steps"])
    assert labels[0] == "Raw point cloud"
    centre_idx = labels.index("Peak-IFF centre + boundary overlay")
    assert labels[centre_idx + 1].startswith("UV initialisation")
    assert labels[centre_idx + 2].startswith("SLIM optimised UV")
    assert labels[-2].startswith("Conformal distortion")
    assert labels[-1].startswith("Area distortion")
    assert set(out["result"]) >= {"V_final", "F_final", "uv_final", "centre_3d"}
