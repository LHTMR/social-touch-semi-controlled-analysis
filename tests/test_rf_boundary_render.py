"""Tests for the boundary-stage renderer's handling of an absent 'all' boundary.

A boundary method may legitimately find no boundary for a gesture (recorded as
an explicit ``None``). For gesture 'all' that must skip ONLY the circular-crop
composites (with a WARNING) while every other figure is still rendered. A
malformed 'all' record, or a missing 'all' entry, must still raise.

All renderer callables are replaced by stubs that touch their ``output_path`` so
the tests assert on real files in ``tmp_path`` without invoking matplotlib.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.contract import BoundaryContour
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    BoundaryParams,
    BoundaryResults,
    PreparedBoundaryData,
)
from analysis.receptive_field_mapping.rendering import rf_boundary_render

_MOD = "analysis.receptive_field_mapping.rendering.rf_boundary_render"
_SESSION = "2022-06-15_ST14-02"
_METHOD = "radial"
_GESTURES = ("all", "tap", "stroke")


def _touch_output(*args, output_path: Path, **kwargs) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"png")


def _patched_renderers() -> ExitStack:
    stack = ExitStack()
    for name in (
        "render_population_rf_map",
        "render_population_rf_composite",
        "render_population_rf_standalone_interpolated",
        "render_population_rf_colorbar",
        "render_population_rf_circular_crop",
    ):
        stack.enter_context(patch(f"{_MOD}.{name}", side_effect=_touch_output))
    stack.enter_context(patch(f"{_MOD}.compute_uv_to_mm_scale", return_value=1.0))
    stack.enter_context(
        patch(f"{_MOD}.compute_highest_contour_center", return_value=None)
    )
    return stack


def _contour(**overrides) -> BoundaryContour:
    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    fields = dict(
        contour_uv=np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float64),
        area_uv=3.1,
        perimeter_uv=6.2,
        circularity=0.99,
        centroid_uv=(0.0, 0.0),
        peak_uv=(0.1, 0.1),
        pca_major_uv=2.0,
        pca_minor_uv=2.0,
        pca_orientation_deg=0.0,
        mean_iff_on_contour=5.0,
        iff_at_centroid=10.0,
        method_name=_METHOD,
    )
    fields.update(overrides)
    return BoundaryContour(**fields)


def _prepared(tmp_path: Path) -> PreparedBoundaryData:
    output_dir = tmp_path / _SESSION / _METHOD
    (output_dir / "aggregated").mkdir(parents=True)
    rng = np.random.default_rng(0)
    forearm_uv = rng.uniform(-5.0, 5.0, size=(20, 2))
    gu, gv = np.meshgrid(np.linspace(-5, 5, 8), np.linspace(-5, 5, 8))
    gz = np.exp(-(gu**2 + gv**2) / 4.0) * 10.0
    return PreparedBoundaryData(
        session_id=_SESSION,
        output_dir=output_dir,
        sentinel=output_dir / "sentinel.json",
        forearm_uv=forearm_uv,
        slim_faces=np.array([[0, 1, 2]], dtype=np.int32),
        slim_V=rng.uniform(size=(20, 3)),
        results={g: (np.ones(20), 10, 2) for g in _GESTURES},
        per_gesture_grids={g: (gu, gv, gz) for g in _GESTURES},
        per_gesture_slim_raw={g: np.ones(20) for g in _GESTURES},
        per_gesture_slim_unique_count={g: np.ones(20, dtype=np.int64) for g in _GESTURES},
        session_vmax=10.0,
        session_vmin=0.1,
        min_overlap_pct=25.0,
        alignment_center=np.zeros(2),
        alignment_rotation_matrix=np.eye(2),
        alignment_angle_deg=0.0,
        flip_u=False,
        slim_vertex_colors=None,
    )


def _render(prepared: PreparedBoundaryData, boundaries: dict) -> list[Path]:
    params = BoundaryParams(neuron_mode="single", boundary_method=_METHOD)
    results = BoundaryResults(boundary_method=_METHOD, boundaries={_METHOD: boundaries})
    produced: list[Path] = []
    with _patched_renderers():
        produced += rf_boundary_render.render_session_figures(prepared, results, params)
        rf_boundary_render.render_global_composites([(prepared, results, produced)], params)
    return produced


def _crop_files(prepared: PreparedBoundaryData) -> list[Path]:
    return sorted(prepared.output_dir.rglob("*_circular_*.png"))


def test_absent_all_boundary_skips_only_circular_crops(tmp_path, caplog):
    prepared = _prepared(tmp_path)
    boundaries = {"all": None, "tap": _contour(), "stroke": None}

    with caplog.at_level(logging.WARNING, logger=_MOD):
        produced = _render(prepared, boundaries)

    assert _crop_files(prepared) == []
    assert not any("_circular_" in p.name for p in produced)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert _SESSION in msg and repr(_METHOD) in msg and "'all'" in msg

    expected = {
        *(f"{_SESSION}_rf_population_{g}.png" for g in _GESTURES),
        *(f"{_SESSION}_rf_population_{p}_composite.png" for p in ("scatter", "interpolated")),
        *(f"{_SESSION}_rf_population_{g}_interpolated.png" for g in _GESTURES),
        f"{_SESSION}_rf_population_colorbar.png",
        f"{_SESSION}_rf_population_colorbar_local.png",
    }
    assert {p.name for p in produced} == expected
    assert all(p.exists() for p in produced)


def test_present_all_boundary_renders_circular_crops(tmp_path, caplog):
    prepared = _prepared(tmp_path)
    boundaries = {"all": _contour(), "tap": _contour(), "stroke": _contour()}

    with caplog.at_level(logging.WARNING, logger=_MOD):
        produced = _render(prepared, boundaries)

    # centroid + peak centres x (global, local) x (marker, clean) x (plain, rfboundary)
    assert len(_crop_files(prepared)) == 2 * 2 * 2 * 2
    assert all(p.exists() for p in produced)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_malformed_all_boundary_raises(tmp_path):
    prepared = _prepared(tmp_path)
    bad = _contour(contour_uv=np.array([[0.0, 0.0], [1.0, np.nan], [1.0, 1.0]]))
    boundaries = {"all": bad, "tap": _contour(), "stroke": None}

    with pytest.raises(ValueError, match="contour_uv"):
        _render(prepared, boundaries)
    assert _crop_files(prepared) == []


def test_missing_all_entry_raises(tmp_path):
    prepared = _prepared(tmp_path)
    boundaries = {"all": None, "tap": _contour(), "stroke": None}
    params = BoundaryParams(neuron_mode="single", boundary_method=_METHOD)
    results = BoundaryResults(boundary_method=_METHOD, boundaries={_METHOD: boundaries})
    produced = _render(prepared, boundaries)  # sanity: the complete record renders

    del boundaries["all"]
    with _patched_renderers(), pytest.raises(KeyError, match="'all'"):
        rf_boundary_render._render_one_session_composites(
            (prepared, results, produced), params,
            global_vmax=10.0, global_vmin=0.1,
            global_uv_xlim=(-5.0, 5.0), global_uv_ylim=(-5.0, 5.0),
            standalone_titles={(_SESSION, g): g for g in _GESTURES},
            standalone_figwidth=6.0,
        )
