"""Downstream figures and summary draw / report every level of a multi-level method.

A multi-level boundary (``area_curve`` / ``nested_levels``: core, mid, foot)
records its levels on the contract; its top-level contour is the primary level
(foot). Downstream consumers that need ONE contour use that primary contour; the
circular-crop ``*_rfboundary`` figures (boundary stage and session comparison)
draw every level in the fixed level colours, and the session-comparison summary
CSV gains per-level columns. Single-level methods are unchanged.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.methods.area_curve import AreaCurveMethod
from analysis.receptive_field_mapping.data.rf_boundary_types import (
    BoundaryParams,
    BoundaryResults,
)
from analysis.receptive_field_mapping.pipelines.rf_session_boundary_comparison_pipeline import (
    level_summary_columns,
)
from analysis.receptive_field_mapping.rendering import rf_boundary_render
from analysis.receptive_field_mapping.rendering import rf_nested_levels_renderer as L
from analysis.receptive_field_mapping.rendering import rf_population_map_renderer as P

# Synthetic hill on a mm grid (uv_to_mm = 1): flat top r <= 3, linear flank to
# r = 8, floor beyond; the data end at r = 16 (same as test_rf_area_curve_boundary).
_U = np.arange(-20.0, 24.0 + 1e-9, 0.5)
_V = np.arange(-18.0, 18.0 + 1e-9, 0.8)
UU, VV = np.meshgrid(_U, _V, indexing="ij")


def _levels_contour():
    r = np.sqrt((UU / 1.2) ** 2 + (VV * 1.2) ** 2)
    z = np.interp(r, [0, 3, 8, 1e3], [30, 30, 10, 10])
    z = z + np.random.default_rng(7).normal(0.0, 1.0, UU.shape)
    z = np.where((UU - 3.0) ** 2 + VV ** 2 <= 16.0 ** 2, z, np.nan)
    c = AreaCurveMethod().compute(UU, VV, z, uv_to_mm=1.0)
    assert list(c.levels) == ["core", "mid", "foot"]
    return z, c


def _single_level(c):
    return dataclasses.replace(c, levels={}, primary_level=None)


def _flat_mesh():
    """A planar triangulated forearm patch covering the grid (UV == XY in mm)."""
    u, v = np.meshgrid(np.linspace(-22, 26, 13), np.linspace(-20, 20, 11), indexing="ij")
    uv = np.column_stack([u.ravel(), v.ravel()])
    xyz = np.column_stack([uv, np.zeros(len(uv))])
    nu, nv = u.shape
    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1
            faces += [[a, b, c], [a, c, d]]
    return uv, xyz, np.asarray(faces, dtype=np.int32)


# -- shared overlay selection -------------------------------------------------

def test_overlay_kwargs_by_capability():
    _, c = _levels_contour()
    assert L.boundary_overlay_kwargs(c) == {"boundary_levels": c.levels}
    single = L.boundary_overlay_kwargs(_single_level(c))
    assert list(single) == ["boundary_contour_uv"]
    np.testing.assert_array_equal(single["boundary_contour_uv"], c.contour_uv)


# -- circular crop renderer ---------------------------------------------------

def _crop(tmp_path: Path, z, **overlay):
    uv, xyz, faces = _flat_mesh()
    P.render_population_rf_circular_crop(
        u_grid=UU, v_grid=VV, interp_grid=z,
        forearm_uv=uv, forearm_V=xyz, forearm_faces=faces,
        center_uv=np.array([0.0, 0.0]), radius_mm=15.0, vmax=30.0, vmin=10.0,
        output_path=tmp_path / "crop.png", dpi=40, **overlay,
    )
    return tmp_path / "crop.png"


def test_circular_crop_draws_every_level_in_its_colour(tmp_path, monkeypatch):
    z, c = _levels_contour()
    colours = []
    real_plot = P.plt.Axes.plot

    def spy(self, *args, **kwargs):
        colours.append(kwargs.get("color"))
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(P.plt.Axes, "plot", spy)
    out = _crop(tmp_path, z, boundary_levels=c.levels)
    assert out.exists() and out.stat().st_size > 0
    assert set(L.LEVEL_COLORS.values()) <= set(colours)


def test_circular_crop_rejects_contour_and_levels_together(tmp_path):
    z, c = _levels_contour()
    with pytest.raises(ValueError, match="not both"):
        _crop(tmp_path, z, boundary_levels=c.levels, boundary_contour_uv=c.contour_uv)


# -- boundary stage: the 'all' rfboundary crops pass the levels ----------------

def test_extract_stage_rfboundary_crops_pass_levels(tmp_path):
    from test_rf_boundary_render import _GESTURES, _patched_renderers, _prepared

    _, c = _levels_contour()
    c = dataclasses.replace(c, method_name="radial")  # the fixture's method folder
    prepared = _prepared(tmp_path)
    params = BoundaryParams(neuron_mode="single", boundary_method="radial")
    results = BoundaryResults(
        boundary_method="radial", boundaries={"radial": {g: c for g in _GESTURES}},
    )
    with _patched_renderers():
        with patch.object(
            rf_boundary_render, "render_population_rf_circular_crop",
            side_effect=lambda **kw: Path(kw["output_path"]).write_bytes(b"png"),
        ) as crop:
            produced: list[Path] = []
            produced += rf_boundary_render.render_session_figures(prepared, results, params)
            rf_boundary_render.render_global_composites([(prepared, results, produced)], params)
    calls = [k for _, k in crop.call_args_list]
    overlay = [k for k in calls if "_rfboundary" in Path(k["output_path"]).name]
    plain = [k for k in calls if "_rfboundary" not in Path(k["output_path"]).name]
    assert overlay and plain
    for k in overlay:
        assert k["boundary_levels"] is c.levels and "boundary_contour_uv" not in k
    for k in plain:
        assert "boundary_levels" not in k and "boundary_contour_uv" not in k


# -- session-comparison summary CSV columns ------------------------------------

def test_level_summary_columns_values():
    _, c = _levels_contour()
    cols = level_summary_columns(c, uv_to_mm=2.0)
    assert cols["primary_level"] == "foot"
    for name, lv in c.levels.items():
        area = lv.area_uv * 4.0
        assert cols[f"level_{name}_area_uv_mm2"] == pytest.approx(area)
        assert cols[f"level_{name}_r_eq_mm"] == pytest.approx(np.sqrt(area / np.pi))
        assert cols[f"level_{name}_value"] == pytest.approx(lv.level_value)
        assert cols[f"level_{name}_censored"] is bool(lv.censored)
    # nested levels -> areas grow outward
    areas = [cols[f"level_{n}_area_uv_mm2"] for n in ("core", "mid", "foot")]
    assert areas == sorted(areas)


def test_level_summary_columns_single_level_is_empty():
    _, c = _levels_contour()
    assert level_summary_columns(_single_level(c), uv_to_mm=1.0) == {}


def test_level_summary_columns_rejects_bad_scale():
    _, c = _levels_contour()
    with pytest.raises(ValueError, match="uv_to_mm"):
        level_summary_columns(c, uv_to_mm=0.0)
