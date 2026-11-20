"""Tests for the cross-method 'all' RF outline overlay of ``spatial_compare_boundaries``.

Synthetic fixtures only: a flat 60 x 60 mm plane (UV == XY, so 1 UV unit = 1 mm),
one Gaussian heat map shared by every method, and per-method circular 'all'
outlines written through the real boundary-stage writer
(:func:`save_boundary_contours_npz`) so discovery and loading run unpatched.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import Normalize
from matplotlib.patches import Circle

from analysis.receptive_field_mapping.boundary.contract import BoundaryContour
from analysis.receptive_field_mapping.data.rf_boundary_io import (
    boundary_contour_npz_path,
    boundary_response_fields_npz_path,
    boundary_session_extract_dir,
    discover_boundary_methods,
    save_boundary_contours_npz,
)
from analysis.receptive_field_mapping.pipelines import rf_session_boundary_comparison_pipeline as pipe
from analysis.receptive_field_mapping.rendering import rf_population_map_renderer as renderer

_METHODS = ("gradient", "inflection", "radial")
_IFF = "mean"


# ---------------------------------------------------------------------------
# Synthetic session
# ---------------------------------------------------------------------------

def _plane_mesh(n: int = 31, half: float = 30.0):
    lin = np.linspace(-half, half, n)
    uu, vv = np.meshgrid(lin, lin)
    V = np.column_stack([uu.ravel(), vv.ravel(), np.zeros(n * n)])
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            i = r * n + c
            faces += [[i, i + 1, i + n], [i + 1, i + n + 1, i + n]]
    return V[:, :2].copy(), V, np.array(faces, dtype=np.int32)


_UV, _V, _FACES = _plane_mesh()
_GU, _GV = np.meshgrid(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41))
_GZ = 50.0 * np.exp(-(_GU ** 2 + _GV ** 2) / 120.0)
_GZ[_GZ < 1.0] = np.nan
_COLORS = np.tile([0.8, 0.6, 0.5, 1.0], (len(_UV), 1))


def _circle(radius: float, cx: float = 0.0) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    return np.column_stack([cx + radius * np.cos(theta), radius * np.sin(theta)])


def _contour(method_name: str, radius: float, cx: float) -> BoundaryContour:
    return BoundaryContour(
        contour_uv=_circle(radius, cx),
        area_uv=np.pi * radius ** 2,
        perimeter_uv=2.0 * np.pi * radius,
        circularity=1.0,
        centroid_uv=(cx, 0.0),
        peak_uv=(0.0, 0.0),
        pca_major_uv=2.0 * radius,
        pca_minor_uv=2.0 * radius,
        pca_orientation_deg=0.0,
        mean_iff_on_contour=5.0,
        iff_at_centroid=40.0,
        method_name=method_name,
    )


_OUTLINE_RADII = {"gradient": (8.0, 0.5), "inflection": (11.0, -0.5), "radial": (5.0, 0.0)}


def _write_session(db: Path, session_id: str, absent: tuple[str, ...] = ()) -> Path:
    """Write every method's boundary NPZ + response-fields NPZ for one session."""
    session_dir = boundary_session_extract_dir(db, _IFF, session_id)
    for m in _METHODS:
        radius, cx = _OUTLINE_RADII[m]
        save_boundary_contours_npz(
            {"all": None if m in absent else _contour(m, radius, cx)},
            method_name=m,
            session_output_dir=session_dir,
            session_id=session_id,
            forearm_uv=_UV,
            forearm_faces=_FACES,
            forearm_V=_V,
            config_snapshot={"boundary_method": m},
        )
        np.savez(
            boundary_response_fields_npz_path(session_dir, m, session_id),
            forearm_uv=_UV, forearm_V=_V, forearm_faces=_FACES,
            gesture_types=np.array(["all"], dtype=object),
            boundary_method=np.array(m, dtype=object),
            heatmap_all=np.linspace(0.0, 50.0, len(_UV)),
            grid_u_all=_GU, grid_v_all=_GV, grid_z_all=_GZ,
            slim_vertex_colors=_COLORS,
        )
    return session_dir


def _configs(tmp_path: Path, sessions: dict[str, tuple[str, ...]]):
    db = tmp_path / "db"
    configs = []
    for sid, absent in sessions.items():
        _write_session(db, sid, absent)
        configs.append((tmp_path / f"{sid}.csv", db))
    return configs


def _run(configs, output_dir: Path, force: bool = False) -> None:
    records, methods = discover_boundary_methods(configs, _IFF)
    pipe._run_all_methods_overlay(
        session_configs=configs, output_dir=output_dir, methods=methods,
        records_by_session=records, force_processing=force, iff_metric=_IFF,
        heatmap_space="linear", cmap="inferno", circular_crop_margin=0.0,
    )


class _FinishSpy:
    """Wrap ``_finish_circular_crop`` to record the drawn lines + legend before saving."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._real = renderer._finish_circular_crop

    def __call__(self, fig, ax, **kwargs):
        legend = ax.get_legend()
        self.calls.append({
            "lines": [ln for ln in ax.lines if ln.get_marker() in ("None", None, "")],
            "markers": [ln for ln in ax.lines if ln.get_marker() == "+"],
            "legend_title": legend.get_title().get_text(),
            "legend_texts": [t.get_text() for t in legend.get_texts()],
            "legend_alphas": [h.get_alpha() for h in legend.legend_handles],
        })
        return self._real(fig, ax, **kwargs)


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

def test_overlay_renders_three_outlines(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    out_dir = tmp_path / "compare" / pipe.ALL_METHODS_DIRNAME
    spy = _FinishSpy()
    with patch.object(renderer, "_finish_circular_crop", spy):
        _run(configs, out_dir)

    png = out_dir / "circular_crops" / "S1" / "S1_rf_population_all_circular_centroid_local_rfboundary_all_methods.png"
    assert png.is_file()
    assert plt.imread(png).shape[0] == 1800  # 6 in x 300 dpi
    assert (out_dir / "all_methods_overlay_done.json").is_file()

    (call,) = spy.calls
    assert len(call["lines"]) == 3
    assert [ln.get_linestyle() for ln in call["lines"]] == ["--", "--", "--"]
    assert [ln.get_gapcolor() for ln in call["lines"]] == ["black"] * 3
    assert len(call["markers"]) == 1  # gradient centroid only
    np.testing.assert_allclose(call["markers"][0].get_xydata(), [[0.5, 0.0]])
    assert call["legend_texts"] == ["gradient", "inflection", "radial"]
    assert call["legend_title"] == "'all' RF outline (+ = gradient centroid)"


def test_absent_outline_listed_in_legend(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ("radial",)})
    spy = _FinishSpy()
    with patch.object(renderer, "_finish_circular_crop", spy):
        _run(configs, tmp_path / "out")

    (call,) = spy.calls
    assert len(call["lines"]) == 2
    assert call["legend_texts"] == ["gradient", "inflection", "radial: no outline found"]
    assert call["legend_alphas"][2] == pytest.approx(0.35)
    assert call["legend_alphas"][0] is None


def test_missing_boundary_npz_raises(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": (), "S2": ()})
    s2_dir = boundary_session_extract_dir(tmp_path / "db", _IFF, "S2")
    radial_npz = boundary_contour_npz_path(s2_dir, "radial", "S2")
    radial_npz.unlink()
    with pytest.raises(FileNotFoundError, match="boundary NPZ missing.*radial"):
        _run(configs, tmp_path / "out")


def test_missing_response_fields_npz_raises(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    s1_dir = boundary_session_extract_dir(tmp_path / "db", _IFF, "S1")
    boundary_response_fields_npz_path(s1_dir, "inflection", "S1").unlink()
    with pytest.raises(FileNotFoundError, match="grid NPZ not found"):
        _run(configs, tmp_path / "out")


def test_method_grids_disagree_raises(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    s1_dir = boundary_session_extract_dir(tmp_path / "db", _IFF, "S1")
    path = boundary_response_fields_npz_path(s1_dir, "radial", "S1")
    with np.load(path, allow_pickle=True) as f:
        data = {k: f[k] for k in f.files}
    data["grid_z_all"] = data["grid_z_all"] * 2.0
    np.savez(path, **data)
    with pytest.raises(ValueError, match="'grid_z_all' differs"):
        _run(configs, tmp_path / "out")


def test_unstyled_method_raises(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    with patch.dict(pipe._OVERLAY_OUTLINE_DASHES, clear=True):
        with pytest.raises(ValueError, match="no overlay dash style"):
            _run(configs, tmp_path / "out")


def test_sentinel_gates_rerun(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    out_dir = tmp_path / "out"
    _run(configs, out_dir)
    with patch.object(pipe, "render_population_rf_circular_crop_outlines") as render:
        _run(configs, out_dir)
        render.assert_not_called()
        _run(configs, out_dir, force=True)
        render.assert_called_once()


def test_comparison_entry_point_renders_overlay(tmp_path: Path) -> None:
    configs = _configs(tmp_path, {"S1": ()})
    out = tmp_path / "compare"
    with patch.object(pipe, "_run_for_method") as per_method:
        pipe.run_session_rf_boundary_comparison(configs, out, iff_metric=_IFF)
    assert [c.kwargs["method_name"] for c in per_method.call_args_list] == list(_METHODS)
    assert (out / "all_methods" / "circular_crops" / "S1"
            / "S1_rf_population_all_circular_centroid_local_rfboundary_all_methods.png").is_file()


def test_outline_with_centroid_but_no_contour_raises(tmp_path: Path) -> None:
    bad = renderer.CircularCropOutline(
        label="x", contour_uv=None, centroid_uv=np.zeros(2), linestyle=(0, (1, 1)),
        color="red", gapcolor="black", linewidth=1.5,
    )
    with pytest.raises(ValueError, match="centroid but no contour"):
        renderer.render_population_rf_circular_crop_outlines(
            u_grid=_GU, v_grid=_GV, interp_grid=_GZ, forearm_uv=_UV, forearm_V=_V,
            forearm_faces=_FACES, center_uv=np.zeros(2), radius_mm=20.0, vmax=50.0,
            vmin=1.0, output_path=tmp_path / "x.png", outlines=[bad], legend_title="t",
            xlim=(-20, 20), ylim=(-20, 20),
        )


# ---------------------------------------------------------------------------
# Single-method crop unchanged by the shared-helper refactor
# ---------------------------------------------------------------------------

def _reference_single_crop(output_path: Path, *, center_uv, radius_mm, vmax, vmin, xlim, ylim,
                           boundary_contour_uv, centroid_uv, dpi) -> None:
    """Frozen copy of the pre-refactor ``render_population_rf_circular_crop`` (fixed viewport)."""
    radius_uv = radius_mm / renderer.compute_uv_to_mm_scale(_UV, _V, _FACES)
    face_mask = np.any((np.linalg.norm(_UV - center_uv, axis=1) <= radius_uv)[_FACES], axis=1)
    fig, ax = plt.subplots(1, 1, figsize=(6.0 * (xlim[1] - xlim[0]) / (ylim[1] - ylim[0]), 6.0))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.set_aspect('equal')
    ax.axis('off')
    renderer._draw_forearm_mesh_background(ax, _UV, _FACES[face_mask], _COLORS)
    ax.pcolormesh(_GU, _GV, _GZ, cmap="inferno", norm=Normalize(vmin=vmin, vmax=vmax),
                  alpha=1.0, zorder=1, shading='auto')
    finite = _GZ[np.isfinite(_GZ)]
    levels = np.linspace(finite.min(), finite.max(), 8)[1:-1]
    ax.contour(_GU, _GV, _GZ, levels=levels, colors="white", alpha=0.7, linewidths=0.8, zorder=2)
    closed = np.vstack([boundary_contour_uv, boundary_contour_uv[0]])
    ax.plot(closed[:, 0], closed[:, 1], color="red", linewidth=1.5, zorder=6)
    ax.plot(centroid_uv[0], centroid_uv[1], color="red", marker='+', markersize=8, zorder=7)
    clip = Circle(center_uv, radius_uv, transform=ax.transData, fill=False, edgecolor='none')
    ax.add_patch(clip)
    for artist in list(ax.collections) + list(ax.lines):
        artist.set_clip_path(clip)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(output_path, dpi=dpi, pad_inches=0, transparent=True)
    plt.close(fig)


def test_single_method_crop_pixels_unchanged(tmp_path: Path) -> None:
    matplotlib.use("Agg")
    kwargs = dict(center_uv=np.array([1.0, 0.0]), radius_mm=18.0, vmax=50.0, vmin=1.0,
                  xlim=(-19.0, 22.0), ylim=(-18.0, 18.0), boundary_contour_uv=_circle(8.0, 0.5),
                  centroid_uv=np.array([0.5, 0.0]), dpi=80)
    ref = tmp_path / "ref.png"
    new = tmp_path / "new.png"
    _reference_single_crop(ref, **kwargs)
    renderer.render_population_rf_circular_crop(
        u_grid=_GU, v_grid=_GV, interp_grid=_GZ, forearm_uv=_UV, forearm_V=_V,
        forearm_faces=_FACES, output_path=new, vertex_colors=_COLORS, heatmap_space="linear",
        cmap="inferno", contour_levels=6, boundary_color="red", **kwargs,
    )
    a, b = plt.imread(ref), plt.imread(new)
    assert a.shape == b.shape
    assert np.array_equal(a, b)
