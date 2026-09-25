"""Per-gesture contour-center offsets and strict per-gesture boundary keys in the
proximal/distal RF comparison pipeline (``run_proximal_distal_comparison``).

``cc_offset_<proximal|distal>_mm`` needs only that gesture and the 'all' reference,
so an absent sibling gesture must not blank it. A gesture that HAS a boundary but
lacks a key the boundary/grid writers always emit for it is inconsistent input
and raises.
"""

from __future__ import annotations

import logging
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis.receptive_field_mapping.boundary.contract import BoundaryContour
from analysis.receptive_field_mapping.data.rf_boundary_io import (
    boundary_response_fields_npz_path,
    boundary_session_extract_dir,
    save_boundary_contours_npz,
)

_METHOD = "radial"
_PIPELINE_MOD = (
    "analysis.receptive_field_mapping.pipelines.rf_proximal_distal_comparison_pipeline"
)
_GTYPES = ('all', 'stroke', 'stroke_proximal', 'stroke_distal')
_CENTERS = {
    'all': (0.5, 0.5),
    'stroke': (0.5, 0.5),
    'stroke_proximal': (0.4, 0.5),
    'stroke_distal': (0.6, 0.5),
}


def _make_simple_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat 5x4 grid mesh: UV [0, 1]^2 ↦ 3D [0, 100] x [0, 80] mm."""
    n_u, n_v = 5, 4
    uu, vv = np.meshgrid(np.linspace(0, 1, n_u), np.linspace(0, 1, n_v), indexing="ij")
    forearm_uv = np.column_stack([uu.ravel(), vv.ravel()])
    forearm_V = np.column_stack([(uu * 100.0).ravel(), (vv * 80.0).ravel(), np.zeros(uu.size)])
    faces = []
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            idx = i * n_v + j
            faces.append([idx, idx + 1, idx + n_v])
            faces.append([idx + 1, idx + n_v + 1, idx + n_v])
    return forearm_uv, forearm_V, np.array(faces, dtype=np.int32)


def _circle(cu: float, cv: float, r: float, n: int = 64) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([cu + r * np.cos(theta), cv + r * np.sin(theta)])
    return np.vstack([pts, pts[:1]])


def _gaussian_grid(cu: float, cv: float, size: int = 150, sigma: float = 0.1):
    u = np.linspace(0, 1, size)
    grid_u, grid_v = np.meshgrid(u, u, indexing="ij")
    grid_z = 50.0 * np.exp(-0.5 * ((grid_u - cu) ** 2 + (grid_v - cv) ** 2) / sigma ** 2)
    return grid_u, grid_v, grid_z


def _make_session(tmp_path: Path, session_id: str, exclude: tuple[str, ...] = ()):
    """Write one session's per-method boundary output; ``exclude`` gestures have
    a grid but no boundary (absent from the method records)."""
    forearm_uv, forearm_V, forearm_faces = _make_simple_mesh()
    grids: dict = {
        'forearm_uv': forearm_uv,
        'forearm_V': forearm_V,
        'forearm_faces': forearm_faces,
        'gesture_types': np.array(_GTYPES, dtype=object),
    }
    contours: dict[str, BoundaryContour | None] = {}
    for g in _GTYPES:
        cu, cv = _CENTERS[g]
        grid_u, grid_v, grid_z = _gaussian_grid(cu, cv)
        grids[f'grid_u_{g}'] = grid_u
        grids[f'grid_v_{g}'] = grid_v
        grids[f'grid_z_{g}'] = grid_z
        grids[f'n_touches_{g}'] = np.int64(30)
        grids[f'threshold_{g}'] = np.float64(0.5)
        if g in exclude:
            contours[g] = None
            continue
        r = 0.1
        contours[g] = BoundaryContour(
            contour_uv=_circle(cu, cv, r),
            area_uv=float(np.pi * r ** 2),
            perimeter_uv=float(2 * np.pi * r),
            circularity=0.9,
            centroid_uv=(cu, cv),
            peak_uv=(cu, cv),
            pca_major_uv=0.12,
            pca_minor_uv=0.10,
            pca_orientation_deg=30.0,
            mean_iff_on_contour=10.0,
            iff_at_centroid=25.0,
            method_name=_METHOD,
        )
    session_dir = boundary_session_extract_dir(tmp_path, "mean", session_id)
    save_boundary_contours_npz(
        contours, method_name=_METHOD, session_output_dir=session_dir,
        session_id=session_id, forearm_uv=forearm_uv, forearm_faces=forearm_faces,
        forearm_V=forearm_V,
        config_snapshot={'boundary_method': _METHOD, 'note': 'synthetic test fixture'},
    )
    np.savez(boundary_response_fields_npz_path(session_dir, _METHOD, session_id), **grids)
    csv_path = tmp_path / f'{session_id}_semicontrolled_data.csv'
    csv_path.touch()
    return csv_path, tmp_path


def _stats_row_stub(*args, **kwargs) -> dict:
    return {'along_col': kwargs['along_col'], 'across_col': kwargs['across_col']}


def _run(session_configs, output_dir: Path) -> pd.Series:
    from analysis.receptive_field_mapping.pipelines.rf_proximal_distal_comparison_pipeline import (
        run_proximal_distal_comparison,
    )
    renderers = [
        'render_center_marked_heatmap', 'render_proximal_distal_aggregate',
        'render_proximal_distal_contour_center_aggregate',
        'render_proximal_distal_contour_overlay',
        'render_proximal_distal_heatmap_triptych',
        'render_proximal_distal_hotspot_aggregate',
        'render_proximal_distal_metric_deltas',
        'render_proximal_distal_population_strips', 'render_paired_metric_violins',
        'render_population_rf_circular_crop',
    ]
    with ExitStack() as stack:
        mocks = {
            name: stack.enter_context(patch(f"{_PIPELINE_MOD}.{name}"))
            for name in renderers
        }
        stack.enter_context(patch(
            f"{_PIPELINE_MOD}.render_shift_decomposition", side_effect=_stats_row_stub,
        ))
        run_proximal_distal_comparison(
            session_configs=session_configs, output_dir=output_dir, force_processing=True,
        )
    df = pd.read_csv(output_dir / _METHOD / 'rf_proximal_distal_comparison_summary.csv')
    return df, mocks


def test_all_present_fills_both_cc_offsets(tmp_path: Path) -> None:
    cfg = _make_session(tmp_path, "ST14-01")
    df, mocks = _run([cfg], tmp_path / "out")
    row = df.iloc[0]
    # proximal cc left of all cc along the arm, distal right of it.
    assert row['cc_offset_u_proximal_mm'] < 0.0 < row['cc_offset_u_distal_mm']
    assert row['cc_offset_u_proximal_mm'] == pytest.approx(-row['cc_offset_u_distal_mm'], rel=1e-3)
    assert mocks['render_proximal_distal_contour_center_aggregate'].called


def test_absent_distal_keeps_proximal_cc_offset(tmp_path: Path, caplog) -> None:
    """Missing distal NaNs only the distal cc columns and the proximal−distal shift;
    the proximal offset (proximal cc − all cc) stays filled."""
    cfg = _make_session(tmp_path, "ST16-05", exclude=('stroke_distal',))
    with caplog.at_level(logging.WARNING):
        df, mocks = _run([cfg], tmp_path / "out")
    row = df.iloc[0]
    assert row['cc_offset_u_proximal_mm'] < 0.0
    assert math.isfinite(row['cc_offset_v_proximal_mm'])
    for col in ('cc_offset_u_distal_mm', 'cc_offset_v_distal_mm',
                'contour_center_shift_along_arm_mm', 'contour_center_shift_across_arm_mm'):
        assert pd.isna(row[col]), col
    assert any("ST16-05 [radial]" in r.getMessage() and "'stroke_distal'" in r.getMessage()
               for r in caplog.records)
    # The aggregate scatter plots both offsets of a session → session left out.
    assert not mocks['render_proximal_distal_contour_center_aggregate'].called


def test_absent_all_blanks_only_cc_offsets(tmp_path: Path, caplog) -> None:
    """Missing 'all' NaNs both offsets (their reference) with a warning, but the
    proximal−distal contour-center shift needs no 'all' and survives."""
    cfg = _make_session(tmp_path, "ST14-02", exclude=('all',))
    with caplog.at_level(logging.WARNING):
        df, _ = _run([cfg], tmp_path / "out")
    row = df.iloc[0]
    for col in ('cc_offset_u_proximal_mm', 'cc_offset_v_proximal_mm',
                'cc_offset_u_distal_mm', 'cc_offset_v_distal_mm'):
        assert pd.isna(row[col]), col
    assert row['contour_center_shift_along_arm_mm'] < 0.0
    assert any("ST14-02 [radial]" in r.getMessage() and "no 'all' boundary" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("key, source", [
    ('boundary_iff_at_centroid_stroke_proximal', 'bkeys'),
    ('grid_z_stroke_proximal', 'grid'),
])
def test_present_gesture_missing_key_raises(tmp_path: Path, key: str, source: str) -> None:
    """A gesture with a boundary always carries iff_at_centroid (mandatory contract
    field) and grid_z (written for every gesture) — a missing one raises instead of
    silently NaN-ing peak_iff / iff_at_centroid."""
    from analysis.receptive_field_mapping.data import rf_boundary_io

    cfg = _make_session(tmp_path, "ST14-01")
    real_view = rf_boundary_io.load_boundary_npz_view

    def _view_missing_key(*args, **kwargs):
        view = real_view(*args, **kwargs)
        if source == 'bkeys':
            del view._bkeys[key]
        else:
            view._npz = {k: view._npz[k] for k in view._npz.files if k != key}
        return view

    with patch(f"{_PIPELINE_MOD}.load_boundary_npz_view", side_effect=_view_missing_key):
        with pytest.raises(KeyError, match=f"'stroke_proximal' has a boundary but '{key}' is missing"):
            _run([cfg], tmp_path / "out")
