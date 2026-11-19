"""Extract-stage level figure: censored runs dashed, one PNG per gesture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.receptive_field_mapping.boundary.methods.nested_levels import NestedLevelsMethod
from analysis.receptive_field_mapping.rendering import rf_nested_levels_renderer as R
from nested_levels_fixtures import default_nested_params, synthetic_session


def test_polyline_runs_split_on_censored_segments():
    pts = np.c_[np.arange(7.0), np.zeros(7)]
    flags = np.array([0, 1, 1, 1, 0, 1, 0], bool)
    runs = R.polyline_runs(pts, flags)
    assert [c for _, c in runs] == [False, True, False]
    assert [len(r) for r, _ in runs] == [2, 3, 4]
    # every segment covered exactly once
    assert sum(len(r) - 1 for r, _ in runs) == len(pts) - 1


def test_polyline_runs_single_flag_is_not_a_run():
    pts = np.c_[np.arange(4.0), np.zeros(4)]
    runs = R.polyline_runs(pts, np.array([0, 1, 0, 0], bool))
    assert runs == [(runs[0][0], False)] and len(runs[0][0]) == 4


def test_polyline_runs_shape_mismatch_raises():
    with pytest.raises(ValueError):
        R.polyline_runs(np.zeros((4, 2)), np.zeros(3, bool))


def _cut_contour():
    hill = [dict(w=10.0, p=4.0, A=40.0, center=(60.0, 60.0))]
    gu0 = np.mgrid[0:100, 0:80][0] * 1.2
    gu, gv, gz, ctx, _ = synthetic_session(hill, mesh=gu0 <= 69.3)
    c = NestedLevelsMethod().compute(gu, gv, gz, vertex_context=ctx, **default_nested_params())
    return gu, gv, gz, c


def test_figure_draws_dashed_censored_runs(tmp_path: Path, monkeypatch):
    gu, gv, gz, c = _cut_contour()
    styles = []
    real_plot = R.plt.Axes.plot

    def spy(self, *args, **kwargs):
        styles.append((kwargs.get("color"), kwargs.get("linestyle")))
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(R.plt.Axes, "plot", spy)
    out = R.render_level_contours_figure(gu, gv, gz, c, uv_to_mm=1.0, title="t",
                                         output_path=tmp_path / "f.png", cmap="inferno")
    assert out.exists() and out.stat().st_size > 0
    for level, color in R.LEVEL_COLORS.items():
        drawn = {ls for col, ls in styles if col == color}
        assert "-" in drawn, level
        assert "--" in drawn, level  # the cut is drawn dashed on every level


def test_figure_requires_levels(tmp_path: Path):
    gu, gv, gz, c = _cut_contour()
    import dataclasses
    single = dataclasses.replace(c, levels={}, primary_level=None)
    with pytest.raises(ValueError, match="no levels"):
        R.render_level_contours_figure(gu, gv, gz, single, uv_to_mm=1.0, title="t",
                                       output_path=tmp_path / "f.png", cmap="inferno")
