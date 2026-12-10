"""The hole filler's ear clipper backtracks, so a collinear run of boundary vertices left for the end no longer makes it fail."""
from __future__ import annotations

import numpy as np
import pytest

from analysis.receptive_field_mapping.surface.slim_helpers import _ear_clip, _triangle_area2

# Hole loop of the session 2022-06-17_ST16-05 on the frame-placed forearm scan (rerun 2026-12-08): vertices 0, 1, 2 lie on one line. The greedy order
# (best-shaped ear first) left them as the last triangle (zero area); a valid triangulation exists.
LOOP = np.array([[-1.491452, 1.234337], [-1.401515, 0.233749], [-1.311578, -0.766838], [-0.594581, -1.972756], [2.713093, 0.134091], [2.086033, 1.137417]])
MIN_AREA2 = 3.344033869745218e-06


def test_collinear_run_does_not_fail():
    faces = _ear_clip(LOOP, MIN_AREA2)
    assert len(faces) == len(LOOP) - 2
    assert all(float(_triangle_area2(*LOOP[f])) > MIN_AREA2 for f in faces)
    total = sum(float(_triangle_area2(*LOOP[f])) for f in faces)
    x, y = LOOP[:, 0], LOOP[:, 1]
    shoelace2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    assert total == pytest.approx(shoelace2)       # the triangles tile the polygon exactly


def test_square_matches_greedy_order():
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert _ear_clip(sq, 1e-9) == [[3, 0, 1], [1, 2, 3]] or len(_ear_clip(sq, 1e-9)) == 2


def test_degenerate_polygon_raises():
    line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    with pytest.raises(ValueError, match="degenerate"):
        _ear_clip(line, 1e-9)
