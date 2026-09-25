"""Per-gesture hotspot loading shared by the proximal/distal and tap/stroke
comparison pipelines (``_load_gesture_hotspots``).

An absent gesture (no boundary) NaNs only its own hotspot; present gestures keep
theirs. A boundary without its hotspot key is inconsistent input and raises.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from analysis.receptive_field_mapping.pipelines._rf_comparison_common import (
    _contour_center_offset_mm,
    _load_gesture_contour_centers,
    _load_gesture_hotspots,
)
from analysis.receptive_field_mapping.pipelines.rf_proximal_distal_comparison_pipeline import (
    _CC_GTYPES,
    _HOTSPOT_GTYPES,
)

_PREFIX = "[RF Proximal-Distal Comparison]"


def _view(present: dict[str, tuple[float, float]]) -> dict[str, np.ndarray]:
    """Minimal boundary view: contour + peak keys for each present gesture."""
    view: dict[str, np.ndarray] = {}
    for g, peak in present.items():
        view[f'boundary_contour_uv_{g}'] = np.zeros((4, 2))
        view[f'boundary_peak_uv_{g}'] = np.asarray(peak, dtype=np.float32)
    return view


def test_absent_distal_keeps_stroke_and_proximal(caplog) -> None:
    view = _view({'stroke': (0.5, 0.5), 'stroke_proximal': (0.3, 0.4)})
    with caplog.at_level(logging.WARNING):
        hs = _load_gesture_hotspots(
            view, _HOTSPOT_GTYPES, log_prefix=_PREFIX,
            session_id="ST16-05", method_name="radial",
        )
    np.testing.assert_allclose(hs['stroke'], [0.5, 0.5])
    np.testing.assert_allclose(hs['stroke_proximal'], [0.3, 0.4], rtol=1e-6)
    assert hs['stroke_proximal'].dtype == np.float64
    assert np.all(np.isnan(hs['stroke_distal']))
    # A derived quantity needing the absent gesture is NaN; one that does not survives.
    assert np.isnan(np.linalg.norm(hs['stroke_proximal'] - hs['stroke_distal']))
    np.testing.assert_allclose(hs['stroke_proximal'] - hs['stroke'], [-0.2, -0.1], rtol=1e-6)
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1
    assert "ST16-05 [radial]" in msgs[0] and "'stroke_distal' hotspot" in msgs[0]


def test_all_present_no_warning(caplog) -> None:
    view = _view({g: (0.1, 0.2) for g in _HOTSPOT_GTYPES})
    with caplog.at_level(logging.WARNING):
        hs = _load_gesture_hotspots(
            view, _HOTSPOT_GTYPES, log_prefix=_PREFIX,
            session_id="S", method_name="radial",
        )
    assert all(np.all(np.isfinite(h)) for h in hs.values())
    assert not caplog.records


@pytest.mark.parametrize("drop", ["contour", "peak"])
def test_contour_hotspot_mismatch_raises(drop: str) -> None:
    view = _view({g: (0.1, 0.2) for g in _HOTSPOT_GTYPES})
    del view[f'boundary_{drop}_uv_stroke_proximal']
    with pytest.raises(KeyError, match="inconsistent boundary data"):
        _load_gesture_hotspots(
            view, _HOTSPOT_GTYPES, log_prefix=_PREFIX,
            session_id="S", method_name="radial",
        )


# ---------------------------------------------------------------------------
# Shared per-gesture contour centers (``_load_gesture_contour_centers``)
# ---------------------------------------------------------------------------

def _gaussian(cu: float, cv: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 1, 100)
    gu, gv = np.meshgrid(u, u, indexing="ij")
    return gu, gv, 50.0 * np.exp(-0.5 * ((gu - cu) ** 2 + (gv - cv) ** 2) / 0.1 ** 2)


def test_contour_centers_absent_distal_keeps_proximal_offset() -> None:
    gwc = {'all': _gaussian(0.5, 0.5), 'stroke_proximal': _gaussian(0.4, 0.5)}
    ccs = _load_gesture_contour_centers(
        gwc, _CC_GTYPES, ['all', 'stroke_proximal'], log_prefix=_PREFIX,
        session_id="ST16-05", method_name="radial",
    )
    assert ccs['stroke_distal'] is None
    off_prox = _contour_center_offset_mm(ccs['stroke_proximal'], ccs['all'], 10.0)
    np.testing.assert_allclose(off_prox, [-1.0, 0.0], atol=0.05)
    assert _contour_center_offset_mm(ccs['stroke_distal'], ccs['all'], 10.0) is None
    assert _contour_center_offset_mm(ccs['stroke_proximal'], None, 10.0) is None


def test_contour_centers_present_gesture_flat_grid_raises() -> None:
    gu, gv, _ = _gaussian(0.5, 0.5)
    gwc = {'all': _gaussian(0.5, 0.5), 'stroke_proximal': (gu, gv, np.full_like(gu, np.nan))}
    with pytest.raises(ValueError, match="no contour center exists"):
        _load_gesture_contour_centers(
            gwc, _CC_GTYPES, ['all', 'stroke_proximal'], log_prefix=_PREFIX,
            session_id="S", method_name="radial",
        )


def test_contour_centers_present_gesture_without_grid_raises() -> None:
    with pytest.raises(KeyError, match="not listed in the grid NPZ"):
        _load_gesture_contour_centers(
            {'all': _gaussian(0.5, 0.5)}, _CC_GTYPES, ['all', 'stroke_distal'],
            log_prefix=_PREFIX, session_id="S", method_name="radial",
        )
