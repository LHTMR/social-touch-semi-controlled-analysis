"""How much noise alone moves each map descriptor, measured on synthetic sessions.

Two experiments, both on a map produced by :mod:`analysis.rf_drivers.simulate`:

* :func:`additive_noise_table`: independent Gaussian noise of a given SD (Hz)
  is added to every observed vertex of a noise-free map; nothing else changes.
* :func:`touch_count_table`: sessions with Poisson spikes are generated with a
  given number of touches; fewer touches mean a noisier map *and* a smaller,
  more ragged support, as in the recordings. The reference is a session of the
  same kind with many touches, not the noise-free map: the instantaneous
  frequency of irregular (Poisson) firing is not its rate, so the two maps
  differ at any number of touches.

Each returns, per descriptor and condition, the mean over replicates, its
difference from the noise-free reference processed in the same way (the bias)
and the SD across replicates, with the share of replicates in which the
descriptor was censored or undefined.

Both can be run on the map as it is or after :func:`smooth_on_support`, the
exposure-weighted Gaussian smoothing of ``07_analysis_design.md`` 2.2, and the
second on the whole stored support or on the pipeline's minimum-overlap
support. Smoothing and support are choices under review; they are here only so
that their effect on the bias can be read side by side.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from numpy import ndarray
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from analysis.rf_drivers.curvature import Surface, boundary_distance_mm
from analysis.rf_drivers.descriptors import DescriptorSettings, MapDescription, describe_map
from analysis.rf_drivers.simulate import (
    GroundTruthRF, SessionSpec, SyntheticSession, TrialSpec, simulate_session,
)

SENSITIVITY_SESSION_ID = "2030-01-03_ST93-01"
#: Chart direction of the synthetic strokes (the ``b`` axis), the axis of ``sigma_along``.
STROKE_AXIS: tuple[float, float] = (0.0, 1.0)
NO_SMOOTHING = "none"
STORED_SUPPORT = "stored"


def smooth_on_support(
    values: ndarray,
    observed: ndarray,
    weights: ndarray,
    positions_mm: ndarray,
    *,
    sigma_mm: float,
    truncate: float,
) -> ndarray:
    """Weighted Gaussian average over the observed vertices within ``truncate * sigma_mm``.

    ``M_v = sum_u k(|x_u - x_v|) w_u m_u / sum_u k(|x_u - x_v|) w_u`` over observed
    ``u``, with ``k`` a Gaussian of SD ``sigma_mm`` in the chart. Unobserved
    vertices contribute nothing and receive NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed)
    weights = np.asarray(weights, dtype=np.float64)
    positions = np.asarray(positions_mm, dtype=np.float64)
    n = len(values)
    if values.ndim != 1 or observed.dtype != np.bool_ or observed.shape != (n,) or weights.shape != (n,):
        raise ValueError("values, observed (bool) and weights must be 1-D arrays of one length.")
    if positions.shape != (n, 2) or not np.all(np.isfinite(positions)):
        raise ValueError(f"positions_mm must be finite ({n}, 2), got shape {positions.shape}.")
    if not observed.any():
        raise ValueError("The map has no observed vertex (empty support).")
    if not np.all(np.isfinite(values[observed])):
        raise ValueError("Observed vertices hold non-finite values.")
    if not np.all(np.isfinite(weights[observed])) or np.any(weights[observed] <= 0):
        raise ValueError("weights must be finite and > 0 on the observed vertices.")
    if not (np.isfinite(sigma_mm) and sigma_mm > 0 and np.isfinite(truncate) and truncate > 0):
        raise ValueError(f"sigma_mm and truncate must be finite and > 0, got {sigma_mm}, {truncate}.")

    ids = np.flatnonzero(observed)
    points = positions[ids]
    pairs = cKDTree(points).query_pairs(truncate * sigma_mm, output_type="ndarray")
    distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    kernel = np.exp(-0.5 * (distance / sigma_mm) ** 2)
    m = len(ids)
    diagonal = np.arange(m)
    matrix = coo_matrix(
        (np.concatenate([kernel, kernel, np.ones(m)]),
         (np.concatenate([pairs[:, 0], pairs[:, 1], diagonal]), np.concatenate([pairs[:, 1], pairs[:, 0], diagonal]))),
        shape=(m, m),
    ).tocsr()
    w = weights[ids]
    smoothed = np.full(n, np.nan)
    smoothed[ids] = (matrix @ (w * values[ids])) / (matrix @ w)
    return smoothed


# ---------------------------------------------------------------------------
# Synthetic design
# ---------------------------------------------------------------------------

def sensitivity_spec(n_stroke_touches: int, n_tap_touches: int, *, iff_mode: str, seed: int) -> SessionSpec:
    """A flat 80 mm patch, a 6 x 4 mm field along the stroke axis, touches scattered by 5 mm.

    Field: 40 Hz above a background of 4 Hz. Strokes: 5 mm contactor, 30 mm
    path at 100 mm/s. Taps: 5 mm contactor, 0.3 s. The coverage extends about
    15 mm to either side of the field centre across the strokes, against a
    floor contour (f0 = 0.25) at 6.7 mm.
    """
    if n_stroke_touches < 1 or n_tap_touches < 1:
        raise ValueError("The design needs at least one stroke and one tap.")
    common = dict(contactor_radius_mm=5.0, max_depth_mm=5.0, speed_instructed_cm_s=9.0,
                  contactor_instructed="one finger tip", force_instructed="light", n_no_contact_touches=0)
    trials = (
        TrialSpec(block_order_id=1, gesture="stroke", n_touches=n_stroke_touches, speed_mm_s=100.0,
                  stroke_length_mm=30.0, tap_duration_s=None, **common),
        TrialSpec(block_order_id=2, gesture="tap", n_touches=n_tap_touches, speed_mm_s=100.0,
                  stroke_length_mm=None, tap_duration_s=0.3, **common),
    )
    return SessionSpec(
        session_id=SENSITIVITY_SESSION_ID, unit_type="SAI", site="back of the hand", site_afferents_sheet="Hand",
        surface_kind="plane", surface_radius_mm=10.0, saddle_second_radius_mm=40.0, surface_half_width_mm=40.0,
        surface_strip_half_width_mm=None, surface_pitch_mm=1.4, scan_noise_sd_mm=0.0,
        rf=GroundTruthRF(background_hz=4.0, peak_hz=40.0, centre_ab=(0.0, 0.0), sd_major_mm=6.0, sd_minor_mm=4.0,
                         angle_deg=90.0),
        trials=trials, touch_position_sd_mm=5.0, response_lag_ms=0.0, depth_weight_alpha=1.0, iff_mode=iff_mode,
        depth_dropout_fraction=0.0, seed=seed,
    )


class SessionMap:
    """The stored ``all`` map of a synthetic session with what the descriptors need."""

    def __init__(self, session: SyntheticSession):
        fields = session.response_fields
        self.values: ndarray = fields["heatmap_pre_threshold_all"]
        self.observed: ndarray = ~np.isnan(self.values)
        self.exposure: ndarray = fields["unique_count_all"].astype(np.float64)
        self.n_touches: int = int(fields["n_touches_all"])
        self.chart: ndarray = session.chart_ab
        surface = Surface(session.vertices, session.faces)
        self.area: ndarray = surface.vertex_area
        self.edges: ndarray = surface.edges
        self.edge_distance: ndarray = boundary_distance_mm(surface, session.vertices)

    def support(self, min_overlap_pct: Optional[float]) -> ndarray:
        """Vertices with an estimate (``None``) or, in addition, touched by at least
        ``min_overlap_pct`` percent of the touches (the pipeline's rule, at least one)."""
        if min_overlap_pct is None:
            return self.observed
        if not 0 < min_overlap_pct <= 100:
            raise ValueError(f"min_overlap_pct must be in (0, 100], got {min_overlap_pct}.")
        return self.observed & (self.exposure >= max(1, round(min_overlap_pct / 100 * self.n_touches)))

    def describe(self, values: ndarray, settings: DescriptorSettings, smoothing_sigma_mm: Optional[float],
                 smoothing_truncate: float, min_overlap_pct: Optional[float] = None) -> MapDescription:
        support = self.support(min_overlap_pct)
        if smoothing_sigma_mm is not None:
            values = smooth_on_support(values, support, self.exposure * self.area, self.chart,
                                       sigma_mm=smoothing_sigma_mm, truncate=smoothing_truncate)
        return describe_map(values, support, self.area, self.chart, self.edges, self.edge_distance,
                            np.asarray(STROKE_AXIS), settings)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _smoothing_label(sigma_mm: Optional[float]) -> str:
    return NO_SMOOTHING if sigma_mm is None else f"gaussian_{sigma_mm:g}mm"


def _support_label(min_overlap_pct: Optional[float]) -> str:
    return STORED_SUPPORT if min_overlap_pct is None else f"min_overlap_{min_overlap_pct:g}pct"


def summarise_replicates(reference: MapDescription, replicates: Sequence[MapDescription]) -> pd.DataFrame:
    """One row per descriptor: reference, mean, bias, SD and censoring shares over the replicates.

    The mean, bias and SD are over the replicates in which the descriptor is
    defined (``n_defined``); they are NaN when there is none, and the bias is
    NaN when the reference itself is undefined. That NaN is a statement about
    the summary, flagged by ``n_defined`` / ``reference_defined``.
    """
    if len(replicates) == 0:
        raise ValueError("No replicate to summarise.")
    rows = []
    for record in reference.records:
        got = [replicate.get(record.name) for replicate in replicates]
        defined = np.array([g.value for g in got if g.is_defined], dtype=np.float64)
        mean = float(defined.mean()) if len(defined) else float("nan")
        bias = mean - record.value if record.is_defined and len(defined) else float("nan")
        rows.append({
            "descriptor": record.name, "unit": record.unit,
            "reference": record.value if record.is_defined else float("nan"),
            "reference_defined": record.is_defined,
            "reference_censor_kind": record.censor_kind.value,
            "n_replicates": len(got), "n_defined": int(len(defined)),
            "mean": mean, "bias": bias,
            "bias_pct": 100.0 * bias / record.value if record.is_defined and record.value != 0 else float("nan"),
            "sd": float(defined.std(ddof=1)) if len(defined) > 1 else float("nan"),
            "share_censored": float(np.mean([g.is_censored for g in got])),
            "share_undefined": float(np.mean([not g.is_defined for g in got])),
        })
    return pd.DataFrame(rows)


def additive_noise_table(
    session: SyntheticSession,
    settings: DescriptorSettings,
    *,
    noise_sd_hz: Sequence[float],
    n_replicates: int,
    smoothing_sigma_mm: Sequence[Optional[float]],
    smoothing_truncate: float,
    seed: int,
) -> pd.DataFrame:
    """Bias and SD of every descriptor against the SD of noise added to a noise-free map.

    ``session`` must be noise-free (``iff_mode='rate'``); its ``all`` map is the
    reference. For each smoothing variant (``None`` = the map as it is) and each
    noise SD, ``n_replicates`` noisy copies are described.
    """
    if session.spec.iff_mode != "rate":
        raise ValueError("The reference session must be noise-free (iff_mode='rate').")
    if n_replicates < 2 or len(noise_sd_hz) == 0 or len(smoothing_sigma_mm) == 0:
        raise ValueError("Need at least 2 replicates, one noise SD and one smoothing variant.")
    if any(not (np.isfinite(sd) and sd > 0) for sd in noise_sd_hz):
        raise ValueError(f"noise_sd_hz must be finite and > 0, got {tuple(noise_sd_hz)}.")
    base = SessionMap(session)
    parts = []
    for sigma in smoothing_sigma_mm:
        reference = base.describe(base.values, settings, sigma, smoothing_truncate)
        for level in noise_sd_hz:
            rng = np.random.default_rng([seed, int(round(1000 * level))])
            replicates = [
                base.describe(base.values + np.where(base.observed, rng.normal(0.0, level, len(base.values)), 0.0),
                              settings, sigma, smoothing_truncate)
                for _ in range(n_replicates)
            ]
            table = summarise_replicates(reference, replicates)
            # The noise as a share of the reference map's contrast (peak - background).
            table.insert(0, "noise_over_contrast", float(level / (reference.peak_hz - reference.background_hz)))
            table.insert(0, "noise_sd_hz", float(level))
            table.insert(0, "smoothing", _smoothing_label(sigma))
            parts.append(table)
    return pd.concat(parts, ignore_index=True)


def touch_count_table(
    settings: DescriptorSettings,
    *,
    n_touches: Sequence[int],
    n_replicates: int,
    n_reference_touches: int,
    reference_iff_mode: str,
    smoothing_sigma_mm: Sequence[Optional[float]],
    smoothing_truncate: float,
    support_min_overlap_pct: Sequence[Optional[float]],
    seed: int,
) -> pd.DataFrame:
    """Bias and SD of every descriptor against the number of touches behind the map.

    Each replicate is a new session of :func:`sensitivity_spec` with Poisson
    spikes and ``n`` touches (half strokes, half taps). The reference is one
    session with ``n_reference_touches`` touches: with ``reference_iff_mode =
    'spikes'`` the large-sample limit of the same estimator (the bias then
    measures the effect of the number of touches alone), with ``'rate'`` the
    noise-free map (the bias then also holds the difference between the
    instantaneous frequency of Poisson firing and its rate). Every combination
    of smoothing and support variant (``None`` = every vertex with an estimate)
    is described on the same replicates.
    """
    if (n_replicates < 2 or len(n_touches) == 0 or len(smoothing_sigma_mm) == 0
            or len(support_min_overlap_pct) == 0):
        raise ValueError("Need at least 2 replicates, one touch count, one smoothing and one support variant.")
    if any(n < 2 or n % 2 for n in n_touches) or n_reference_touches < 2 or n_reference_touches % 2:
        raise ValueError("Touch counts must be even and >= 2 (half strokes, half taps).")
    variants = [(sigma, pct) for sigma in smoothing_sigma_mm for pct in support_min_overlap_pct]
    reference_map = SessionMap(simulate_session(sensitivity_spec(
        n_reference_touches // 2, n_reference_touches // 2, iff_mode=reference_iff_mode, seed=seed)))
    references = {
        (sigma, pct): reference_map.describe(reference_map.values, settings, sigma, smoothing_truncate, pct)
        for sigma, pct in variants}
    parts = []
    for n in n_touches:
        replicates = {variant: [] for variant in variants}
        median_exposure = {pct: [] for pct in support_min_overlap_pct}
        for replicate in range(n_replicates):
            noisy = SessionMap(simulate_session(sensitivity_spec(
                n // 2, n // 2, iff_mode="spikes", seed=seed + 1 + 1000 * n + replicate)))
            for pct in support_min_overlap_pct:
                median_exposure[pct].append(float(np.median(noisy.exposure[noisy.support(pct)])))
            for sigma, pct in variants:
                replicates[(sigma, pct)].append(
                    noisy.describe(noisy.values, settings, sigma, smoothing_truncate, pct))
        for sigma, pct in variants:
            table = summarise_replicates(references[(sigma, pct)], replicates[(sigma, pct)])
            table.insert(0, "median_touches_per_vertex", float(np.mean(median_exposure[pct])))
            table.insert(0, "n_touches", int(n))
            table.insert(0, "support", _support_label(pct))
            table.insert(0, "smoothing", _smoothing_label(sigma))
            parts.append(table)
    return pd.concat(parts, ignore_index=True)
