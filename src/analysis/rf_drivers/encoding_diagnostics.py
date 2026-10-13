"""Misfit diagnostics of the encoding model (design 4.7, items A and E).

A. **Residual map in contact-position space.** The lagged contact positions of
   the driven bins are binned in square cells; per cell, observed minus
   predicted spikes over ``sqrt(predicted)``, where at least
   ``residual_min_expected`` spikes are predicted. A single Gaussian hill cannot
   hold a second hotspot or a field cut by the scan edge: those show as a
   connected patch of same-sign cells beyond the threshold. A patch larger than
   ``inadequate_patch_mm2`` labels the fit ``parametric field inadequate``.
E. **Dispersion.** Variance of the trial-level Pearson residuals, and the SD of
   a trial log-gain that would produce the excess over Poisson. Known limitation:
   the estimate is biased low, because the gains and block terms are fitted to
   the same trials (a planted SD of 0.3 comes back as 0.14 to 0.23 in the gate),
   and an excess below Poisson is returned as exactly 0.

Diagnostic A has no power against two hills that merge into one wider hill (flag
rate 0.000 at 12 mm in the gate); :func:`analysis.rf_drivers.encoding_lag.hill_adequacy`
is the held-out test to use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy import ndarray
from scipy import ndimage

from analysis.rf_drivers.encoding_config import DiagnosticSettings
from analysis.rf_drivers.encoding_model import EncodingData, EncodingFit, predicted_counts


@dataclass(frozen=True)
class ResidualMap:
    """Diagnostic A. ``z`` is NaN in cells with too few predicted spikes."""

    u_edges: ndarray
    v_edges: ndarray
    observed: ndarray               # (n_u, n_v) spikes
    predicted: ndarray
    z: ndarray
    n_tested_cells: int
    share_beyond_threshold: float
    largest_patch_mm2: float
    largest_patch_sign: int         # +1: more spikes than predicted; -1: fewer; 0: no patch
    largest_patch_centre_mm: tuple  # (u, v) of the patch centroid; (nan, nan) when no patch
    parametric_field_inadequate: bool


def residual_map(fit: EncodingFit, data: EncodingData, settings: DiagnosticSettings) -> ResidualMap:
    """Diagnostic A for *fit* on *data* (the counts of *data* are the observed ones)."""
    design = data.design(fit.lag_ms)
    if len(design.bin_index) == 0:
        raise ValueError(f"{data.session_id}: no driven bin at lag {fit.lag_ms} ms.")
    cell = settings.residual_cell_mm
    predicted_bins = predicted_counts(fit.x, fit.layout, data, fit.lag_ms)[design.bin_index]
    observed_bins = data.counts[design.bin_index]

    def edges(values: ndarray) -> ndarray:
        low = np.floor(values.min() / cell) * cell
        n_cells = int(np.floor((values.max() - low) / cell)) + 1
        return low + cell * np.arange(n_cells + 1)

    u_edges, v_edges = edges(design.u), edges(design.v)
    iu = np.minimum(((design.u - u_edges[0]) / cell).astype(np.int64), len(u_edges) - 2)
    iv = np.minimum(((design.v - v_edges[0]) / cell).astype(np.int64), len(v_edges) - 2)
    shape = (len(u_edges) - 1, len(v_edges) - 1)
    flat = iu * shape[1] + iv
    observed = np.bincount(flat, weights=observed_bins, minlength=shape[0] * shape[1]).reshape(shape)
    predicted = np.bincount(flat, weights=predicted_bins, minlength=shape[0] * shape[1]).reshape(shape)
    tested = predicted >= settings.residual_min_expected
    n_tested = int(tested.sum())
    if n_tested == 0:
        raise ValueError(
            f"{data.session_id}: no cell of the residual map predicts {settings.residual_min_expected} spikes.")
    z = np.full(shape, np.nan)
    z[tested] = (observed[tested] - predicted[tested]) / np.sqrt(predicted[tested])

    threshold = settings.residual_z_threshold
    best_area, best_sign, best_centre = 0.0, 0, (float("nan"), float("nan"))
    u_mid, v_mid = 0.5 * (u_edges[:-1] + u_edges[1:]), 0.5 * (v_edges[:-1] + v_edges[1:])
    for sign in (1, -1):
        beyond = tested & (sign * np.where(tested, z, 0.0) > threshold)
        labels, n_patches = ndimage.label(beyond)       # 4-connected
        if n_patches == 0:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        largest = int(np.argmax(sizes)) + 1
        area = float(sizes[largest - 1]) * cell * cell
        if area > best_area:
            rows, columns = np.nonzero(labels == largest)
            best_area, best_sign = area, sign
            best_centre = (float(u_mid[rows].mean()), float(v_mid[columns].mean()))
    return ResidualMap(
        u_edges=u_edges, v_edges=v_edges, observed=observed, predicted=predicted, z=z,
        n_tested_cells=n_tested,
        share_beyond_threshold=float((np.abs(z[tested]) > threshold).mean()),
        largest_patch_mm2=best_area, largest_patch_sign=best_sign, largest_patch_centre_mm=best_centre,
        parametric_field_inadequate=bool(best_area > settings.inadequate_patch_mm2))


@dataclass(frozen=True)
class Dispersion:
    """Diagnostic E."""

    n_trials: int
    pearson_variance: float         # 1 for Poisson counts under the fitted model
    trial_log_gain_sd: float        # SD of a trial log gain giving the excess variance; 0 if none


def trial_dispersion(fit: EncodingFit, data: EncodingData) -> Dispersion:
    """Diagnostic E: over-dispersion of the spike totals of the trials."""
    design = data.design(fit.lag_ms)
    used = np.ones(len(data.counts), dtype=bool)
    used[design.excluded_bin_index] = False               # not in the likelihood: not in the residuals
    predicted = predicted_counts(fit.x, fit.layout, data, fit.lag_ms)[used]
    trial = data.covariates.trial[data.bin_stroke][used]
    n_trials = int(data.covariates.trial.max()) + 1
    expected = np.bincount(trial, weights=predicted, minlength=n_trials)
    observed = np.bincount(trial, weights=data.counts[used], minlength=n_trials)
    present = np.bincount(trial, minlength=n_trials) > 0
    expected, observed = expected[present], observed[present]
    if len(expected) < 2:
        raise ValueError(f"{data.session_id}: dispersion needs at least 2 trials, got {len(expected)}.")
    if (expected <= 0).any():
        raise ValueError(f"{data.session_id}: a trial has no predicted spike.")
    pearson = (observed - expected) / np.sqrt(expected)
    # Var(O) = E + sd^2 E^2 for a multiplicative trial gain of small log SD.
    excess = float(np.mean(((observed - expected) ** 2 - expected) / expected ** 2))
    return Dispersion(n_trials=len(expected), pearson_variance=float(pearson.var(ddof=1)),
                      trial_log_gain_sd=float(np.sqrt(max(excess, 0.0))))
