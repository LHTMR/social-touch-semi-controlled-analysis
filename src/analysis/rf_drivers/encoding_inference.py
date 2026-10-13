"""Uncertainty of the encoding model with the block as the resampling unit (design 4.5).

* 7 blocks or more: block bootstrap, percentile interval.
* 3 to 6 blocks: leave-one-block-out range (not a confidence interval).
* 1 or 2 blocks: no block-level uncertainty.

For the two slopes there is in addition a model-based reference distribution:
data sets simulated from the fitted model with both slopes set to zero, on the
session's own trajectories, with a trial gain noise, each refitted. The observed
estimate is placed in that distribution. It is a calibration under the model's
assumptions, and the simulation gate found it wanting: it omits the variance of
the lag (held at the fit's), of the starts (the generating parameters) and of the
block terms (those of one fit), and the rejection rate under the null depends on
which fit anchors it. No statement on the width slopes rests on it
(``speed-slope not calibrated``).

Every block refit re-estimates the lag over the whole grid. A refit that does not
converge is kept in the returned table with its status and left out of every
interval. A value that sits on a bound (or a lag on the edge of its grid) is not
an estimate and never enters an interval. An interval is given only when enough
refits are usable (``inference.min_usable_refit_share``; every refit for a
leave-one-block-out range). No interval is given for the two width slopes: the
simulation gate found no calibrated statement on them (``not_calibrated``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.rf_drivers.encoding_config import EncodingConfig, InferenceSettings
from analysis.rf_drivers.encoding_model import (
    EncodingData,
    EncodingFit,
    FitStatus,
    build_encoding_data,
    fit_encoding_model,
    simulate_counts,
)
from analysis.rf_drivers.io.stroke_frames import STROKE_TABLE_COLUMNS, StrokeFrames

#: Estimates carried through every resampling table.
REPORTED_PARAMETERS: tuple[str, ...] = (
    "mu_u_mm", "mu_v_mm", "s_u0_mm", "s_v0_mm", "gamma_u", "gamma_v", "theta_deg", "baseline_hz",
    "kappa_mm", "lag_ms", "smear_ms",
)


#: Reported parameter -> the optimiser parameter whose bound makes it a non-estimate.
BOUND_OF: dict = {
    "mu_u_mm": "mu_u", "mu_v_mm": "mu_v", "s_u0_mm": "ln_su0", "s_v0_mm": "ln_sv0", "gamma_u": "gamma_u",
    "gamma_v": "gamma_v", "theta_deg": "theta", "baseline_hz": "ln_b", "kappa_mm": "kappa", "smear_ms": "ln_T",
}
#: Parameters on which the gate allows no calibrated statement: no interval is written for them.
NOT_CALIBRATED: tuple[str, ...] = ("gamma_u", "gamma_v")
NOT_CALIBRATED_LABEL = "not_calibrated"
INSUFFICIENT_LABEL = "too_few_usable_refits"


class IntervalKind(Enum):
    BLOCK_BOOTSTRAP = "block_bootstrap_percentile_interval"
    LEAVE_ONE_BLOCK_OUT = "leave_one_block_out_range"
    NONE = "no_block_level_uncertainty_available"


def interval_kind(n_blocks: int, settings: InferenceSettings) -> IntervalKind:
    """Which interval the number of stroke blocks allows."""
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
    if n_blocks >= settings.block_bootstrap_min_blocks:
        return IntervalKind.BLOCK_BOOTSTRAP
    if n_blocks >= settings.leave_one_block_out_min_blocks:
        return IntervalKind.LEAVE_ONE_BLOCK_OUT
    return IntervalKind.NONE


def select_blocks(frames: StrokeFrames, blocks: list) -> StrokeFrames:
    """The strokes of *blocks*, in that order; a block listed twice becomes two blocks.

    The copies get new block ids (1, 2, ... in the order of *blocks*), so each
    carries its own block terms in a refit. The 1 kHz arrays are shared.
    """
    if len(blocks) == 0:
        raise ValueError("select_blocks needs at least one block.")
    available = set(frames.strokes["block_order_id"])
    parts = []
    for new_id, block in enumerate(blocks, start=1):
        if block not in available:
            raise ValueError(f"Block {block!r} is not in the frame table ({sorted(available)}).")
        part = frames.strokes.loc[frames.strokes["block_order_id"] == block].copy()
        part["block_order_id"] = new_id
        parts.append(part)
    strokes = pd.concat(parts, ignore_index=True)
    trial_keys = list(zip(strokes["block_order_id"], strokes["trial_id"]))
    order = {key: i for i, key in enumerate(dict.fromkeys(trial_keys))}
    strokes["trial"] = [order[key] for key in trial_keys]
    old_start = strokes["bin_start"].to_numpy()
    n_bins = strokes["n_bins"].to_numpy()
    strokes["bin_start"] = np.concatenate([[0], np.cumsum(n_bins)[:-1]])
    counts = np.concatenate([frames.counts[s:s + n] for s, n in zip(old_start, n_bins)])
    return replace(frames, strokes=strokes[list(STROKE_TABLE_COLUMNS)], counts=counts)


def _row(fit: EncodingFit, **extra) -> dict:
    parameters = fit.parameters
    lags = fit.lag_profile["lag_ms"].to_numpy()
    return {**extra, "status": fit.status.value, **{name: parameters[name] for name in REPORTED_PARAMETERS},
            "at_bound": "/".join(fit.at_bound), "n_lags_profiled": len(lags),
            "lag_on_grid_edge": bool(len(lags) > 1 and fit.lag_ms in (lags.min(), lags.max()))}


def _refit_blocks(frames: StrokeFrames, blocks: list, fit: EncodingFit, settings: EncodingConfig,
                  rng: np.random.Generator) -> EncodingFit:
    data = build_encoding_data(select_blocks(frames, blocks), tuple(settings.model.lag_grid_ms))
    held = {name: value for name, value in fit.fixed.items()}
    # The lag is profiled again: a refit at the fit's lag would give the lag no interval.
    return fit_encoding_model(data, settings, smear=fit.smear, rng=rng, fixed=held)


def block_bootstrap(frames: StrokeFrames, fit: EncodingFit, settings: EncodingConfig,
                    rng: np.random.Generator, n_replicates: int) -> pd.DataFrame:
    """Refits on blocks drawn with replacement, the lag profiled again in each. One row per replicate."""
    fit.require_converged()
    blocks = sorted(frames.strokes["block_order_id"].unique())
    kind = interval_kind(len(blocks), settings.inference)
    if kind is not IntervalKind.BLOCK_BOOTSTRAP:
        raise ValueError(f"{frames.session_id}: {len(blocks)} blocks allow only {kind.value}.")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}.")
    rows = []
    for replicate in range(n_replicates):
        draw = [blocks[j] for j in rng.integers(0, len(blocks), size=len(blocks))]
        refit = _refit_blocks(frames, draw, fit, settings, rng)
        rows.append(_row(refit, replicate=replicate, blocks="/".join(str(b) for b in draw)))
    return pd.DataFrame(rows)


def leave_one_block_out(frames: StrokeFrames, fit: EncodingFit, settings: EncodingConfig,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Refits with each block left out in turn, the lag profiled again in each. One row per left-out block."""
    fit.require_converged()
    blocks = sorted(frames.strokes["block_order_id"].unique())
    if len(blocks) < 2:
        raise ValueError(f"{frames.session_id}: leave-one-block-out needs at least 2 blocks.")
    rows = []
    for left_out in blocks:
        refit = _refit_blocks(frames, [b for b in blocks if b != left_out], fit, settings, rng)
        rows.append(_row(refit, left_out_block=left_out))
    return pd.DataFrame(rows)


def summarise_refits(refits: pd.DataFrame, kind: IntervalKind, central_mass: float,
                     min_usable_share: float) -> pd.DataFrame:
    """Per parameter: interval kind, bounds, and how many refits entered.

    Percentiles for the block bootstrap, minimum and maximum for the
    leave-one-block-out range. A refit is usable for a parameter when it
    converged and that parameter is not on a bound (for the lag: not on the edge
    of its grid). The bootstrap needs at least *min_usable_share* of the refits,
    the leave-one-block-out range every one of them; otherwise the row carries
    ``too_few_usable_refits`` and no bounds. The width slopes carry
    ``not_calibrated`` and no bounds.
    """
    if kind is IntervalKind.NONE:
        raise ValueError("No interval is defined for IntervalKind.NONE.")
    for column in ("status", "at_bound", "lag_on_grid_edge", *REPORTED_PARAMETERS):
        if column not in refits.columns:
            raise ValueError(f"Refit table lacks column {column!r}.")
    if len(refits) < 2:
        raise ValueError(f"{len(refits)} refit(s): no interval can be given.")
    converged = (refits["status"] == FitStatus.CONVERGED.value).to_numpy()
    on_bound = [set(str(names).split("/")) if isinstance(names, str) else set() for names in refits["at_bound"]]
    needed = (len(refits) if kind is IntervalKind.LEAVE_ONE_BLOCK_OUT
              else max(2, int(np.ceil(min_usable_share * len(refits)))))
    tail = 100.0 * (1.0 - central_mass) / 2.0
    rows = []
    for name in REPORTED_PARAMETERS:
        base = {"parameter": name, "n_refits": len(refits)}
        if name in NOT_CALIBRATED:
            rows.append({**base, "interval_kind": NOT_CALIBRATED_LABEL, "low": np.nan, "high": np.nan,
                         "n_refits_used": 0})
            continue
        if name == "lag_ms":
            usable = converged & ~refits["lag_on_grid_edge"].to_numpy(dtype=bool)
        else:
            usable = converged & np.array([BOUND_OF[name] not in names for names in on_bound])
        values = refits.loc[usable, name].to_numpy(dtype=np.float64)
        if len(values) < needed:
            rows.append({**base, "interval_kind": INSUFFICIENT_LABEL, "low": np.nan, "high": np.nan,
                         "n_refits_used": len(values)})
            continue
        if kind is IntervalKind.BLOCK_BOOTSTRAP:
            low, high = np.percentile(values, [tail, 100.0 - tail])
        else:
            low, high = values.min(), values.max()
        rows.append({**base, "interval_kind": kind.value, "low": float(low), "high": float(high),
                     "n_refits_used": len(values)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model-based reference distribution of the slopes
# ---------------------------------------------------------------------------

def null_parameters(fit: EncodingFit) -> ndarray:
    """The fitted optimiser vector with both width slopes set to zero."""
    x = fit.x.copy()
    x[fit.layout.index["gamma_u"]] = 0.0
    x[fit.layout.index["gamma_v"]] = 0.0
    return x


def reference_distribution(fit: EncodingFit, data: EncodingData, settings: EncodingConfig,
                           rng: np.random.Generator, n_replicates: int,
                           trial_log_gain_sd: float) -> pd.DataFrame:
    """Slope estimates on data simulated from *fit* with the slopes at zero.

    Every data set is drawn on the trajectories of *data* at the fitted lag,
    with an independent Gaussian log gain per trial of SD *trial_log_gain_sd*,
    and refitted at that lag from the generating parameters plus the usual
    cold starts. The lag is not re-estimated: the reference is conditional on it.
    """
    fit.require_converged()
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}.")
    if not trial_log_gain_sd >= 0:
        raise ValueError(f"trial_log_gain_sd must be >= 0, got {trial_log_gain_sd}.")
    generating = null_parameters(fit)
    for name in ("gamma_u", "gamma_v"):
        if name in fit.fixed and fit.fixed[name] != 0.0:
            raise ValueError(f"{name} is fixed at {fit.fixed[name]} in the fit; the null sets it to 0.")
    trial = data.covariates.trial
    n_trials = int(trial.max()) + 1
    rows = []
    for replicate in range(n_replicates):
        gain = rng.normal(0.0, trial_log_gain_sd, size=n_trials)[trial]
        counts = simulate_counts(generating, fit.layout, data, fit.lag_ms, rng, stroke_log_gain=gain)
        refit = fit_encoding_model(data.with_counts(counts), settings, smear=fit.smear, rng=rng,
                                   fixed=dict(fit.fixed), fixed_lag_ms=fit.lag_ms, warm_start=generating)
        rows.append(_row(refit, replicate=replicate))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ReferenceInterval:
    low: float
    high: float
    n_used: int
    order: int                      # the interval is [k-th smallest, k-th largest]
    expected_coverage: float


def reference_interval(values: ndarray, central_mass: float) -> ReferenceInterval:
    """Prediction interval ``[x_(k), x_(n+1-k)]`` of a further draw, with ``k = (n + 1)(1 - mass) / 2``.

    Its expected coverage is exactly ``1 - 2k / (n + 1)`` for exchangeable
    draws, so no finite-sample correction is needed. ``k`` must be a whole
    number >= 1: choose ``n`` accordingly (39, 79, 119, 159, 199 for mass 0.95).
    """
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Reference values must be a finite 1-D array.")
    n = len(values)
    k_exact = (n + 1) * (1.0 - central_mass) / 2.0
    k = int(round(k_exact))
    if k < 1 or abs(k_exact - k) > 1e-9:
        raise ValueError(
            f"{n} reference values do not give an exact {central_mass} interval: "
            f"(n + 1)(1 - mass) / 2 = {k_exact:.4g} must be a whole number >= 1.")
    return ReferenceInterval(low=float(values[k - 1]), high=float(values[n - k]), n_used=n, order=k,
                             expected_coverage=1.0 - 2.0 * k / (n + 1))


def usable_reference_size(n_converged: int, central_mass: float) -> int:
    """Largest ``n <= n_converged`` for which :func:`reference_interval` is exact; raises if none."""
    step = 2.0 / (1.0 - central_mass)
    k = int(np.floor((n_converged + 1) / step + 1e-9))
    if k < 1:
        raise ValueError(f"{n_converged} converged reference fits are too few for a {central_mass} interval.")
    return int(round(k * step)) - 1


def outside_reference(estimate: float, interval: ReferenceInterval) -> bool:
    """True when *estimate* lies outside the reference interval ('rejection' of design 9.2)."""
    if not np.isfinite(estimate):
        raise ValueError(f"Estimate {estimate} is not finite.")
    return bool(estimate < interval.low or estimate > interval.high)
