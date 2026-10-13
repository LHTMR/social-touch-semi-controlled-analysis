"""Response lag of a neuron, with and without the single-hill assumption, and a misfit test.

Three tools, all on the stroke frame table
(:mod:`analysis.rf_drivers.io.stroke_frames`):

* **Model-free lag** (:func:`map_lag`). For a candidate lag the contact position
  read that much earlier is binned in square cells; the spikes are described by
  ``rate = gain[level x contactor] * map[cell]`` in the driven bins and a
  constant rate in the off bins (no hill, no width, no orientation). The lag is
  the one whose map predicts held-out trials best (Poisson log-likelihood,
  trials held out in folds). A wrong lag smears the map along the strokes in
  opposite senses for the two stroke directions, so its held-out likelihood is
  lower whatever the shape of the field.
* **Model-based lag** (:func:`model_lag`): the lag profile of the encoding model
  with both width slopes fixed at zero.
* **Adequacy of the single hill** (:func:`hill_adequacy`): held-out
  log-likelihood of the position map minus that of the fitted hill, same folds,
  same lag. A positive difference means a map with no shape assumption predicts
  unseen trials better than the hill: ``single hill not adequate``.

A lag confounds two things: a response time ``tau`` and a constant displacement
``kappa`` along the motion, which acts as a time ``kappa / speed``. Per speed
level the apparent lag is ``tau + kappa / speed``; :func:`decompose_level_lags`
separates the two by least squares over the levels.

Every estimate carries a :class:`LagStatus`; block resampling gives its range
(:func:`block_range`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.rf_drivers.encoding_config import EncodingConfig, LagSettings
from analysis.rf_drivers.encoding_inference import IntervalKind, interval_kind, select_blocks
from analysis.rf_drivers.encoding_model import (
    EncodingData,
    EncodingFit,
    FitStatus,
    SmearMode,
    build_encoding_data,
    fit_encoding_model,
    predicted_counts,
)
from analysis.rf_drivers.io.stroke_frames import STROKE_TABLE_COLUMNS, StrokeFrames


class LagStatus(Enum):
    """Why a lag estimate is, or is not, usable. Only ``OK`` is an estimate."""

    OK = "ok"
    AT_GRID_EDGE = "lag_at_grid_edge"
    FLAT = "criterion_flat_around_optimum"
    TOO_FEW_SPIKES = "too_few_spikes"
    TOO_FEW_STROKES = "too_few_held_out_strokes"
    MODEL_NOT_CONVERGED = "model_fit_not_converged"
    TOO_FEW_LEVELS = "fewer_than_three_usable_speed_levels"


@dataclass(frozen=True)
class LagEstimate:
    status: LagStatus
    lag_ms: float                   # grid value at the optimum; NaN when no criterion could be computed
    lag_interpolated_ms: float      # vertex of the parabola through the optimum and its neighbours; NaN if not OK
    drop: float                     # smaller criterion loss at the two neighbouring lags; NaN at an edge
    criterion: pd.DataFrame         # lag_ms, criterion (higher is better)
    n_spikes: int
    n_strokes: int
    within_drop_low_ms: float = float("nan")    # smallest and largest grid lag whose criterion is within
    within_drop_high_ms: float = float("nan")   # ``min_criterion_drop`` of the optimum: the range a flat optimum allows


def subset_strokes(frames: StrokeFrames, keep: ndarray) -> StrokeFrames:
    """The strokes selected by the boolean mask *keep*, block and trial ids unchanged."""
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (len(frames.strokes),):
        raise ValueError(f"keep must be a boolean mask of length {len(frames.strokes)}.")
    if not keep.any():
        raise ValueError("The mask selects no stroke.")
    strokes = frames.strokes.loc[keep].reset_index(drop=True).copy()
    old_start, n_bins = strokes["bin_start"].to_numpy(), strokes["n_bins"].to_numpy()
    strokes["bin_start"] = np.concatenate([[0], np.cumsum(n_bins)[:-1]])
    order = {trial: i for i, trial in enumerate(dict.fromkeys(strokes["trial"]))}
    strokes["trial"] = [order[trial] for trial in strokes["trial"]]
    counts = np.concatenate([frames.counts[s:s + n] for s, n in zip(old_start, n_bins)])
    return replace(frames, strokes=strokes[list(STROKE_TABLE_COLUMNS)], counts=counts)


def trial_folds(data: EncodingData, n_folds: int) -> ndarray:
    """Fold of every stroke (by trial), or -1 for strokes that are never held out.

    Inside each level x contactor cell the trials go to the folds in turn, so a
    held-out trial always leaves its cell in the training data. A cell with a
    single trial is never held out.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    cov = data.covariates
    folds = np.full(cov.n_strokes, -1, dtype=np.int64)
    for cell in np.unique(cov.cell):
        trials = np.unique(cov.trial[cov.cell == cell])
        if len(trials) < 2:
            continue
        for position, trial in enumerate(trials):
            # Shifted by the cell: the trials of a cell follow the force order, and a fold must not
            # remove one force level from every cell at once.
            folds[(cov.cell == cell) & (cov.trial == trial)] = (position + int(cell)) % n_folds
    return folds


def _cell_index(data: EncodingData, lag_ms: int, cell_mm: float) -> tuple[ndarray, int]:
    design = data.design(lag_ms)
    u_low, u_high, v_low, v_high = data.position_box
    n_u = int(np.floor((u_high - u_low) / cell_mm)) + 1
    n_v = int(np.floor((v_high - v_low) / cell_mm)) + 1
    iu = np.clip(((design.u - u_low) / cell_mm).astype(np.int64), 0, n_u - 1)
    iv = np.clip(((design.v - v_low) / cell_mm).astype(np.int64), 0, n_v - 1)
    return iu * n_v + iv, n_u * n_v


def map_held_out_loglik(data: EncodingData, lag_ms: int, folds: ndarray, settings: LagSettings) -> float:
    """Held-out Poisson log-likelihood (without ``ln y!``) of the position map at *lag_ms*.

    Summed over every bin, driven or off, of the strokes that are held out once,
    so that values at different lags are comparable.
    """
    design, dt, cov = data.design(lag_ms), data.dt_s, data.covariates
    position, n_positions = _cell_index(data, lag_ms, settings.map_cell_mm)
    y = data.counts[design.bin_index]
    gain_cell = cov.cell[design.stroke]
    n_gain = len(cov.cell_labels)
    fold_driven, fold_off = folds[design.stroke], folds[design.off_stroke]
    y_off = data.counts[design.off_bin_index]
    prior = settings.map_prior_spikes
    total = 0.0
    for fold in np.unique(folds[folds >= 0]):
        train, test = fold_driven != fold, fold_driven == fold
        y_train = y[train]
        gain = np.ones(n_gain)
        level = np.ones(n_positions)
        spikes_gain = np.bincount(gain_cell[train], weights=y_train, minlength=n_gain)
        spikes_position = np.bincount(position[train], weights=y_train, minlength=n_positions)
        for _ in range(settings.map_iterations):
            exposure = np.bincount(gain_cell[train], weights=dt * level[position[train]], minlength=n_gain)
            if (exposure <= 0).any():
                raise ValueError(f"{data.session_id}: a level x contactor cell has no training bin at lag {lag_ms} ms.")
            gain = (spikes_gain + prior) / exposure
            exposure = np.bincount(position[train], weights=dt * gain[gain_cell[train]], minlength=n_positions)
            level = (spikes_position + prior) / (exposure + prior)
        expected = dt * gain[gain_cell[test]] * level[position[test]]
        total += float(np.dot(y[test], np.log(expected)) - expected.sum())
        off_train, off_test = fold_off != fold, fold_off == fold
        rate = (y_off[off_train].sum() + prior) / (off_train.sum() + 1.0)      # spikes per off bin
        total += float(y_off[off_test].sum() * np.log(rate) - rate * off_test.sum())
    return total


def _finish(lags: ndarray, criterion: ndarray, min_drop: float, max_width_ms: float, n_spikes: int,
            n_strokes: int) -> LagEstimate:
    """Status and estimate from a criterion over the lag grid (higher is better).

    ``AT_GRID_EDGE`` when the optimum is the first or last lag. ``FLAT`` when
    the lags within *min_drop* of the optimum span more than *max_width_ms* or
    reach an edge of the grid: the criterion does not single out a lag, and the
    span (``within_drop_low_ms`` to ``within_drop_high_ms``) is what can be
    reported. Otherwise ``OK`` with the vertex of the parabola through the
    optimum and its two neighbours.
    """
    table = pd.DataFrame({"lag_ms": lags, "criterion": criterion})
    best = int(np.argmax(criterion))
    close = lags[criterion >= criterion[best] - min_drop]
    within = (float(close.min()), float(close.max()))
    if best in (0, len(lags) - 1):
        return LagEstimate(LagStatus.AT_GRID_EDGE, float(lags[best]), float("nan"), float("nan"), table,
                           n_spikes, n_strokes, *within)
    left, centre, right = criterion[best - 1], criterion[best], criterion[best + 1]
    drop = float(min(centre - left, centre - right))
    if within[1] - within[0] > max_width_ms or within[0] == lags[0] or within[1] == lags[-1]:
        return LagEstimate(LagStatus.FLAT, float(lags[best]), float("nan"), drop, table, n_spikes, n_strokes,
                           *within)
    step = float(lags[best + 1] - lags[best])
    if not np.isclose(lags[best] - lags[best - 1], step):
        raise ValueError("The lag grid must be evenly spaced around the optimum.")
    vertex = lags[best] + 0.5 * step * (left - right) / (left - 2.0 * centre + right)
    return LagEstimate(LagStatus.OK, float(lags[best]), float(vertex), drop, table, n_spikes, n_strokes, *within)


def _empty(status: LagStatus, n_spikes: int, n_strokes: int) -> LagEstimate:
    return LagEstimate(status, float("nan"), float("nan"), float("nan"),
                       pd.DataFrame({"lag_ms": [], "criterion": []}), n_spikes, n_strokes)


def map_lag(frames: StrokeFrames, settings: EncodingConfig) -> LagEstimate:
    """Model-free lag: the grid value whose position map has the largest held-out log-likelihood."""
    rules = settings.lag
    data = build_encoding_data(frames, rules.grid_ms)
    folds = trial_folds(data, rules.n_folds)
    n_spikes, n_held_out = int(data.counts.sum()), int((folds >= 0).sum())
    if n_spikes < rules.min_spikes:
        return _empty(LagStatus.TOO_FEW_SPIKES, n_spikes, n_held_out)
    if n_held_out < rules.min_strokes or len(np.unique(folds[folds >= 0])) < 2:
        return _empty(LagStatus.TOO_FEW_STROKES, n_spikes, n_held_out)
    lags = np.array(sorted(data.designs))
    criterion = np.array([map_held_out_loglik(data, int(lag), folds, rules) for lag in lags])
    return _finish(lags, criterion, rules.min_criterion_drop, rules.max_within_drop_width_ms, n_spikes, n_held_out)


def model_lag(frames: StrokeFrames, settings: EncodingConfig, rng: np.random.Generator
              ) -> tuple[LagEstimate, EncodingFit]:
    """Model-based lag: profile of the single-hill model (no smear, width slopes fixed at zero)."""
    rules = settings.lag
    data = build_encoding_data(frames, rules.grid_ms)
    n_spikes = int(data.counts.sum())
    if n_spikes < rules.min_spikes:
        raise ValueError(f"{frames.session_id}: {n_spikes} spikes, fewer than lag.min_spikes = {rules.min_spikes}.")
    fit = fit_encoding_model(data, settings, smear=SmearMode.ZERO, rng=rng,
                             fixed={"gamma_u": 0.0, "gamma_v": 0.0})
    profile = fit.lag_profile
    estimate = _finish(profile["lag_ms"].to_numpy(), -profile["objective"].to_numpy(), rules.min_criterion_drop,
                       rules.max_within_drop_width_ms, n_spikes, data.covariates.n_strokes)
    if fit.status is not FitStatus.CONVERGED:
        estimate = replace(estimate, status=LagStatus.MODEL_NOT_CONVERGED, lag_ms=float("nan"),
                           lag_interpolated_ms=float("nan"))
    return estimate, fit


class RangeStatus(Enum):
    """Whether a block range could be given."""

    OK = "ok"
    TOO_FEW_BLOCKS = "too_few_blocks_for_resampling"
    TOO_FEW_USABLE = "too_few_usable_resamples"


@dataclass(frozen=True)
class BlockRange:
    kind: IntervalKind
    low: float
    high: float
    n_resamples: int
    n_used: int                     # resamples whose status is OK
    lags: tuple                     # interpolated lags of the used resamples
    status: RangeStatus = RangeStatus.OK


def block_range(frames: StrokeFrames, settings: EncodingConfig, estimator: Callable[[StrokeFrames], LagEstimate],
                rng: np.random.Generator, n_bootstrap: int) -> BlockRange:
    """Range of a lag estimator under block resampling (design 4.5).

    Block bootstrap (central interval of ``inference.reference_central_mass``)
    with at least ``block_bootstrap_min_blocks`` blocks, leave-one-block-out
    minimum to maximum with at least ``leave_one_block_out_min_blocks``, else
    no range. The lag is re-estimated from scratch in every resample. A
    resample whose estimate is not ``OK`` (grid edge, flat, not converged) never
    enters the range: a leave-one-block-out range needs every resample, a
    bootstrap interval at least ``inference.min_usable_refit_share`` of them;
    otherwise no range is given and the status says so.
    """
    blocks = sorted(frames.strokes["block_order_id"].unique())
    kind = interval_kind(len(blocks), settings.inference)
    if kind is IntervalKind.NONE:
        return BlockRange(kind, float("nan"), float("nan"), 0, 0, (), RangeStatus.TOO_FEW_BLOCKS)
    if kind is IntervalKind.BLOCK_BOOTSTRAP:
        if n_bootstrap < 2:
            raise ValueError(f"n_bootstrap must be >= 2, got {n_bootstrap}.")
        draws = [[blocks[j] for j in rng.integers(0, len(blocks), size=len(blocks))] for _ in range(n_bootstrap)]
    else:
        draws = [[b for b in blocks if b != left_out] for left_out in blocks]
    lags = []
    for draw in draws:
        estimate = estimator(select_blocks(frames, draw))
        if estimate.status is LagStatus.OK:
            lags.append(estimate.lag_interpolated_ms)
    needed = (len(draws) if kind is IntervalKind.LEAVE_ONE_BLOCK_OUT
              else max(2, int(np.ceil(settings.inference.min_usable_refit_share * len(draws)))))
    if len(lags) < needed:
        return BlockRange(kind, float("nan"), float("nan"), len(draws), len(lags), tuple(lags),
                          RangeStatus.TOO_FEW_USABLE)
    if kind is IntervalKind.BLOCK_BOOTSTRAP:
        tail = 100.0 * (1.0 - settings.inference.reference_central_mass) / 2.0
        low, high = np.percentile(lags, [tail, 100.0 - tail])
    else:
        low, high = min(lags), max(lags)
    return BlockRange(kind, float(low), float(high), len(draws), len(lags), tuple(lags))


def decompose_level_lags(lags_ms: ndarray, mean_inverse_speed_s_mm: ndarray) -> tuple[float, float]:
    """Least squares of ``lag = tau + kappa / speed`` over speed levels: ``(tau ms, kappa mm)``.

    Needs at least three levels with distinct mean inverse speeds.
    """
    lags_ms = np.asarray(lags_ms, dtype=np.float64)
    x = 1000.0 * np.asarray(mean_inverse_speed_s_mm, dtype=np.float64)        # ms per mm
    if lags_ms.shape != x.shape or lags_ms.ndim != 1 or len(lags_ms) < 3:
        raise ValueError("decompose_level_lags needs at least three levels.")
    if not np.isfinite(lags_ms).all() or not np.isfinite(x).all() or np.ptp(x) <= 0:
        raise ValueError("Level lags and inverse speeds must be finite, with distinct inverse speeds.")
    kappa, tau = np.polyfit(x, lags_ms, 1)
    return float(tau), float(kappa)


# ---------------------------------------------------------------------------
# Adequacy of the single hill
# ---------------------------------------------------------------------------

class AdequacyVerdict(Enum):
    ADEQUATE = "single hill adequate"
    NOT_ADEQUATE = "single hill not adequate"
    #: The trials cannot be held out without removing a block, a force level or a
    #: level x contactor cell from the training data (too few trials).
    NOT_TESTABLE = "not testable: too few trials to hold out"


@dataclass(frozen=True)
class HillAdequacy:
    lag_ms: int
    map_loglik: float               # held-out, position map
    hill_loglik: float              # held-out, single-hill model
    difference: float               # map minus hill; positive: the map predicts better
    difference_per_spike: float
    n_held_out_spikes: int
    n_folds: int
    n_fold_fits_not_converged: int
    verdict: AdequacyVerdict

    @property
    def single_hill_adequate(self) -> bool:
        return self.verdict is AdequacyVerdict.ADEQUATE


def hill_adequacy(frames: StrokeFrames, fit: EncodingFit, settings: EncodingConfig,
                  rng: np.random.Generator) -> HillAdequacy:
    """Held-out comparison of the fitted single-hill model with the position map, at the lag of *fit*.

    The hill is refitted on the training trials of each fold (same variant and
    fixed parameters as *fit*, its lag, warm-started from it) and scored on the
    held-out trials; the map is trained and scored on the same folds. The hill
    is ``adequate`` when it predicts the held-out spikes at least as well as the map.
    When holding out a fold would remove a block, a force level or a cell from the
    training data, or fewer than two folds exist, the verdict is ``NOT_TESTABLE``.

    Measured on planted data (40 replicates per session and case, 9 sessions):
    false ``not adequate`` on a true single hill 0.050 (0.000 to 0.175 by session);
    two hills 12 mm apart flagged in 0.044, 20 mm apart in 0.100. The test has no
    power against hills that merge into one wider hill: ``adequate`` certifies
    nothing, ``not adequate`` is evidence.
    """
    rules = settings.lag
    data = build_encoding_data(frames, (fit.lag_ms,))
    folds = trial_folds(data, rules.n_folds)
    used = np.unique(folds[folds >= 0])
    cov = data.covariates
    untestable = len(used) < 2 or any(
        set(values[folds != fold]) != set(values)
        for fold in used for values in (cov.cell, cov.force, cov.block))
    if untestable:
        return HillAdequacy(
            lag_ms=int(fit.lag_ms), map_loglik=float("nan"), hill_loglik=float("nan"), difference=float("nan"),
            difference_per_spike=float("nan"), n_held_out_spikes=0, n_folds=len(used),
            n_fold_fits_not_converged=0, verdict=AdequacyVerdict.NOT_TESTABLE)
    fold_settings = replace(settings, fit=replace(settings.fit, n_starts=2))
    held_out = folds[data.bin_stroke].copy()
    held_out[data.design(fit.lag_ms).excluded_bin_index] = -1      # not in the likelihood of either model
    hill_loglik, not_converged = 0.0, 0
    for fold in used:
        training = build_encoding_data(subset_strokes(frames, folds != fold), (fit.lag_ms,))
        if (training.covariates.cell_labels != data.covariates.cell_labels
                or training.covariates.force_labels != data.covariates.force_labels
                or training.covariates.block_labels != data.covariates.block_labels):
            raise ValueError(f"{frames.session_id}: fold {fold} removes a block, force or cell from the training data.")
        refit = fit_encoding_model(training, fold_settings, smear=fit.smear, rng=rng, fixed=dict(fit.fixed),
                                   fixed_lag_ms=fit.lag_ms, warm_start=fit.x)
        not_converged += int(refit.status is not FitStatus.CONVERGED)
        expected = predicted_counts(refit.x, refit.layout, data, fit.lag_ms)[held_out == fold]
        observed = data.counts[held_out == fold]
        hill_loglik += float(np.dot(observed, np.log(expected)) - expected.sum())
    map_loglik = map_held_out_loglik(data, fit.lag_ms, folds, rules)
    n_spikes = int(data.counts[held_out >= 0].sum())
    if n_spikes == 0:
        raise ValueError(f"{frames.session_id}: no spike in the held-out trials.")
    difference = map_loglik - hill_loglik
    return HillAdequacy(
        lag_ms=int(fit.lag_ms), map_loglik=map_loglik, hill_loglik=hill_loglik, difference=difference,
        difference_per_spike=difference / n_spikes, n_held_out_spikes=n_spikes, n_folds=len(used),
        n_fold_fits_not_converged=not_converged,
        verdict=AdequacyVerdict.ADEQUATE if difference <= 0.0 else AdequacyVerdict.NOT_ADEQUATE)


def level_lags(frames: StrokeFrames, settings: EncodingConfig) -> pd.DataFrame:
    """Model-free lag of every instructed speed level: level, status, lag, mean inverse speed, counts."""
    rows = []
    for level in sorted(frames.strokes["speed_instructed_cm_s"].unique()):
        member = (frames.strokes["speed_instructed_cm_s"] == level).to_numpy()
        estimate = map_lag(subset_strokes(frames, member), settings)
        rows.append({"level_cm_s": float(level), "status": estimate.status.value, "lag_ms": estimate.lag_ms,
                     "lag_interpolated_ms": estimate.lag_interpolated_ms, "drop": estimate.drop,
                     "mean_inverse_speed_s_mm": float((1.0 / frames.strokes.loc[member, "speed_mm_s"]).mean()),
                     "n_strokes": int(member.sum()), "n_spikes": estimate.n_spikes,
                     "n_blocks": int(frames.strokes.loc[member, "block_order_id"].nunique())})
    return pd.DataFrame(rows)


def constant_time_lag(frames: StrokeFrames, settings: EncodingConfig) -> tuple[LagEstimate, float]:
    """``tau`` of ``lag(level) = tau + kappa / speed`` over the usable levels, and ``kappa`` (mm).

    The returned estimate has status ``TOO_FEW_LEVELS`` (and NaN) with fewer
    than three levels whose own lag is ``OK``.
    """
    table = level_lags(frames, settings)
    usable = table.loc[table["status"] == LagStatus.OK.value]
    n_spikes, n_strokes = int(frames.counts.sum()), len(frames.strokes)
    if len(usable) < 3:
        return _empty(LagStatus.TOO_FEW_LEVELS, n_spikes, n_strokes), float("nan")
    tau, kappa = decompose_level_lags(usable["lag_interpolated_ms"].to_numpy(),
                                      usable["mean_inverse_speed_s_mm"].to_numpy())
    estimate = LagEstimate(LagStatus.OK, float("nan"), tau, float(usable["drop"].min()),
                           pd.DataFrame({"lag_ms": [], "criterion": []}), n_spikes, n_strokes)
    return estimate, kappa


# ---------------------------------------------------------------------------
# What a reader may do with a latency, and with an adequacy outcome
# ---------------------------------------------------------------------------

class SupportLevel(Enum):
    """How far the validation on planted data supports a latency estimate."""

    SUPPORTED_WITH_BLOCK_RANGE = "supported_with_block_range"
    #: A block range exists, but the planted-data validation of the session does not show that such a
    #: range can be relied on in every scenario without a shift. Point estimate and range stay in the table.
    BLOCK_RANGE_NOT_VALIDATED = "block_range_not_validated"
    POINT_ONLY = "point_only"
    WEAK = "weak"
    NOT_SUPPORTED = "not_supported"
    #: The method has no validation of its own on that session (direction and level splits,
    #: constant-time intercept, model profile).
    NOT_VALIDATED = "not_validated"


#: Said beside every effective latency: what the number contains.
LATENCY_CONTENT = ("delay plus any shift of the field along the motion (a shift s lengthens the value by "
                   "s / speed); the two are not separated")


@dataclass(frozen=True)
class ScenarioValidation:
    """What the planted-data validation of one session measured in one scenario."""

    n_replicates: int
    n_with_range: int
    range_coverage: float           # share of the ranges that hold the planted delay; NaN without any range
    lag_sd_ms: float                # SD of the recovered delay; NaN with fewer than two estimates

    def __post_init__(self) -> None:
        if self.n_replicates < 1 or not 0 <= self.n_with_range <= self.n_replicates:
            raise ValueError(f"Need n_replicates >= 1 and 0 <= n_with_range <= n_replicates, got "
                             f"{self.n_replicates}, {self.n_with_range}.")
        if self.n_with_range > 0 and not 0.0 <= self.range_coverage <= 1.0:
            raise ValueError(f"range_coverage must be in [0, 1] when a range exists, got {self.range_coverage}.")


def support_level(status: LagStatus, range_status: RangeStatus, validation_sd_ms: float,
                  validation_ok_share: float, no_shift: Mapping[str, ScenarioValidation], *,
                  max_sd_supported_ms: float, max_sd_weak_ms: float, min_ok_share: float,
                  no_shift_scenarios: tuple[str, ...], min_range_share: float, min_range_coverage: float,
                  ) -> tuple[SupportLevel, str]:
    """Support of one estimate, from its own status and the session's validation on planted data.

    ``validation_sd_ms`` and ``validation_ok_share`` are those of the planted single hill.
    ``NOT_SUPPORTED`` when the estimate is not ``OK``, when fewer than *min_ok_share* of the
    single-hill replicates gave an estimate, or when their SD exceeds *max_sd_weak_ms*; ``WEAK``
    when that SD lies between the two limits; ``POINT_ONLY`` when the estimate has no block range.
    An estimate with a block range is ``SUPPORTED_WITH_BLOCK_RANGE`` only if, in every scenario of
    *no_shift_scenarios* (``no_shift`` must hold each of them, or this raises), a range was
    obtained in at least *min_range_share* of the replicates, it held the planted delay in at least
    *min_range_coverage* of those, and the SD of the recovered delay is at most *max_sd_weak_ms*;
    otherwise ``BLOCK_RANGE_NOT_VALIDATED``. Returns the level and the reason in words.
    """
    if not 0 < max_sd_supported_ms < max_sd_weak_ms or not 0 < min_ok_share <= 1:
        raise ValueError("Need 0 < max_sd_supported_ms < max_sd_weak_ms and 0 < min_ok_share <= 1.")
    if not 0 < min_range_share <= 1 or not 0 < min_range_coverage <= 1 or len(no_shift_scenarios) == 0:
        raise ValueError("Need min_range_share and min_range_coverage in (0, 1] and at least one no-shift scenario.")
    missing = [name for name in no_shift_scenarios if name not in no_shift]
    if missing:
        raise ValueError(f"The validation of the session lacks the scenario(s) {missing}.")
    if status is not LagStatus.OK:
        return SupportLevel.NOT_SUPPORTED, f"no estimate: {status.value}"
    if not np.isfinite(validation_ok_share) or not np.isfinite(validation_sd_ms):
        raise ValueError("The validation of the session is missing or not finite.")
    if validation_ok_share < min_ok_share:
        return SupportLevel.NOT_SUPPORTED, (
            f"planted lag gave an estimate in {validation_ok_share:.2f} of the replicates (< {min_ok_share})")
    if validation_sd_ms > max_sd_weak_ms:
        return SupportLevel.NOT_SUPPORTED, f"planted-lag SD {validation_sd_ms:.1f} ms (> {max_sd_weak_ms:g})"
    if validation_sd_ms > max_sd_supported_ms:
        return SupportLevel.WEAK, f"planted-lag SD {validation_sd_ms:.1f} ms (> {max_sd_supported_ms:g})"
    if range_status is not RangeStatus.OK:
        return SupportLevel.POINT_ONLY, (
            f"planted-lag SD {validation_sd_ms:.1f} ms; no block range ({range_status.value})")
    failures = []
    for name in no_shift_scenarios:
        check = no_shift[name]
        share = check.n_with_range / check.n_replicates
        if share < min_range_share:
            failures.append(f"{name}: a range in {check.n_with_range} of {check.n_replicates} runs "
                            f"(< {min_range_share:g})")
        elif check.range_coverage < min_range_coverage:
            failures.append(f"{name}: the range holds the planted delay in {check.range_coverage:.2f} of "
                            f"{check.n_with_range} runs (< {min_range_coverage:g})")
        elif not np.isfinite(check.lag_sd_ms):
            raise ValueError(f"The validation scenario {name!r} has ranges but no SD of the recovered delay.")
        elif check.lag_sd_ms > max_sd_weak_ms:
            failures.append(f"{name}: planted-lag SD {check.lag_sd_ms:.1f} ms (> {max_sd_weak_ms:g})")
    if failures:
        return SupportLevel.BLOCK_RANGE_NOT_VALIDATED, "block range given but not validated; " + "; ".join(failures)
    return SupportLevel.SUPPORTED_WITH_BLOCK_RANGE, (
        f"planted-lag SD {validation_sd_ms:.1f} ms; block range given and validated in "
        f"{', '.join(no_shift_scenarios)}")


class ReportedAdequacy(Enum):
    """The verdict that may be written for a neuron, given the measured power of the test."""

    ADEQUATE = "single_hill_adequate"
    NOT_ADEQUATE = "single_hill_not_adequate"
    NOT_TESTABLE = "not_testable_too_few_trials"
    #: The test did not flag the neuron, but it flags planted two-hill fields too rarely for
    #: that to mean anything.
    NOT_ASSESSABLE_LOW_POWER = "not_assessable_low_power"


def reported_adequacy(outcome: AdequacyVerdict, detection_rates: dict, min_detection_rate: float
                      ) -> ReportedAdequacy:
    """Verdict to report. An unflagged neuron is ``ADEQUATE`` only if the test detects planted misfit.

    *detection_rates* maps a planted misfit to the rate at which the test flagged it; all of them
    must reach *min_detection_rate* for "not flagged" to be read as "adequate".
    """
    if not detection_rates:
        raise ValueError("reported_adequacy needs the measured detection rates of the test.")
    if not all(0.0 <= rate <= 1.0 for rate in detection_rates.values()) or not 0 < min_detection_rate <= 1:
        raise ValueError("Detection rates and min_detection_rate must be rates.")
    if outcome is AdequacyVerdict.NOT_TESTABLE:
        return ReportedAdequacy.NOT_TESTABLE
    if outcome is AdequacyVerdict.NOT_ADEQUATE:
        return ReportedAdequacy.NOT_ADEQUATE
    if min(detection_rates.values()) < min_detection_rate:
        return ReportedAdequacy.NOT_ASSESSABLE_LOW_POWER
    return ReportedAdequacy.ADEQUATE
