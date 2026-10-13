"""Touch-level encoding model of one neuron (design 4.2 to 4.4).

Spike counts in bins of ``dt`` are Poisson with rate, in bin ``k`` of stroke ``i``::

    lambda_k = b + G_i * exp(-q_k / 2)                                (driven bins)
    lambda_k = b                                                      (off bins: no contact)
    excluded bins (tracker dropout, or lagged row before the stroke) do not enter the likelihood
    q_k      = a_k^2 / (s_u,i^2 + rho_k^2 + (speed_i T)^2) + c_k^2 / (s_v,i^2 + rho_k^2)
    (a_k, c_k) = R(theta) (x(t_k - tau) - mu - delta_block(i) - kappa * motion_i)
    s_u,i    = s_u0 * 2^(gamma_u z_i),   s_v,i = s_v0 * 2^(gamma_v z_i)
    ln G_i   = g[level, contactor] + f[force] + h * score_i + r * direction_i + eta_block(i)

``x`` is the contact position in the stroke plane, ``rho^2`` the footprint
variance (a known blur), ``motion_i`` the unit vector of the stroke's motion,
``z_i = log2(speed_i / reference)``. ``tau`` (the lag) is not a continuous
parameter: it selects which :class:`~analysis.rf_drivers.io.stroke_frames.BinDesign`
is used and is estimated by profiling over a grid.

Optimiser vector (see :class:`ParameterLayout`): ``mu_u, mu_v, ln_su0, ln_sv0,
gamma_u, gamma_v, theta, ln_b, kappa, [ln_T], g[...], f[...], h, r, [eta[...]],
[delta_u[...], delta_v[...]]``. ``ln_T`` (seconds) exists only with
``SmearMode.FREE``; the block terms only with more than one block. The block
offsets sum to zero: all but the last block are free, the last is minus their sum.

Penalties (Gaussian priors) apply to ``gamma``, ``f``, ``h``, ``r``, ``eta`` and
``delta`` only. Bounds are box bounds in optimiser units; penalised parameters
are bounded at six prior standard deviations.

Nothing here returns a best-effort number silently: a fit carries a
:class:`FitStatus`, every parameter of interest a :class:`ParameterVerdict`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from enum import Enum
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from numpy import ndarray
from scipy.optimize import minimize

from analysis.rf_drivers.encoding_config import EncodingConfig, ModelSettings
from analysis.rf_drivers.io.stroke_frames import BinDesign, StrokeFrames, bin_design
from analysis.rf_drivers.io.touch_table import INSTRUCTED_FORCES

logger = logging.getLogger(__name__)

_LN2 = float(np.log(2.0))
_PENALTY_BOUND_SDS = 6.0
_CORE = ("mu_u", "mu_v", "ln_su0", "ln_sv0", "gamma_u", "gamma_v", "theta", "ln_b", "kappa")


class SmearMode(Enum):
    """Whether the temporal smear ``T`` is a free parameter or absent (``T = 0``)."""

    FREE = "free"
    ZERO = "zero"


class FitStatus(Enum):
    """Outcome of the multi-start optimisation. Only ``CONVERGED`` yields usable estimates."""

    CONVERGED = "converged"
    NOT_SINGLE_OPTIMUM = "not_converged_to_a_single_optimum"
    OPTIMISER_FAILED = "optimiser_failed"


class ParameterVerdict(Enum):
    """Whether the data determine a parameter at the fitted optimum."""

    IDENTIFIED = "identified"
    NOT_IDENTIFIED = "not_identified"
    AT_BOUND = "at_bound"
    FIXED = "fixed"
    #: The Hessian rule is met, but with another parameter held on a bound: the
    #: standard error is that of a smaller model and says nothing about the full one.
    CONDITIONAL_ON_BOUND = "conditional_on_bound"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrokeCovariates:
    """Per-stroke inputs of the model, as arrays aligned with the stroke table."""

    z: ndarray
    speed_mm_s: ndarray
    motion_u: ndarray
    motion_v: ndarray
    direction: ndarray
    score: ndarray
    cell: ndarray
    force: ndarray
    block: ndarray
    trial: ndarray
    cell_labels: tuple          # ((speed level cm/s, contactor), ...)
    force_labels: tuple
    block_labels: tuple

    @property
    def n_strokes(self) -> int:
        return len(self.z)


@dataclass(frozen=True)
class EncodingData:
    """Everything a fit reads: covariates, one bin design per lag, the spike counts."""

    session_id: str
    dt_s: float
    covariates: StrokeCovariates
    designs: Mapping[int, BinDesign]
    counts: ndarray             # (n_bins_total,) spikes per bin
    bin_stroke: ndarray         # (n_bins_total,) stroke of every bin
    position_box: tuple         # (u_low, u_high, v_low, v_high) of the tracked positions

    def with_counts(self, counts: ndarray) -> "EncodingData":
        counts = np.asarray(counts, dtype=np.float64)
        if counts.shape != self.counts.shape:
            raise ValueError(f"counts must have shape {self.counts.shape}, got {counts.shape}.")
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("counts must be finite and non-negative.")
        return replace(self, counts=counts)

    def design(self, lag_ms: int) -> BinDesign:
        if lag_ms not in self.designs:
            raise ValueError(f"No bin design for lag {lag_ms} ms (available: {sorted(self.designs)}).")
        return self.designs[lag_ms]


def build_encoding_data(frames: StrokeFrames, lag_grid_ms: tuple[int, ...]) -> EncodingData:
    """Covariates, bin designs for every lag of the grid (on one common set of bins), and the counts."""
    strokes = frames.strokes
    cells = sorted(set(zip(strokes["speed_instructed_cm_s"], strokes["contactor_instructed"])))
    cell_of = {cell: i for i, cell in enumerate(cells)}
    forces = tuple(f for f in INSTRUCTED_FORCES if f in set(strokes["force_instructed"]))
    blocks = tuple(sorted(int(b) for b in strokes["block_order_id"].unique()))
    covariates = StrokeCovariates(
        z=strokes["z_speed"].to_numpy(dtype=np.float64),
        speed_mm_s=strokes["speed_mm_s"].to_numpy(dtype=np.float64),
        motion_u=strokes["motion_u"].to_numpy(dtype=np.float64),
        motion_v=strokes["motion_v"].to_numpy(dtype=np.float64),
        direction=strokes["direction"].to_numpy(dtype=np.float64),
        score=strokes["contact_size_score"].to_numpy(dtype=np.float64),
        cell=np.array([cell_of[c] for c in zip(strokes["speed_instructed_cm_s"],
                                               strokes["contactor_instructed"])], dtype=np.int64),
        force=np.array([forces.index(f) for f in strokes["force_instructed"]], dtype=np.int64),
        block=np.array([blocks.index(int(b)) for b in strokes["block_order_id"]], dtype=np.int64),
        trial=strokes["trial"].to_numpy(dtype=np.int64),
        cell_labels=tuple(cells), force_labels=forces, block_labels=blocks,
    )
    designs = {int(lag): bin_design(frames, int(lag)) for lag in lag_grid_ms}
    # One set of bins for every lag. A bin that is excluded at any lag of the grid (its lagged row is a
    # tracker dropout or lies before the stroke) is excluded at all of them: likelihoods at different
    # lags are then sums over the same bins and can be compared. Without this a longer lag, which
    # excludes more bins, would look better for having fewer terms.
    excluded = np.unique(np.concatenate([design.excluded_bin_index for design in designs.values()]))
    if len(excluded):
        keep = np.ones(frames.n_bins, dtype=bool)
        keep[excluded] = False
        for lag, design in designs.items():
            driven, off = keep[design.bin_index], keep[design.off_bin_index]
            designs[lag] = replace(
                design, bin_index=design.bin_index[driven], stroke=design.stroke[driven], u=design.u[driven],
                v=design.v[driven], rho2=design.rho2[driven], off_bin_index=design.off_bin_index[off],
                off_stroke=design.off_stroke[off], excluded_bin_index=excluded)
    tracked_uv = frames.uv[frames.tracked]
    box = (float(tracked_uv[:, 0].min()), float(tracked_uv[:, 0].max()),
           float(tracked_uv[:, 1].min()), float(tracked_uv[:, 1].max()))
    return EncodingData(
        session_id=frames.session_id, dt_s=frames.bin_width_ms / 1000.0, covariates=covariates,
        designs=designs, counts=frames.counts.astype(np.float64),
        bin_stroke=np.repeat(np.arange(len(strokes)), strokes["n_bins"].to_numpy()), position_box=box)


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParameterLayout:
    """Names, positions, bounds and penalties of the optimiser vector."""

    smear: SmearMode
    names: tuple
    index: Mapping[str, int]
    n_cells: int
    n_forces: int
    n_blocks: int
    lower: ndarray
    upper: ndarray
    precision: ndarray          # 1 / sd^2 of the Gaussian prior; 0 where unpenalised
    block_offset_precision: float

    @property
    def size(self) -> int:
        return len(self.names)

    def span(self, prefix: str, count: int) -> slice:
        if count == 0:
            return slice(0, 0)
        start = self.index[f"{prefix}[0]"]
        return slice(start, start + count)

    def as_dict(self, x: ndarray) -> dict:
        return {name: float(value) for name, value in zip(self.names, x)}


def build_layout(covariates: StrokeCovariates, settings: ModelSettings, position_box: tuple,
                 smear: SmearMode) -> ParameterLayout:
    """The optimiser vector for a data set: which gains and block terms exist, and their bounds."""
    if not isinstance(smear, SmearMode):
        raise ValueError(f"smear must be a SmearMode, got {smear!r}.")
    n_cells, n_forces, n_blocks = (len(covariates.cell_labels), len(covariates.force_labels),
                                   len(covariates.block_labels))
    sd = settings.penalty_sd
    u_low, u_high, v_low, v_high = position_box
    margin = settings.centre_margin_mm
    theta = np.radians(settings.theta_bound_deg)
    slope = _PENALTY_BOUND_SDS * sd.width_slope
    covariate = _PENALTY_BOUND_SDS * sd.gain_covariate
    entries: list[tuple[str, float, float, float]] = [
        ("mu_u", u_low - margin, u_high + margin, 0.0),
        ("mu_v", v_low - margin, v_high + margin, 0.0),
        ("ln_su0", *np.log(settings.width_bounds_mm), 0.0),
        ("ln_sv0", *np.log(settings.width_bounds_mm), 0.0),
        ("gamma_u", -slope, slope, sd.width_slope ** -2),
        ("gamma_v", -slope, slope, sd.width_slope ** -2),
        ("theta", -theta, theta, 0.0),
        ("ln_b", *np.log(settings.baseline_bounds_hz), 0.0),
        ("kappa", -settings.displacement_bound_mm, settings.displacement_bound_mm, 0.0),
    ]
    if smear is SmearMode.FREE:
        entries.append(("ln_T", *np.log(np.asarray(settings.smear_bounds_ms) / 1000.0), 0.0))
    entries += [(f"g[{i}]", -settings.log_gain_bound, settings.log_gain_bound, 0.0) for i in range(n_cells)]
    entries += [(f"f[{i}]", -covariate, covariate, sd.gain_covariate ** -2) for i in range(n_forces - 1)]
    entries += [("h", -covariate, covariate, sd.gain_covariate ** -2),
                ("r", -covariate, covariate, sd.gain_covariate ** -2)]
    if n_blocks > 1:
        gain = _PENALTY_BOUND_SDS * sd.block_log_gain
        offset = _PENALTY_BOUND_SDS * sd.block_offset_mm
        entries += [(f"eta[{i}]", -gain, gain, sd.block_log_gain ** -2) for i in range(n_blocks)]
        # The block-offset penalty couples the free offsets (the last is minus their sum);
        # it is applied in the objective, not through `precision`.
        entries += [(f"delta_u[{i}]", -offset, offset, 0.0) for i in range(n_blocks - 1)]
        entries += [(f"delta_v[{i}]", -offset, offset, 0.0) for i in range(n_blocks - 1)]
    names = tuple(e[0] for e in entries)
    return ParameterLayout(
        smear=smear, names=names, index={name: i for i, name in enumerate(names)},
        n_cells=n_cells, n_forces=n_forces, n_blocks=n_blocks,
        lower=np.array([e[1] for e in entries], dtype=np.float64),
        upper=np.array([e[2] for e in entries], dtype=np.float64),
        precision=np.array([e[3] for e in entries], dtype=np.float64),
        block_offset_precision=sd.block_offset_mm ** -2)


# ---------------------------------------------------------------------------
# Rate, likelihood, gradient
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _StrokeTerms:
    su2: ndarray
    sv2: ndarray
    smear2: ndarray
    offset_u: ndarray
    offset_v: ndarray
    log_gain: ndarray
    delta_u: ndarray            # per block, including the dependent last one
    delta_v: ndarray


def _block_offsets(x: ndarray, layout: ParameterLayout) -> tuple[ndarray, ndarray]:
    if layout.n_blocks == 1:
        return np.zeros(1), np.zeros(1)
    free_u = x[layout.span("delta_u", layout.n_blocks - 1)]
    free_v = x[layout.span("delta_v", layout.n_blocks - 1)]
    return np.append(free_u, -free_u.sum()), np.append(free_v, -free_v.sum())


def _stroke_terms(x: ndarray, layout: ParameterLayout, cov: StrokeCovariates) -> _StrokeTerms:
    ix = layout.index
    su2 = np.exp(2.0 * (x[ix["ln_su0"]] + _LN2 * x[ix["gamma_u"]] * cov.z))
    sv2 = np.exp(2.0 * (x[ix["ln_sv0"]] + _LN2 * x[ix["gamma_v"]] * cov.z))
    if layout.smear is SmearMode.FREE:
        smear2 = (cov.speed_mm_s * np.exp(x[ix["ln_T"]])) ** 2
    else:
        smear2 = np.zeros(cov.n_strokes)
    delta_u, delta_v = _block_offsets(x, layout)
    kappa = x[ix["kappa"]]
    force = np.concatenate([[0.0], x[layout.span("f", layout.n_forces - 1)]])
    log_gain = (x[layout.span("g", layout.n_cells)][cov.cell] + force[cov.force]
                + x[ix["h"]] * cov.score + x[ix["r"]] * cov.direction)
    if layout.n_blocks > 1:
        log_gain = log_gain + x[layout.span("eta", layout.n_blocks)][cov.block]
    return _StrokeTerms(
        su2=su2, sv2=sv2, smear2=smear2,
        offset_u=x[ix["mu_u"]] + delta_u[cov.block] + kappa * cov.motion_u,
        offset_v=x[ix["mu_v"]] + delta_v[cov.block] + kappa * cov.motion_v,
        log_gain=log_gain, delta_u=delta_u, delta_v=delta_v)


def _require_vector(x: ndarray, layout: ParameterLayout) -> ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (layout.size,):
        raise ValueError(f"Parameter vector must have shape ({layout.size},), got {x.shape}.")
    if not np.isfinite(x).all():
        raise ValueError("Parameter vector holds non-finite values.")
    return x


def driven_rate(x: ndarray, layout: ParameterLayout, cov: StrokeCovariates, design: BinDesign,
                stroke_log_gain: Optional[ndarray] = None,
                second_hotspot: Optional[tuple[float, float]] = None) -> ndarray:
    """Stimulus-driven part of the rate (Hz) in the driven bins: ``G_i exp(-q_k / 2)``.

    *stroke_log_gain* adds a per-stroke log gain (simulation of trial effects);
    *second_hotspot* ``(separation_mm, amplitude)`` adds a second hill displaced
    along the field's ``u`` axis (simulation of a field the model cannot hold).
    """
    x = _require_vector(x, layout)
    terms = _stroke_terms(x, layout, cov)
    i = design.stroke
    cos, sin = np.cos(x[layout.index["theta"]]), np.sin(x[layout.index["theta"]])
    du = design.u - terms.offset_u[i]
    dv = design.v - terms.offset_v[i]
    a = cos * du + sin * dv
    c = -sin * du + cos * dv
    var_a = terms.su2[i] + design.rho2 + terms.smear2[i]
    var_c = terms.sv2[i] + design.rho2
    shape = np.exp(-0.5 * (a * a / var_a + c * c / var_c))
    if second_hotspot is not None:
        separation, amplitude = second_hotspot
        shape = shape + amplitude * np.exp(-0.5 * ((a - separation) ** 2 / var_a + c * c / var_c))
    log_gain = terms.log_gain if stroke_log_gain is None else terms.log_gain + np.asarray(stroke_log_gain)
    return np.exp(log_gain[i]) * shape


def penalty(x: ndarray, layout: ParameterLayout) -> tuple[float, ndarray]:
    """Quadratic penalty and its gradient."""
    grad = layout.precision * x
    value = 0.5 * float(np.dot(grad, x))
    if layout.n_blocks > 1:
        for prefix in ("delta_u", "delta_v"):
            span = layout.span(prefix, layout.n_blocks - 1)
            free = x[span]
            total = free.sum()
            value += 0.5 * layout.block_offset_precision * float(np.dot(free, free) + total * total)
            grad[span] = layout.block_offset_precision * (free + total)
    return value, grad


def negative_log_likelihood(x: ndarray, layout: ParameterLayout, data: EncodingData,
                            lag_ms: int) -> tuple[float, ndarray]:
    """Poisson negative log-likelihood (without the ``ln y!`` constant) and its analytic gradient."""
    x = _require_vector(x, layout)
    cov, design, dt = data.covariates, data.design(lag_ms), data.dt_s
    ix = layout.index
    terms = _stroke_terms(x, layout, cov)
    i = design.stroke
    y = data.counts[design.bin_index]
    n_off = len(design.off_bin_index)
    y_off = float(data.counts[design.off_bin_index].sum())
    baseline = float(np.exp(x[ix["ln_b"]]))
    cos, sin = np.cos(x[ix["theta"]]), np.sin(x[ix["theta"]])

    du = design.u - terms.offset_u[i]
    dv = design.v - terms.offset_v[i]
    a = cos * du + sin * dv
    c = -sin * du + cos * dv
    var_a = terms.su2[i] + design.rho2 + terms.smear2[i]
    var_c = terms.sv2[i] + design.rho2
    a_scaled = a / var_a
    c_scaled = c / var_c
    driven = np.exp(terms.log_gain[i] - 0.5 * (a * a_scaled + c * c_scaled))
    rate = baseline + driven
    value = (dt * (float(rate.sum()) + n_off * baseline) - float(np.dot(y, np.log(dt * rate)))
             - y_off * float(np.log(dt * baseline)))

    weight = dt - y / rate                       # d NLL / d rate
    driven_weight = weight * driven              # d NLL / d ln(driven)
    n = cov.n_strokes
    position_u = a_scaled * cos - c_scaled * sin  # d(-q/2) / d offset_u
    position_v = a_scaled * sin + c_scaled * cos
    sum_gain = np.bincount(i, weights=driven_weight, minlength=n)
    sum_u = np.bincount(i, weights=driven_weight * position_u, minlength=n)
    sum_v = np.bincount(i, weights=driven_weight * position_v, minlength=n)
    sum_aa = np.bincount(i, weights=driven_weight * a_scaled * a_scaled, minlength=n)
    sum_cc = np.bincount(i, weights=driven_weight * c_scaled * c_scaled, minlength=n)

    grad = np.zeros(layout.size)
    grad[ix["mu_u"]] = sum_u.sum()
    grad[ix["mu_v"]] = sum_v.sum()
    along = terms.su2 * sum_aa
    across = terms.sv2 * sum_cc
    grad[ix["ln_su0"]] = along.sum()
    grad[ix["ln_sv0"]] = across.sum()
    grad[ix["gamma_u"]] = _LN2 * float(np.dot(cov.z, along))
    grad[ix["gamma_v"]] = _LN2 * float(np.dot(cov.z, across))
    grad[ix["theta"]] = -float(np.dot(driven_weight, a * c * (1.0 / var_a - 1.0 / var_c)))
    grad[ix["ln_b"]] = baseline * (float(weight.sum()) + dt * n_off) - y_off
    grad[ix["kappa"]] = float(np.dot(sum_u, cov.motion_u) + np.dot(sum_v, cov.motion_v))
    if layout.smear is SmearMode.FREE:
        grad[ix["ln_T"]] = float(np.dot(terms.smear2, sum_aa))
    grad[layout.span("g", layout.n_cells)] = np.bincount(cov.cell, weights=sum_gain, minlength=layout.n_cells)
    grad[layout.span("f", layout.n_forces - 1)] = np.bincount(
        cov.force, weights=sum_gain, minlength=layout.n_forces)[1:]
    grad[ix["h"]] = float(np.dot(sum_gain, cov.score))
    grad[ix["r"]] = float(np.dot(sum_gain, cov.direction))
    if layout.n_blocks > 1:
        grad[layout.span("eta", layout.n_blocks)] = np.bincount(
            cov.block, weights=sum_gain, minlength=layout.n_blocks)
        for prefix, sums in (("delta_u", sum_u), ("delta_v", sum_v)):
            per_block = np.bincount(cov.block, weights=sums, minlength=layout.n_blocks)
            grad[layout.span(prefix, layout.n_blocks - 1)] = per_block[:-1] - per_block[-1]
    return value, grad


def objective(x: ndarray, layout: ParameterLayout, data: EncodingData, lag_ms: int) -> tuple[float, ndarray]:
    """Penalised negative log-likelihood and gradient: what the optimiser minimises."""
    value, grad = negative_log_likelihood(x, layout, data, lag_ms)
    penalty_value, penalty_grad = penalty(np.asarray(x, dtype=np.float64), layout)
    return value + penalty_value, grad + penalty_grad


def simulate_counts(x: ndarray, layout: ParameterLayout, data: EncodingData, lag_ms: int,
                    rng: np.random.Generator, stroke_log_gain: Optional[ndarray] = None,
                    second_hotspot: Optional[tuple[float, float]] = None) -> ndarray:
    """Poisson spike counts of every bin of the session, drawn from the model at ``lag_ms``."""
    design = data.design(lag_ms)
    baseline = float(np.exp(x[layout.index["ln_b"]]))
    rate = np.full(design.n_bins_total, baseline)
    rate[design.bin_index] += driven_rate(x, layout, data.covariates, design, stroke_log_gain, second_hotspot)
    if not np.isfinite(rate).all():
        raise ValueError("Simulated rate is not finite.")
    return rng.poisson(data.dt_s * rate).astype(np.float64)


def predicted_counts(x: ndarray, layout: ParameterLayout, data: EncodingData, lag_ms: int) -> ndarray:
    """Expected spike count of every bin under the model."""
    design = data.design(lag_ms)
    rate = np.full(design.n_bins_total, float(np.exp(x[layout.index["ln_b"]])))
    rate[design.bin_index] += driven_rate(x, layout, data.covariates, design)
    return data.dt_s * rate


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EncodingFit:
    """Result of :func:`fit_encoding_model`. Read ``status`` before any number."""

    status: FitStatus
    status_detail: str
    smear: SmearMode
    layout: ParameterLayout
    lag_ms: int
    x: ndarray
    objective: float                    # penalised negative log-likelihood at ``x``
    log_likelihood: float               # unpenalised, without the ln y! constant
    lag_profile: pd.DataFrame           # lag_ms, objective, refined (fitted at the full tolerance)
    scale: ndarray                      # diagonal scaling of the optimiser variables used by this fit
    starts: pd.DataFrame                # one row per start at the selected lag
    fixed: Mapping[str, float]
    at_bound: tuple                     # names of free parameters that sit on a bound
    n_evaluations: int

    @property
    def parameters(self) -> dict:
        """Estimates in natural units."""
        p = self.layout.as_dict(self.x)
        out = {
            "mu_u_mm": p["mu_u"], "mu_v_mm": p["mu_v"], "s_u0_mm": float(np.exp(p["ln_su0"])),
            "s_v0_mm": float(np.exp(p["ln_sv0"])), "gamma_u": p["gamma_u"], "gamma_v": p["gamma_v"],
            "theta_deg": float(np.degrees(p["theta"])), "baseline_hz": float(np.exp(p["ln_b"])),
            "kappa_mm": p["kappa"], "lag_ms": float(self.lag_ms),
            "smear_ms": float(1000.0 * np.exp(p["ln_T"])) if self.smear is SmearMode.FREE else 0.0,
        }
        out.update({name: value for name, value in p.items() if name not in _CORE and name != "ln_T"})
        return out

    def require_converged(self) -> "EncodingFit":
        if self.status is not FitStatus.CONVERGED:
            raise ValueError(f"Encoding fit is not usable: {self.status.value} ({self.status_detail}).")
        return self


def _apply_fixed(layout: ParameterLayout, fixed: Mapping[str, float]) -> tuple[ndarray, ndarray]:
    lower, upper = layout.lower.copy(), layout.upper.copy()
    for name, value in fixed.items():
        if name not in layout.index:
            raise ValueError(f"Cannot fix {name!r}: not a parameter of this layout ({layout.names}).")
        j = layout.index[name]
        if not layout.lower[j] <= value <= layout.upper[j]:
            raise ValueError(f"Fixed value {value} of {name!r} is outside its bounds "
                             f"[{layout.lower[j]}, {layout.upper[j]}].")
        lower[j] = upper[j] = float(value)
    return lower, upper


def start_vector(layout: ParameterLayout, data: EncodingData, lag_ms: int, settings: EncodingConfig,
                 rng: Optional[np.random.Generator]) -> ndarray:
    """A data-driven start: centre and widths from the spike-weighted positions, gains from the counts.

    With *rng* the centre, widths, orientation and smear are jittered before the gains are set.
    """
    cov, design, dt = data.covariates, data.design(lag_ms), data.dt_s
    y = data.counts[design.bin_index]
    total = float(y.sum())
    if total < 2:
        raise ValueError(f"{data.session_id}: {total:g} spike(s) in driven bins; a start cannot be placed.")
    ix = layout.index
    x = np.zeros(layout.size)
    centre = np.array([np.dot(y, design.u), np.dot(y, design.v)]) / total
    variance = np.array([np.dot(y, (design.u - centre[0]) ** 2), np.dot(y, (design.v - centre[1]) ** 2)]) / total
    blur = float(np.dot(y, design.rho2) / total)
    low, high = settings.model.width_bounds_mm
    widths = np.sqrt(np.clip(variance - blur, (2.0 * low) ** 2, (0.5 * high) ** 2))
    log_widths, theta = np.log(widths), 0.0
    log_smear = float(np.log(2e-3))
    if rng is not None:
        centre = centre + rng.normal(0.0, settings.fit.start_centre_jitter_mm, size=2)
        log_widths = log_widths + rng.normal(0.0, settings.fit.start_log_jitter, size=2)
        theta = float(rng.normal(0.0, 0.5 * np.radians(settings.model.theta_bound_deg)))
        log_smear += float(rng.normal(0.0, 1.0))
    x[ix["mu_u"]], x[ix["mu_v"]] = centre
    x[ix["ln_su0"]], x[ix["ln_sv0"]] = log_widths
    x[ix["theta"]] = theta
    if layout.smear is SmearMode.FREE:
        x[ix["ln_T"]] = log_smear
    # Baseline start, one rule: the rate over the bins without contact together with the tenth of the
    # driven bins that lie farthest from the spike-weighted centre. Real strokes are segmented from
    # contact to contact, so bins without contact are few or absent; the far bins are then the data
    # that hold the baseline. It is a start value: the optimiser estimates the baseline.
    distance = np.hypot(design.u - centre[0], design.v - centre[1])
    far = distance >= np.quantile(distance, 0.9)
    n_off = len(design.off_bin_index)
    y_off = float(data.counts[design.off_bin_index].sum())
    baseline = (y_off + float(y[far].sum()) + 0.5) / (dt * (n_off + int(far.sum()) + 1.0))
    x[ix["ln_b"]] = np.log(baseline)
    x = np.clip(x, layout.lower, layout.upper)
    shape = driven_rate(x, layout, cov, design)          # all gains are 0 here: this is exp(-q / 2)
    cell = cov.cell[design.stroke]
    observed = np.bincount(cell, weights=y, minlength=layout.n_cells)
    exposure = dt * np.bincount(cell, weights=shape, minlength=layout.n_cells)
    n_bins = np.bincount(cell, minlength=layout.n_cells)
    if (n_bins == 0).any():
        raise ValueError(f"{data.session_id}: a level x contactor cell has no driven bin at lag {lag_ms} ms.")
    excess = np.maximum(observed - dt * baseline * n_bins, 0.5)
    x[layout.span("g", layout.n_cells)] = np.log(excess / np.maximum(exposure, 1e-12))
    return np.clip(x, layout.lower, layout.upper)


def diagonal_scale(x: ndarray, layout: ParameterLayout, data: EncodingData, lag_ms: int,
                   lower: ndarray, upper: ndarray, step: float) -> ndarray:
    """Per-parameter scale ``1 / sqrt(|H_jj|)`` from forward differences of the gradient at *x*.

    L-BFGS-B converges several times faster on ``x / scale`` than on ``x``: the
    raw variables mix millimetres, log gains and log seconds. A fixed parameter
    (equal bounds) keeps scale 1.
    """
    base = objective(x, layout, data, lag_ms)[1]
    curvature = np.zeros(layout.size)
    for j in range(layout.size):
        if lower[j] == upper[j]:
            continue
        shift = np.zeros(layout.size)
        shift[j] = step if x[j] + step <= upper[j] else -step
        curvature[j] = abs((objective(x + shift, layout, data, lag_ms)[1][j] - base[j]) / shift[j])
    largest = float(curvature.max())
    if not largest > 0 or not np.isfinite(largest):
        raise ValueError(f"{data.session_id}: the objective has no curvature at the start (lag {lag_ms} ms).")
    scale = 1.0 / np.sqrt(np.maximum(curvature, 1e-8 * largest))
    scale[lower == upper] = 1.0
    return scale


def _minimise(start: ndarray, layout: ParameterLayout, data: EncodingData, lag_ms: int,
              lower: ndarray, upper: ndarray, settings: EncodingConfig, scale: ndarray,
              function_tolerance: float):
    """L-BFGS-B on the scaled variables; ``result.x`` is returned in optimiser units."""

    def scaled(t: ndarray) -> tuple[float, ndarray]:
        value, grad = objective(t * scale, layout, data, lag_ms)
        return value, grad * scale

    result = minimize(
        scaled, np.clip(start, lower, upper) / scale, jac=True, method="L-BFGS-B",
        bounds=list(zip(lower / scale, upper / scale)),
        options={"maxiter": settings.fit.max_iterations, "ftol": function_tolerance,
                 "gtol": settings.fit.gradient_tolerance, "maxcor": 20, "maxfun": 4 * settings.fit.max_iterations})
    result.x = np.clip(result.x * scale, lower, upper)
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError(f"{data.session_id}: the optimiser returned a non-finite value at lag {lag_ms} ms.")
    return result


def _profile_lags(seed_x: ndarray, seed_lag: int, layout, data, lower, upper, settings, scale):
    """Fit every lag of the grid, each warm-started from its neighbour, outward from *seed_lag*.

    First pass at ``profile_function_tolerance``; the best lag and its two
    neighbours are then refitted at ``function_tolerance``. Returns
    ``{lag: result}``, the set of refined lags and the number of evaluations.
    """
    lags = sorted(data.designs)
    position = lags.index(seed_lag)
    results = {}
    n_evaluations = 0
    for order in (range(position, len(lags)), range(position - 1, -1, -1)):
        warm = seed_x
        for j in order:
            result = _minimise(warm, layout, data, lags[j], lower, upper, settings, scale,
                               settings.fit.profile_function_tolerance)
            n_evaluations += result.nfev
            results[lags[j]] = result
            warm = result.x
    refined: set = set()
    while True:
        # The optimum over ALL lags and its two neighbours must be at the full tolerance:
        # the selection and the lag verdict never compare values fitted at different tolerances.
        best = lags.index(min(results, key=lambda lag: results[lag].fun))
        pending = [lags[j] for j in range(max(best - 1, 0), min(best + 2, len(lags))) if lags[j] not in refined]
        if not pending:
            break
        for lag in pending:
            result = _minimise(results[lag].x, layout, data, lag, lower, upper, settings, scale,
                               settings.fit.function_tolerance)
            n_evaluations += result.nfev
            results[lag] = result
            refined.add(lag)
    return results, refined, n_evaluations


def fit_encoding_model(data: EncodingData, settings: EncodingConfig, *, smear: SmearMode,
                       rng: np.random.Generator, fixed: Optional[Mapping[str, float]] = None,
                       fixed_lag_ms: Optional[int] = None,
                       warm_start: Optional[ndarray] = None) -> EncodingFit:
    """Fit the model: lag by profile over the grid, the rest by multi-start L-BFGS-B.

    Procedure: (1) a loose fit from the data-driven start at the middle of the
    lag grid (or from *warm_start*), which also fixes the scaling of the variables; (2) the lag profile, each lag warm-started from
    its neighbour at the looser profile tolerance, the best lag and its two
    neighbours then refitted at the full tolerance; (3) at the best lag, ``n_starts - 1`` further jittered
    cold starts; if one of them finds a better optimum than the profile by more
    than the log-likelihood tolerance, the profile is redone once from it.
    The convergence rule of design 4.4 is then applied to the starts at the
    selected lag: the best two that terminated normally must agree within
    ``max_loglik_gap_between_starts`` and ``max_width_relative_gap``. Otherwise
    the status says so; the estimate is never replaced by one of them silently.

    *fixed* holds parameters at given values (optimiser units). *fixed_lag_ms*
    skips the profile and fits at that lag only.
    """
    fixed = dict(fixed or {})
    layout = build_layout(data.covariates, settings.model, data.position_box, smear)
    lower, upper = _apply_fixed(layout, fixed)
    lags = sorted(data.designs)
    if fixed_lag_ms is not None and fixed_lag_ms not in data.designs:
        raise ValueError(f"fixed_lag_ms {fixed_lag_ms} is not among the designs {lags}.")
    seed_lag = fixed_lag_ms if fixed_lag_ms is not None else lags[len(lags) // 2]
    n_evaluations = 0
    seed = warm_start if warm_start is not None else start_vector(layout, data, seed_lag, settings, None)
    seed = np.clip(_require_vector(seed, layout), lower, upper)
    tolerance = settings.fit.function_tolerance
    # Scaling in two steps: the curvature at the raw start is a poor guide (it took several
    # times more iterations in the timing pilot), so a first loose fit is run with it and the
    # scale that every later minimisation uses is taken at that solution.
    scale = diagonal_scale(seed, layout, data, seed_lag, lower, upper, settings.fit.scaling_step)
    first = _minimise(seed, layout, data, seed_lag, lower, upper, settings, scale,
                      settings.fit.profile_function_tolerance)
    seed = first.x
    scale = diagonal_scale(seed, layout, data, seed_lag, lower, upper, settings.fit.scaling_step)
    n_evaluations += first.nfev + 2 * (layout.size + 1)

    def run_profile(seed_x, seed_at):
        if fixed_lag_ms is not None:
            result = _minimise(seed_x, layout, data, fixed_lag_ms, lower, upper, settings, scale, tolerance)
            return {fixed_lag_ms: result}, {fixed_lag_ms}, result.nfev
        return _profile_lags(seed_x, seed_at, layout, data, lower, upper, settings, scale)

    profile, refined, used = run_profile(seed, seed_lag)
    n_evaluations += used
    gap = settings.fit.max_loglik_gap_between_starts
    cold_rows: list = []
    for attempt in range(2):
        best_lag = min(refined, key=lambda lag: profile[lag].fun)
        cold_rows = []
        for _ in range(settings.fit.n_starts - 1):
            start = start_vector(layout, data, best_lag, settings, rng)
            result = _minimise(start, layout, data, best_lag, lower, upper, settings, scale, tolerance)
            n_evaluations += result.nfev
            cold_rows.append(result)
        better = min(cold_rows, key=lambda r: r.fun)
        if attempt == 0 and better.fun < profile[best_lag].fun - gap:
            profile, refined, used = run_profile(better.x, best_lag)
            n_evaluations += used
            continue
        break
    best_lag = min(refined, key=lambda lag: profile[lag].fun)
    candidates = [profile[best_lag], *cold_rows]
    ix = layout.index
    starts = pd.DataFrame({
        "source": ["profile"] + ["cold"] * len(cold_rows),
        "objective": [float(r.fun) for r in candidates],
        "terminated_normally": [bool(r.success) for r in candidates],
        "s_u0_mm": [float(np.exp(r.x[ix["ln_su0"]])) for r in candidates],
        "s_v0_mm": [float(np.exp(r.x[ix["ln_sv0"]])) for r in candidates],
        "n_iterations": [int(r.nit) for r in candidates],
    }).sort_values("objective", kind="stable").reset_index(drop=True)
    ordered = sorted(candidates, key=lambda r: r.fun)
    best = ordered[0]
    normal = starts.loc[starts["terminated_normally"]].reset_index(drop=True)

    if len(normal) < 2 or not bool(best.success):
        status = FitStatus.OPTIMISER_FAILED
        detail = (f"{len(normal)} of {len(starts)} starts terminated normally; "
                  f"best start terminated normally: {bool(best.success)}")
    else:
        first, second = normal.iloc[0], normal.iloc[1]
        loglik_gap = float(second["objective"] - first["objective"])
        width_gap = max(abs(second[w] / first[w] - 1.0) for w in ("s_u0_mm", "s_v0_mm"))
        if best.fun < profile[best_lag].fun - gap:
            status = FitStatus.NOT_SINGLE_OPTIMUM
            detail = (f"a cold start is {profile[best_lag].fun - best.fun:.3g} better than the lag profile after "
                      f"the profile was redone once: the profile is not at the best optimum")
        elif loglik_gap > gap or width_gap > settings.fit.max_width_relative_gap:
            status = FitStatus.NOT_SINGLE_OPTIMUM
            detail = (f"best two starts differ by {loglik_gap:.3g} in penalised log-likelihood and "
                      f"{100.0 * width_gap:.3g} % in a width")
        else:
            status, detail = FitStatus.CONVERGED, "best two starts agree"

    free = np.array([name not in fixed for name in layout.names])
    tolerance = settings.fit.bound_tolerance
    on_bound = free & ((best.x - layout.lower < tolerance) | (layout.upper - best.x < tolerance))
    log_likelihood = -negative_log_likelihood(best.x, layout, data, best_lag)[0]
    lag_profile = pd.DataFrame({"lag_ms": sorted(profile),
                                "objective": [float(profile[lag].fun) for lag in sorted(profile)],
                                "refined": [lag in refined for lag in sorted(profile)]})
    return EncodingFit(
        status=status, status_detail=detail, smear=smear, layout=layout, lag_ms=int(best_lag),
        x=np.asarray(best.x, dtype=np.float64), objective=float(best.fun), log_likelihood=float(log_likelihood),
        lag_profile=lag_profile, scale=scale, starts=starts, fixed=fixed,
        at_bound=tuple(name for name, flag in zip(layout.names, on_bound) if flag),
        n_evaluations=int(n_evaluations))


# ---------------------------------------------------------------------------
# Identifiability
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Identifiability:
    """Hessian-based diagnostics at a fitted optimum."""

    hessian_positive_definite: bool
    smallest_eigenvalue: float
    condition_number: float
    standard_errors: Mapping[str, float]      # optimiser units; NaN where not available
    verdicts: Mapping[str, ParameterVerdict]  # parameters of interest and the lag
    lag_loglik_drop: float                    # smaller of the two drops to the neighbouring lags


def objective_hessian(fit: EncodingFit, data: EncodingData, step: float) -> ndarray:
    """Hessian of the penalised objective at the optimum, by central differences of the gradient."""
    size = fit.layout.size
    hessian = np.zeros((size, size))
    for j in range(size):
        shift = np.zeros(size)
        shift[j] = step
        forward = objective(fit.x + shift, fit.layout, data, fit.lag_ms)[1]
        backward = objective(fit.x - shift, fit.layout, data, fit.lag_ms)[1]
        hessian[j] = (forward - backward) / (2.0 * step)
    return 0.5 * (hessian + hessian.T)


def assess_identifiability(fit: EncodingFit, data: EncodingData, settings: EncodingConfig) -> Identifiability:
    """Standard errors from the Hessian over the free interior parameters, and the verdicts.

    A parameter fixed by the caller is ``FIXED``; one on a bound is ``AT_BOUND``
    (both are left out of the Hessian). When any parameter sits on a bound, a
    width or slope that meets its rule is ``CONDITIONAL_ON_BOUND``, not
    ``IDENTIFIED``. A width is ``IDENTIFIED`` when the SE of
    its log is at most ``max_se_log_width``; a slope when its SE is at most
    ``max_se_width_slope`` (above it the prior, not the data, sets the value).
    When the Hessian is not positive definite nothing is identified.
    """
    rules = settings.identifiability
    layout = fit.layout
    hessian = objective_hessian(fit, data, rules.hessian_step)
    held = set(fit.fixed) | set(fit.at_bound)
    keep = np.array([name not in held for name in layout.names])
    reduced = hessian[np.ix_(keep, keep)]
    eigenvalues = np.linalg.eigvalsh(reduced)
    positive = bool(eigenvalues[0] > 0)
    errors = {name: float("nan") for name in layout.names}
    if positive:
        diagonal = np.diag(np.linalg.inv(reduced))
        if (diagonal <= 0).any():
            raise ValueError("Inverse of a positive-definite Hessian has a non-positive diagonal.")
        for name, value in zip(np.array(layout.names)[keep], np.sqrt(diagonal)):
            errors[str(name)] = float(value)
    limits = {"ln_su0": rules.max_se_log_width, "ln_sv0": rules.max_se_log_width,
              "gamma_u": rules.max_se_width_slope, "gamma_v": rules.max_se_width_slope}
    verdicts: dict = {}
    for name, limit in limits.items():
        if name in fit.fixed:
            verdicts[name] = ParameterVerdict.FIXED
        elif name in fit.at_bound:
            verdicts[name] = ParameterVerdict.AT_BOUND
        elif positive and errors[name] <= limit:
            verdicts[name] = (ParameterVerdict.CONDITIONAL_ON_BOUND if fit.at_bound
                              else ParameterVerdict.IDENTIFIED)
        else:
            verdicts[name] = ParameterVerdict.NOT_IDENTIFIED

    profile = fit.lag_profile.set_index("lag_ms")["objective"]
    lags = list(profile.index)
    if len(lags) == 1:
        verdicts["lag"], drop = ParameterVerdict.FIXED, float("nan")
    elif fit.lag_ms in (lags[0], lags[-1]):
        verdicts["lag"], drop = ParameterVerdict.AT_BOUND, float("nan")
    else:
        position = lags.index(fit.lag_ms)
        drop = float(min(profile.iloc[position - 1], profile.iloc[position + 1]) - profile.iloc[position])
        verdicts["lag"] = (ParameterVerdict.IDENTIFIED if drop > rules.max_se_lag_loglik_drop
                           else ParameterVerdict.NOT_IDENTIFIED)
    return Identifiability(
        hessian_positive_definite=positive, smallest_eigenvalue=float(eigenvalues[0]),
        condition_number=float(eigenvalues[-1] / eigenvalues[0]) if positive else float("inf"),
        standard_errors=errors, verdicts=verdicts, lag_loglik_drop=drop)


def profile_parameter(fit: EncodingFit, data: EncodingData, settings: EncodingConfig, name: str,
                      grid: ndarray) -> pd.DataFrame:
    """Profile of the penalised objective over *name*: refit with it fixed at each grid value.

    Fits at the lag of *fit*, each warm-started from the previous grid value
    (the grid is walked outward from the fitted value). Returns ``value``,
    ``objective`` and ``drop`` (objective minus the fit's).
    """
    fit.require_converged()
    if name not in fit.layout.index:
        raise ValueError(f"{name!r} is not a parameter of this fit.")
    if name in fit.fixed:
        raise ValueError(f"{name!r} is already fixed in this fit.")
    grid = np.sort(np.asarray(grid, dtype=np.float64))
    if grid.ndim != 1 or len(grid) < 2 or len(np.unique(grid)) != len(grid):
        raise ValueError("grid must hold at least two distinct values.")
    j = fit.layout.index[name]
    centre = int(np.argmin(np.abs(grid - fit.x[j])))
    values: dict = {}
    for order in (range(centre, len(grid)), range(centre - 1, -1, -1)):
        warm = fit.x
        for k in order:
            lower, upper = _apply_fixed(fit.layout, {**fit.fixed, name: float(grid[k])})
            result = _minimise(warm, fit.layout, data, fit.lag_ms, lower, upper, settings, fit.scale,
                               settings.fit.function_tolerance)
            if not result.success:
                raise ValueError(f"Profile of {name!r} at {grid[k]}: optimiser did not terminate normally "
                                 f"({result.message}).")
            values[k] = float(result.fun)
            warm = result.x
    objective_values = np.array([values[k] for k in range(len(grid))])
    return pd.DataFrame({"value": grid, "objective": objective_values, "drop": objective_values - fit.objective})
