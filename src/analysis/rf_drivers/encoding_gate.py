"""Simulation gate of the encoding model on real trajectories (design section 9).

Every simulated neuron lives on the stroke trajectories, contact areas, speed
levels, trial sizes and block structure of one session (a
:class:`~analysis.rf_drivers.io.stroke_frames.StrokeFrames`). Only the spikes are
simulated, from the model's rate, with gains set so that every level x contactor
cell holds the spike total it really holds. The observed spikes are used for two
things only: the centre of the planted field (their weighted mean position at
the planted lag) and those totals. The production fitting code is what is run.

Scenarios (:class:`Scenario`): null, recovery of a planted along-axis slope,
temporal smear with zero slope, within-block gain change with block shifts,
direction offset with a longer lag, two hotspots, across-axis slope.

"Rejection" of design 9.2 is: the estimate of ``gamma_u`` lies outside the
central interval of a reference distribution (design 4.5), which is built from
the fitted model of one replicate of the same session, scenario and model
variant (the *anchor*). Running one reference distribution per replicate would
cost the square of the replicate count; the anchor index is recorded so that
the dependence on the anchor can be measured with several of them.

Known limitations (independent review of 2026-10-13; not fixed, by decision):

* The generator shares ``driven_rate`` and the 5 ms bin design with the fitter, so the gate cannot
  detect an error in lag sign, binning, blur or units. The independent 1 kHz generator of
  ``tests/rf_drivers/rf_drivers_encoding_independent.py`` covers that in the tests, not in the gate.
* The reference distribution omits variance: the lag is held at the anchor's, refits start from the
  generating parameters, block terms are those of one fit. It is narrower than the sampling
  distribution; with the anchor dependence this is why the verdict is ``speed-slope not calibrated``.
* The trial dispersion that feeds it is biased low (planted 0.3 gives 0.14 to 0.23).

Functions here are pure computations on one task; the script
``scripts/run_rf_driver_encoding_gate.py`` schedules them and writes the files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.rf_drivers.encoding_config import EncodingConfig, GateCriteria
from analysis.rf_drivers.encoding_diagnostics import residual_map, trial_dispersion
from analysis.rf_drivers.encoding_inference import (
    REPORTED_PARAMETERS,
    reference_distribution,
    reference_interval,
    usable_reference_size,
)
from analysis.rf_drivers.encoding_model import (
    EncodingData,
    EncodingFit,
    FitStatus,
    ParameterLayout,
    SmearMode,
    assess_identifiability,
    build_layout,
    driven_rate,
    fit_encoding_model,
    negative_log_likelihood,
    objective,
    simulate_counts,
)


class Scenario(Enum):
    NULL = "G-null"
    RECOVERY = "G-rec"
    SMEAR = "G-time"
    BLOCK = "G-block"
    DIRECTION = "G-dir"
    SHAPE = "G-shape"
    ACROSS = "G-across"


#: Model variants fitted in each scenario. The variant without a temporal smear
#: is fitted everywhere; the variant with a free smear where the design asks
#: what it does to the along-axis slope.
SCENARIO_VARIANTS: dict = {
    Scenario.NULL: (SmearMode.ZERO, SmearMode.FREE),
    Scenario.RECOVERY: (SmearMode.ZERO, SmearMode.FREE),
    Scenario.SMEAR: (SmearMode.ZERO, SmearMode.FREE),
    Scenario.BLOCK: (SmearMode.ZERO,),
    Scenario.DIRECTION: (SmearMode.ZERO,),
    Scenario.SHAPE: (SmearMode.ZERO,),
    Scenario.ACROSS: (SmearMode.ZERO,),
}

#: Scenarios in which gamma_u is planted at zero, so that a rejection is a false positive.
ZERO_SLOPE_SCENARIOS: tuple = (Scenario.NULL, Scenario.SMEAR, Scenario.BLOCK, Scenario.DIRECTION, Scenario.SHAPE)


@dataclass(frozen=True)
class Planted:
    """What is planted in one scenario of one session, before the per-replicate random terms."""

    scenario: Scenario
    layout: ParameterLayout             # layout of the generating model
    x: ndarray                          # generating optimiser vector (block terms at zero)
    lag_ms: int
    second_hotspot: Optional[tuple]
    values: dict                        # planted values of the reported parameters
    n_gain_cells_floored: int           # cells planted with one driven spike (real total below the baseline)


def field_centre(data: EncodingData, lag_ms: int, min_spikes: int) -> ndarray:
    """Spike-weighted mean lagged contact position: where the planted field is centred."""
    design = data.design(lag_ms)
    y = data.counts[design.bin_index]
    total = float(y.sum())
    if total < min_spikes:
        raise ValueError(f"{data.session_id}: {total:g} spikes on driven bins, fewer than {min_spikes}; "
                         f"no field centre can be placed.")
    return np.array([np.dot(y, design.u), np.dot(y, design.v)]) / total


def plant(data: EncodingData, settings: EncodingConfig, scenario: Scenario) -> Planted:
    """Generating parameters of *scenario* on the trajectories of *data* (which holds the real counts)."""
    truth, planted = settings.gate.truth, settings.gate.planted
    smear = SmearMode.FREE if scenario is Scenario.SMEAR else SmearMode.ZERO
    lag = planted.direction_lag_ms if scenario is Scenario.DIRECTION else truth.lag_ms
    layout = build_layout(data.covariates, settings.model, data.position_box, smear)
    ix = layout.index
    x = np.zeros(layout.size)
    centre = field_centre(data, truth.lag_ms, settings.gate.min_spikes_for_centre)
    x[ix["mu_u"]], x[ix["mu_v"]] = centre
    x[ix["ln_su0"]], x[ix["ln_sv0"]] = np.log(truth.width_along_mm), np.log(truth.width_across_mm)
    x[ix["theta"]] = np.radians(truth.theta_deg)
    x[ix["ln_b"]] = np.log(truth.baseline_hz)
    if scenario is Scenario.RECOVERY:
        x[ix["gamma_u"]] = planted.recovery_slope
    if scenario is Scenario.ACROSS:
        x[ix["gamma_v"]] = planted.across_slope
    if scenario is Scenario.DIRECTION:
        x[ix["kappa"]] = planted.direction_offset_mm
    if scenario is Scenario.SMEAR:
        x[ix["ln_T"]] = np.log(planted.smear_ms / 1000.0)
    hotspot = ((planted.hotspot_separation_mm, planted.hotspot_second_amplitude)
               if scenario is Scenario.SHAPE else None)
    if (x < layout.lower).any() or (x > layout.upper).any():
        raise ValueError(f"{data.session_id}: planted parameters of {scenario.value} are outside the bounds.")

    # Gains: every level x contactor cell holds its real spike total (driven bins, real lag unknown:
    # the totals are taken at the planted lag).
    design = data.design(lag)
    shape = driven_rate(x, layout, data.covariates, design, second_hotspot=hotspot)   # gains are 0
    cell = data.covariates.cell[design.stroke]
    real = np.bincount(cell, weights=data.counts[design.bin_index], minlength=layout.n_cells)
    n_bins = np.bincount(cell, minlength=layout.n_cells)
    exposure = data.dt_s * np.bincount(cell, weights=shape, minlength=layout.n_cells)
    if (exposure <= 0).any():
        raise ValueError(f"{data.session_id}: a level x contactor cell never meets the planted field.")
    driven_real = real - data.dt_s * truth.baseline_hz * n_bins
    n_floored = int((driven_real < 1.0).sum())     # cells whose real total is below the planted baseline
    driven_total = np.maximum(driven_real, 1.0)
    x[layout.span("g", layout.n_cells)] = np.log(driven_total / exposure)
    if (x < layout.lower).any() or (x > layout.upper).any():
        raise ValueError(f"{data.session_id}: calibrated gains of {scenario.value} are outside the bounds.")
    values = {
        "mu_u_mm": float(centre[0]), "mu_v_mm": float(centre[1]), "s_u0_mm": truth.width_along_mm,
        "s_v0_mm": truth.width_across_mm, "gamma_u": float(x[ix["gamma_u"]]), "gamma_v": float(x[ix["gamma_v"]]),
        "theta_deg": truth.theta_deg, "baseline_hz": truth.baseline_hz, "kappa_mm": float(x[ix["kappa"]]),
        "lag_ms": float(lag), "smear_ms": planted.smear_ms if scenario is Scenario.SMEAR else 0.0,
    }
    return Planted(scenario=scenario, layout=layout, x=x, lag_ms=int(lag), second_hotspot=hotspot, values=values,
                   n_gain_cells_floored=n_floored)


def draw_replicate(planted: Planted, data: EncodingData, settings: EncodingConfig,
                   rng: np.random.Generator) -> ndarray:
    """Spike counts of one replicate: the planted model plus its random trial and block terms.

    All scenarios carry a trial log gain (not in the fitted model), a block log
    gain and a block position offset at the SDs of ``gate.truth``. ``G-block``
    replaces the random block offsets by shifts of fixed size in random
    directions and lets the gain fall linearly, by ``block_gain_drop``, from the
    first to the last trial of each block.
    """
    truth, extra = settings.gate.truth, settings.gate.planted
    cov, layout = data.covariates, planted.layout
    x = planted.x.copy()
    n_trials = int(cov.trial.max()) + 1
    stroke_gain = rng.normal(0.0, truth.trial_log_gain_sd, size=n_trials)[cov.trial]
    if layout.n_blocks > 1:
        x[layout.span("eta", layout.n_blocks)] = rng.normal(0.0, truth.block_log_gain_sd, size=layout.n_blocks)
        if planted.scenario is Scenario.BLOCK:
            angle = rng.uniform(0.0, 2.0 * np.pi, size=layout.n_blocks)
            offsets = extra.block_shift_mm * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        else:
            offsets = rng.normal(0.0, truth.block_offset_sd_mm, size=(layout.n_blocks, 2))
        offsets = offsets - offsets.mean(axis=0)           # the model's block offsets sum to zero
        x[layout.span("delta_u", layout.n_blocks - 1)] = offsets[:-1, 0]
        x[layout.span("delta_v", layout.n_blocks - 1)] = offsets[:-1, 1]
    if planted.scenario is Scenario.BLOCK:
        for block in range(layout.n_blocks):
            member = cov.block == block
            trials = np.unique(cov.trial[member])
            if len(trials) < 2:
                continue                                    # one trial: no first-to-last change to plant
            position = np.searchsorted(trials, cov.trial[member]) / (len(trials) - 1.0)
            stroke_gain[member] += np.log(1.0 - extra.block_gain_drop * position)
    if (x < layout.lower).any() or (x > layout.upper).any():
        raise ValueError(f"{data.session_id}: a drawn block term of {planted.scenario.value} is outside the bounds.")
    return simulate_counts(x, layout, data, planted.lag_ms, rng, stroke_log_gain=stroke_gain,
                           second_hotspot=planted.second_hotspot)


def fit_row(fit: EncodingFit, data: EncodingData, settings: EncodingConfig) -> dict:
    """Flat record of one fit: status, estimates, identifiability verdicts, misfit diagnostics."""
    parameters = fit.parameters
    identifiability = assess_identifiability(fit, data, settings)
    residuals = residual_map(fit, data, settings.diagnostics)
    dispersion = trial_dispersion(fit, data)
    row = {
        "smear": fit.smear.value, "status": fit.status.value, "status_detail": fit.status_detail,
        **{name: parameters[name] for name in REPORTED_PARAMETERS},
        "objective": fit.objective, "log_likelihood": fit.log_likelihood,
        "at_bound": "/".join(fit.at_bound), "n_evaluations": fit.n_evaluations,
        "hessian_positive_definite": identifiability.hessian_positive_definite,
        "lag_loglik_drop": identifiability.lag_loglik_drop,
        **{f"verdict_{name}": verdict.value for name, verdict in identifiability.verdicts.items()},
        **{f"se_{name}": identifiability.standard_errors[name]
           for name in ("ln_su0", "ln_sv0", "gamma_u", "gamma_v")},
        "residual_share_beyond": residuals.share_beyond_threshold,
        "residual_patch_mm2": residuals.largest_patch_mm2,
        "residual_patch_sign": residuals.largest_patch_sign,
        "parametric_field_inadequate": residuals.parametric_field_inadequate,
        "pearson_variance": dispersion.pearson_variance,
        "trial_log_gain_sd": dispersion.trial_log_gain_sd,
        "x": fit.x.tolist(),
    }
    return row


def replicate_rng(seed: int, session_index: int, scenario: Scenario, replicate: int,
                  stream: int = 0) -> np.random.Generator:
    """Independent, reproducible generator of one task."""
    scenario_index = list(Scenario).index(scenario)
    return np.random.default_rng(np.random.SeedSequence([seed, session_index, scenario_index, replicate, stream]))


def run_replicate(data: EncodingData, settings: EncodingConfig, scenario: Scenario, replicate: int,
                  session_index: int) -> list:
    """Simulate replicate *replicate* of *scenario* and fit every variant of the scenario. Rows per variant."""
    planted = plant(data, settings, scenario)
    rng = replicate_rng(settings.seed, session_index, scenario, replicate)
    counts = draw_replicate(planted, data, settings, rng)
    simulated = data.with_counts(counts)
    fastest = data.covariates.z >= np.quantile(data.covariates.z, 0.8)
    per_stroke = np.bincount(data.bin_stroke, weights=counts, minlength=data.covariates.n_strokes)
    rows = []
    for variant in SCENARIO_VARIANTS[scenario]:
        started = time.perf_counter()
        fit = fit_encoding_model(simulated, settings, smear=variant, rng=rng)
        row = fit_row(fit, simulated, settings)
        row.update({
            "session_id": data.session_id, "scenario": scenario.value, "replicate": replicate,
            "n_simulated_spikes": float(counts.sum()),
            "median_spikes_fastest_strokes": float(np.median(per_stroke[fastest])),
            "seconds": time.perf_counter() - started,
        })
        rows.append(row)
    return rows


def restored_fit(data: EncodingData, settings: EncodingConfig, variant: SmearMode, x: ndarray,
                 lag_ms: int) -> EncodingFit:
    """The fit object of a converged gate fit, rebuilt from its stored optimum (no refit)."""
    layout = build_layout(data.covariates, settings.model, data.position_box, variant)
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (layout.size,):
        raise ValueError(f"Stored optimum has shape {x.shape}, the layout has {layout.size} parameters.")
    value, _ = objective(x, layout, data, lag_ms)
    log_likelihood = -negative_log_likelihood(x, layout, data, lag_ms)[0]
    return EncodingFit(
        status=FitStatus.CONVERGED, status_detail="restored from a converged gate fit", smear=variant,
        layout=layout, lag_ms=int(lag_ms), x=x, objective=float(value), log_likelihood=float(log_likelihood),
        lag_profile=pd.DataFrame({"lag_ms": [int(lag_ms)], "objective": [float(value)], "refined": [True]}),
        scale=np.ones(layout.size), starts=pd.DataFrame(), fixed={}, at_bound=(), n_evaluations=0)


def run_reference(data: EncodingData, settings: EncodingConfig, scenario: Scenario, variant: SmearMode,
                  anchor_replicate: int, anchor_x: ndarray, anchor_lag_ms: int, chunk: int, n_replicates: int,
                  session_index: int) -> pd.DataFrame:
    """One chunk of the reference distribution built on the anchor replicate's fitted model.

    The anchor's data are regenerated from its seed and its fit is rebuilt from
    the stored optimum (the caller passes a converged fit); the trial gain SD of
    the reference is the anchor's fitted dispersion.
    """
    planted = plant(data, settings, scenario)
    counts = draw_replicate(planted, data, settings,
                            replicate_rng(settings.seed, session_index, scenario, anchor_replicate))
    simulated = data.with_counts(counts)
    rng = replicate_rng(settings.seed, session_index, scenario, anchor_replicate, stream=1 + chunk)
    started = time.perf_counter()
    anchor = restored_fit(simulated, settings, variant, anchor_x, anchor_lag_ms)
    dispersion = trial_dispersion(anchor, simulated)
    table = reference_distribution(anchor, simulated, settings, rng, n_replicates, dispersion.trial_log_gain_sd)
    table.insert(0, "session_id", data.session_id)
    table.insert(1, "scenario", scenario.value)
    table.insert(2, "smear", variant.value)
    table.insert(3, "anchor_replicate", anchor_replicate)
    table.insert(4, "chunk", chunk)
    table["anchor_trial_log_gain_sd"] = dispersion.trial_log_gain_sd
    table["seconds_per_fit"] = (time.perf_counter() - started) / n_replicates
    return table


# ---------------------------------------------------------------------------
# Summary and acceptance criteria
# ---------------------------------------------------------------------------

def binomial_se(rate: float, n: int) -> float:
    """Monte-Carlo standard error of a rate estimated from *n* replicates."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    return float(np.sqrt(rate * (1.0 - rate) / n))


def nominal_upper_bound(nominal: float, n: int) -> float:
    """Rate below which a true *nominal* rate is observed in 97.5 % of runs of *n* replicates."""
    return nominal + 1.96 * binomial_se(nominal, n)


def reference_intervals(reference: pd.DataFrame, central_mass: float) -> pd.DataFrame:
    """Interval of gamma_u and gamma_v per session, scenario, variant and anchor.

    Only converged reference fits enter; the largest subset size that gives an
    exact interval is used (the first rows, in replicate order).
    """
    rows = []
    keys = ["session_id", "scenario", "smear", "anchor_replicate"]
    for key, group in reference.groupby(keys, sort=True):
        group = group.sort_values(["chunk", "replicate"])
        converged = group.loc[group["status"] == FitStatus.CONVERGED.value]
        n_used = usable_reference_size(len(converged), central_mass)
        row = dict(zip(keys, key))
        row.update({"n_reference": len(group), "n_reference_converged": len(converged), "n_reference_used": n_used})
        for name in ("gamma_u", "gamma_v"):
            interval = reference_interval(converged[name].to_numpy()[:n_used], central_mass)
            row.update({f"{name}_low": interval.low, f"{name}_high": interval.high,
                        f"{name}_reference_sd": float(converged[name].std(ddof=1))})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_gate(fits: pd.DataFrame, intervals: pd.DataFrame, settings: EncodingConfig,
                   planted_values: pd.DataFrame) -> pd.DataFrame:
    """Per session, scenario, variant and quantity: planted value, bias, spread, rejection, identification.

    *planted_values* has one row per (session_id, scenario) with the planted
    value of every reported parameter. Estimates of non-converged fits are left
    out of bias and spread and counted in ``n_not_converged``. Rejection of
    ``gamma_u`` (``gamma_v``) uses the session's own reference interval of the
    same scenario and variant when it exists, else that of ``G-null`` (the
    ``reference_scenario`` column says which); one row per anchor.
    """
    quantities = ("gamma_u", "gamma_v", "s_u0_mm", "s_v0_mm", "lag_ms", "kappa_mm", "smear_ms", "theta_deg",
                  "mu_u_mm", "mu_v_mm")
    verdict_column = {"gamma_u": "verdict_gamma_u", "gamma_v": "verdict_gamma_v", "s_u0_mm": "verdict_ln_su0",
                      "s_v0_mm": "verdict_ln_sv0", "lag_ms": "verdict_lag"}
    planted_index = planted_values.set_index(["session_id", "scenario"])
    interval_index = {}
    for _, row in intervals.iterrows():
        interval_index.setdefault((row["session_id"], row["scenario"], row["smear"]), []).append(row)
    rows = []
    for (session_id, scenario, smear), group in fits.groupby(["session_id", "scenario", "smear"], sort=True):
        converged = group.loc[group["status"] == FitStatus.CONVERGED.value]
        n, n_converged = len(group), len(converged)
        for quantity in quantities:
            truth = float(planted_index.loc[(session_id, scenario), quantity])
            base = {
                "session_id": session_id, "scenario": scenario, "smear": smear, "quantity": quantity,
                "planted": truth, "n_replicates": n, "n_converged": n_converged,
                "n_not_converged": n - n_converged,
                "inadequate_flag_rate": float(group["parametric_field_inadequate"].mean()),
            }
            if n_converged >= 2:
                values = converged[quantity].to_numpy(dtype=np.float64)
                base.update({"median": float(np.median(values)), "mean": float(values.mean()),
                             "bias": float(values.mean() - truth), "spread_sd": float(values.std(ddof=1)),
                             "bias_mc_se": float(values.std(ddof=1) / np.sqrt(n_converged))})
            if quantity in verdict_column and n_converged >= 1:
                base["identified_share"] = float((converged[verdict_column[quantity]] == "identified").mean())
            anchors = []
            if quantity in ("gamma_u", "gamma_v") and n_converged >= 1:
                for reference_scenario in (scenario, Scenario.NULL.value):
                    anchors = interval_index.get((session_id, reference_scenario, smear), [])
                    if anchors:
                        break
            if not anchors:
                rows.append(base)
                continue
            for anchor in anchors:
                low, high = float(anchor[f"{quantity}_low"]), float(anchor[f"{quantity}_high"])
                outside = (converged[quantity] < low) | (converged[quantity] > high)
                rate = float(outside.mean())
                rows.append({
                    **base, "reference_scenario": anchor["scenario"],
                    "anchor_replicate": int(anchor["anchor_replicate"]),
                    "n_reference_used": int(anchor["n_reference_used"]), "reference_low": low,
                    "reference_high": high, "rejection_rate": rate,
                    # The fits that did not converge are not a random subset: this is the rate if each
                    # of them is counted as a rejection.
                    "rejection_rate_unusable_as_rejections": float((outside.sum() + n - n_converged) / n),
                    "rejection_mc_se": binomial_se(rate, n_converged),
                    "rejection_bound_if_nominal": nominal_upper_bound(
                        1.0 - settings.inference.reference_central_mass, n_converged),
                })
    return pd.DataFrame(rows)


def evaluate_criteria(summary: pd.DataFrame, criteria: GateCriteria) -> pd.DataFrame:
    """Pass / fail of every acceptance criterion of design 9.2 that this module can evaluate.

    One row per session, criterion and (where a rejection rate is involved)
    anchor. ``passed`` is True / False, or None for report-only numbers.
    """
    rows = []

    def add(row, criterion, value, passed, rule):
        rows.append({"session_id": row["session_id"], "scenario": row["scenario"], "smear": row["smear"],
                     "anchor_replicate": row.get("anchor_replicate"), "criterion": criterion,
                     "value": value, "passed": passed, "rule": rule, "n_converged": row["n_converged"]})

    def has(row, column):
        return column in row.index and pd.notna(row[column])

    slope = summary.loc[summary["quantity"] == "gamma_u"]
    for _, row in slope.iterrows():
        scenario, smear = row["scenario"], row["smear"]
        rejection = float(row["rejection_rate"]) if has(row, "rejection_rate") else None
        own_reference = has(row, "reference_scenario") and row["reference_scenario"] == scenario
        if scenario == Scenario.NULL.value and rejection is not None:
            # No per-neuron verdict: the rate depends on which replicate anchors the reference
            # (differences of up to 0.115 between two anchors of one neuron in the gate run).
            add(row, "null_rejection_rate_gamma_u", rejection, None,
                f"reported per anchor (limit {criteria.null_max_rejection_per_neuron}); see the pooled table")
        if scenario == Scenario.RECOVERY.value and has(row, "median"):
            low, high = criteria.recovery_median_range
            add(row, "recovery_median_gamma_u", float(row["median"]), bool(low <= row["median"] <= high),
                f"in [{low}, {high}]")
            add(row, "minimum_detectable_slope", float(criteria.detectable_spread_factor * row["spread_sd"]),
                None, f"{criteria.detectable_spread_factor} x spread (reported)")
            if rejection is not None:
                add(row, "recovery_detection_rate", rejection, None, "reported (reference of G-null)")
        if scenario == Scenario.SMEAR.value:
            if smear == SmearMode.FREE.value and has(row, "median"):
                add(row, "smear_median_gamma_u_with_free_smear", float(row["median"]),
                    bool(abs(row["median"]) <= criteria.smear_max_abs_median_slope),
                    f"|median| <= {criteria.smear_max_abs_median_slope}")
            if rejection is not None and own_reference:
                add(row, f"smear_rejection_rate_gamma_u_smear_{smear}", rejection, None, "reported")
        if scenario == Scenario.BLOCK.value and rejection is not None and own_reference:
            add(row, "block_rejection_rate_gamma_u", rejection,
                bool(rejection <= criteria.null_max_rejection_per_neuron),
                f"<= {criteria.null_max_rejection_per_neuron}, else 'not separable from within-block gain change'")
        if scenario == Scenario.DIRECTION.value and rejection is not None and own_reference:
            add(row, "direction_rejection_rate_gamma_u", rejection,
                bool(rejection <= criteria.null_max_rejection_per_neuron),
                f"<= {criteria.null_max_rejection_per_neuron}")
        if scenario == Scenario.SHAPE.value:
            add(row, "shape_inadequate_flag_rate", float(row["inadequate_flag_rate"]),
                bool(row["inadequate_flag_rate"] >= criteria.shape_min_flag_rate),
                f">= {criteria.shape_min_flag_rate}")
            if rejection is not None and own_reference:
                add(row, "shape_rejection_rate_gamma_u", rejection, None, "reported")
        if scenario == Scenario.NULL.value:
            add(row, "null_inadequate_flag_rate", float(row["inadequate_flag_rate"]), None,
                "reported (false flags of diagnostic A)")
    for quantity, criterion, tolerance in (
            ("lag_ms", "direction_median_lag_error_ms", criteria.direction_lag_tolerance_ms),
            ("kappa_mm", "direction_median_offset_error_mm", criteria.direction_offset_tolerance_mm)):
        subset = summary.loc[(summary["quantity"] == quantity) & (summary["scenario"] == Scenario.DIRECTION.value)]
        for _, row in subset.iterrows():
            if has(row, "median"):
                error = float(row["median"] - row["planted"])
                add(row, criterion, error, bool(abs(error) <= tolerance), f"|error| <= {tolerance}")
    across = summary.loc[(summary["quantity"] == "gamma_v") & (summary["scenario"] == Scenario.ACROSS.value)]
    for _, row in across.iterrows():
        if has(row, "rejection_rate"):
            add(row, "across_detection_rate_gamma_v", float(row["rejection_rate"]), None,
                "reported (reference of G-null)")
    return pd.DataFrame(rows)


NOT_CALIBRATED_VERDICT = "speed-slope not calibrated"
CALIBRATED_VERDICT = "pooled null rejection within its limit for every anchor"


def pooled_null_rejection(fits: pd.DataFrame, intervals: pd.DataFrame, criteria: GateCriteria,
                          nominal: float) -> pd.DataFrame:
    """Rejection rate of gamma_u in G-null pooled over sessions: one row per variant and anchor rank.

    The anchors of a session are ranked by replicate number (0 = first). Per
    row: the rate over the converged fits with its binomial error, the rate with
    every unusable fit counted as a rejection, and the spread between anchors
    that the binomial error does not contain (SD and largest absolute value,
    over sessions, of the difference between a session's rates under its first
    two anchors). ``verdict`` is the same on every row: ``speed-slope not
    calibrated`` as soon as one variant and anchor exceeds the pooled limit with
    unusable fits counted, which is the reading the limit was written for.
    """
    null = fits.loc[fits["scenario"] == Scenario.NULL.value]
    anchors = intervals.loc[intervals["scenario"] == Scenario.NULL.value].copy()
    if len(null) == 0 or len(anchors) == 0:
        raise ValueError("pooled_null_rejection needs G-null fits and G-null reference intervals.")
    anchors["anchor_rank"] = anchors.groupby(["session_id", "smear"])["anchor_replicate"].rank(method="first").astype(int) - 1
    rows = []
    for smear, group in null.groupby("smear", sort=True):
        per_session: dict = {}
        for rank, ranked in anchors.loc[anchors["smear"] == smear].groupby("anchor_rank", sort=True):
            n_fits = n_converged = n_outside = 0
            for _, anchor in ranked.iterrows():
                session = group.loc[group["session_id"] == anchor["session_id"]]
                converged = session.loc[session["status"] == FitStatus.CONVERGED.value]
                outside = int(((converged["gamma_u"] < anchor["gamma_u_low"])
                               | (converged["gamma_u"] > anchor["gamma_u_high"])).sum())
                n_fits, n_converged, n_outside = n_fits + len(session), n_converged + len(converged), n_outside + outside
                if len(converged):
                    per_session.setdefault(anchor["session_id"], {})[int(rank)] = outside / len(converged)
            if n_converged == 0:
                raise ValueError(f"No converged G-null fit for variant {smear!r}.")
            rate = n_outside / n_converged
            rows.append({
                "smear": smear, "anchor_rank": int(rank), "n_sessions": len(ranked), "n_fits": n_fits,
                "n_converged": n_converged, "rejection_rate": rate,
                "rejection_mc_se": binomial_se(rate, n_converged),
                "rejection_rate_unusable_as_rejections": (n_outside + n_fits - n_converged) / n_fits,
                "bound_if_nominal": nominal_upper_bound(nominal, n_converged),
                "limit": criteria.null_max_rejection_pooled})
        differences = np.array([rates[0] - rates[1] for rates in per_session.values() if 0 in rates and 1 in rates])
        for row in rows:
            if row["smear"] == smear:
                row["n_sessions_with_two_anchors"] = len(differences)
                row["between_anchor_difference_sd"] = float(differences.std(ddof=1)) if len(differences) > 1 else np.nan
                row["between_anchor_difference_max_abs"] = float(np.abs(differences).max()) if len(differences) else np.nan
    table = pd.DataFrame(rows)
    exceeded = bool((table["rejection_rate_unusable_as_rejections"] > table["limit"]).any())
    table["verdict"] = NOT_CALIBRATED_VERDICT if exceeded else CALIBRATED_VERDICT
    return table
