"""Response lag per neuron (model-free and model-based), its validation, and the single-hill adequacy test.

Phases (frame tables must exist: ``run_rf_driver_encoding_gate.py frames``):

    validate   model-free lag on planted data: real trajectories of every session, plus one
               synthetic session; single hill, two hotspots, direction offset, field cut by the
               coverage edge. Bias, spread and coverage of the block range.
    adequacy   held-out hill-against-map test on planted data: G-null (false flags), G-shape,
               and G-shape with the hotspots further apart.
    real       the lag table of the real neurons, the adequacy verdict of their fits, one figure each.

Everything is written under ``<output_analysed_dir>/encoding_lag/``.

The quantity is called the **effective latency**: the shift between the tracked contact
position and the spikes that best aligns them. It contains the afferent's conduction and
response time, the response dynamics (a pure delay of 20 ms followed by an exponential
jitter of mean 15 ms reads as 30 to 35 ms) and any offset between the tracker clock and the
spike clock. ``lag_metadata.json`` repeats this next to the table.
"""

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import json
import logging
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.rf_drivers.interpreter_guard import require_own_checkout

require_own_checkout()

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, load_encoding_config
from analysis.rf_drivers.encoding_gate import Scenario, draw_replicate, plant, replicate_rng
from analysis.rf_drivers.encoding_lag import (
    AdequacyVerdict,
    LagStatus,
    block_range,
    constant_time_lag,
    hill_adequacy,
    level_lags,
    map_lag,
    model_lag,
    subset_strokes,
)
from analysis.rf_drivers.encoding_model import (
    SmearMode,
    build_encoding_data,
    driven_rate,
    fit_encoding_model,
)

logger = logging.getLogger("rf_driver_encoding_lag")
GATE_DIRNAME, OUT_DIRNAME = "encoding_gate", "encoding_lag"
SYNTHETIC_ID = "synthetic_3_blocks"
#: Validation scenarios: label -> (gate scenario, field cut by the coverage edge).
VALIDATION = {"single_hill": (Scenario.NULL, False), "two_hotspots": (Scenario.SHAPE, False),
              "direction_offset": (Scenario.DIRECTION, False), "edge_cut": (Scenario.NULL, True)}


def _frames(config, session_id, work_dir):
    path = (Path(work_dir) / f"{SYNTHETIC_ID}_stroke_frames.pkl" if session_id == SYNTHETIC_ID
            else config.output_dir(GATE_DIRNAME) / "frames" / f"{session_id}_stroke_frames.pkl")
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _write_synthetic(work_dir: Path, settings) -> None:
    """One synthetic session from the package generator (tests' specification), as a frame table."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "rf_drivers"))
    from rf_drivers_encoding_fixtures import encoding_spec, frames_from_spec

    path = work_dir / f"{SYNTHETIC_ID}_stroke_frames.pkl"
    if path.exists():
        return
    _, _, _, _, frames = frames_from_spec(encoding_spec(), work_dir, settings)
    with open(path, "wb") as handle:
        pickle.dump(replace(frames, session_id=SYNTHETIC_ID), handle)


def _planted(data, settings, scenario, edge_cut):
    planted = plant(data, settings, scenario)
    if not edge_cut:
        return planted
    # Centre the hill 2 mm inside the far end of the covered positions: about half of it is never touched.
    layout, x = planted.layout, planted.x.copy()
    design = data.design(planted.lag_ms)
    before = driven_rate(x, layout, data.covariates, design).sum()
    x[layout.index["mu_u"]] = data.position_box[1] - 2.0
    after = driven_rate(x, layout, data.covariates, design).sum()
    x[layout.span("g", layout.n_cells)] += np.log(before / after)          # keep the spike total
    if (x < layout.lower).any() or (x > layout.upper).any():
        raise ValueError(f"{data.session_id}: edge-cut plant is outside the bounds.")
    return replace(planted, x=x, values={**planted.values, "mu_u_mm": float(x[layout.index["mu_u"]])})


def _range_columns(found) -> dict:
    return {"range_kind": found.kind.value, "range_status": found.status.value, "range_low_ms": found.low,
            "range_high_ms": found.high, "n_resamples": found.n_resamples, "n_resamples_used": found.n_used}


# ------------------------------------------------------------------ validate
def _validate_task(config_path, encoding_path, work_dir, session_id, session_index, label, replicates,
                   n_bootstrap) -> list:
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    frames = _frames(config, session_id, work_dir)
    data = build_encoding_data(frames, settings.lag.grid_ms)
    scenario, edge_cut = VALIDATION[label]
    if int(data.counts.sum()) < settings.gate.min_spikes_for_centre:
        raise ValueError(f"{session_id}: too few spikes to plant a field.")
    planted = _planted(data, settings, scenario, edge_cut)
    rows = []
    for replicate in replicates:
        rng = replicate_rng(settings.seed, session_index, scenario, replicate, stream=50 + int(edge_cut))
        simulated = replace(frames, counts=draw_replicate(planted, data, settings, rng))
        pooled = map_lag(simulated, settings)
        found = block_range(simulated, settings, lambda f: map_lag(f, settings), rng, n_bootstrap)
        constant, kappa = constant_time_lag(simulated, settings)
        rows.append({
            "session_id": session_id, "scenario": label, "replicate": replicate,
            "planted_lag_ms": planted.values["lag_ms"], "planted_kappa_mm": planted.values["kappa_mm"],
            "status": pooled.status.value, "lag_grid_ms": pooled.lag_ms, "lag_ms": pooled.lag_interpolated_ms,
            **_range_columns(found), "tau_status": constant.status.value, "tau_ms": constant.lag_interpolated_ms,
            "kappa_mm": kappa, "n_spikes": pooled.n_spikes})
    return rows


def phase_validate(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    out_dir = config.output_dir(OUT_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic(args.work_dir, settings)
    sessions = [*config.session_ids, SYNTHETIC_ID]
    chunks = [list(range(start, min(start + args.chunk, args.replicates)))
              for start in range(0, args.replicates, args.chunk)]
    tasks = [(session_id, index, label, chunk) for index, session_id in enumerate(sessions)
             for label in VALIDATION for chunk in chunks]
    results = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_validate_task)(args.config, args.encoding_config, args.work_dir, *task, args.bootstrap)
        for task in tasks)
    table = pd.DataFrame([row for rows in results for row in rows])
    table.to_csv(out_dir / "validation_replicates.csv", index=False)
    summary = []
    for (session_id, label), group in table.groupby(["session_id", "scenario"], sort=True):
        ok = group.loc[group["status"] == LagStatus.OK.value]
        truth = float(group["planted_lag_ms"].iloc[0])
        ranged = ok.loc[ok["range_low_ms"].notna()]
        tau = group.loc[group["tau_status"] == LagStatus.OK.value]
        summary.append({
            "session_id": session_id, "scenario": label, "planted_lag_ms": truth,
            "planted_kappa_mm": float(group["planted_kappa_mm"].iloc[0]), "n_replicates": len(group),
            "ok_share": len(ok) / len(group),
            "lag_bias_ms": float(ok["lag_ms"].mean() - truth) if len(ok) else np.nan,
            "lag_sd_ms": float(ok["lag_ms"].std(ddof=1)) if len(ok) > 1 else np.nan,
            "lag_median_abs_error_ms": float((ok["lag_ms"] - truth).abs().median()) if len(ok) else np.nan,
            "range_kind": group["range_kind"].iloc[0], "n_with_range": len(ranged),
            "range_coverage": float(((ranged["range_low_ms"] <= truth) & (truth <= ranged["range_high_ms"])).mean())
            if len(ranged) else np.nan,
            "range_median_width_ms": float((ranged["range_high_ms"] - ranged["range_low_ms"]).median())
            if len(ranged) else np.nan,
            "tau_ok_share": len(tau) / len(group),
            "tau_bias_ms": float(tau["tau_ms"].mean() - truth) if len(tau) else np.nan,
            "tau_sd_ms": float(tau["tau_ms"].std(ddof=1)) if len(tau) > 1 else np.nan,
            "kappa_mean_mm": float(tau["kappa_mm"].mean()) if len(tau) else np.nan,
            "kappa_sd_mm": float(tau["kappa_mm"].std(ddof=1)) if len(tau) > 1 else np.nan})
    pd.DataFrame(summary).to_csv(out_dir / "validation_summary.csv", index=False)
    logger.info("validate: %d replicate rows -> %s", len(table), out_dir)


# ------------------------------------------------------------------ adequacy on planted data
def _adequacy_task(config_path, encoding_path, session_id, session_index, label, scenario_value, separation,
                   replicates) -> list:
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    if separation is not None:
        settings = replace(settings, gate=replace(settings.gate, planted=replace(
            settings.gate.planted, hotspot_separation_mm=separation)))
    frames = _frames(config, session_id, None)
    data = build_encoding_data(frames, settings.model.lag_grid_ms)
    scenario = Scenario(scenario_value)
    planted = plant(data, settings, scenario)
    rows = []
    for replicate in replicates:
        rng = replicate_rng(settings.seed, session_index, scenario, replicate, stream=70)
        simulated = replace(frames, counts=draw_replicate(planted, data, settings, rng))
        fit = fit_encoding_model(data.with_counts(simulated.counts), settings, smear=SmearMode.ZERO, rng=rng)
        result = hill_adequacy(simulated, fit, settings, rng)
        rows.append({"session_id": session_id, "scenario": label, "replicate": replicate,
                     "fit_status": fit.status.value, "lag_ms": fit.lag_ms,
                     "s_u0_mm": fit.parameters["s_u0_mm"], "difference": result.difference,
                     "difference_per_spike": result.difference_per_spike,
                     "n_held_out_spikes": result.n_held_out_spikes,
                     "n_fold_fits_not_converged": result.n_fold_fits_not_converged,
                     "verdict": result.verdict.value,
                     "flag_not_adequate": result.verdict is AdequacyVerdict.NOT_ADEQUATE})
    return rows


def phase_adequacy(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    out_dir = config.output_dir(OUT_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = [s for s in config.session_ids if s not in settings.gate.excluded_sessions]
    cases = [("G-null", Scenario.NULL.value, None), ("G-shape_12mm", Scenario.SHAPE.value, None),
             (f"G-shape_{args.far_separation:g}mm", Scenario.SHAPE.value, args.far_separation)]
    chunks = [list(range(start, min(start + args.chunk, args.replicates)))
              for start in range(0, args.replicates, args.chunk)]
    tasks = [(session_id, config.session_ids.index(session_id), *case, chunk)
             for chunk in chunks for session_id in sessions for case in cases]
    results = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_adequacy_task)(args.config, args.encoding_config, *task) for task in tasks)
    table = pd.DataFrame([row for rows in results for row in rows])
    table.to_csv(out_dir / "adequacy_planted_replicates.csv", index=False)
    summary = (table.groupby(["session_id", "scenario"])
               .agg(n=("flag_not_adequate", "size"), flag_rate=("flag_not_adequate", "mean"),
                    median_difference=("difference", "median"), median_s_u0_mm=("s_u0_mm", "median"),
                    fit_converged_share=("fit_status", lambda s: float((s == "converged").mean())))
               .reset_index())
    summary["flag_rate_mc_se"] = np.sqrt(summary["flag_rate"] * (1 - summary["flag_rate"]) / summary["n"])
    summary.to_csv(out_dir / "adequacy_planted_summary.csv", index=False)
    logger.info("adequacy: %d rows -> %s", len(table), out_dir)


# ------------------------------------------------------------------ real neurons
def _row(session_id, method, estimate, found, n_blocks, **extra) -> dict:
    return {"neuron": session_id, "method": method, "status": estimate.status.value,
            "effective_latency_ms": estimate.lag_interpolated_ms if estimate.status is LagStatus.OK else np.nan,
            **_range_columns(found), "n_blocks": n_blocks,
            # Not estimates: where the criterion peaks on the grid, and the lags it cannot tell from that peak.
            "grid_optimum_ms": estimate.lag_ms, "within_drop_low_ms": estimate.within_drop_low_ms,
            "within_drop_high_ms": estimate.within_drop_high_ms, "criterion_drop": estimate.drop,
            "n_spikes": estimate.n_spikes, "n_strokes": estimate.n_strokes, **extra}


def _real_map_task(config_path, encoding_path, session_id, session_index) -> tuple:
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    frames = _frames(config, session_id, None)
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, 901, session_index]))
    n_boot = settings.lag.n_bootstrap

    def blocks_of(part):
        return int(part.strokes["block_order_id"].nunique())

    def one(part, method, **extra):
        estimate = map_lag(part, settings)
        found = block_range(part, settings, lambda f: map_lag(f, settings), rng, n_boot)
        return _row(session_id, method, estimate, found, blocks_of(part), **extra), estimate

    rows, curves = [], {}
    row, estimate = one(frames, "map_pooled")
    rows.append(row)
    curves["map_pooled"] = estimate.criterion
    for direction in (1, -1):
        member = (frames.strokes["direction"] == direction).to_numpy()
        if member.any():
            row, estimate = one(subset_strokes(frames, member), f"map_direction_{'plus' if direction > 0 else 'minus'}")
            rows.append(row)
            curves[row["method"]] = estimate.criterion
    for level in sorted(frames.strokes["speed_instructed_cm_s"].unique()):
        member = (frames.strokes["speed_instructed_cm_s"] == level).to_numpy()
        row, estimate = one(subset_strokes(frames, member), f"map_level_{level:g}cm_s",
                            mean_speed_mm_s=float(frames.strokes.loc[member, "speed_mm_s"].mean()))
        rows.append(row)
        curves[row["method"]] = estimate.criterion
    constant, kappa = constant_time_lag(frames, settings)
    found = block_range(frames, settings, lambda f: constant_time_lag(f, settings)[0], rng, n_boot)
    rows.append(_row(session_id, "map_constant_time_tau", constant, found, blocks_of(frames), kappa_mm=kappa))
    return rows, curves, level_lags(frames, settings).assign(neuron=session_id)


def _real_model_task(config_path, encoding_path, session_id, session_index) -> tuple:
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    frames = _frames(config, session_id, None)
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, 902, session_index]))
    n_spikes = int(frames.counts.sum())
    if n_spikes < settings.lag.min_spikes:
        raise ValueError(f"{session_id}: too few spikes for the model-based lag.")
    estimate, fit = model_lag(frames, settings, rng)
    found = block_range(frames, settings, lambda f: model_lag(f, settings, rng)[0], rng,
                        settings.lag.n_model_bootstrap)
    row = _row(session_id, "model_profile", estimate, found, int(frames.strokes["block_order_id"].nunique()),
               kappa_mm=fit.parameters["kappa_mm"], model_fit_status=fit.status.value)
    # Adequacy of the full single-hill model (free width slopes, no smear) at its own lag.
    data = build_encoding_data(frames, settings.lag.grid_ms)
    full = fit_encoding_model(data, settings, smear=SmearMode.ZERO, rng=rng)
    result = hill_adequacy(frames, full, settings, rng)
    adequacy = {"neuron": session_id, "fit_status": full.status.value, "lag_ms": full.lag_ms,
                "map_held_out_loglik": result.map_loglik, "hill_held_out_loglik": result.hill_loglik,
                "difference": result.difference, "difference_per_spike": result.difference_per_spike,
                "n_held_out_spikes": result.n_held_out_spikes,
                "n_fold_fits_not_converged": result.n_fold_fits_not_converged,
                "verdict": result.verdict.value}
    profile = pd.DataFrame({"lag_ms": estimate.criterion["lag_ms"], "criterion": estimate.criterion["criterion"]})
    return row, adequacy, profile


def _figure(session_id, curves, model_profile, table, levels, out_path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, style in (("map_pooled", "k-"), ("map_direction_plus", "C0--"), ("map_direction_minus", "C3--")):
        curve = curves.get(name)
        if curve is not None and len(curve):
            axes[0].plot(curve["lag_ms"], curve["criterion"] - curve["criterion"].max(), style, label=name)
    if model_profile is not None and len(model_profile):
        axes[0].plot(model_profile["lag_ms"], model_profile["criterion"] - model_profile["criterion"].max(),
                     "C2:", label="model_profile")
    axes[0].set_xlabel("lag (ms)")
    axes[0].set_ylabel("log-likelihood below its maximum")
    axes[0].set_title("held-out map likelihood and model profile")
    axes[0].legend(fontsize=7)
    shown = table.loc[~table["method"].str.startswith("map_level")].reset_index(drop=True)
    for position, row in shown.iterrows():
        if np.isfinite(row["effective_latency_ms"]):
            axes[1].plot(row["effective_latency_ms"], position, "ko")
        elif np.isfinite(row["within_drop_low_ms"]):
            axes[1].plot([row["within_drop_low_ms"], row["within_drop_high_ms"]], [position, position],
                         color="0.7", lw=4)          # no estimate: the lags the criterion cannot tell apart
        if np.isfinite(row["range_low_ms"]):
            axes[1].plot([row["range_low_ms"], row["range_high_ms"]], [position, position], "k-")
    axes[1].set_yticks(range(len(shown)))
    axes[1].set_yticklabels([f"{m}\n[{s}]" for m, s in zip(shown["method"], shown["status"])], fontsize=6)
    axes[1].set_xlabel("effective latency (ms); black: estimate and block range; grey: no estimate")
    axes[1].set_title("estimates")
    usable = levels.loc[levels["status"] == LagStatus.OK.value]
    axes[2].plot(1000 * levels["mean_inverse_speed_s_mm"], levels["lag_ms"], "o", color="0.7", label="grid optimum (any status)")
    axes[2].plot(1000 * usable["mean_inverse_speed_s_mm"], usable["lag_interpolated_ms"], "ko", label="status ok")
    for _, level in levels.iterrows():
        axes[2].annotate(f"{level['level_cm_s']:g} cm/s", (1000 * level["mean_inverse_speed_s_mm"], level["lag_ms"]),
                         fontsize=6)
    axes[2].set_xlabel("mean 1 / speed (ms per mm)")
    axes[2].set_ylabel("lag (ms)")
    axes[2].set_title("lag by speed level: slope = constant displacement (mm)")
    axes[2].legend(fontsize=7)
    figure.suptitle(f"{session_id} - effective latency (PRELIMINARY)")
    figure.tight_layout()
    figure.savefig(out_path, dpi=130)
    plt.close(figure)


def phase_real(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    out_dir = config.output_dir(OUT_DIRNAME)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    sessions = list(config.session_ids)
    model_sessions = [s for s in sessions
                      if int(_frames(config, s, None).counts.sum()) >= settings.lag.min_spikes]
    maps = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_real_map_task)(args.config, args.encoding_config, s, sessions.index(s)) for s in sessions)
    models = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_real_model_task)(args.config, args.encoding_config, s, sessions.index(s)) for s in model_sessions)
    rows = [row for map_rows, _, _ in maps for row in map_rows] + [row for row, _, _ in models]
    table = pd.DataFrame(rows)
    table.insert(1, "label", "PRELIMINARY")
    table = table.sort_values(["neuron", "method"]).reset_index(drop=True)
    table.to_csv(out_dir / "lag_table.csv", index=False)
    metadata = {
        "quantity": "effective latency (ms)",
        "definition": "shift between the tracked contact position and the spikes that best aligns them",
        "includes": ["conduction and response time of the afferent",
                     "response dynamics (20 ms pure delay + exponential jitter of mean 15 ms reads as 30-35 ms)",
                     "any offset between the tracker clock and the spike clock"],
        "grid_ms": list(settings.lag.grid_ms),
        "methods": {
            "map_pooled": "model-free: lag whose binned position map predicts held-out trials best",
            "map_direction_plus / map_direction_minus": "the same on one stroke direction",
            "map_level_<v>cm_s": "the same on one instructed speed level",
            "map_constant_time_tau": "intercept of level latency against 1 / speed; the slope kappa_mm is a "
                                     "constant displacement along the motion",
            "model_profile": "lag profile of the single-hill model, width slopes fixed at zero"},
        "estimate_column": "effective_latency_ms (NaN unless status is 'ok')",
        "range": "block resampling with the latency re-estimated in every resample; a resample that is not "
                 "'ok' never enters; leave-one-block-out needs every resample, the bootstrap at least "
                 f"{settings.inference.min_usable_refit_share} of them",
        "statuses": [status.value for status in LagStatus],
        "label": "PRELIMINARY",
    }
    with open(out_dir / "lag_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    pd.DataFrame([adequacy for _, adequacy, _ in models]).to_csv(out_dir / "adequacy_real.csv", index=False)
    pd.concat([levels for _, _, levels in maps], ignore_index=True).to_csv(out_dir / "lag_by_level.csv", index=False)
    profiles = {session_id: profile for session_id, (_, _, profile) in zip(model_sessions, models)}
    for session_id, (_, curves, levels) in zip(sessions, maps):
        _figure(session_id, curves, profiles.get(session_id), table.loc[table["neuron"] == session_id], levels,
                out_dir / "figures" / f"{session_id}_lag.png")
    logger.info("real: %d rows -> %s", len(table), out_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--encoding-config", type=Path, default=DEFAULT_ENCODING_CONFIG_PATH)
    parser.add_argument("--jobs", type=int, required=True)
    phases = parser.add_subparsers(dest="phase", required=True)
    validate = phases.add_parser("validate")
    validate.add_argument("--replicates", type=int, required=True)
    validate.add_argument("--chunk", type=int, required=True)
    validate.add_argument("--bootstrap", type=int, required=True)
    validate.add_argument("--work-dir", type=Path, required=True)
    adequacy = phases.add_parser("adequacy")
    adequacy.add_argument("--replicates", type=int, required=True)
    adequacy.add_argument("--chunk", type=int, required=True)
    adequacy.add_argument("--far-separation", type=float, required=True)
    phases.add_parser("real")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    {"validate": phase_validate, "adequacy": phase_adequacy, "real": phase_real}[args.phase](args)


if __name__ == "__main__":
    main()
