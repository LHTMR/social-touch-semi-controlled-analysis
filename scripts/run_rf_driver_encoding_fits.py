"""PRELIMINARY real-data fits of the RF-driver encoding model, for the neurons that passed the gate.

Reads the gate's ``gate_criteria.csv`` (``scripts/run_rf_driver_encoding_gate.py summary``) and
fits the real spikes of a session only if the session passed; every other session is written
with an explicit status and no estimate. Writes under ``<output_analysed_dir>/encoding_preliminary/``.

Gate rule per session (model variant without temporal smear, every anchor):

* ``field``  : G-dir recovers the lag and the direction offset. Required for any estimate.
* ``gamma_u`` and ``gamma_v`` are never reported: the gate's verdict is ``speed-slope not
  calibrated`` (the null rejection rate depends on the reference anchor and exceeds its pooled
  limit), and the across-axis slope is not recoverable in any session. Both columns carry the
  status ``not_calibrated`` and no number, in the parameter table and in the interval table.

Per fitted session and variant: point estimates, fit status, Hessian verdicts, lag profile,
residual-map diagnostic, trial dispersion, and the block-level uncertainty its block count
allows (block bootstrap, leave-one-block-out range, or none).
"""

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import hashlib
import json
import logging
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.rf_drivers.interpreter_guard import REPO_ROOT, require_own_checkout

require_own_checkout()

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, load_encoding_config
from analysis.rf_drivers.encoding_gate import fit_row, restored_fit
from analysis.rf_drivers.encoding_inference import (
    NOT_CALIBRATED_LABEL,
    IntervalKind,
    block_bootstrap,
    interval_kind,
    leave_one_block_out,
    summarise_refits,
)
from analysis.rf_drivers.encoding_model import FitStatus, SmearMode, build_encoding_data, fit_encoding_model

logger = logging.getLogger("rf_driver_encoding_fits")
GATE_DIRNAME = "encoding_gate"
OUT_DIRNAME = "encoding_preliminary"
LABEL = "PRELIMINARY"


def gate_verdicts(criteria: pd.DataFrame, sessions: list) -> pd.DataFrame:
    """Per session: which statements the gate allows (see the module docstring)."""
    zero = criteria.loc[criteria["smear"] == SmearMode.ZERO.value]

    def all_pass(session_id: str, names: tuple) -> bool:
        rows = zero.loc[(zero["session_id"] == session_id) & zero["criterion"].isin(names)]
        if set(rows["criterion"]) != set(names):
            raise ValueError(f"{session_id}: gate criteria {sorted(set(names) - set(rows['criterion']))} are missing.")
        return bool(rows["passed"].astype(bool).all())

    rows = []
    for session_id in sessions:
        if session_id not in set(criteria["session_id"]):
            rows.append({"session_id": session_id, "gate_field": False, "gate_gamma_u": False,
                         "gamma_u_label": NOT_CALIBRATED_LABEL,
                         "gate_note": "excluded from the gate: not identifiable in the design pilot"})
            continue
        field = all_pass(session_id, ("direction_median_lag_error_ms", "direction_median_offset_error_mm"))
        rows.append({"session_id": session_id, "gate_field": field, "gate_gamma_u": False,
                     "gamma_u_label": NOT_CALIBRATED_LABEL, "gate_note": "" if field else "G-dir criteria failed"})
    return pd.DataFrame(rows)


def _load_frames(config, session_id: str):
    with open(config.output_dir(GATE_DIRNAME) / "frames" / f"{session_id}_stroke_frames.pkl", "rb") as handle:
        return pickle.load(handle)


def _main_fit(config_path, encoding_path, session_id, variant_value, seed_index):
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    frames = _load_frames(config, session_id)
    data = build_encoding_data(frames, settings.model.lag_grid_ms)
    variant = SmearMode(variant_value)
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, 777, seed_index, list(SmearMode).index(variant)]))
    fit = fit_encoding_model(data, settings, smear=variant, rng=rng)
    row = fit_row(fit, data, settings)
    row.update({"session_id": session_id, "n_blocks": int(frames.strokes["block_order_id"].nunique()),
                "n_strokes": len(frames.strokes), "n_spikes": float(data.counts.sum())})
    profile = fit.lag_profile.assign(session_id=session_id, smear=variant_value)
    return row, profile


def _refit_chunk(config_path, encoding_path, session_id, variant_value, x, lag_ms, kind_value, chunk, n, seed_index):
    config, settings = load_config(config_path), load_encoding_config(encoding_path)
    frames = _load_frames(config, session_id)
    data = build_encoding_data(frames, settings.model.lag_grid_ms)
    fit = restored_fit(data, settings, SmearMode(variant_value), np.asarray(x), lag_ms)
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, 778, seed_index, chunk,
                                                        list(SmearMode).index(SmearMode(variant_value))]))
    if kind_value == IntervalKind.BLOCK_BOOTSTRAP.value:
        table = block_bootstrap(frames, fit, settings, rng, n)
        table["replicate"] = table["replicate"] + chunk * n
    else:
        table = leave_one_block_out(frames, fit, settings, rng)
    return table.assign(session_id=session_id, smear=variant_value)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--encoding-config", type=Path, default=DEFAULT_ENCODING_CONFIG_PATH)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--bootstrap-chunk", type=int, required=True)
    parser.add_argument("--variants", nargs="+", required=True, choices=[mode.value for mode in SmearMode])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    out_dir = config.output_dir(OUT_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    criteria = pd.read_csv(config.output_dir(GATE_DIRNAME) / "gate_criteria.csv")
    verdicts = gate_verdicts(criteria, list(config.session_ids))
    verdicts.insert(1, "label", LABEL)
    verdicts.to_csv(out_dir / "gate_verdicts.csv", index=False)
    passed = verdicts.loc[verdicts["gate_field"], "session_id"].tolist()
    logger.info("gate passed (field): %s", passed)

    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], check=True,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise ValueError("The working tree is not clean: commit before producing result tables.")
    variants = list(dict.fromkeys(args.variants))
    results = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_main_fit)(args.config, args.encoding_config, session_id, variant, config.session_ids.index(session_id))
        for session_id in passed for variant in variants)
    fits = pd.DataFrame([row for row, _ in results])
    pd.concat([profile for _, profile in results], ignore_index=True).to_csv(out_dir / "lag_profile.csv", index=False)

    n_bootstrap, chunk = settings.inference.n_bootstrap, args.bootstrap_chunk
    if n_bootstrap % chunk != 0:
        raise ValueError("--bootstrap-chunk must divide inference.n_bootstrap.")
    tasks = []
    for _, row in fits.iterrows():
        kind = interval_kind(int(row["n_blocks"]), settings.inference)
        if row["status"] != FitStatus.CONVERGED.value or kind is IntervalKind.NONE:
            continue
        n_chunks = n_bootstrap // chunk if kind is IntervalKind.BLOCK_BOOTSTRAP else 1
        tasks += [(row["session_id"], row["smear"], row["x"], int(row["lag_ms"]), kind.value, c, chunk,
                   config.session_ids.index(row["session_id"])) for c in range(n_chunks)]
    refit_tables = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_refit_chunk)(args.config, args.encoding_config, *task) for task in tasks)
    refits = pd.concat(refit_tables, ignore_index=True) if refit_tables else pd.DataFrame()
    refits.to_csv(out_dir / "block_refits.csv", index=False)

    interval_rows = []
    for _, row in fits.iterrows():
        kind = interval_kind(int(row["n_blocks"]), settings.inference)
        base = {"session_id": row["session_id"], "smear": row["smear"]}
        if row["status"] != FitStatus.CONVERGED.value or kind is IntervalKind.NONE:
            interval_rows.append({**base, "parameter": "all", "interval_kind": IntervalKind.NONE.value
                                  if kind is IntervalKind.NONE else "fit_not_converged"})
            continue
        own = refits.loc[(refits["session_id"] == row["session_id"]) & (refits["smear"] == row["smear"])]
        interval_rows += summarise_refits(
            own, kind, settings.inference.reference_central_mass,
            settings.inference.min_usable_refit_share).assign(**base).to_dict("records")
    intervals = pd.DataFrame(interval_rows)
    intervals.to_csv(out_dir / "block_intervals.csv", index=False)

    # Parameters table: one row per session and variant; estimates only where the fit converged and the gate allows.
    estimate_columns = ["mu_u_mm", "mu_v_mm", "s_u0_mm", "s_v0_mm", "gamma_u", "gamma_v", "theta_deg",
                        "baseline_hz", "kappa_mm", "lag_ms", "smear_ms"]
    rows = []
    for _, verdict in verdicts.iterrows():
        session_fits = fits.loc[fits["session_id"] == verdict["session_id"]] if len(fits) else fits
        if not verdict["gate_field"]:
            rows.append({"session_id": verdict["session_id"], "label": LABEL, "status": "not_identified_gate",
                         "note": verdict["gate_note"]})
            continue
        for _, row in session_fits.iterrows():
            record = {"session_id": row["session_id"], "label": LABEL, "smear": row["smear"], "status": row["status"],
                      "status_detail": row["status_detail"], "at_bound": row["at_bound"]}
            if row["status"] == FitStatus.CONVERGED.value:
                record.update({name: row[name] for name in estimate_columns})
                for name in ("gamma_u", "gamma_v"):
                    record[name] = np.nan
                    record[f"{name}_status"] = NOT_CALIBRATED_LABEL
                record.update({key: row[key] for key in row.index
                               if key.startswith(("verdict_", "se_", "residual_")) and "gamma" not in key})
                record.update({"parametric_field_inadequate": row["parametric_field_inadequate"],
                               "trial_log_gain_sd": row["trial_log_gain_sd"], "log_likelihood": row["log_likelihood"],
                               "n_blocks": row["n_blocks"], "n_strokes": row["n_strokes"], "n_spikes": row["n_spikes"]})
            rows.append(record)
    pd.DataFrame(rows).to_csv(out_dir / "parameters_preliminary.csv", index=False)
    frames_now = {s: _load_frames(config, s) for s in config.session_ids}
    manifest = {
        "label": LABEL, "code_commit": commit, "worktree_clean": True, "repo_root": str(REPO_ROOT),
        "written": time.strftime("%Y-%m-%d %H:%M:%S"), "variants": variants,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "encoding_config_sha256": hashlib.sha256(Path(args.encoding_config).read_bytes()).hexdigest(),
        "notes": [
            "gamma_u and gamma_v carry the status not_calibrated and no number (gate verdict: speed-slope not calibrated)",
            "block refits re-profile the lag; values on a bound and lags on the grid edge never enter an interval",
            "the lag grid of these fits is model.lag_grid_ms; the effective latency deliverable is ../encoding_lag",
        ],
        "lost_frames": {s: {"n_bridged_frames": f.n_bridged_runs, "n_bridged_rows": f.n_bridged_rows,
                            "bridged_spike_share": f.bridged_spike_share,
                            "n_unbridged_dropouts_excluded": f.n_unbridged_runs,
                            "n_unbridged_rows_excluded": f.n_unbridged_rows} for s, f in frames_now.items()},
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    logger.info("written %s", out_dir)


if __name__ == "__main__":
    main()
