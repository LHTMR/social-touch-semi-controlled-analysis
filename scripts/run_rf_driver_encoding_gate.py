"""Simulation gate of the RF-driver encoding model on the real stroke trajectories.

Phases (run in this order; each skips the tasks whose result file exists):

    frames     build the stroke frame table of every session, write the feasibility table
    fits       simulate and fit the replicates of the scenarios
    reference  reference distributions on anchor replicates (needs the fits)
    summary    gate table, acceptance criteria, timing

Everything is written under ``<output_analysed_dir>/encoding_gate/`` (config
``configs/rf_driver_analysis.yaml``); the experimental data folders are read only.
No real spike enters a model fit: the observed spikes place the planted field
and set the simulated spike totals, nothing else.

Example::

    python scripts/run_rf_driver_encoding_gate.py fits --jobs 12 \
        --replicates G-null=200 G-rec=100 G-time=100 G-block=100 G-dir=100 G-shape=100 G-across=100
"""

import os

# One thread per process: the gate parallelises over processes.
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
from analysis.rf_drivers.encoding_gate import (
    SCENARIO_VARIANTS,
    ZERO_SLOPE_SCENARIOS,
    Scenario,
    evaluate_criteria,
    plant,
    pooled_null_rejection,
    reference_intervals,
    run_reference,
    run_replicate,
    summarise_gate,
)
from analysis.rf_drivers.encoding_model import FitStatus, SmearMode, build_encoding_data
from analysis.rf_drivers.io.stroke_frames import build_stroke_frames, feasibility_row, read_stroke_series
from analysis.rf_drivers.io.touch_table import load_touch_table

logger = logging.getLogger("rf_driver_encoding_gate")
GATE_DIRNAME = "encoding_gate"
_DATA_CACHE: dict = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _gate_dir(config) -> Path:
    return config.output_dir(GATE_DIRNAME)


def _frames_path(config, session_id: str) -> Path:
    return _gate_dir(config) / "frames" / f"{session_id}_stroke_frames.pkl"


def _encoding_data(config_path: Path, encoding_path: Path, session_id: str):
    """Per-process cache of (config, settings, data) of a session."""
    key = (str(config_path), str(encoding_path), session_id)
    if key not in _DATA_CACHE:
        config, settings = load_config(config_path), load_encoding_config(encoding_path)
        with open(_frames_path(config, session_id), "rb") as handle:
            frames = pickle.load(handle)
        _DATA_CACHE[key] = (config, settings, build_encoding_data(frames, settings.model.lag_grid_ms))
    return _DATA_CACHE[key]


def _gate_sessions(config, settings) -> list:
    unknown = sorted(set(settings.gate.excluded_sessions) - set(config.session_ids))
    if unknown:
        raise ValueError(f"gate.excluded_sessions names unknown session(s) {unknown}.")
    return [s for s in config.session_ids if s not in settings.gate.excluded_sessions]


# ------------------------------------------------------------------ frames
def phase_frames(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    gate_dir = _gate_dir(config)
    (gate_dir / "frames").mkdir(parents=True, exist_ok=True)
    ranges = config.plausible_ranges
    rows, inputs = [], {}
    for session_id in config.session_ids:
        csv_path = config.series_csv(session_id)
        touch_table = load_touch_table(
            csv_path, session_id=session_id, expected_n_touches=config.expected_n_touches(session_id),
            contact_depth_range_mm=ranges.contact_depth_mm, contact_area_range_mm2=ranges.contact_area_mm2,
            hand_speed_range_mm_s=ranges.hand_speed_mm_s, iff_range_hz=ranges.iff_hz,
            touch_duration_range_s=ranges.touch_duration_s)
        frames = build_stroke_frames(read_stroke_series(csv_path), session_id=session_id,
                                     settings=settings.frames, touch_table=touch_table)
        with open(_frames_path(config, session_id), "wb") as handle:
            pickle.dump(frames, handle)
        row = feasibility_row(frames)
        row["in_gate"] = session_id not in settings.gate.excluded_sessions
        rows.append(row)
        inputs[session_id] = {"series_csv": str(csv_path), "sha256": _sha256(csv_path),
                              "bytes": csv_path.stat().st_size}
        logger.info("%s: %d strokes, %d bins", session_id, row["n_strokes"], row["n_bins"])
    pd.DataFrame(rows).to_csv(gate_dir / "frame_feasibility.csv", index=False)
    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], check=True,
                           capture_output=True, text=True).stdout.strip()
    manifest = {
        "code_commit": commit, "worktree_clean": dirty == "", "repo_root": str(REPO_ROOT),
        "config": str(args.config), "config_sha256": _sha256(args.config),
        "encoding_config": str(args.encoding_config), "encoding_config_sha256": _sha256(args.encoding_config),
        "inputs": inputs, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(gate_dir / "run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


# ------------------------------------------------------------------ fits
def _fit_task_path(gate_dir: Path, session_id: str, scenario: Scenario, replicate: int) -> Path:
    return gate_dir / "tasks" / f"fit__{session_id}__{scenario.value}__{replicate:04d}.pkl"


def _fit_task(config_path, encoding_path, session_id, session_index, scenario, replicate, out_path) -> float:
    _, settings, data = _encoding_data(config_path, encoding_path, session_id)
    started = time.perf_counter()
    rows = run_replicate(data, settings, scenario, replicate, session_index)
    temporary = out_path.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        pickle.dump(rows, handle)
    temporary.replace(out_path)
    return time.perf_counter() - started


def _parse_counts(pairs: list, what: str) -> dict:
    by_value = {scenario.value: scenario for scenario in Scenario}
    counts = {}
    for pair in pairs:
        name, _, number = pair.partition("=")
        if name not in by_value or not number.isdigit():
            raise ValueError(f"{what}: expected SCENARIO=N with SCENARIO in {sorted(by_value)}, got {pair!r}.")
        if by_value[name] in counts:
            raise ValueError(f"{what}: {name} given twice.")
        counts[by_value[name]] = int(number)
    return counts


def _session_cost(config, session_id: str) -> int:
    return _frames_path(config, session_id).stat().st_size


def phase_fits(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    gate_dir = _gate_dir(config)
    (gate_dir / "tasks").mkdir(parents=True, exist_ok=True)
    counts = _parse_counts(args.replicates, "--replicates")
    sessions = _gate_sessions(config, settings)
    if args.sessions:
        unknown = sorted(set(args.sessions) - set(sessions))
        if unknown:
            raise ValueError(f"--sessions names session(s) outside the gate: {unknown}.")
        sessions = [s for s in sessions if s in args.sessions]
    tasks = []
    for session_id in sessions:
        session_index = config.session_ids.index(session_id)
        for scenario, n_replicates in counts.items():
            for replicate in range(args.first_replicate, n_replicates):
                path = _fit_task_path(gate_dir, session_id, scenario, replicate)
                if not path.exists():
                    tasks.append((session_id, session_index, scenario, replicate, path))
    # Replicate order outermost so that an interrupted run holds complete low replicates of everything.
    tasks.sort(key=lambda t: (t[3], -_session_cost(config, t[0])))
    logger.info("fits: %d task(s) to run on %d process(es)", len(tasks), args.jobs)
    started = time.perf_counter()
    seconds = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_fit_task)(args.config, args.encoding_config, *task) for task in tasks)
    logger.info("fits: %d task(s), %.0f core-seconds, %.0f s wall", len(tasks), float(np.sum(seconds)),
                time.perf_counter() - started)


def _collect_fits(gate_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((gate_dir / "tasks").glob("fit__*.pkl")):
        with open(path, "rb") as handle:
            rows.extend(pickle.load(handle))
    if not rows:
        raise ValueError(f"No fit task result under {gate_dir / 'tasks'}.")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ reference
def _reference_task_path(gate_dir, session_id, scenario, variant, anchor, chunk) -> Path:
    return gate_dir / "tasks" / (
        f"ref__{session_id}__{scenario.value}__{variant.value}__a{anchor:04d}__c{chunk:03d}.pkl")


def _reference_task(config_path, encoding_path, session_id, session_index, scenario, variant, anchor,
                    anchor_x, anchor_lag, chunk, n_replicates, out_path) -> float:
    _, settings, data = _encoding_data(config_path, encoding_path, session_id)
    started = time.perf_counter()
    table = run_reference(data, settings, scenario, variant, anchor, np.asarray(anchor_x), anchor_lag, chunk,
                          n_replicates, session_index)
    temporary = out_path.with_suffix(".tmp")
    table.to_pickle(temporary)
    temporary.replace(out_path)
    return time.perf_counter() - started


def phase_reference(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    gate_dir = _gate_dir(config)
    anchors = _parse_counts(args.anchors, "--anchors")
    if args.n_reference % args.chunk_size != 0:
        raise ValueError("--n-reference must be a multiple of --chunk-size.")
    fits = _collect_fits(gate_dir)
    tasks = []
    for scenario, n_anchors in anchors.items():
        if scenario not in ZERO_SLOPE_SCENARIOS:
            raise ValueError(f"{scenario.value} plants a non-zero slope; it uses the reference of G-null.")
        for session_id in _gate_sessions(config, settings):
            if args.sessions and session_id not in args.sessions:
                continue
            session_index = config.session_ids.index(session_id)
            for variant in SCENARIO_VARIANTS[scenario]:
                usable = fits.loc[(fits["session_id"] == session_id) & (fits["scenario"] == scenario.value)
                                  & (fits["smear"] == variant.value)
                                  & (fits["status"] == FitStatus.CONVERGED.value)].sort_values("replicate")
                if len(usable) < n_anchors:
                    raise ValueError(
                        f"{session_id} {scenario.value} {variant.value}: {len(usable)} converged fit(s) for "
                        f"{n_anchors} anchor(s); the reference distribution cannot be built.")
                for _, anchor in usable.head(n_anchors).iterrows():
                    for chunk in range(args.n_reference // args.chunk_size):
                        path = _reference_task_path(gate_dir, session_id, scenario, variant,
                                                    int(anchor["replicate"]), chunk)
                        if not path.exists():
                            tasks.append((session_id, session_index, scenario, variant, int(anchor["replicate"]),
                                          list(anchor["x"]), int(anchor["lag_ms"]), chunk, args.chunk_size, path))
    tasks.sort(key=lambda t: (t[7], -_session_cost(config, t[0])))
    logger.info("reference: %d task(s) to run on %d process(es)", len(tasks), args.jobs)
    started = time.perf_counter()
    seconds = Parallel(n_jobs=args.jobs, batch_size=1)(
        delayed(_reference_task)(args.config, args.encoding_config, *task) for task in tasks)
    logger.info("reference: %d task(s), %.0f core-seconds, %.0f s wall", len(tasks), float(np.sum(seconds)),
                time.perf_counter() - started)


# ------------------------------------------------------------------ summary
def phase_summary(args) -> None:
    config, settings = load_config(args.config), load_encoding_config(args.encoding_config)
    gate_dir = _gate_dir(config)
    fits = _collect_fits(gate_dir)
    fits.drop(columns=["x"]).to_csv(gate_dir / "gate_fits.csv", index=False)
    reference_paths = sorted((gate_dir / "tasks").glob("ref__*.pkl"))
    if not reference_paths:
        raise ValueError("No reference task result: run the 'reference' phase first.")
    reference = pd.concat([pd.read_pickle(path) for path in reference_paths], ignore_index=True)
    reference.to_csv(gate_dir / "gate_reference.csv", index=False)
    intervals = reference_intervals(reference, settings.inference.reference_central_mass)
    intervals.to_csv(gate_dir / "gate_reference_intervals.csv", index=False)

    planted_rows = []
    for session_id in sorted(fits["session_id"].unique()):
        _, _, data = _encoding_data(args.config, args.encoding_config, session_id)
        for scenario in Scenario:
            planted_rows.append({"session_id": session_id, "scenario": scenario.value,
                                 **plant(data, settings, scenario).values})
    planted_values = pd.DataFrame(planted_rows)
    summary = summarise_gate(fits, intervals, settings, planted_values)
    with open(gate_dir / "run_manifest.json", "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    for table in (summary,):
        table["code_commit"] = manifest["code_commit"]
        table["encoding_config_sha256"] = manifest["encoding_config_sha256"]
    summary.to_csv(gate_dir / "simulation_gate.csv", index=False)
    criteria = evaluate_criteria(summary, settings.gate.criteria)
    criteria.to_csv(gate_dir / "gate_criteria.csv", index=False)
    pooled = pooled_null_rejection(fits, intervals, settings.gate.criteria,
                                   1.0 - settings.inference.reference_central_mass)
    pooled.to_csv(gate_dir / "gate_pooled_null.csv", index=False)
    with open(gate_dir / "gate_verdict.txt", "w", encoding="utf-8") as handle:
        handle.write(f"{pooled['verdict'].iloc[0]}\n")
    timing = (fits.groupby(["session_id", "scenario", "smear"])
              .agg(n_fits=("seconds", "size"), median_seconds=("seconds", "median"),
                   total_seconds=("seconds", "sum"), median_evaluations=("n_evaluations", "median"))
              .reset_index())
    timing.to_csv(gate_dir / "timing.csv", index=False)
    status = fits.groupby(["session_id", "scenario", "smear", "status"]).size().unstack(fill_value=0)
    status.to_csv(gate_dir / "gate_fit_status.csv")
    logger.info("summary: %d fit rows, %d reference rows, %d criteria rows -> %s", len(fits), len(reference),
                len(criteria), gate_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--encoding-config", type=Path, default=DEFAULT_ENCODING_CONFIG_PATH)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("frames")
    fits = phases.add_parser("fits")
    fits.add_argument("--replicates", nargs="+", required=True, metavar="SCENARIO=N")
    fits.add_argument("--jobs", type=int, required=True)
    fits.add_argument("--first-replicate", type=int, required=True)
    fits.add_argument("--sessions", nargs="*", default=[])
    reference = phases.add_parser("reference")
    reference.add_argument("--anchors", nargs="+", required=True, metavar="SCENARIO=N")
    reference.add_argument("--n-reference", type=int, required=True)
    reference.add_argument("--chunk-size", type=int, required=True)
    reference.add_argument("--jobs", type=int, required=True)
    reference.add_argument("--sessions", nargs="*", default=[])
    phases.add_parser("summary")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    {"frames": phase_frames, "fits": phase_fits, "reference": phase_reference,
     "summary": phase_summary}[args.phase](args)


if __name__ == "__main__":
    main()
