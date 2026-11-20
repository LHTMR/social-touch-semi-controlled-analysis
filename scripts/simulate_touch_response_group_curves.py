"""Simulate the group scoring on real groupings before the real run, into a new folder.

Usage:
    python scripts/simulate_touch_response_group_curves.py <new folder> [--part noise|shapes] [--unit I]
    python scripts/simulate_touch_response_group_curves.py <new folder> --merge <part folder> [<part folder> ...] [--merge-without-shapes-of-unit I]
    python scripts/simulate_touch_response_group_curves.py <new folder> --rescore-training-mean-runs <old folder>
    python scripts/simulate_touch_response_group_curves.py --time-only

A part lets the noise runs, on which the stop rule rests, finish before the long shape runs. Parts
can be merged because each run's seed depends on its identity, not on what else ran with it.

Each folder gets simulation_runs.parquet, simulation_summary.csv, simulation_overlap_gap.csv and
simulation_meta.json. The stop rule's verdict is in the meta file and is printed. Nothing is tuned.
"""

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from analysis.touch_response_curves.group_curve_config import read_group_curves_config_file
from analysis.touch_response_curves.group_curves_workflow import load_validated_inputs, simulation_units
from analysis.touch_response_curves.group_simulation import (
    NOISE_CONDITION,
    overlap_inflation_table,
    rescore_training_mean_runs_on_overall_average,
    run_simulation,
    simulation_jobs,
    stop_rule_verdict,
    summarise_simulation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path, nargs="?")
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_response_group_curves_contact_speed.yaml"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--time-only", action="store_true")
    parser.add_argument("--part", choices=("noise", "shapes"))
    parser.add_argument("--unit", type=int)
    parser.add_argument("--merge", type=Path, nargs="+")
    parser.add_argument("--merge-without-shapes-of-unit", type=int)
    parser.add_argument("--rescore-training-mean-runs", type=Path)
    args = parser.parse_args()
    config = read_group_curves_config_file(args.config)
    compute = replace(config.compute, n_workers=args.workers) if args.workers else config.compute
    groups, touches = load_validated_inputs(config)
    units = simulation_units(config, groups, touches)
    shape_names = config.fit_settings.shape_names

    jobs = simulation_jobs(config.simulation, shape_names, len(units[0]))
    if args.time_only:
        noise_jobs = [job for job in jobs if job.condition == NOISE_CONDITION and job.run < 3]
        start = time.perf_counter()
        sample = run_simulation(units, noise_jobs, config.simulation, shape_names, config.fit_settings.solver, compute)
        elapsed = time.perf_counter() - start
        print(f"{len(noise_jobs)} runs in {elapsed:.0f} s on {compute.n_workers} workers; {len(jobs)} runs in all")
        # The sample ran side by side, so its time is that of its longest run, and this is too.
        print(f"Upper limit on these workers, if every run took as long as the longest: {elapsed * len(jobs) / len(noise_jobs) / 60:.0f} min")
        print(sample[["neuron", "dimension", "rule", "top_score", "named_shape", "shapes_left_comparison"]].to_string())
        return

    if args.output_dir is None:
        raise ValueError("A new output folder is required")
    if args.output_dir.exists():
        raise FileExistsError(f"Output folder already exists: {args.output_dir}")
    if args.rescore_training_mean_runs:
        stored = pd.read_parquet(args.rescore_training_mean_runs / "simulation_runs.parquet")
        stored_conditions = set(zip(stored["neuron"], stored["condition"]))
        in_store = [
            job
            for job in jobs
            if (config.simulation.units[job.unit_index][0], job.condition) in stored_conditions
        ]
        runs = rescore_training_mean_runs_on_overall_average(stored, units, in_store, config.simulation)
    elif args.merge:
        runs = pd.concat([pd.read_parquet(part / "simulation_runs.parquet") for part in args.merge], ignore_index=True)
        identity = ["neuron", "dimension", "condition", "signal_share", "run", "rule"]
        if runs.duplicated(identity).any():
            raise ValueError("The merged parts repeat a run")
        if args.merge_without_shapes_of_unit is not None:
            jobs = [
                job
                for job in jobs
                if job.unit_index != args.merge_without_shapes_of_unit or job.condition == NOISE_CONDITION
            ]
        n_expected = 2 * len(jobs)
        if len(runs) != n_expected:
            raise ValueError(f"The merged parts hold {len(runs)} rows, expected {n_expected}")
    else:
        if args.part == "noise":
            jobs = [job for job in jobs if job.condition == NOISE_CONDITION]
        elif args.part == "shapes":
            jobs = [job for job in jobs if job.condition != NOISE_CONDITION]
        if args.unit is not None:
            jobs = [job for job in jobs if job.unit_index == args.unit]
        runs = run_simulation(units, jobs, config.simulation, shape_names, config.fit_settings.solver, compute)
    summary = summarise_simulation(runs)
    gap = overlap_inflation_table(runs)
    has_noise = (runs["condition"] == NOISE_CONDITION).any()
    verdict = stop_rule_verdict(summary, config.simulation.stop_rule) if has_noise else {"stop": "no noise runs in this part"}
    args.output_dir.mkdir(parents=True)
    runs.to_parquet(args.output_dir / "simulation_runs.parquet", index=False, engine="pyarrow")
    summary.to_csv(args.output_dir / "simulation_summary.csv", index=False, encoding="utf-8", lineterminator="\n")
    gap.to_csv(args.output_dir / "simulation_overlap_gap.csv", index=False, encoding="utf-8", lineterminator="\n")
    with open(args.output_dir / "simulation_meta.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {
                "input_sha256": config.expectation.sha256,
                "touch_table_sha256": config.touch_table_sha256,
                "config_simulation": config.as_plain_data["simulation"],
                "shape_runs_not_run_for_unit": args.merge_without_shapes_of_unit,
                "stop_rule_verdict": verdict,
                "n_workers": compute.n_workers,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            handle,
            indent=1,
            ensure_ascii=False,
        )
        handle.write("\n")
    print(json.dumps(verdict, indent=1))
    print(f"Stop before the real run: {verdict['stop']}")


if __name__ == "__main__":
    main()
