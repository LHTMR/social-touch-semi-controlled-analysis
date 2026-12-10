"""Fit the map-outcome curves on groups of touches, or time them on a sample, or name them again.

Usage:
    python scripts/run_touch_response_group_curves.py run <new output folder> [--config <yaml>]
    python scripts/run_touch_response_group_curves.py time-sample [--config <yaml>] [--workers N]
    python scripts/run_touch_response_group_curves.py rename <finished folder> [--config <yaml>]

``run`` raises if the folder exists. ``rename`` fits nothing: it runs the naming step on the stored
per-group errors. ``time-sample`` writes nothing: it fits a spread of curve sets and estimates the
full run from the time per hidden group and the number of hidden groups.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from analysis.touch_response_curves.group_curve_config import read_group_curves_config_file
from analysis.touch_response_curves.group_curves_workflow import (
    load_validated_inputs,
    rename_from_stored_errors,
    run_group_curves_stage,
)
from analysis.touch_response_curves.run_group_curves import (
    build_group_curve_set_tasks,
    fit_all_group_curve_sets,
)


def _time_sample(config, workers: int) -> None:
    groups, _ = load_validated_inputs(config)
    tasks = build_group_curve_set_tasks(groups, config.expectation, config.columns)
    by_size = sorted(tasks, key=lambda task: task.x.size)
    # An even spread over the sorted sizes, so small and large curve sets are both timed.
    positions = np.linspace(0, len(by_size) - 1, 2 * workers).round().astype(int)
    sample = [by_size[position] for position in sorted(set(positions.tolist()))]
    compute = replace(config.compute, n_workers=workers)
    start = time.perf_counter()
    fit_all_group_curve_sets(sample, config.fit_settings, compute)
    elapsed = time.perf_counter() - start
    fitted = sum(task.x.size for task in sample)
    total = sum(task.x.size for task in tasks)
    # Each fit costs at least a constant and at most in proportion to its groups, so these two
    # scalings bracket the whole run.
    fitted_squares = sum(task.x.size**2 for task in sample)
    total_squares = sum(task.x.size**2 for task in tasks)
    print(f"Sample: {len(sample)} curve sets, {fitted} hidden groups, {elapsed:.0f} s on {workers} workers")
    print(f"Whole run: {total} hidden groups")
    print(
        f"Estimate on {workers} workers: {elapsed * total / fitted / 60:.0f} to "
        f"{elapsed * total_squares / fitted_squares / 60:.0f} min"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "time-sample", "rename"))
    parser.add_argument("output_dir", type=Path, nargs="?")
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_response_group_curves_contact_speed.yaml"))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    config = read_group_curves_config_file(args.config)
    if args.action == "time-sample":
        if args.workers is None:
            raise ValueError("time-sample needs --workers")
        _time_sample(config, args.workers)
        return
    if args.output_dir is None:
        raise ValueError(f"{args.action} needs an output folder")
    if args.action == "run":
        for path in run_group_curves_stage(config, args.output_dir):
            print(path)
    else:
        print(rename_from_stored_errors(config, args.output_dir))


if __name__ == "__main__":
    main()
