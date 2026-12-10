"""Fit the touch response curves into a new output folder named on the command line.

The workflow node always writes to the folder set in analysis.pipeline.output_dirs. This
script is for a run that must keep that folder's results untouched, so it raises if the
named folder exists.

Usage:
    python scripts/run_touch_response_curves.py <new output folder> [--config <yaml>]
"""

import argparse
from pathlib import Path

from analysis.touch_response_curves.curve_config import read_curves_config_file
from analysis.touch_response_curves.curves_workflow import run_touch_response_curves_stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_response_curves_contact_speed.yaml"))
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output folder already exists: {args.output_dir}")
    config = read_curves_config_file(args.config)
    for path in run_touch_response_curves_stage(config, args.output_dir, force_processing=False):
        print(path)


if __name__ == "__main__":
    main()
