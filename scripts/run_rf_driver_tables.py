"""Write the RF driver analysis tables (location / curvature predictors, map descriptors).

Usage (PYTHONPATH must name this checkout's ``src``):

    python scripts/run_rf_driver_tables.py --config configs/rf_driver_analysis.yaml --stage location
    python scripts/run_rf_driver_tables.py --config configs/rf_driver_analysis.yaml --stage descriptors

Reads the pipeline outputs under the config's ``data_root`` and writes only
under its ``output_analysed_dir``. ``--overwrite`` replaces existing tables.
"""
import argparse
import logging
import sys
from pathlib import Path

from analysis.rf_drivers.interpreter_guard import require_own_checkout

require_own_checkout()

from analysis.rf_drivers.config import load_config  # noqa: E402
from analysis.rf_drivers.flows import run_location_predictors, run_map_descriptors  # noqa: E402

STAGES = ("location", "descriptors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    config = load_config(arguments.config)
    if arguments.stage == "location":
        written = run_location_predictors(config, overwrite=arguments.overwrite)
    else:
        written = (run_map_descriptors(config, overwrite=arguments.overwrite),)
    for path in written:
        print(f"written: {path}")


if __name__ == "__main__":
    main()
