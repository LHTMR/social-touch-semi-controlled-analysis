"""Write the RF driver analysis tables.

Usage (PYTHONPATH must name this checkout's ``src``):

    python scripts/run_rf_driver_tables.py --config configs/rf_driver_analysis.yaml --stage location
    python scripts/run_rf_driver_tables.py --config configs/rf_driver_analysis.yaml --stage descriptors
    python scripts/run_rf_driver_tables.py --config configs/rf_driver_analysis.yaml --stage descriptive \
        --workers 4 --intervals

Stages: ``location`` (location / curvature predictors of the stored map),
``descriptors`` (descriptors of the stored maps), ``descriptive`` (smoothed
neural and contact-exposure maps of every contactor x touch-subset cell and
their descriptors; ``--intervals`` adds the block-resampling spread), ``neurons``
(one row per neuron from the outputs of ``descriptive``, with the curvature of
the skin under its RF region).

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
from analysis.rf_drivers.flows import (  # noqa: E402
    run_descriptive_maps, run_location_predictors, run_map_descriptors, run_neuron_table,
)

STAGES = ("location", "descriptors", "descriptive", "neurons")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help="processes, one session each (stage 'descriptive'; required there)")
    parser.add_argument("--intervals", action="store_true",
                        help="block-resampling spread of every descriptor (stage 'descriptive')")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    config = load_config(arguments.config)
    if arguments.stage != "descriptive" and (arguments.workers is not None or arguments.intervals):
        parser.error("--workers and --intervals belong to the stage 'descriptive'.")
    if arguments.stage == "location":
        written = run_location_predictors(config, overwrite=arguments.overwrite)
    elif arguments.stage == "descriptors":
        written = (run_map_descriptors(config, overwrite=arguments.overwrite),)
    elif arguments.stage == "neurons":
        written = (run_neuron_table(config, overwrite=arguments.overwrite),)
    else:
        if arguments.workers is None:
            parser.error("the stage 'descriptive' needs --workers.")
        written = run_descriptive_maps(config, overwrite=arguments.overwrite, with_intervals=arguments.intervals,
                                       n_workers=arguments.workers)
    for path in written:
        print(f"written: {path}")


if __name__ == "__main__":
    main()
