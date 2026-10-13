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
the skin under its RF region), ``iff_statistics`` (settled estimator, maximum,
plain mean and spike-count rate recomputed from the frames, gated on parity
with the stored values, mapped and described on one support), ``figures`` (PNG
and PDF figures of the three stages before it; no window is opened),
``sensitivity`` (bias and spread of the descriptors against noise and touch
count, on synthetic sessions only), ``stationarity`` (each neural-against-contact
descriptor placed in its distribution under two nulls, firing rotated in time
within each touch and firing exchanged between touches of a trial, with one
figure per neuron and null and the measured calibration of both nulls), ``predictor_outcome`` (each RF descriptor against neuron
type, site, participant and skin curvature with censoring-honest statistics,
within-neuron contrasts between touch subsets, a confounding table, figures and
a plain-word summary; needs ``--predictor-outcome-config`` and the outputs of
``descriptive``, ``neurons`` and ``stationarity``).

Refuses to run when the checkout differs from its commit (modified or untracked
files): every output folder gets a manifest naming the commit, the config hash
and the hash of every input.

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
    require_clean_checkout,
    run_descriptive_maps, run_descriptor_sensitivity, run_figures, run_stationarity_null, run_iff_statistics, run_location_predictors, run_map_descriptors, run_neuron_table,
)

from analysis.rf_drivers.predictor_outcome_flow import run_predictor_outcome  # noqa: E402

STAGES = ("location", "descriptors", "descriptive", "neurons", "iff_statistics", "figures", "sensitivity", "stationarity",
          "predictor_outcome")
PARALLEL_STAGES = ("descriptive", "iff_statistics", "stationarity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help="processes, one session each (stages 'descriptive' and 'iff_statistics')")
    parser.add_argument("--intervals", action="store_true",
                        help="block-resampling spread of every descriptor (stage 'descriptive')")
    parser.add_argument("--predictor-outcome-config", type=Path, default=None,
                        help="settings of the stage 'predictor_outcome' (configs/rf_driver_predictor_outcome.yaml)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    commit = require_clean_checkout()
    logging.info("[RF drivers] code commit %s", commit)
    config = load_config(arguments.config)
    if arguments.intervals and arguments.stage != "descriptive":
        parser.error("--intervals belongs to the stage 'descriptive'.")
    if (arguments.workers is not None) != (arguments.stage in PARALLEL_STAGES):
        parser.error(f"--workers is required for, and only for, the stages {PARALLEL_STAGES}.")
    if (arguments.predictor_outcome_config is not None) != (arguments.stage == "predictor_outcome"):
        parser.error("--predictor-outcome-config is required for, and only for, the stage 'predictor_outcome'.")
    if arguments.stage == "predictor_outcome":
        written = run_predictor_outcome(config, arguments.predictor_outcome_config, overwrite=arguments.overwrite)
    elif arguments.stage == "location":
        written = run_location_predictors(config, overwrite=arguments.overwrite)
    elif arguments.stage == "descriptors":
        written = (run_map_descriptors(config, overwrite=arguments.overwrite),)
    elif arguments.stage == "neurons":
        written = (run_neuron_table(config, overwrite=arguments.overwrite),)
    elif arguments.stage == "stationarity":
        written = run_stationarity_null(config, overwrite=arguments.overwrite, n_workers=arguments.workers)
    elif arguments.stage == "sensitivity":
        written = run_descriptor_sensitivity(config, overwrite=arguments.overwrite)
    elif arguments.stage == "figures":
        written = run_figures(config, overwrite=arguments.overwrite)
    elif arguments.stage == "iff_statistics":
        written = run_iff_statistics(config, overwrite=arguments.overwrite, n_workers=arguments.workers)
    else:
        written = run_descriptive_maps(config, overwrite=arguments.overwrite, with_intervals=arguments.intervals,
                                       n_workers=arguments.workers)
    for path in written:
        print(f"written: {path}")


if __name__ == "__main__":
    main()
