"""Rewrite a touch response curves run's tally.csv and sentences.md from its tables, fitting nothing.

Raises unless the folder holds a complete run of this config, or if curve_fits.parquet
changes. Runs the sentence check before it reports.

Usage:
    python scripts/regenerate_touch_response_sentences.py <output folder> [--config <yaml>]
"""

import argparse
from pathlib import Path

from analysis.touch_response_curves.curve_config import read_curves_config_file
from analysis.touch_response_curves.curves_workflow import regenerate_sentences_from_existing_fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_response_curves_contact_speed.yaml"))
    args = parser.parse_args()
    config = read_curves_config_file(args.config)
    print(f"Regenerated, no mismatch: {regenerate_sentences_from_existing_fits(config, args.output_dir)}")


if __name__ == "__main__":
    main()
