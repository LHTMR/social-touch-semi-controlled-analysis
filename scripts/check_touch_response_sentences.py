"""Re-read each number of a touch response curves run's sentences.md from its tables.

Exits non-zero and prints the sentence at the first mismatch.

Usage:
    python scripts/check_touch_response_sentences.py <output folder> [--config <yaml>]
"""

import argparse
from pathlib import Path

from analysis.touch_response_curves.curve_config import read_curves_config_file
from analysis.touch_response_curves.sentence_check import check_sentences_against_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_response_curves_contact_speed.yaml"))
    args = parser.parse_args()
    config = read_curves_config_file(args.config)
    counts = check_sentences_against_tables(args.output_dir, config.bands, config.sentences)
    print(f"No mismatch: {counts}")


if __name__ == "__main__":
    main()
