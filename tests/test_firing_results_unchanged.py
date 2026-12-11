"""The delivered legacy firing tables (old velocity, 6723 touches) must stay byte-identical.

Only the hashes are checked: the config that produced them names the retired velocity fields and
now lives in configs/legacy/, where the velocity guard refuses it, so a refit is no longer possible.
"""

from __future__ import annotations

from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_under_data_root

import pytest

from analysis.touch_response_curves.touch_table import sha256_of_file

DELIVERED = resolve_under_data_root("4_analysed - backup - 2026-11-04/4_cross/10_touch_response_curves_valid")
DELIVERED_SHA256 = {
    "curve_fits.parquet": "2e61b1a4a12bafad0115bebcc9a445a009f75f2d3b1a22ebbf87155d0d2daba8",
    "curve_summary.csv": "f285056e67024b4bf397eb89a823e3f0e5b9a65fd65ffe244d8096d709475653",
    "excluded_touches.csv": "026ebd6d0bf956b0de3bb1e3acd1e730d818a4ba560428de4ce82cff9a317bbf",
    "run_meta.json": "1118605c8489ffc503af505067d1ffc94746acc4f522582f73732388fb774569",
    "sentences.md": "7baee200e654037c5c654318547f82976ce38d424b7a0e9927a925e7fc52c90b",
    "tally.csv": "c5cdc3eac11fa46605f97bf60d30334e7aff317b4b06124cab26a65215731a92",
}
REFITTED_NEURONS_AND_CONTACTS = (("ST16-02", "tap"), ("ST16-05", "tap"))


@pytest.fixture(autouse=True)
def delivered_run_must_exist():
    if not DELIVERED.is_dir():
        raise FileNotFoundError(f"Delivered run not found: {DELIVERED}")


@pytest.mark.parametrize("name", list(DELIVERED_SHA256))
def test_delivered_firing_tables_are_byte_identical(name):
    assert sha256_of_file(DELIVERED / name) == DELIVERED_SHA256[name]
