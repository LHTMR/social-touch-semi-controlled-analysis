"""Equivalence of the ported single-touch table builder with the two frozen input tables of the 2026-11-19 run.

Run with: pytest -m equivalence tests/test_single_touch_table_equivalence.py
PLAN PHASE 3: the builder averages depth and area over contact rows only, so its tables differ from the frozen ones by design. These tests therefore put the
legacy all-rows means (tests/legacy_single_touch.py, a test fixture, not part of src) and the legacy validity back into the built table before comparing, which keeps
the phase-1 equivalence of the speeds, ids, counts and legacy validity provable. The contact-row effect itself is in test_totals_and_contact_row_effect.

Needs GROUPS5_REFERENCE_DIR = the sandbox run folder (port_reference_2026-11-19/run); the frozen tables are read from the sibling folder inputs/ and their SHA-256
is checked against MANIFEST_SHA256.txt. When the marker is selected and the variable is missing the tests FAIL (they never skip). The repo data root comes from
configs/single_touch_table.yaml (data_root: auto), the frozen single-touch list from its frozen_touch_list.path.

The tables are rebuilt from the repo's data (at most 6 Idle workers, about 15 minutes) into a temporary folder, unless SINGLE_TOUCH_BUILD_DIR names a folder
that holds an earlier build of the same code.

Compared: the 10 neurons scanned once against their rows of touch_table_depth_along_normal_7145.csv (all 16 columns the builder produces; the six fix__ firing
columns of that file are perimeter firing and are not built here) and ST18-01 (reprocessed scan) against touch_table_valid_ST18-01.csv. Rows (ids and order)
equal, integer columns equal, float columns within rtol 1e-9 with the same missing values; the largest relative deviation per column is printed.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.touch_analytics.single_touch.build import build_tables
from analysis.touch_analytics.single_touch.config import load_config
from analysis.touch_analytics.single_touch.session_io import resolve_data_root
from legacy_single_touch import legacy_table

pytestmark = pytest.mark.equivalence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "single_touch_table.yaml"
RTOL = 1e-9
OLD_TABLE, NEW_TABLE = "touch_table_depth_along_normal_7145.csv", "touch_table_valid_ST18-01.csv"


def reference_inputs() -> Path:
    v = os.environ.get("GROUPS5_REFERENCE_DIR")
    if not v:
        pytest.fail("GROUPS5_REFERENCE_DIR is not set; the equivalence tests need the sandbox run folder")
    inputs = Path(v).parent / "inputs"
    manifest = Path(v).parent / "MANIFEST_SHA256.txt"
    lines = {ln.split("  ", 1)[1].strip().replace("\\", "/"): ln.split("  ", 1)[0] for ln in manifest.read_text(encoding="utf-8").splitlines() if "  " in ln}
    for name in (OLD_TABLE, NEW_TABLE):
        p = inputs / name
        if not p.is_file():
            pytest.fail(f"{p} does not exist")
        want = lines[f"inputs/{name}"]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == want, f"{p} does not match MANIFEST_SHA256.txt"
    return inputs


def with_current_summaries(cfg, folder: Path):
    """The data root's summaries may pre-date the contact-row means (the P7 upstream rerun has not run yet): regenerate the 'mean' summaries of every session with the
    current extraction code into a temporary folder and point the config at it (an absolute summary_dir replaces the data-root-relative one)."""
    from dataclasses import replace

    from analysis.touch_analytics.extraction_pipeline import run_feature_extraction
    root = resolve_data_root(cfg)
    series_dir = root / cfg.series_dir
    items = [(Path(p.name.replace("_series_augmented.csv", "_semicontrolled_aggregated_session.csv")), root) for p in sorted(series_dir.glob("*_series_augmented.csv"))]
    assert len(items) == len(cfg.neurons)
    run_feature_extraction(items, {"mean": {"enabled": True}}, folder, force=True, series_dir=series_dir)
    return replace(cfg, summary_dir=str(folder / "mean"))


@pytest.fixture(scope="session")
def built(tmp_path_factory) -> Path:
    given = os.environ.get("SINGLE_TOUCH_BUILD_DIR")
    if given:
        return Path(given)
    out = tmp_path_factory.mktemp("single_touch_build")
    cfg = load_config(CONFIG_PATH)
    build_tables(with_current_summaries(cfg, tmp_path_factory.mktemp("summaries")), out, 6)
    return out


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, float_precision="round_trip", low_memory=False)


@pytest.fixture(scope="session")
def legacy(built) -> pd.DataFrame:
    cfg = load_config(CONFIG_PATH)
    return legacy_table(cfg, resolve_data_root(cfg), read(built / "touch_table_all.csv"))


def legacy_export(legacy: pd.DataFrame, name: str) -> pd.DataFrame:
    x = next(e for e in load_config(CONFIG_PATH).exports if e.name == name)
    part = legacy[legacy.neuron_id.isin(x.neurons)]
    return part[part.valid][list(x.columns)].reset_index(drop=True)


def compare(mine: pd.DataFrame, frozen: pd.DataFrame, label: str) -> dict:
    assert list(mine.columns) == list(frozen.columns), f"{label}: columns differ"
    assert len(mine) == len(frozen), f"{label}: {len(mine)} rows against {len(frozen)}"
    assert mine.touch_id.tolist() == frozen.touch_id.tolist(), f"{label}: row ids or order differ"
    worst = {}
    for c in mine.columns:
        a, b = mine[c], frozen[c]
        if a.dtype == object or b.dtype == object or a.dtype == bool or b.dtype == bool:
            assert (a.astype(str) == b.astype(str)).all(), f"{label}.{c}: values differ"
            worst[c] = 0.0
            continue
        assert (a.isna() == b.isna()).all(), f"{label}.{c}: missing values differ"
        x, y = a.to_numpy(float), b.to_numpy(float)
        ok = ~np.isnan(y)
        rel = np.abs(x[ok] - y[ok]) / np.maximum(np.abs(y[ok]), np.finfo(float).tiny)
        worst[c] = float(rel.max()) if ok.any() else 0.0
        if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
            assert (a == b).all(), f"{label}.{c}: integers differ"
    print(f"\n{label}: {len(mine)} rows, largest relative deviation per column")
    for c, w in worst.items():
        print(f"  {c:32s} {w:.3e}")
    bad = {c: w for c, w in worst.items() if w > RTOL}
    assert not bad, f"{label}: columns beyond rtol {RTOL}: {bad}"
    return worst


def sha_of_frame(df: pd.DataFrame, path: Path) -> str:
    df.to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ten_old_scan_neurons_equal_their_rows_of_the_7145_table(built, legacy, tmp_path):
    cfg = load_config(CONFIG_PATH)
    export = next(x for x in cfg.exports if x.name == "old_scan_table")
    mine = legacy_export(legacy, "old_scan_table")
    frozen = read(reference_inputs() / OLD_TABLE)
    frozen = frozen[frozen.neuron_id.isin(export.neurons)][list(export.columns)].reset_index(drop=True)
    compare(mine, frozen, "old-scan neurons vs 7145 table")
    a, b = sha_of_frame(mine, tmp_path / "mine.csv"), sha_of_frame(frozen, tmp_path / "frozen.csv")
    print(f"SHA-256 of the 16-column subset: ported {a}, frozen {b}, {'MATCH' if a == b else 'NO MATCH'}")


def test_st1801_equals_the_frozen_reprocessed_table(built, legacy, tmp_path):
    frozen_path = reference_inputs() / NEW_TABLE
    mine = legacy_export(legacy, "st1801_table")
    compare(mine, read(frozen_path), "ST18-01 vs touch_table_valid_ST18-01.csv")
    a, b = sha_of_frame(mine, tmp_path / "st1801.csv"), hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    print(f"SHA-256 of the file: ported {a}, frozen {b}, {'MATCH' if a == b else 'NO MATCH'}")


def test_legacy_totals_and_validity_counts(legacy):
    assert len(legacy) == 7160 and int(legacy.valid.sum()) == 7145         # 7156 single touches of the frozen list plus the four taps without any contact row
    assert legacy[legacy.valid].groupby("contact_type").size().to_dict() == {"stroke": 4566, "tap": 2579}


def test_totals_and_contact_row_effect(built, legacy):
    """Contact-row means against the legacy all-rows means: same single touches, the valid set and the area change as the plan's phase 3 expects."""
    t = read(built / "touch_table_all.csv")
    cfg = load_config(CONFIG_PATH)
    assert len(t) == 7160 and t.touch_id.tolist() == legacy.touch_id.tolist()
    assert int(t.valid.sum()) == cfg.expected.valid_total
    both = t.valid & legacy.valid
    assert (t.loc[both, "touch_area"] >= legacy.loc[both, "touch_area"] - 1e-9).all()      # dropping zero rows can only raise a mean of non-negative numbers
    cross = (t.touch_area >= 350) != (legacy.touch_area >= 350)
    print(f"\nsingle touches on the other side of 350 mm2 after contact-row means: {int(cross.sum())}")
