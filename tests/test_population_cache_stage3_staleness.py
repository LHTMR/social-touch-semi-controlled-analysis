"""A population cache older than a Stage 3 summary of its session is a miss.

The sidecar cache keeps features merged from the Stage 3 summaries, and those are
only supplemented when none are cached. Without this check, a cache written before
``stimulus_extract_features`` keeps stale features, such as missing new depth.
Synthetic fixtures only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.pipeline.output_dirs import (  # noqa: E402
    STIMULUS_EXTRACT_FEATURES,
    TOUCH_COMPUTE_SERIES,
    analysed_dir,
)
from analysis.pipeline.shared_constants import NERVE_FREQ_COL, NERVE_SPIKE_COL  # noqa: E402
from analysis.receptive_field_mapping.data import touch_population_data as tpop  # noqa: E402

from interpolated_depth_field_fixtures import (  # noqa: E402
    BLOCKS_STAGE_DIR,
    SESSION,
    block_csv_name,
    block_metadata,
    block_parquet_name,
    entries,
    write_block_parquet,
    write_forearm,
)

_BLOCK = "04"
_NEW_MEAN = "contact_depth_along_normal_mean"
_OLD_MEAN = "contact_depth_mean"
_BASE_TIME = 1_700_000_000
_AFTER_THE_CACHE = 1_000
_BEFORE_THE_CACHE = -1_000


def _write_summary(features_dir: Path, session: str, columns: dict[str, float]) -> Path:
    path = features_dir / "mean" / f"{session}_semicontrolled_touch_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"trial_id": 1, "single_touch_id": 1, **columns}]).to_csv(path, index=False)
    return path


def _set_time(path: Path, seconds: int) -> None:
    os.utime(path, (seconds, seconds))


@pytest.fixture()
def env(tmp_path: Path) -> dict:
    merged_root = tmp_path / "3_merged" / SESSION
    blocks_dir = merged_root / BLOCKS_STAGE_DIR
    blocks_dir.mkdir(parents=True)
    ply_path = merged_root / f"{SESSION}_forearm.ply"
    write_forearm(ply_path)

    write_block_parquet(
        blocks_dir / block_parquet_name(_BLOCK),
        entries([0, 1], [5, 6], measured=[True, True]),
        metadata=block_metadata(coordinate_space="pca_calibrated"),
    )

    csv_path = analysed_dir(tmp_path, TOUCH_COMPUTE_SERIES) / f"{SESSION}_series_augmented.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "block_order_id": _BLOCK,
            "trial_id": 1,
            "single_touch_id": 1,
            NERVE_SPIKE_COL: 0,
            NERVE_FREQ_COL: 10.0,
            "gesture_type": "tap",
            "pressure": 1.0,
            "hand_velocity_signed": 0.5,
            "block_row": row,
            "source_block_file": block_csv_name(_BLOCK),
        }
        for row in (0, 1)
    ]).to_csv(csv_path, index=False)

    features_dir = analysed_dir(tmp_path, STIMULUS_EXTRACT_FEATURES)
    summary = _write_summary(features_dir, SESSION, {_OLD_MEAN: 2.5})

    environment = {
        "blocks_dir": blocks_dir,
        "ply_path": ply_path,
        "csv_path": csv_path,
        "features_dir": features_dir,
        "summary": summary,
        "cache_path": tpop._population_cache_path(csv_path),
    }
    data = _load_population(environment)
    assert data.feature_names == [_OLD_MEAN]

    for source in (ply_path, csv_path, summary, *blocks_dir.iterdir()):
        _set_time(source, _BASE_TIME + _BEFORE_THE_CACHE)
    _set_time(environment["cache_path"], _BASE_TIME)
    return environment


def _load_population(env: dict):
    return tpop.load_population_data(
        env["csv_path"], env["ply_path"], env["features_dir"],
        depth_blocks_dir=env["blocks_dir"],
    )


def _read_cache(env: dict, features_dir):
    return tpop._load_population_cache(
        env["csv_path"], env["ply_path"], env["blocks_dir"], features_dir,
    )


def test_cache_newer_than_every_source_is_a_hit(env):
    assert _read_cache(env, env["features_dir"]) is not None


def test_older_stage3_csv_is_a_hit(env):
    _set_time(env["summary"], _BASE_TIME + _BEFORE_THE_CACHE)
    assert _read_cache(env, env["features_dir"]) is not None


def test_newer_stage3_csv_is_a_miss(env):
    _set_time(env["summary"], _BASE_TIME + _AFTER_THE_CACHE)
    assert _read_cache(env, env["features_dir"]) is None


def test_stage3_csv_in_any_family_folder_counts(env):
    other_family = _write_summary(env["features_dir"] / "nested", SESSION, {"contact_area_max": 1.0})
    _set_time(other_family, _BASE_TIME + _AFTER_THE_CACHE)
    assert _read_cache(env, env["features_dir"]) is None


def test_newer_stage3_csv_of_another_session_does_not_count(env):
    other = _write_summary(env["features_dir"], "2099-01-01_ST99-99", {_OLD_MEAN: 9.0})
    _set_time(other, _BASE_TIME + _AFTER_THE_CACHE)
    assert _read_cache(env, env["features_dir"]) is not None


def test_no_features_directory_does_not_compare_stage3_times(env):
    _set_time(env["summary"], _BASE_TIME + _AFTER_THE_CACHE)
    assert _read_cache(env, None) is not None


def test_series_csv_newer_is_still_a_miss(env):
    _set_time(env["csv_path"], _BASE_TIME + _AFTER_THE_CACHE)
    assert _read_cache(env, env["features_dir"]) is None


def test_schema_version_is_eight():
    assert tpop._CACHE_SCHEMA_VERSION == 8


def test_old_schema_version_is_a_miss(env):
    cache_path = env["cache_path"]
    with np.load(cache_path, allow_pickle=True) as npz:
        payload = {key: npz[key] for key in npz.files}
    payload["cache_schema_version"] = np.array(7, dtype=np.int64)
    np.savez_compressed(cache_path, **payload)
    _set_time(cache_path, _BASE_TIME)
    assert _read_cache(env, env["features_dir"]) is None


def test_rewritten_summary_reaches_the_loaded_features(env):
    """End to end: the cached features are replaced, not kept."""
    assert _load_population(env).feature_names == [_OLD_MEAN]

    summary = _write_summary(env["features_dir"], SESSION, {_OLD_MEAN: 2.5, _NEW_MEAN: 7.25})
    _set_time(summary, _BASE_TIME + _AFTER_THE_CACHE)
    data = _load_population(env)

    assert data.feature_names == [_OLD_MEAN, _NEW_MEAN]
    assert data.get_feature_array(_NEW_MEAN).tolist() == [7.25]
