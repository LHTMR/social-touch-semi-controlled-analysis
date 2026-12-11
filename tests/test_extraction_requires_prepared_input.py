"""Feature extraction reads only prepared / series-augmented CSVs.

There is no raw-CSV fallback: when neither ``<session>_series_augmented.csv``
nor ``<session>_prepared.csv`` exists, extraction raises FileNotFoundError
naming the session, the paths looked for, and the stages to run. Synthetic
fixtures only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.touch_analytics.extraction_pipeline import run_feature_extraction  # noqa: E402

_SESSION = "2022-06-14_ST13-01"


def _touch_df(depth_offset: float) -> pd.DataFrame:
    return pd.DataFrame({
        "block_order_id": [1] * 4,
        "trial_id": [1] * 4,
        "single_touch_id": [1, 1, 2, 2],
        "gesture_type": ["tap"] * 4,
        "contact_depth": [depth_offset + v for v in (1.0, 3.0, 2.0, 4.0)],
    })


def _layout(tmp_path: Path):
    raw = tmp_path / "raw" / f"{_SESSION}_semicontrolled_aggregated.csv"
    raw.parent.mkdir()
    # Raw CSV deliberately carries different values: it must never be read.
    _touch_df(1000.0).to_csv(raw, index=False)
    series_dir = tmp_path / "series"
    prep_dir = tmp_path / "prep"
    series_dir.mkdir()
    prep_dir.mkdir()
    return raw, series_dir, prep_dir


def _run(raw: Path, tmp_path: Path, series_dir, prep_dir):
    out = tmp_path / "out"
    result = run_feature_extraction(
        input_items=[(raw, tmp_path)],
        features={"max": {"enabled": True}},
        output_dir=out,
        force=True,
        series_dir=series_dir,
        preparation_dir=prep_dir,
    )
    return pd.read_csv(result["max"][0])


def test_missing_both_files_raises_with_helpful_message(tmp_path):
    raw, series_dir, prep_dir = _layout(tmp_path)
    with pytest.raises(FileNotFoundError) as info:
        _run(raw, tmp_path, series_dir, prep_dir)
    msg = str(info.value)
    assert _SESSION in msg
    assert str(series_dir / f"{_SESSION}_series_augmented.csv") in msg
    assert str(prep_dir / f"{_SESSION}_prepared.csv") in msg
    assert "touch_prepare_sessions" in msg and "touch_compute_series" in msg


def test_both_dirs_none_raises(tmp_path):
    raw, _, _ = _layout(tmp_path)
    with pytest.raises(FileNotFoundError, match="touch_prepare_sessions"):
        _run(raw, tmp_path, None, None)


def test_prepared_only_loads(tmp_path):
    raw, series_dir, prep_dir = _layout(tmp_path)
    _touch_df(0.0).to_csv(prep_dir / f"{_SESSION}_prepared.csv", index=False)
    summary = _run(raw, tmp_path, series_dir, prep_dir)
    assert sorted(summary["contact_depth_max"]) == [3.0, 4.0]


def test_series_only_loads(tmp_path):
    raw, series_dir, prep_dir = _layout(tmp_path)
    _touch_df(10.0).to_csv(series_dir / f"{_SESSION}_series_augmented.csv", index=False)
    summary = _run(raw, tmp_path, series_dir, prep_dir)
    assert sorted(summary["contact_depth_max"]) == [13.0, 14.0]


def test_series_preferred_over_prepared(tmp_path):
    raw, series_dir, prep_dir = _layout(tmp_path)
    _touch_df(0.0).to_csv(prep_dir / f"{_SESSION}_prepared.csv", index=False)
    _touch_df(10.0).to_csv(series_dir / f"{_SESSION}_series_augmented.csv", index=False)
    summary = _run(raw, tmp_path, series_dir, prep_dir)
    assert sorted(summary["contact_depth_max"]) == [13.0, 14.0]


def test_edge_projected_flag_is_no_feature_and_range_does_not_fail(tmp_path):
    """The bool provenance flag contact_points_is_edge_projected is excluded explicitly; range (max - min) over every feature must not hit a boolean subtract."""
    raw, series_dir, prep_dir = _layout(tmp_path)
    df = _touch_df(0.0)
    df["contact_points_is_edge_projected"] = [False, True, False, False]
    df.to_csv(prep_dir / f"{_SESSION}_prepared.csv", index=False)
    out = tmp_path / "out"
    result = run_feature_extraction(input_items=[(raw, tmp_path)], features={"range": {"enabled": True}, "skewness": {"enabled": True}},
                                    output_dir=out, force=True, series_dir=series_dir, preparation_dir=prep_dir)
    summary = pd.read_csv(result["range"][0])
    assert "contact_depth_range" in summary.columns
    assert not [c for c in summary.columns if "edge_projected" in c]


def test_manually_aligned_input_writes_the_plain_session_summary_name(tmp_path):
    sid = "2022-06-14_ST13-03"          # declared in configs/session_input_variants.yaml
    raw = tmp_path / "raw" / f"{sid}_manually-aligned_semicontrolled_aggregated_session.csv"
    raw.parent.mkdir()
    _touch_df(0.0).to_csv(raw, index=False)
    series_dir, prep_dir = tmp_path / "series", tmp_path / "prep"
    series_dir.mkdir(); prep_dir.mkdir()
    _touch_df(0.0).to_csv(prep_dir / f"{sid}_prepared.csv", index=False)
    result = run_feature_extraction(input_items=[(raw, tmp_path)], features={"max": {"enabled": True}}, output_dir=tmp_path / "out", force=True,
                                    series_dir=series_dir, preparation_dir=prep_dir)
    assert Path(result["max"][0]).name == f"{sid}_semicontrolled_touch_summary.csv"
