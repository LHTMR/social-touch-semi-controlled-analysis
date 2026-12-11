"""``contact_depth_along_normal_unflagged``: new depth with flagged rows emptied.

The column equals new depth, except it is empty on a flagged Kinect row and on a
filled 1 kHz row between two Kinect rows where at least one is flagged. Rows never
bridge two blocks. Rows with no number stay empty, and a flagged zero leaves the mean.
Every other column is byte-identical with and without this column. Known answers on
synthetic frames only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.touch_analytics.extraction_pipeline import run_feature_extraction  # noqa: E402
from analysis.touch_analytics.non_feature_columns import (  # noqa: E402
    FRAME_NON_FEATURE_COLUMNS,
    raise_on_non_feature_summary_columns,
)
from analysis.touch_analytics.preparation.flagged_frames import (  # noqa: E402
    rows_excluded_with_flagged_frames,
)
from analysis.touch_analytics.preparation.interpolation import (  # noqa: E402
    CONTACT_1KHZ_BASE_COLUMNS,
    INTERPOLATED_COLUMNS,
    interpolate_touch_columns,
    prepare_touch_columns,
    replace_contact_with_1khz,
    resolve_contact_from_1khz,
)
from analysis.touch_analytics.preparation_pipeline import run_preparation  # noqa: E402
from analysis.touch_analytics.representation.feature_characterization import (  # noqa: E402
    StatisticalExtractor,
)
from analysis.touch_analytics.series_pipeline import run_series_transforms  # noqa: E402

SESSION = "2022-06-15_ST14-02"
NAN = np.nan
FLAG = "implausible_geometry"
NEW = "contact_depth_along_normal"
TWIN = f"{NEW}_1khz"
UNFLAGGED = f"{NEW}_unflagged"
FAMILIES = (
    "max", "min", "mean", "median", "std", "range", "skewness",
    "mean_during_iff", "mean_before_iff", "spike_count",
)
_NO_TRANSFORMS = {
    "hand_velocity": {"enabled": False},
    "hand_acceleration": {"enabled": False},
    "pressure": {"enabled": True},
    "mechanics_of_solids": {"enabled": True, "youngs_modulus_kpa": 100.0, "skin_thickness_mm": 1.5},
    "hand_velocity_amplitude": {"enabled": False},
    "hand_velocity_signed": {"enabled": False},
}


def _session(
    twin: list,
    flags: list,
    *,
    block: str = "02",
    touch: list | None = None,
    start_time: float = 0.0,
) -> pd.DataFrame:
    """A block with one depth value per row; Kinect rows are those with a flag."""
    n = len(twin)
    kinect = pd.Series(flags).notna().to_numpy()
    touch_ids = [1] * n if touch is None else touch
    sparse_twin = np.where(kinect, np.asarray(twin, dtype=float), NAN)
    data = {
        "block_order_id": [block] * n,
        "source_block_file": [f"{SESSION}_semicontrolled_block-order-{block}_merged.csv"] * n,
        "trial_id": [1] * n,
        "single_touch_id": touch_ids,
        "type_metadata": ["tap"] * n,
        "contact_area_metadata": ["finger"] * n,
        "time": start_time + np.arange(n) * 0.001,
        "Nerve_spike": [0] * n,
        "Nerve_freq": [10.0] * n,
        "contact_points": ["[]"] * n,
        "contact_points_is_interpolated": ~kinect,
        NEW: sparse_twin,
        TWIN: twin,
        FLAG: flags,
        "implausible_geometry_reasons": [
            "slope" if flag == 1 else NAN for flag in flags
        ],
        f"{NEW}_no_value_count": np.where(kinect, 0.0, NAN),
        f"{NEW}_incomplete_count": np.where(kinect, 0.0, NAN),
    }
    # Old depth is half of new depth; area is ten times new depth.
    for col, scale in (("contact_depth", 0.5), ("contact_area", 10.0)):
        data[col] = sparse_twin * scale
        data[f"{col}_1khz"] = np.asarray(twin, dtype=float) * scale
    for axis in "xyz":
        data[f"contact_location_{axis}"] = sparse_twin
        data[f"contact_location_{axis}_1khz"] = twin
    for sticker in ("blue", "green", "yellow"):
        for axis in "xyz":
            data[f"sticker_{sticker}_position_{axis}"] = np.where(kinect, np.arange(n) * 1.0, NAN)
    return pd.DataFrame(data)


def _write_session(tmp_path: Path, df: pd.DataFrame) -> Path:
    path = tmp_path / "3_merged" / SESSION / f"{SESSION}_semicontrolled_aggregated_session.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# Kinect rows 0, 3, 6, 9 with flags 0, 1, 0, 0.
TWIN_VALUES = [1.0, 1.5, 1.8, 2.0, 2.4, 2.8, 3.0, 3.1, 3.2, 3.3]
FLAGS = [0.0, NAN, NAN, 1.0, NAN, NAN, 0.0, NAN, NAN, 0.0]
# 1-2 before and 4-5 after the flagged row go; 7-8 sit between two clean rows and stay.
EXPECTED = [1.0, NAN, NAN, NAN, NAN, NAN, 3.0, 3.1, 3.2, 3.3]


# --- the rule, on the 1 kHz path -------------------------------------------

def test_flagged_kinect_row_and_filled_rows_either_side_are_empty():
    out = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz=True)
    np.testing.assert_array_equal(out[UNFLAGGED].to_numpy(), EXPECTED)


def test_filled_row_between_flagged_and_unflagged_is_empty():
    out = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz=True)
    assert out[UNFLAGGED].iloc[[1, 2, 4, 5]].isna().all()


def test_filled_row_between_two_unflagged_keeps_its_value():
    out = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz=True)
    assert out.loc[7, UNFLAGGED] == 3.1
    assert out.loc[8, UNFLAGGED] == 3.2


def test_new_depth_keeps_every_value_flagged_or_not():
    out = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz=True)
    np.testing.assert_array_equal(out[NEW].to_numpy(), TWIN_VALUES)


def test_a_row_with_no_number_stays_empty_and_does_not_become_zero():
    twin = [1.0, NAN, NAN, 2.0, NAN, NAN, 3.0]
    flags = [0.0, NAN, NAN, 0.0, NAN, NAN, 0.0]
    out = prepare_touch_columns(_session(twin, flags), contact_from_1khz=True)
    np.testing.assert_array_equal(out[UNFLAGGED].to_numpy(), twin)


def test_flagged_no_contact_zero_is_empty_and_leaves_the_mean():
    # Row 0: no-contact 0, flagged. Row 6: a no-contact 0, not flagged, stays 0.
    twin = [0.0, NAN, NAN, 5.0, NAN, NAN, 0.0]
    flags = [1.0, NAN, NAN, 0.0, NAN, NAN, 0.0]
    out = prepare_touch_columns(_session(twin, flags), contact_from_1khz=True)
    assert np.isnan(out.loc[0, UNFLAGGED])
    assert out.loc[6, UNFLAGGED] == 0.0
    assert out[NEW].mean() == pytest.approx((0 + 5 + 0) / 3)
    assert out[UNFLAGGED].mean() == pytest.approx((5 + 0) / 2)


def test_the_clamp_flows_through_new_depth_into_the_column():
    df = _session(TWIN_VALUES, FLAGS)
    df.loc[7, "contact_depth_1khz"] = -0.5
    out = prepare_touch_columns(df, contact_from_1khz=True)
    assert out.loc[7, NEW] == 0.0
    assert out.loc[7, UNFLAGGED] == 0.0


# --- two adjacent blocks ---------------------------------------------------

def _two_blocks(first_flags: list, second_flags: list) -> pd.DataFrame:
    # Block 02 ends on filled rows; block 04 starts on filled rows.
    first = _session([1.0, 1.1, 1.2, 1.3], first_flags, block="02")
    second = _session([2.0, 2.1, 2.2, 2.3], second_flags, block="04", start_time=1.0)
    return pd.concat([first, second], ignore_index=True)


def test_a_flag_at_the_end_of_a_block_does_not_reach_the_next_block():
    df = _two_blocks([0.0, 1.0, NAN, NAN], [NAN, NAN, 0.0, 0.0])
    out = prepare_touch_columns(df, contact_from_1khz=True)
    np.testing.assert_array_equal(
        out[UNFLAGGED].to_numpy(), [1.0, NAN, NAN, NAN, 2.0, 2.1, 2.2, 2.3]
    )


def test_a_flag_at_the_start_of_a_block_does_not_reach_the_previous_block():
    df = _two_blocks([0.0, 0.0, NAN, NAN], [NAN, NAN, 1.0, 0.0])
    out = prepare_touch_columns(df, contact_from_1khz=True)
    np.testing.assert_array_equal(
        out[UNFLAGGED].to_numpy(), [1.0, 1.1, 1.2, 1.3, NAN, NAN, NAN, 2.3]
    )


# --- input checks ----------------------------------------------------------

@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_missing_flag_raises_naming_it(contact_from_1khz):
    df = _session(TWIN_VALUES, FLAGS).drop(columns=[FLAG])
    with pytest.raises(ValueError, match=FLAG):
        prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)


@pytest.mark.parametrize("contact_from_1khz", [True, False])
@pytest.mark.parametrize("invalid", [2.0, -1.0, 0.5, "yes", "1"])
def test_invalid_flag_raises_naming_the_value(contact_from_1khz, invalid):
    df = _session(TWIN_VALUES, FLAGS)
    df[FLAG] = df[FLAG].astype(object)
    df.loc[6, FLAG] = invalid
    with pytest.raises(ValueError, match=rf"{FLAG} holds .*1 row"):
        prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)


def test_missing_flag_leaves_no_output(tmp_path):
    src = _write_session(tmp_path, _session(TWIN_VALUES, FLAGS).drop(columns=[FLAG]))
    prep_dir = tmp_path / "prep"
    with pytest.raises(ValueError, match=FLAG):
        run_preparation([(src, tmp_path)], {}, prep_dir, force=True)
    assert not (prep_dir / f"{SESSION}_prepared.csv").exists()


def test_rows_out_of_time_order_raise():
    df = _session(TWIN_VALUES, FLAGS)
    df.loc[5, "time"] = 0.0
    with pytest.raises(ValueError, match="out of order"):
        prepare_touch_columns(df, contact_from_1khz=True)


def test_time_restarting_in_the_next_block_is_allowed():
    first = _session([1.0, 1.1], [0.0, 0.0], block="02")
    second = _session([2.0, 2.1], [0.0, 0.0], block="04")
    excluded = rows_excluded_with_flagged_frames(pd.concat([first, second], ignore_index=True))
    assert not excluded.any()


def test_null_block_id_raises():
    df = _session(TWIN_VALUES, FLAGS)
    df.loc[2, "block_order_id"] = None
    with pytest.raises(ValueError, match="block_order_id is null"):
        rows_excluded_with_flagged_frames(df)


def test_no_preparation_key_turns_it_on_or_off():
    with pytest.raises(ValueError, match="unknown key"):
        resolve_contact_from_1khz({"flagged_ignored": True})


# --- the 30 Hz path: same rule ---------------------------------------------

def test_off_path_applies_the_same_rule():
    out = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz=False)
    # Linear between Kinect values 1, 2, 3, 3.3 on rows 0, 3, 6, 9.
    new = [1.0, 4 / 3, 5 / 3, 2.0, 7 / 3, 8 / 3, 3.0, 3.1, 3.2, 3.3]
    np.testing.assert_allclose(out[NEW].to_numpy(), new)
    expected = [1.0, NAN, NAN, NAN, NAN, NAN, 3.0, 3.1, 3.2, 3.3]
    np.testing.assert_allclose(out[UNFLAGGED].to_numpy(), expected, equal_nan=True)


def test_off_path_does_not_bridge_two_blocks():
    df = _two_blocks([0.0, NAN, NAN, 1.0], [0.0, NAN, NAN, 0.0])
    out = prepare_touch_columns(df, contact_from_1khz=False)
    # Block 02: 1.0 to 1.3 with row 3 flagged, all between it and row 0 empty.
    # Block 04: untouched by that flag.
    np.testing.assert_allclose(
        out[UNFLAGGED].to_numpy(), [1.0, NAN, NAN, NAN, 2.0, 2.1, 2.2, 2.3], equal_nan=True,
    )


def test_both_paths_empty_the_same_rows():
    df = _session(TWIN_VALUES, FLAGS)
    on = prepare_touch_columns(df, contact_from_1khz=True)
    off = prepare_touch_columns(df, contact_from_1khz=False)
    np.testing.assert_array_equal(on[UNFLAGGED].isna().to_numpy(), off[UNFLAGGED].isna().to_numpy())


# --- nothing else moves ----------------------------------------------------

def _prepared_as_before_this_column(df: pd.DataFrame, contact_from_1khz: bool) -> pd.DataFrame:
    """The body of ``prepare_touch_columns`` before the new column existed."""
    if contact_from_1khz:
        return interpolate_touch_columns(
            replace_contact_with_1khz(df), skip_columns=CONTACT_1KHZ_BASE_COLUMNS
        )
    return interpolate_touch_columns(df)


@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_every_other_column_is_byte_identical_with_and_without_it(contact_from_1khz):
    df = _session(TWIN_VALUES, FLAGS)
    without = _prepared_as_before_this_column(df, contact_from_1khz)
    with_column = prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)
    assert list(with_column.columns) == [*without.columns, UNFLAGGED]
    assert with_column[without.columns].to_csv(index=False) == without.to_csv(index=False)


@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_old_and_new_depth_do_not_depend_on_the_flags(contact_from_1khz):
    flagged = prepare_touch_columns(_session(TWIN_VALUES, FLAGS), contact_from_1khz)
    clean_flags = [0.0 if pd.notna(flag) else NAN for flag in FLAGS]
    clean = prepare_touch_columns(_session(TWIN_VALUES, clean_flags), contact_from_1khz)
    columns = ["contact_depth", "contact_area", NEW]
    assert flagged[columns].to_csv(index=False) == clean[columns].to_csv(index=False)


def test_column_is_not_interpolated_itself():
    assert UNFLAGGED not in INTERPOLATED_COLUMNS
    assert UNFLAGGED not in CONTACT_1KHZ_BASE_COLUMNS


# --- through to features ---------------------------------------------------

def _features(tmp_path: Path, df: pd.DataFrame, contact_from_1khz: bool) -> tuple[pd.DataFrame, dict]:
    src = _write_session(tmp_path, df)
    prep_dir = tmp_path / "prep"
    run_preparation([(src, tmp_path)], {"contact_from_1khz": contact_from_1khz}, prep_dir, force=True)
    series_dir = tmp_path / "series"
    [series_path] = run_series_transforms(
        input_items=[(src, tmp_path)],
        transforms=_NO_TRANSFORMS,
        output_dir=series_dir,
        force=True,
        preparation_dir=prep_dir,
    )
    result = run_feature_extraction(
        input_items=[(src, tmp_path)],
        features={family: {"enabled": True} for family in FAMILIES},
        output_dir=tmp_path / "features",
        force=True,
        series_dir=series_dir,
        preparation_dir=prep_dir,
    )
    return pd.read_csv(series_path), {f: pd.read_csv(result[f][0]) for f in FAMILIES}


def _two_touches(all_excluded_flags: list) -> pd.DataFrame:
    """Touch 1 has every row excluded; touch 2 is clean. Row 3 is touch 2's first row."""
    twin = [4.0, 4.5, 5.0, 6.0, 6.5, 7.0, 8.0]
    flags = [*all_excluded_flags, 0.0, NAN, NAN, 0.0]
    return _session(twin, flags, touch=[1, 1, 1, 2, 2, 2, 2])


@pytest.mark.parametrize("contact_from_1khz", [True, False])
def test_all_excluded_touch_gets_an_empty_mean_not_zero_and_no_crash(tmp_path, contact_from_1khz):
    # Rows 0-2 are touch 1, flagged at row 0. Rows 1-2 are filled, next to it.
    series, summaries = _features(tmp_path, _two_touches([1.0, NAN, NAN]), contact_from_1khz)
    assert FLAG in series.columns
    assert UNFLAGGED in series.columns

    mean = summaries["mean"].set_index("single_touch_id")
    assert np.isnan(mean.loc[1, f"{UNFLAGGED}_mean"])
    # New depth keeps the touch: only the new column empties.
    assert mean.loc[1, f"{NEW}_mean"] > 0
    assert mean.loc[2, f"{UNFLAGGED}_mean"] == pytest.approx(mean.loc[2, f"{NEW}_mean"])

    for family in ("max", "min", "median", "std", "range", "skewness",
                   "mean_during_iff", "mean_before_iff"):
        summary = summaries[family].set_index("single_touch_id")
        assert np.isnan(summary.loc[1, f"{UNFLAGGED}_{family}"]), family


def test_the_empty_mean_is_an_empty_cell_on_disk(tmp_path):
    _features(tmp_path, _two_touches([1.0, NAN, NAN]), True)
    csv = tmp_path / "features" / "mean" / f"{SESSION}_semicontrolled_touch_summary.csv"
    raw = pd.read_csv(csv, dtype=str, keep_default_na=False)
    cells = dict(zip(raw["single_touch_id"], raw[f"{UNFLAGGED}_mean"]))
    assert cells["1"] == ""
    assert cells["2"] != ""


@pytest.mark.parametrize("aggregations", [["mean"], ["mean", "median", "std", "min", "max", "range"]])
def test_statistical_extractor_gives_empty_on_an_all_empty_column(aggregations):
    group = pd.DataFrame({UNFLAGGED: [NAN, NAN, NAN], "contact_depth": [1.0, 2.0, 3.0], "contact_area": [1.0, 1.0, 1.0]})
    row = StatisticalExtractor().extract(group, {"aggregations": aggregations})
    for agg in aggregations:
        assert np.isnan(row[f"{UNFLAGGED}_{agg}"])


def test_every_family_produces_it_and_flags_and_counts_stay_out(tmp_path):
    _, summaries = _features(tmp_path, _session(TWIN_VALUES, FLAGS), True)
    for family, summary in summaries.items():
        if family != "spike_count":
            assert f"{UNFLAGGED}_{family}" in summary.columns, family
        raise_on_non_feature_summary_columns(summary.columns, family)
        leaked = [
            c for c in summary.columns
            if c.startswith(FLAG) or "_no_value_count" in c or "_incomplete_count" in c or "_1khz" in c
        ]
        assert leaked == [], family


def test_known_mean_through_all_stages(tmp_path):
    _, summaries = _features(tmp_path, _session(TWIN_VALUES, FLAGS), True)
    row = summaries["mean"].iloc[0]
    assert row[f"{UNFLAGGED}_mean"] == pytest.approx((1.0 + 3.0 + 3.1 + 3.2 + 3.3) / 5)
    assert row[f"{NEW}_mean"] == pytest.approx(sum(TWIN_VALUES) / 10)
    assert row["contact_depth_mean"] == pytest.approx(sum(TWIN_VALUES) / 10 * 0.5)
    assert row["contact_area_mean"] == pytest.approx(sum(TWIN_VALUES) / 10 * 10.0)


def test_pressure_does_not_read_the_column(tmp_path):
    with_flags, _ = _features(tmp_path / "a", _session(TWIN_VALUES, FLAGS), True)
    clean_flags = [0.0 if pd.notna(flag) else NAN for flag in FLAGS]
    without_flags, _ = _features(tmp_path / "b", _session(TWIN_VALUES, clean_flags), True)
    columns = ["pressure", "mos_strain", "mos_stress_kpa"]
    pd.testing.assert_frame_equal(with_flags[columns], without_flags[columns])


# --- the shared non-feature set --------------------------------------------

def test_it_is_a_feature_and_the_guard_still_catches_flags_and_counts():
    assert UNFLAGGED not in FRAME_NON_FEATURE_COLUMNS
    raise_on_non_feature_summary_columns(
        [f"{UNFLAGGED}_{agg}" for agg in ("mean", "max", "mean_during_iff")], "summary",
    )
    for caught in (f"{FLAG}_mean", f"{NEW}_no_value_count_max", f"{NEW}_incomplete_count_mean"):
        with pytest.raises(ValueError, match=caught):
            raise_on_non_feature_summary_columns([f"{UNFLAGGED}_mean", caught], "summary")
