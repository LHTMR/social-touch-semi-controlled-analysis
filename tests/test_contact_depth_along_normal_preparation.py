"""``contact_depth_along_normal`` gets the 1 kHz treatment of ``contact_depth``.

Same ``_1khz`` overwrite, same empty rows, same raise on a missing twin, same skip at
interpolation. The clamp mask stays on the old pair; new depth follows it to 0 on
those rows and never feeds it, and a negative new depth raises. Pressure and MOS stay
on old depth. Known answers on synthetic frames only.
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
from analysis.touch_analytics.preparation.interpolation import (  # noqa: E402
    CONTACT_1KHZ_BASE_COLUMNS,
    INTERPOLATED_COLUMNS,
    interpolate_touch_columns,
    prepare_touch_columns,
    resolve_contact_from_1khz,
)
from analysis.touch_analytics.preparation_pipeline import run_preparation  # noqa: E402
from analysis.touch_analytics.representation.feature_characterization import (  # noqa: E402
    StatisticalExtractor,
)
from analysis.touch_analytics.series_pipeline import run_series_transforms  # noqa: E402

SESSION = "2022-06-15_ST14-02"
N = 7
KINECT = [0, 3, 6]
NAN = np.nan
NEW = "contact_depth_along_normal"
TWIN = f"{NEW}_1khz"
OLD_TWIN_VALUES = [0.0, 1.5, 1.8, 2.0, NAN, NAN, 4.0]
NEW_TWIN_VALUES = [0.0, 5.5, 5.8, 6.0, NAN, NAN, 8.0]
FAMILIES = (
    "max", "min", "mean", "median", "std", "range", "skewness",
    "mean_during_iff", "mean_before_iff", "spike_count",
)


def _sparse(values: list) -> list:
    out = [NAN] * N
    for row, value in zip(KINECT, values):
        out[row] = value
    return out


def _session() -> pd.DataFrame:
    """One touch, 7 rows at 1 kHz: row 0 is a no-contact frame, rows 4-5 hold no value."""
    data = {
        "block_order_id": ["02"] * N,
        "source_block_file": [f"{SESSION}_semicontrolled_block-order-02_merged.csv"] * N,
        "trial_id": [1] * N,
        "single_touch_id": [1] * N,
        "type_metadata": ["tap"] * N,
        "contact_area_metadata": ["finger"] * N,
        "time": np.arange(N) * 0.001,
        "Nerve_spike": [0, 1, 0, 0, 0, 0, 1],
        "Nerve_freq": [0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 10.0],
        "contact_points": ["[]"] * N,
        "contact_points_is_interpolated": [False] * N,
        "contact_depth": _sparse([0.0, 2.0, 4.0]),
        "contact_depth_1khz": OLD_TWIN_VALUES,
        "contact_area": _sparse([0.0, 20.0, 40.0]),
        "contact_area_1khz": [0.0, 15.0, 18.0, 20.0, NAN, NAN, 40.0],
        NEW: _sparse([0.0, 6.0, 12.0]),
        TWIN: NEW_TWIN_VALUES,
        "implausible_geometry": _sparse([0.0, 1.0, 0.0]),
        "implausible_geometry_reasons": _sparse([NAN, "slope", NAN]),
        f"{NEW}_no_value_count": _sparse([0.0, 2.0, 0.0]),
        f"{NEW}_incomplete_count": _sparse([0.0, 0.0, 1.0]),
    }
    for axis in "xyz":
        data[f"contact_location_{axis}"] = _sparse([0.0, 3.0, 6.0])
        data[f"contact_location_{axis}_1khz"] = [0.0, 1.0, 2.0, 3.0, NAN, NAN, 6.0]
    for sticker in ("blue", "green", "yellow"):
        for axis in "xyz":
            data[f"sticker_{sticker}_position_{axis}"] = _sparse([0.0, 30.0, 60.0])
    return pd.DataFrame(data)


def _without_new_depth(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[NEW, TWIN])


def _write_session(tmp_path: Path, df: pd.DataFrame) -> Path:
    path = tmp_path / "3_merged" / SESSION / f"{SESSION}_semicontrolled_aggregated_session.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_new_depth_is_in_both_column_sets():
    assert NEW in INTERPOLATED_COLUMNS
    assert NEW in CONTACT_1KHZ_BASE_COLUMNS


# --- option ON -------------------------------------------------------------

def test_twin_overwrites_empty_rows_stay_empty_twin_dropped():
    out = prepare_touch_columns(_session(), contact_from_1khz=True)
    assert TWIN not in out.columns
    np.testing.assert_array_equal(out[NEW].to_numpy(), NEW_TWIN_VALUES)


def test_empty_rows_match_old_depth():
    out = prepare_touch_columns(_session(), contact_from_1khz=True)
    np.testing.assert_array_equal(out[NEW].isna().to_numpy(), out["contact_depth"].isna().to_numpy())


def test_missing_twin_raises_naming_it():
    with pytest.raises(ValueError, match=TWIN):
        prepare_touch_columns(_session().drop(columns=[TWIN]), contact_from_1khz=True)


def test_zero_row_stays_zero():
    out = prepare_touch_columns(_session(), contact_from_1khz=True)
    assert out.loc[0, NEW] == 0.0
    assert out.loc[0, "contact_depth"] == 0.0


# --- option OFF ------------------------------------------------------------

def test_off_interpolates_linearly_and_leaves_twin_out_of_features():
    out = prepare_touch_columns(_session(), contact_from_1khz=False)
    np.testing.assert_allclose(out[NEW].to_numpy(), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    row = StatisticalExtractor().extract(out, {"aggregations": ["mean"]})
    assert row[f"{NEW}_mean"] == pytest.approx(7.0)      # mean over the 6 contact rows (row 0 is a no-contact frame: contact_area 0), as in the batch path
    assert f"{TWIN}_mean" not in row


def test_off_session_without_new_depth_raises_naming_it():
    with pytest.raises(ValueError, match=NEW):
        prepare_touch_columns(_session().drop(columns=[NEW]), contact_from_1khz=False)


def test_off_touch_with_one_kinect_row_is_treated_as_old():
    df = _session()
    for col in ("contact_depth", NEW):
        df[col] = NAN
    df.loc[3, "contact_depth"] = 2.0
    df.loc[3, NEW] = 6.0
    out = prepare_touch_columns(df, contact_from_1khz=False)
    np.testing.assert_array_equal(out["contact_depth"].to_numpy(), [2.0] * N)
    np.testing.assert_array_equal(out[NEW].to_numpy(), [6.0] * N)


# --- the clamp -------------------------------------------------------------

@pytest.mark.parametrize("contact_from_1khz, negative_column", [
    (True, "contact_depth_1khz"),
    (True, "contact_area_1khz"),
    (False, "contact_depth"),
    (False, "contact_area"),
])
def test_negative_old_pair_sets_depth_area_and_new_depth_to_zero(contact_from_1khz, negative_column):
    df = _session()
    df.loc[3, negative_column] = -0.5
    out = prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)
    assert out.loc[3, "contact_depth"] == 0.0
    assert out.loc[3, "contact_area"] == 0.0
    assert out.loc[3, NEW] == 0.0


def test_clamp_leaves_other_rows_of_new_depth_alone():
    df = _session()
    df.loc[3, "contact_depth_1khz"] = -0.5
    out = prepare_touch_columns(df, contact_from_1khz=True)
    np.testing.assert_array_equal(
        out[NEW].to_numpy(), [0.0, 5.5, 5.8, 0.0, NAN, NAN, 8.0]
    )


@pytest.mark.parametrize("contact_from_1khz, column, n_rows", [
    (True, TWIN, 2),
    # Off, the check follows interpolation: rows 1-2 lie between -1 and -1.
    (False, NEW, 4),
])
def test_negative_new_depth_raises_naming_the_row_count(contact_from_1khz, column, n_rows):
    df = _session()
    df.loc[[0, 3], column] = -1.0
    with pytest.raises(ValueError, match=rf"{NEW}: {n_rows} row"):
        prepare_touch_columns(df, contact_from_1khz=contact_from_1khz)


def test_negative_new_depth_leaves_no_output(tmp_path):
    df = _session()
    df.loc[1, TWIN] = -1.0
    src = _write_session(tmp_path, df)
    prep_dir = tmp_path / "prep"
    with pytest.raises(ValueError, match=NEW):
        run_preparation([(src, tmp_path)], {}, prep_dir, force=True)
    assert not (prep_dir / f"{SESSION}_prepared.csv").exists()


# --- old depth does not move -----------------------------------------------

OLD_COLUMNS = ["contact_depth", "contact_area"]


def test_on_old_columns_identical_with_and_without_new_depth():
    df = _session()
    with_new = prepare_touch_columns(df, contact_from_1khz=True)
    without = _without_new_depth(df)
    for col in OLD_COLUMNS:
        without[col] = without[f"{col}_1khz"]
    without = interpolate_touch_columns(without, skip_columns=CONTACT_1KHZ_BASE_COLUMNS)
    pd.testing.assert_frame_equal(with_new[OLD_COLUMNS], without[OLD_COLUMNS])
    np.testing.assert_array_equal(with_new["contact_depth"].to_numpy(), OLD_TWIN_VALUES)


def test_off_old_columns_identical_with_and_without_new_depth():
    df = _session()
    with_new = prepare_touch_columns(df, contact_from_1khz=False)
    without = interpolate_touch_columns(_without_new_depth(df))
    pd.testing.assert_frame_equal(with_new[OLD_COLUMNS], without[OLD_COLUMNS])


_MOS_AND_PRESSURE = {
    "hand_velocity": {"enabled": False},
    "hand_acceleration": {"enabled": False},
    "pressure": {"enabled": True},
    "mechanics_of_solids": {"enabled": True, "youngs_modulus_kpa": 100.0, "skin_thickness_mm": 1.5},
    "hand_velocity_amplitude": {"enabled": False},
    "hand_velocity_signed": {"enabled": False},
}


def _series(tmp_path: Path, name: str, df: pd.DataFrame) -> pd.DataFrame:
    root = tmp_path / name
    src = _write_session(root, df)
    prep_dir = root / "prep"
    run_preparation([(src, root)], {}, prep_dir, force=True)
    [path] = run_series_transforms(
        input_items=[(src, root)],
        transforms=_MOS_AND_PRESSURE,
        output_dir=root / "series",
        force=True,
        preparation_dir=prep_dir,
    )
    return pd.read_csv(path)


def test_pressure_and_mos_do_not_move_with_new_depth(tmp_path):
    reference = _series(tmp_path, "reference", _session())
    changed = _session()
    changed[TWIN] = changed[TWIN] * 3.0 + 1.0
    moved = _series(tmp_path, "moved", changed)
    assert not reference[NEW].equals(moved[NEW])

    columns = ["pressure", "mos_strain", "mos_stress_kpa", "mos_elastic_energy_mj", "mos_impulse_mns"]
    pd.testing.assert_frame_equal(reference[columns], moved[columns])
    # Row 3: old depth 2 mm, area 20 mm2, new depth 6 mm.
    assert reference.loc[3, "pressure"] == pytest.approx(2.0 / 20.0)
    assert reference.loc[3, "mos_strain"] == pytest.approx(2.0 / 1.5)


# --- option parsing --------------------------------------------------------

@pytest.mark.parametrize("cfg", [{"depth_source": NEW}, {"contact_from_1khz": True, "new_depth": True}])
def test_resolve_contact_from_1khz_still_refuses_other_keys(cfg):
    with pytest.raises(ValueError, match="unknown key"):
        resolve_contact_from_1khz(cfg)


# --- prepare, series and extraction together --------------------------------

def test_session_through_prepare_series_and_extraction(tmp_path):
    src = _write_session(tmp_path, _session())
    prep_dir = tmp_path / "prep"
    run_preparation([(src, tmp_path)], {}, prep_dir, force=True)
    series_dir = tmp_path / "series"
    [series_path] = run_series_transforms(
        input_items=[(src, tmp_path)],
        transforms=_MOS_AND_PRESSURE,
        output_dir=series_dir,
        force=True,
        preparation_dir=prep_dir,
    )
    series = pd.read_csv(series_path)
    np.testing.assert_array_equal(series[NEW].to_numpy(), NEW_TWIN_VALUES)
    assert TWIN not in series.columns
    assert "implausible_geometry" in series.columns

    result = run_feature_extraction(
        input_items=[(src, tmp_path)],
        features={family: {"enabled": True} for family in FAMILIES},
        output_dir=tmp_path / "features",
        force=True,
        series_dir=series_dir,
        preparation_dir=prep_dir,
    )

    summaries = {family: pd.read_csv(result[family][0]) for family in FAMILIES}
    # Depth and area means run over the contact rows only (contact_area > 0: rows 1, 2, 3, 6); the no-contact 0 of row 0 and the empty rows 4-5 are not in them.
    assert summaries["mean"][f"{NEW}_mean"].iloc[0] == pytest.approx((5.5 + 5.8 + 6 + 8) / 4)
    assert summaries["mean"]["contact_depth_mean"].iloc[0] == pytest.approx((1.5 + 1.8 + 2 + 4) / 4)
    assert summaries["mean"]["contact_area_mean"].iloc[0] == pytest.approx((15 + 18 + 20 + 40) / 4)
    # Nerve_freq > 0 on rows 1, 2, 3, 6; the window before them is row 0 alone.
    assert summaries["mean_during_iff"][f"{NEW}_mean_during_iff"].iloc[0] == pytest.approx(
        (5.5 + 5.8 + 6 + 8) / 4
    )
    assert summaries["mean_before_iff"][f"{NEW}_mean_before_iff"].iloc[0] == 0.0
    for family, summary in summaries.items():
        if family != "spike_count":
            assert f"{NEW}_{family}" in summary.columns
        leaked = [
            c for c in summary.columns
            if c.startswith("implausible_geometry") or "_count_" in c or "_1khz" in c
            or c.endswith(("_no_value_count", "_incomplete_count"))
        ]
        assert leaked == [], family
