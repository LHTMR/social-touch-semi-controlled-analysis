"""``preparation.contact_from_1khz``: contact columns from the upstream 1 kHz twins.

ON (default): each of ``contact_area``, ``contact_depth``,
``contact_depth_along_normal`` and ``contact_location_{x,y,z}`` is overwritten by its
``<col>_1khz`` twin, the twin is dropped, and those six columns are not interpolated
within a touch (NaN stays
NaN); sticker columns are still interpolated. OFF: the old 30 Hz per-touch linear
interpolation, and the ``_1khz`` twins never become features. The series stage
has no inline preparation: it reads only Stage 1 output and fails loudly
otherwise. Synthetic frames only.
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

from analysis.touch_analytics.preparation.interpolation import (  # noqa: E402
    CONTACT_1KHZ_BASE_COLUMNS,
    CONTACT_1KHZ_COLUMNS,
    INTERPOLATED_COLUMNS,
    interpolate_touch_columns,
    prepare_touch_columns,
    replace_contact_with_1khz,
    resolve_contact_from_1khz,
)
from analysis.touch_analytics.non_feature_columns import FRAME_NON_FEATURE_COLUMNS  # noqa: E402
from analysis.touch_analytics.preparation_pipeline import run_preparation  # noqa: E402
from analysis.touch_analytics.representation.feature_characterization.statistical import (  # noqa: E402
    StatisticalExtractor,
)
from analysis.touch_analytics.series_pipeline import run_series_transforms  # noqa: E402

SESSION = "2022-06-15_ST14-02"
N = 7
# Kinect (30 Hz) sample rows inside the touch; the rows between are NaN.
KINECT = [0, 3, 6]
NAN = np.nan


def _sparse(values: list[float]) -> list[float]:
    out = [NAN] * N
    for row, value in zip(KINECT, values):
        out[row] = value
    return out


def _session(with_1khz: bool = True) -> pd.DataFrame:
    """One touch, 7 rows at 1 kHz. 30 Hz columns sparse; ``_1khz`` twins distinct."""
    data = {
        "block_order_id": ["02"] * N,
        "source_block_file": [f"{SESSION}_semicontrolled_block-order-02_merged.csv"] * N,
        "trial_id": [1] * N,
        "single_touch_id": [1] * N,
        "type_metadata": ["tap"] * N,
        "contact_area_metadata": ["finger"] * N,
        "time": np.arange(N) * 0.001,
        "Nerve_spike": [0] * N,
        "Nerve_freq": [0.0] * N,
        "contact_points": ["[]"] * N,
        "contact_points_is_interpolated": [False] * N,
        "contact_depth": _sparse([1.0, 2.0, 4.0]),
        "contact_depth_along_normal": _sparse([3.0, 6.0, 12.0]),
        "contact_area": _sparse([10.0, 20.0, 40.0]),
        "contact_location_x": _sparse([0.0, 3.0, 6.0]),
        "contact_location_y": _sparse([0.0, 3.0, 6.0]),
        "contact_location_z": _sparse([0.0, 3.0, 6.0]),
        "implausible_geometry": _sparse([0.0, 0.0, 0.0]),
    }
    for sticker in ("blue", "green", "yellow"):
        for axis in "xyz":
            data[f"sticker_{sticker}_position_{axis}"] = _sparse([0.0, 30.0, 60.0])
    if with_1khz:
        # Rows 1-2: an interpolated contact gap (values); rows 4-5: NaN.
        data["contact_depth_1khz"] = [1.0, 1.5, 1.8, 2.0, NAN, NAN, 4.0]
        data["contact_depth_along_normal_1khz"] = [3.0, 3.5, 3.8, 6.0, NAN, NAN, 12.0]
        data["contact_area_1khz"] = [10.0, 15.0, 18.0, 20.0, NAN, NAN, 40.0]
        for axis in "xyz":
            data[f"contact_location_{axis}_1khz"] = [0.0, 1.0, 2.0, 3.0, NAN, NAN, 6.0]
    return pd.DataFrame(data)


def test_constants_pair_the_six_columns():
    assert CONTACT_1KHZ_COLUMNS == tuple(f"{c}_1khz" for c in CONTACT_1KHZ_BASE_COLUMNS)
    assert set(CONTACT_1KHZ_BASE_COLUMNS) <= set(INTERPOLATED_COLUMNS)


# --- option parsing -------------------------------------------------------

def test_option_defaults_to_true_when_absent():
    assert resolve_contact_from_1khz({}) is True


@pytest.mark.parametrize("cfg", [
    {"interpolation": {"method": "cubic"}},
    {"contact_from_1khz": True, "interpolation": {"method": "cubic"}},
    {"contact_from_1khz_typo": False},
])
def test_unknown_preparation_key_raises(cfg):
    with pytest.raises(ValueError, match="unknown key"):
        resolve_contact_from_1khz(cfg)


@pytest.mark.parametrize("value", [True, False])
def test_option_passes_bools_through(value):
    assert resolve_contact_from_1khz({"contact_from_1khz": value}) is value


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, 1.0])
def test_non_bool_option_raises(value):
    with pytest.raises(ValueError, match="contact_from_1khz must be a bool"):
        resolve_contact_from_1khz({"contact_from_1khz": value})


def test_non_dict_config_raises():
    with pytest.raises(ValueError, match="must be a dict"):
        resolve_contact_from_1khz(None)


def test_prepare_touch_columns_rejects_non_bool_flag():
    with pytest.raises(ValueError, match="must be a bool"):
        prepare_touch_columns(_session(), 1)


# --- option ON ------------------------------------------------------------

def test_on_copies_1khz_into_30hz_and_drops_twins():
    out = prepare_touch_columns(_session(), contact_from_1khz=True)
    for col in CONTACT_1KHZ_COLUMNS:
        assert col not in out.columns
    np.testing.assert_array_equal(
        out["contact_depth"].to_numpy(), [1.0, 1.5, 1.8, 2.0, NAN, NAN, 4.0]
    )
    np.testing.assert_array_equal(
        out["contact_area"].to_numpy(), [10.0, 15.0, 18.0, 20.0, NAN, NAN, 40.0]
    )
    for axis in "xyz":
        np.testing.assert_array_equal(
            out[f"contact_location_{axis}"].to_numpy(), [0.0, 1.0, 2.0, 3.0, NAN, NAN, 6.0]
        )


def test_on_does_not_interpolate_contact_but_still_interpolates_stickers():
    out = prepare_touch_columns(_session(), contact_from_1khz=True)
    # NaN inside the touch stays NaN for the six contact columns.
    for col in CONTACT_1KHZ_BASE_COLUMNS:
        assert out[col].iloc[4:6].isna().all(), col
    for sticker in ("blue", "green", "yellow"):
        for axis in "xyz":
            np.testing.assert_allclose(
                out[f"sticker_{sticker}_position_{axis}"].to_numpy(),
                np.arange(N) * 10.0,
            )


def test_on_keeps_the_clamp():
    df = _session()
    df.loc[1, "contact_depth_1khz"] = -0.5
    out = prepare_touch_columns(df, contact_from_1khz=True)
    assert out.loc[1, "contact_depth"] == 0.0
    assert out.loc[1, "contact_area"] == 0.0


def test_on_keeps_contact_points_is_interpolated():
    df = _session()
    df["contact_points_is_interpolated"] = [False, True, True, False, False, False, False]
    out = prepare_touch_columns(df, contact_from_1khz=True)
    assert list(out["contact_points_is_interpolated"]) == list(df["contact_points_is_interpolated"])


@pytest.mark.parametrize("missing", CONTACT_1KHZ_COLUMNS)
def test_on_with_missing_1khz_column_raises(missing):
    with pytest.raises(ValueError, match=missing):
        prepare_touch_columns(_session().drop(columns=[missing]), contact_from_1khz=True)


def test_missing_error_names_every_missing_column():
    with pytest.raises(ValueError) as info:
        replace_contact_with_1khz(_session(with_1khz=False))
    for col in CONTACT_1KHZ_COLUMNS:
        assert col in str(info.value)


def test_unknown_skip_column_raises():
    with pytest.raises(ValueError, match="not interpolated"):
        interpolate_touch_columns(_session(), skip_columns=["contact_depth_1khz"])


# --- option OFF -----------------------------------------------------------

def test_off_reproduces_old_interpolation():
    df = _session()
    out = prepare_touch_columns(df, contact_from_1khz=False)
    assert out.drop(columns=["contact_depth_along_normal_unflagged"]).equals(interpolate_touch_columns(df))


def test_off_interpolates_30hz_and_leaves_twins_untouched():
    out = prepare_touch_columns(_session(), contact_from_1khz=False)
    np.testing.assert_allclose(
        out["contact_depth"].to_numpy(), [1.0, 4 / 3, 5 / 3, 2.0, 8 / 3, 10 / 3, 4.0]
    )
    for col in CONTACT_1KHZ_COLUMNS:
        pd.testing.assert_series_equal(out[col], _session()[col])


def test_off_twins_are_excluded_from_features():
    out = prepare_touch_columns(_session(), contact_from_1khz=False)
    assert set(CONTACT_1KHZ_COLUMNS) <= FRAME_NON_FEATURE_COLUMNS
    row = StatisticalExtractor().extract(out, {"aggregations": ["mean"]})
    assert "contact_depth_mean" in row
    assert [k for k in row if "_1khz" in k] == []


# --- stage wiring ---------------------------------------------------------

def _write_session(tmp_path: Path, df: pd.DataFrame) -> Path:
    path = tmp_path / "3_merged" / SESSION / f"{SESSION}_semicontrolled_aggregated_session.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("cfg, expect_on", [({}, True), ({"contact_from_1khz": False}, False)])
def test_preparation_stage_honours_option(tmp_path, cfg, expect_on):
    src = _write_session(tmp_path, _session())
    [out_path] = run_preparation([(src, tmp_path)], cfg, tmp_path / "prep", force=True)
    prepared = pd.read_csv(out_path)
    assert all((c in prepared.columns) is (not expect_on) for c in CONTACT_1KHZ_COLUMNS)
    assert bool(prepared["contact_depth"].iloc[4:6].isna().all()) is expect_on


def test_gesture_summary_keeps_the_rows_of_sessions_a_subset_run_did_not_touch(tmp_path):
    src = _write_session(tmp_path, _session())
    other = tmp_path / "3_merged" / "2022-06-17_ST16-05" / "2022-06-17_ST16-05_semicontrolled_aggregated_session.csv"
    other.parent.mkdir(parents=True)
    _session().to_csv(other, index=False)
    prep = tmp_path / "prep"
    run_preparation([(src, tmp_path), (other, tmp_path)], {}, prep, force=True)
    run_preparation([(src, tmp_path)], {}, prep, force=True)
    summary = pd.read_csv(prep / "gesture_type_summary.csv")
    assert summary["session_id"].tolist() == ["2022-06-15_ST14-02", "2022-06-17_ST16-05"]


def test_preparation_stage_rejects_non_bool_option(tmp_path):
    src = _write_session(tmp_path, _session())
    with pytest.raises(ValueError, match="must be a bool"):
        run_preparation([(src, tmp_path)], {"contact_from_1khz": "yes"}, tmp_path / "prep", force=True)


_NO_TRANSFORMS = {
    name: {"enabled": False}
    for name in (
        "hand_velocity", "hand_acceleration", "pressure", "mechanics_of_solids",
        "hand_velocity_amplitude", "hand_velocity_signed",
    )
}


# --- series stage: Stage 1 output only, fail fast --------------------------

def _prepared(tmp_path: Path) -> tuple[Path, Path]:
    """Run Stage 1 on the synthetic session; return (aggregated csv, prepared dir)."""
    src = _write_session(tmp_path, _session())
    prep_dir = tmp_path / "prep"
    run_preparation([(src, tmp_path)], {}, prep_dir, force=True)
    return src, prep_dir


def _run_series(src: Path, prep_dir: Path | None, out_dir: Path, transforms=None):
    return run_series_transforms(
        input_items=[(src, src.parents[2])],
        transforms=_NO_TRANSFORMS if transforms is None else transforms,
        output_dir=out_dir,
        force=True,
        preparation_dir=prep_dir,
    )


def test_series_reads_prepared_csv(tmp_path):
    src, prep_dir = _prepared(tmp_path)
    [out_path] = _run_series(src, prep_dir, tmp_path / "series")
    series = pd.read_csv(out_path)
    assert "block_row" in series.columns
    assert (series["single_touch_id"] != 0).all()
    assert all(c not in series.columns for c in CONTACT_1KHZ_COLUMNS)


def test_series_raises_when_preparation_dir_is_none(tmp_path):
    src = _write_session(tmp_path, _session())
    with pytest.raises(ValueError, match="touch_prepare_sessions"):
        _run_series(src, None, tmp_path / "series")
    assert not (tmp_path / "series").exists()


def test_series_raises_when_prepared_csv_missing(tmp_path):
    src = _write_session(tmp_path, _session())
    (tmp_path / "prep").mkdir()
    with pytest.raises(FileNotFoundError, match="prepared CSV not found"):
        _run_series(src, tmp_path / "prep", tmp_path / "series")


def test_series_load_failure_raises(tmp_path):
    src = _write_session(tmp_path, _session())
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    (prep_dir / f"{SESSION}_prepared.csv").write_text("", encoding="utf-8")
    with pytest.raises(pd.errors.EmptyDataError):
        _run_series(src, prep_dir, tmp_path / "series")


def test_series_save_failure_raises(tmp_path, monkeypatch):
    src, prep_dir = _prepared(tmp_path)

    def _fail(self, path, *args, **kwargs):
        raise OSError(f"disk full writing {path}")

    monkeypatch.setattr(pd.DataFrame, "to_csv", _fail)
    with pytest.raises(OSError, match="disk full"):
        _run_series(src, prep_dir, tmp_path / "series")


def test_series_unknown_mechanics_key_raises(tmp_path):
    src, prep_dir = _prepared(tmp_path)
    transforms = dict(_NO_TRANSFORMS)
    transforms["mechanics_of_solids"] = {
        "enabled": False, "youngs_modulus_kpa": 100.0, "poissons_ratio": 0.45,
    }
    with pytest.raises(ValueError, match=r"mechanics_of_solids: unknown key\(s\) \['poissons_ratio'\]"):
        _run_series(src, prep_dir, tmp_path / "series", transforms)


def test_series_unknown_transform_name_raises(tmp_path):
    src, prep_dir = _prepared(tmp_path)
    transforms = dict(_NO_TRANSFORMS)
    transforms["hand_jerk"] = {"enabled": True}
    with pytest.raises(ValueError, match=r"unknown transform name\(s\) \['hand_jerk'\]"):
        _run_series(src, prep_dir, tmp_path / "series", transforms)
