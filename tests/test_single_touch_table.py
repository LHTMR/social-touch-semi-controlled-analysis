"""Unit tests of the single-touch table builder (block 1): config, depth and area means, legacy validity, tap fall speed, stroke contact speed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML
from scipy.signal import butter

from analysis.touch_analytics.single_touch import table as T
from analysis.touch_analytics.single_touch import velocity as V
from analysis.touch_analytics.single_touch.config import StrokeContactSpeedConfig, TapFallSpeedConfig, load_config, parse_config
from analysis.touch_analytics.single_touch.session_io import SessionFiles, touches_of_session

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "single_touch_table.yaml"
KEY = ["block_order_id", "trial_id", "single_touch_id"]


def raw_config() -> dict:
    return YAML(typ="rt").load(CONFIG_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- config

def test_config_loads_and_marks_legacy_behaviour():
    cfg = load_config(CONFIG_PATH)
    assert cfg.depth_area_mean_rows == "all_rows_legacy"
    assert cfg.validity_rule == "legacy_depth_area_velocity_above_zero"
    assert len(cfg.neurons) == 11
    assert cfg.expected.touches == {"tap": 2581, "stroke": 4575}


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("normal"),
    lambda r: r.update(extra_key=1),
    lambda r: r.update(depth_area_mean_rows="contact_rows_only"),
    lambda r: r.update(validity_rule="strict"),
    lambda r: r["tap_fall_speed"].update(cutoff_hz=15.0),
    lambda r: r["normal"].update(min_points=True),
    lambda r: r["exports"][0].update(neurons=["ST99-99"]),
    lambda r: r.update(stroke_gesture_types=["tap"]),
])
def test_config_raises_on_bad_input(mutate):
    raw = raw_config()
    mutate(raw)
    with pytest.raises(ValueError):
        parse_config(raw)


# ---------------------------------------------------------------- depth and area, validity

def write_session(tmp_path: Path) -> SessionFiles:
    """One tap (touch 0): 4 contact rows with depth 2 / area 10 and 2 no-contact rows with depth 0 / area 0; one stroke_unknown row (touch 1)."""
    rows = []
    for i in range(6):
        rows.append(dict(block_order_id=1, trial_id=1, single_touch_id=1, frame_index=float(i), implausible_geometry=0, contact_depth=2.0 if i < 4 else 0.0,
                         contact_depth_along_normal=4.0 if i < 4 else 0.0, contact_area=10.0 if i < 4 else 0.0))
    rows.append(dict(block_order_id=1, trial_id=1, single_touch_id=2, frame_index=np.nan, implausible_geometry=0, contact_depth=1.0, contact_depth_along_normal=1.0, contact_area=1.0))
    series = tmp_path / "s_series_augmented.csv"
    pd.DataFrame(rows).to_csv(series, index=False)
    summary = tmp_path / "s_summary.csv"
    pd.DataFrame([dict(block_order_id=1, trial_id=1, single_touch_id=1, gesture_type="tap", contact_depth_mean=4 * 2.0 / 6, contact_depth_along_normal_mean=4 * 4.0 / 6,
                       contact_area_mean=40.0 / 6),
                  dict(block_order_id=1, trial_id=1, single_touch_id=2, gesture_type="stroke_unknown", contact_depth_mean=1.0, contact_depth_along_normal_mean=1.0,
                       contact_area_mean=1.0)]).to_csv(summary, index=False)
    return SessionFiles("ST00-01", "2022-01-01_ST00-01", series, summary, tmp_path)


def test_depth_area_legacy_mean_includes_no_contact_rows(tmp_path):
    files = write_session(tmp_path)
    per = T.depth_area(files, "all_rows_legacy").set_index("single_touch_id")
    assert per.loc[1, "touch_depth"] == pytest.approx(8.0 / 6)          # contact-only mean would be 2.0
    assert per.loc[1, "touch_area"] == pytest.approx(40.0 / 6)          # contact-only mean would be 10.0
    assert per.loc[1, "touch_depth_along_normal"] == pytest.approx(16.0 / 6)
    assert per.loc[1, "n_contact_frames"] == 4 and per.loc[1, "n_flagged_frames"] == 0


def test_depth_area_unknown_rule_raises(tmp_path):
    with pytest.raises(ValueError, match="not implemented"):
        T.depth_area(write_session(tmp_path), "contact_rows_only")


def test_depth_area_raises_when_summary_disagrees(tmp_path):
    files = write_session(tmp_path)
    s = pd.read_csv(files.summary)
    s.loc[0, "contact_area_mean"] += 1e-3
    s.to_csv(files.summary, index=False)
    with pytest.raises(ValueError, match="differ"):
        T.depth_area(files, "all_rows_legacy")


def test_touches_of_session_keeps_only_tap_and_stroke_types(tmp_path):
    cfg = load_config(CONFIG_PATH)
    t = touches_of_session(cfg, write_session(tmp_path))
    assert t.touch_id.tolist() == ["ST00-01_tap_0"] and t.contact_type.tolist() == ["tap"]


def _frozen_setup(tmp_path, touch_ids, extra_rows=()):
    cfg = load_config(CONFIG_PATH)
    rows = [dict(touch_id=t, neuron_id="ST00-01", contact_type="tap", touch=i, block_order_id=1, trial_id=1, single_touch_id=i + 1, source="friday_7084",
                 own__max_iff_raw_hz=1.0) for i, t in enumerate(touch_ids)]
    path = tmp_path / "frozen.csv"
    pd.DataFrame(rows + list(extra_rows)).to_csv(path, index=False)
    from dataclasses import replace
    from analysis.touch_analytics.single_touch.config import ExcludedTouch, FrozenTouchList
    return replace(cfg, frozen_touch_list=FrozenTouchList(path, ("source", "own__max_iff_raw_hz")), excluded_single_touches=(ExcludedTouch("ST00-01_tap_2", "test"),))


def _summary_touches(ids):
    return pd.DataFrame([dict(touch_id=t, neuron_id="ST00-01", contact_type="tap", touch=i, block_order_id=1, trial_id=1, single_touch_id=i + 1) for i, t in enumerate(ids)])


def test_select_single_touches_drops_listed_exclusion(tmp_path):
    cfg = _frozen_setup(tmp_path, ["ST00-01_tap_0", "ST00-01_tap_1"])
    ids = ["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_2"]
    kept, frozen = T.select_single_touches(cfg, _summary_touches(ids))
    assert kept.touch_id.tolist() == ids[:2] and len(frozen) == 2


def test_select_single_touches_raises_on_unlisted_extra_summary_row(tmp_path):
    cfg = _frozen_setup(tmp_path, ["ST00-01_tap_0"])
    with pytest.raises(ValueError, match="missing from the frozen list"):
        T.select_single_touches(cfg, _summary_touches(["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_2"]))


def test_select_single_touches_raises_when_listed_row_is_in_the_frozen_list(tmp_path):
    cfg = _frozen_setup(tmp_path, ["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_2"])
    with pytest.raises(ValueError, match="listed as excluded"):
        T.select_single_touches(cfg, _summary_touches(["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_2"]))


def test_select_single_touches_raises_when_frozen_touch_is_not_in_the_summaries(tmp_path):
    cfg = _frozen_setup(tmp_path, ["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_9"])
    with pytest.raises(ValueError, match="in the frozen list but not"):
        T.select_single_touches(cfg, _summary_touches(["ST00-01_tap_0", "ST00-01_tap_1", "ST00-01_tap_2"]))


def test_valid_legacy_truth_table():
    rule = "legacy_depth_area_velocity_above_zero"
    rows = []
    for ct in ("tap", "stroke"):
        for depth in (1.0, 0.0, np.nan):
            for area in (1.0, 0.0):
                for vel in (1.0, 0.0, np.nan):
                    rows.append(dict(contact_type=ct, touch_depth_along_normal=depth, touch_area=area,
                                     tap_fall_speed=vel if ct == "tap" else np.nan, stroke_contact_speed=vel if ct == "stroke" else np.nan))
    t = pd.DataFrame(rows)
    expected = (t.touch_depth_along_normal.fillna(0) > 0) & (t.touch_area > 0) & (t.tap_fall_speed.fillna(t.stroke_contact_speed).fillna(0) > 0)
    assert T.valid_legacy(t, rule).tolist() == expected.tolist()
    assert int(expected.sum()) == 2


def test_velocity_of_raises_on_other_contact_type_velocity():
    t = pd.DataFrame(dict(contact_type=["tap"], tap_fall_speed=[1.0], stroke_contact_speed=[2.0]))
    with pytest.raises(ValueError):
        T.velocity_of(t)


def test_valid_legacy_unknown_rule_raises():
    with pytest.raises(ValueError, match="not implemented"):
        T.valid_legacy(pd.DataFrame(), "strict")


# ---------------------------------------------------------------- tap fall speed

TAP = TapFallSpeedConfig(fps=30.0, cutoff_hz=12.0, filter_order=2, max_velocity_mm_s=2000.0, max_acceleration_mm_s2=50000.0)


def test_fall_of_known_fall():
    t = np.arange(8) / 30.0
    y = np.array([1, 5, 10, 6, 2, 0.5, 3, 8.0])
    A, Tm, a, b = V.fall_of(y, t)
    assert (a, b) == (2, 5) and A == pytest.approx(9.5) and Tm == pytest.approx(3 / 30.0)


def test_fall_of_none_when_lowest_is_first_frame():
    t = np.arange(4) / 30.0
    assert V.fall_of(np.array([0.0, 1, 2, 3]), t) is None
    assert V.fall_of(np.array([3.0, 2, 1, 0]), t) == pytest.approx((3.0, 0.1, 0, 3))


def test_fall_of_raises_on_nan():
    with pytest.raises(ValueError):
        V.fall_of(np.array([1.0, np.nan]), np.array([0.0, 1.0]))


def test_clean_positions_fills_nan_and_replaces_spikes():
    n = 60
    base = np.column_stack([np.linspace(0, 30, n), np.zeros(n), np.zeros(n)])
    raw = base.copy()
    raw[10, 0] = np.nan
    raw[30, 1] = 500.0                      # spike: velocity and acceleration beyond the hard limits
    out = V.clean_positions(raw, TAP, butter(2, 12.0 / 15.0))
    assert np.isfinite(out).all()
    assert np.abs(out[:, 1]).max() < 1.0 and np.abs(out[:, 0] - base[:, 0])[5:-5].max() < 0.5


def test_clean_positions_raises_on_all_nan_axis():
    raw = np.full((20, 3), np.nan)
    with pytest.raises(ValueError, match="all NaN"):
        V.clean_positions(raw, TAP, butter(2, 12.0 / 15.0))


def test_triangle_wave_fall_speed_without_filter_is_exact():
    """A triangle between 30 and 0 mm with a crest every 6/sp s falls at 10 * sp mm/s; crest to crest through fall_of."""
    fps = 30.0
    for sp in (3, 9):
        period = 6.0 / sp
        t = np.arange(0, 30, 1 / fps)
        w = (t / period) % 1.0
        y = np.where(w < .5, 30 * (1 - 2 * w), 30 * (2 * w - 1))
        crest = np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:])) + 1
        vals = [V.fall_of(y[a:b + 1], t[a:b + 1]) for a, b in zip(crest[1:-2], crest[2:-1])]
        speeds = [r[0] / r[1] for r in vals if r is not None]
        assert np.median(speeds) == pytest.approx(10 * sp, rel=0.15)


# ---------------------------------------------------------------- stroke contact speed

STROKE = StrokeContactSpeedConfig(linkage_mm=4.0, min_group_points=3, min_genuine_contact_frames=2)


def cell(points) -> str:
    return "[" + " ".join(f"[{x} {y} {z}]" for x, y, z in points) + "]"


def line(x0, n=6, step=1.0):
    return [(x0 + i * step, 0.0, 0.0) for i in range(n)]


def test_groups_of_links_by_linkage_and_absorbs_specks():
    far = line(100.0)
    p = np.array(line(0.0) + far + [(50.0, 0.0, 0.0)])     # two chains and one isolated point
    lab = V._groups_of(p, STROKE)
    assert len(set(lab[:6])) == 1 and len(set(lab[6:12])) == 1 and lab[0] != lab[6]
    assert lab[12] in (lab[0], lab[6])                      # the speck joins its nearest solid group (the one at 0..5 is 45 mm away, 100.. is 50 mm away)
    assert lab[12] == lab[0]


def test_events_simple_step_and_displacement():
    a = V._Frame(cell(line(0.0)), STROKE)
    c = V._Frame(cell(line(0.0)), STROKE)
    ev = V._events(a, c)
    assert len(ev) == 1 and len(ev[0][0]) == 1 and len(ev[0][1]) == 1


def test_events_vanish_and_appear_when_no_shared_vertex():
    a = V._Frame(cell(line(0.0)), STROKE)
    c = V._Frame(cell(line(50.0)), STROKE)
    ev = V._events(a, c)
    assert sorted((len(p), len(q)) for p, q in ev) == [(0, 1), (1, 0)]


def test_parse_points_rejects_non_string_and_bad_length():
    with pytest.raises(ValueError):
        V.parse_points(float("nan"))
    with pytest.raises(ValueError):
        V.parse_points("[1 2 3 4]")
