"""Tests of the pure parts of analysis.stroke_direction (no data needed)."""
import copy

import numpy as np
import pandas as pd
import pytest

from analysis.stroke_direction.config import DEFAULT_CONFIG, Neurons, load_config
from analysis.stroke_direction.figure_layout import significance_label, star_offsets_pt, text_ink_center_pt
from analysis.stroke_direction.fig_summary import render_summary
from analysis.stroke_direction.geometry import along_arm, average_hotspot, classify_direction, hotspot_of_stroke, principal_axis
from analysis.stroke_direction.stats import bootstrap_gap_interval, freedman_lane, holm, label_shuffle_p, t_interval
from analysis.stroke_direction.tables import direction_difference_table, groups_table


def test_config_is_valid_and_ordered():
    cfg = load_config(DEFAULT_CONFIG)
    nr = Neurons.from_config(cfg)
    assert [nr.label[i] for i in nr.ids] == [f"N{k}" for k in range(1, 12)]
    assert nr.color[nr.ids[0]] == cfg["type_colors"]["SAI"]


def test_type_legend_order_follows_the_neurons():
    cfg = load_config(DEFAULT_CONFIG)
    assert Neurons.from_config(cfg).type_order == ("SAI", "SAII", "Field", "HFA", "CT")     # order of first appearance along N1..N11
    cfg2 = copy.deepcopy(cfg)
    for n in cfg2["neurons"]:
        if n["label"] in ("N1", "N2"):
            n["type"] = "CT"
    assert Neurons.from_config(cfg2).type_order == ("CT", "SAII", "Field", "HFA")
    cfg3 = copy.deepcopy(cfg)
    cfg3["neurons"][0]["type"] = "unknown"
    with pytest.raises(ValueError):
        load_config_from(cfg3)


def load_config_from(cfg, tmp=None):
    """validate an in-memory config the way load_config does (uses the same checks through a YAML round trip)"""
    import io
    from ruamel.yaml import YAML
    buf = io.StringIO()
    YAML(typ="rt").dump(cfg, buf)
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "c.yaml"
        p.write_text(buf.getvalue(), encoding="utf8")
        return load_config(p)


def test_config_rejects_missing_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(DEFAULT_CONFIG.read_text(encoding="utf8").replace("min_cos_to_axis", "min_cos_to_axis_x"), encoding="utf8")
    with pytest.raises(ValueError, match="min_cos_to_axis"):
        load_config(p)


def test_direction_rule():
    u_elbow = np.array([1.0, 0.0])                               # elbow is +x, wrist is -x
    vec = np.array([[20.0, 0.0], [-20.0, 0.0], [5.0, 0.0], [20.0, 20.0], [-15.0, 10.0], [20.0, 0.0]])
    valid = np.array([True, True, True, True, True, False])
    d, ln, cos = classify_direction(vec, u_elbow, valid, 10.0, 0.5)
    # 20 mm toward the elbow = proximal; away = distal; 5 mm too short; 45 degrees is within 60; (-15, 10) is 33.7 degrees off the axis -> distal; no fitted motion
    assert list(d) == ["proximal", "distal", "x_too_short", "proximal", "distal", "x_no_motion"]
    d2, _, _ = classify_direction(np.array([[10.0, 18.0], [10.0, 17.0]]), u_elbow, np.array([True, True]), 10.0, 0.5)
    assert list(d2) == ["x_ambiguous", "proximal"]               # 60.9 degrees off the axis (cos 0.486) is ambiguous, 59.5 degrees (cos 0.506) is inside


def test_direction_rule_boundary_values():
    u = np.array([0.0, 1.0])
    d, _, cos = classify_direction(np.array([[0.0, 10.0], [0.0, -10.0], [8.0, 6.0]]), u, np.ones(3, bool), 10.0, 0.5)
    assert list(d) == ["proximal", "distal", "proximal"] and cos[2] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        classify_direction(np.array([[12.0, 0.0]]), np.array([0.0, 1.0]), np.array([True]), 10.0, 0.0)   # zero displacement along the axis cannot be labelled


def test_principal_axis_is_sign_free_and_unit():
    v = np.array([[10.0, 1.0], [-12.0, -1.0], [9.0, 0.0], [-11.0, 0.5]])
    ax, share = principal_axis(v)
    assert abs(np.linalg.norm(ax) - 1) < 1e-12 and abs(ax[0]) > 0.99 and share > 0.99
    with pytest.raises(ValueError):
        principal_axis(np.array([[1.0, 2.0]]))


def test_along_arm_projection_and_zero_mean():
    hot = np.array([[0.0, 0.0], [4.0, 3.0], [-2.0, 5.0]])
    hb = average_hotspot(hot)
    w = np.array([1.0, 0.0])                                      # wrist along +x
    a = along_arm(hot, hb, w)
    assert a == pytest.approx(hot[:, 0] - hot[:, 0].mean()) and abs(a.mean()) < 1e-12
    assert along_arm([[hb[0] + 7.0, hb[1] + 100.0]], hb, w)[0] == pytest.approx(7.0)     # across-arm offset does not count
    with pytest.raises(ValueError):
        average_hotspot(np.array([[np.nan, 0.0]]))


def test_hotspot_tie_rule():
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [10.0, 10.0]])
    pos, nt, mx = hotspot_of_stroke([0, 1, 2, 3], [1.0, 5.0, 5.0, 2.0], uv, 10)
    assert nt == 2 and mx == 5.0 and pos == pytest.approx([3.0, 0.0])
    with pytest.raises(ValueError, match="tie"):
        hotspot_of_stroke([0, 1, 2], [5.0, 5.0, 5.0], uv, 2)


def test_holm_known_values_and_monotone():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm(np.array([0.5])) == pytest.approx([0.5])
    assert (holm(np.array([0.9, 0.8])) <= 1).all()
    with pytest.raises(ValueError):
        holm(np.array([0.1, np.nan]))


def test_label_shuffle_p_floor_and_null():
    rng = np.random.default_rng(1)
    a = np.r_[np.full(20, 10.0), np.full(20, -10.0)] + rng.normal(0, 0.1, 40)
    isd = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    p = label_shuffle_p(a, isd, rng, 2000, 500)
    assert p == pytest.approx(1 / 2001)                           # perfectly separated: the floor 1 / (draws + 1)
    assert label_shuffle_p(np.arange(40.0), np.arange(40) % 2 == 0, rng, 2000, 500) > 0.5     # interleaved, no separation
    assert label_shuffle_p(np.r_[np.zeros(5), np.zeros(5)], np.r_[np.ones(5, bool), np.zeros(5, bool)], rng, 400, 100) == 1.0   # identical groups: every shuffle is as extreme
    with pytest.raises(ValueError):
        label_shuffle_p(np.arange(5.0), np.ones(5, bool), rng, 100, 100)


def test_bootstrap_interval_and_t_interval():
    rng = np.random.default_rng(2)
    ad, ap = rng.normal(3, 1, 50), rng.normal(-2, 1, 60)
    lo, hi = bootstrap_gap_interval(ad, ap, rng, 4000, 1000)
    assert lo < ad.mean() - ap.mean() < hi and 0 < hi - lo < 1.5
    lo2, hi2 = t_interval(ad)
    assert lo2 < ad.mean() < hi2 and np.isnan(t_interval([1.0])[0])


def test_freedman_lane_separates_direction_from_location():
    rng = np.random.default_rng(3)
    n = 120
    mid = rng.normal(0, 10, n)
    d = (mid + rng.normal(0, 5, n) > 0).astype(float)             # direction depends on location
    a_loc_only = 0.5 * mid + rng.normal(0, 1, n)                  # outcome depends on location only
    a_dir = a_loc_only + 6.0 * d                                  # plus a real direction effect
    _, _, p0 = freedman_lane(a_loc_only, d, mid, rng, 2000, 500)
    b1, _, p1 = freedman_lane(a_dir, d, mid, rng, 2000, 500)
    assert p0 > 0.01 and p1 < 0.01 and abs(b1 - 6.0) < 1.5


def _synthetic(cfg, seed=5, n_per=25):
    rng = np.random.default_rng(seed)
    nr = Neurons.from_config(cfg)
    rows = []
    for k, n in enumerate(nr.ids):
        for dirn, shift in (("proximal", -1.0 * (k % 4)), ("distal", 1.0 * (k % 4))):
            a = rng.normal(shift, 6.0, n_per)
            rows.append(pd.DataFrame(dict(neuron=n, direction=dirn, hot_along=a, start_along=rng.normal(0, 20, n_per), end_along=rng.normal(0, 20, n_per))))
    S = pd.concat(rows, ignore_index=True)
    S["hot_along"] -= S.groupby("neuron").hot_along.transform("mean")
    return S, nr


def _small_cfg():
    cfg = copy.deepcopy(load_config(DEFAULT_CONFIG))
    cfg["statistics"]["label_shuffle"].update(draws=2000, chunk=500)
    cfg["statistics"]["bootstrap"].update(draws=1000, chunk=500)
    cfg["statistics"]["location_control"].update(draws=1000, chunk=500)
    return cfg


def test_tables_and_untested_neuron_stays_out_of_holm():
    cfg = _small_cfg()
    S, nr = _synthetic(cfg)
    drop = S[(S.neuron == nr.ids[3]) & (S.direction == "distal")].index[5:]
    S = S.drop(drop).reset_index(drop=True)                       # 5 distal strokes left for one neuron
    g = groups_table(S, cfg)
    d = direction_difference_table(S, cfg, sorted(nr.ids))
    assert len(g) == 33 and not d.set_index("neuron").loc[nr.ids[3], "tested"]
    assert d.p_perm_holm.notna().sum() == 10 and np.isnan(d.set_index("neuron").loc[nr.ids[3], "p_perm_holm"])
    t = d[d.tested]
    assert (t.p_perm_holm >= t.p_perm - 1e-12).all() and (t.p_perm >= 1 / 2001 - 1e-12).all()


def test_significance_label_and_star_geometry():
    assert [significance_label(p) for p in (0.0005, 0.005, 0.03, 0.3, np.nan)] == ["***", "**", "*", "ns", "n<10"]
    assert star_offsets_pt(3, 8.0) == [-8.0, 0.0, 8.0] and star_offsets_pt(1, 8.0) == [0.0] and star_offsets_pt(2, 8.0) == [-4.0, 4.0]
    assert 0 < text_ink_center_pt("ns", 11) < 11 and text_ink_center_pt("n<10", 11) > 0


def test_summary_figure_renders_with_aligned_labels(tmp_path):
    cfg = _small_cfg()
    S, nr = _synthetic(cfg)
    g = groups_table(S, cfg)
    d = direction_difference_table(S, cfg, sorted(nr.ids))
    res = render_summary(g, d, S, nr, cfg, tmp_path / "fig1.png")
    assert (tmp_path / "fig1.png").stat().st_size > 10000
    assert res["label_spread_pt"] <= cfg["figure"]["label_alignment_tolerance_pt"] and len(res["label_ink_centres_pt"]) == 11
    assert abs(res["pair_distance_pt"] - cfg["figure"]["pair_distance_pt"]) < 0.15
    assert len(res["outside"]) == 22


def _frame_hidden(fig):
    for ax in fig.axes:
        if ax.axison:
            assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
            assert not ax.patch.get_edgecolor()[3] or ax.patch.get_linewidth() == 0 or not ax.patch.get_visible() or ax.patch.get_edgecolor()[3] == 0
    assert not fig.patch.get_visible() or fig.patch.get_linewidth() == 0 or fig.patch.get_edgecolor()[3] == 0


def test_top_and_right_spines_are_hidden_in_both_figures(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from analysis.stroke_direction.fig_start_grid import render_start_grid
    plt.rcdefaults()                                              # the default rcParams draw all four spines
    cfg = _small_cfg()
    S, nr = _synthetic(cfg)
    g = groups_table(S, cfg)
    d = direction_difference_table(S, cfg, sorted(nr.ids))
    seen = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: (seen.append(fig), real_close(fig))[1])
    render_summary(g, d, S, nr, cfg, tmp_path / "f1.png")
    S["start_along"] = S.start_along.clip(-60, 60)
    render_start_grid(S, nr, cfg, tmp_path / "f3.png")
    assert len(seen) == 2
    # closed figures keep their axes: check every drawn axes of both figures
    for fig in seen:
        for ax in fig.axes:
            if ax.axison:
                assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()


def test_arrow_extends_beyond_the_ticks():
    cfg = _small_cfg()
    ext = cfg["figure"]["arrow_extension_mm"]
    lim = max(abs(t) for t in cfg["figure"]["arrow_ticks_mm"])
    assert 0 < ext and lim + ext < cfg["figure"]["visible_range_mm"][1]
    S, nr = _synthetic(cfg)
    g = groups_table(S, cfg)
    d = direction_difference_table(S, cfg, sorted(nr.ids))
    import matplotlib.pyplot as plt
    seen = []
    real_close = plt.close
    plt.close = lambda fig=None: (seen.append(fig), real_close(fig))[1]
    try:
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as t:
            render_summary(g, d, S, nr, cfg, pathlib.Path(t) / "f.png")
    finally:
        plt.close = real_close
    ax = seen[0].axes[0]
    assert ax.spines["left"].get_bounds() == pytest.approx((-lim - ext, lim + ext))
    assert list(ax.get_yticks()) == pytest.approx(cfg["figure"]["arrow_ticks_mm"])
