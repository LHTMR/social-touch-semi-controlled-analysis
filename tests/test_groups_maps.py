"""Group maps of 5 single touches: config strictness, legacy coverage rule, map construction on a synthetic mesh, memoisation identity."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from ruamel.yaml import YAML
from scipy import sparse

from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import map_config as MC
from analysis.receptive_field_mapping.groups import outline as OL

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "groups_maps.yaml"


def raw_config():
    return YAML(typ="rt").load(CONFIG_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- config
def test_production_config_parses():
    cfg = MC.load_config(CONFIG_PATH)
    assert cfg.coverage.share_pct == 25 and cfg.coverage.rounding == "ceil"
    assert cfg.coverage.threshold(5) == 2
    assert cfg.area_curve.multi_peak is False and cfg.area_curve.level_method == "pl3"
    assert cfg.results_dir_of("ST18-01") != cfg.results_dir_of("ST13-01")
    with pytest.raises(ValueError, match="no single-touch source"):
        cfg.results_dir_of("ST99-99")


@pytest.mark.parametrize("path,value,msg", [
    (("coverage", "rounding"), "round", "ceil"),
    (("coverage", "legacy_share_pct"), 0, "share_pct"),
    (("coverage", "legacy_share_pct"), 25.0, "integer"),
    (("performance", "memoise_interpolation"), "yes", "true or false"),
    (("area_curve", "n_r"), 5, "n_r"),
])
def test_config_rejects_bad_values(path, value, msg):
    raw = raw_config()
    raw[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=msg):
        MC.parse_config(raw)


def test_config_rejects_missing_and_unknown_keys():
    raw = raw_config()
    del raw["area_curve"]["sigma_mm"]
    with pytest.raises(ValueError, match="sigma_mm"):
        MC.parse_config(raw)
    raw = raw_config()
    raw["coverage"]["minimum_share"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        MC.parse_config(raw)
    raw = raw_config()
    raw["extra"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        MC.parse_config(raw)


def test_config_rejects_neuron_served_twice():
    raw = raw_config()
    raw["single_touch_sources"][1]["neurons"] = ["ST13-01"]
    with pytest.raises(ValueError, match="two sources"):
        MC.parse_config(raw)


def test_multi_peak_outline_is_refused():
    raw = copy.deepcopy(raw_config())
    raw["area_curve"]["multi_peak"] = True
    cfg = MC.parse_config(raw)
    with pytest.raises(ValueError, match="main hill only"):
        OL.area_curve_outline(np.ones((20, 20)), (1.0, 1.0), cfg.area_curve)


# ---------------------------------------------------------------- legacy rule
@pytest.mark.parametrize("n,expected", [(1, 1), (4, 1), (5, 2), (8, 2), (9, 3), (10, 3)])
def test_legacy_threshold_is_ceil_of_a_quarter(n, expected):
    assert GM.LegacyCoverageRule(25, "ceil").threshold(n) == expected


def test_vertex_threshold_blanks_only_pressed_vertices_below_threshold():
    pre = np.array([np.nan, 3.0, 4.0, 5.0])
    cnt = np.array([0, 1, 2, 5])
    out = GM.apply_vertex_threshold(pre, cnt, 2)
    assert np.isnan(out[0]) and out[1] == -1.0 and out[2] == 4.0 and out[3] == 5.0
    assert pre[1] == 3.0  # input untouched


# ---------------------------------------------------------------- synthetic mesh
def synthetic(n_side=14, n_touch=9, seed=3):
    xs, ys = np.meshgrid(np.arange(n_side, dtype=float), np.arange(n_side, dtype=float), indexing="ij")
    V = np.column_stack([xs.ravel(), ys.ravel(), 0.05 * (xs.ravel() - 6) ** 2])
    idx = np.arange(n_side * n_side).reshape(n_side, n_side)
    faces = np.concatenate([np.column_stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel()]),
                            np.column_stack([idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()])])
    uv = V[:, :2].copy()
    gu, gv = np.mgrid[-1:n_side:40j, -1:n_side:40j]
    rng = np.random.default_rng(seed)
    nv = len(V)
    R = np.zeros((n_touch, nv))
    M = np.zeros((n_touch, nv))
    C = np.zeros((n_touch, nv))
    for t in range(n_touch):
        cx, cy = 6 + rng.integers(-2, 3), 6 + rng.integers(-2, 3)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if dx * dx + dy * dy <= 8 + (t % 3):
                    v = (cx + dx) * n_side + (cy + dy)
                    R[t, v] = 10.0 * np.exp(-(dx * dx + dy * dy) / 6.0) * (1 + 0.1 * t)
                    M[t, v] = 1
                    C[t, v] = 1 + (t % 2)
    touch = dict(session_id="ST00-00", gtypes=np.array(["tap"] * n_touch), R=sparse.csr_matrix(R), M=sparse.csr_matrix(M),
                 C=sparse.csr_matrix(C), n_touches=n_touch)
    session = dict(session_id="ST00-00", gesture="tap", grid_u=gu, grid_v=gv, cell_mm=(0.5, 0.5), vertex=dict(uv=uv, faces=faces, V=V))
    return session, touch


def test_group_map_applies_legacy_threshold_and_keeps_largest_island():
    session, touch = synthetic()
    members = np.array([0, 2, 3, 5, 7])
    gm = GM.build_group_map(session, touch, members, GM.LegacyCoverageRule(25, "ceil"))
    assert gm.n == 5 and gm.threshold == 2
    assert gm.z.shape == (40, 40) and gm.valid.any() and np.array_equal(gm.valid, np.isfinite(gm.z))
    assert (gm.z[gm.valid] >= 0).all()
    w = np.zeros(touch["n_touches"])
    w[members] = 1
    assert np.array_equal(gm.vertex_count, np.rint(touch["C"].T @ w).astype(np.int64))
    # a weaker rule (share 1 % -> threshold 1) keeps vertices the 25 % rule blanked: the observed area cannot shrink
    weak = GM.build_group_map(session, touch, members, GM.LegacyCoverageRule(1, "ceil"))
    assert weak.threshold == 1 and weak.valid.sum() >= gm.valid.sum()


def test_member_checks_raise():
    session, touch = synthetic()
    rule = GM.LegacyCoverageRule(25, "ceil")
    with pytest.raises(ValueError, match="exactly 5"):
        GM.build_group_map(session, touch, np.array([0, 1, 2, 3]), rule)
    with pytest.raises(ValueError, match="repeat"):
        GM.build_group_map(session, touch, np.array([0, 1, 2, 3, 3]), rule)
    with pytest.raises(ValueError, match="outside"):
        GM.build_group_map(session, touch, np.array([0, 1, 2, 3, 99]), rule)
    touch["gtypes"][4] = "stroke_proximal"
    with pytest.raises(ValueError, match="not tap"):
        GM.build_group_map(session, touch, np.array([0, 1, 2, 3, 4]), rule)


def test_group_key_depends_on_neuron_contact_and_set_not_order():
    a = GM.group_key("ST13-01", "tap", np.array([5, 1, 3, 2, 4]))
    assert a == GM.group_key("ST13-01", "tap", np.array([1, 2, 3, 4, 5]))
    assert a != GM.group_key("ST13-01", "stroke", np.array([1, 2, 3, 4, 5]))
    assert a != GM.group_key("ST13-01", "tap", np.array([1, 2, 3, 4, 6]))


def test_mask_pack_roundtrip():
    m = np.random.default_rng(0).random((17, 13)) > 0.5
    assert np.array_equal(OL.unpack_mask(OL.pack_mask(m)), m)


def test_zone_areas_use_cell_area():
    masks = {"core": np.zeros((4, 4), bool), "mid": np.zeros((4, 4), bool), "foot": np.zeros((4, 4), bool)}
    masks["core"][1, 1] = True
    masks["mid"][1:3, 1:3] = True
    masks["foot"][:] = True
    a = OL.zone_areas_mm2(masks, (0.5, 2.0))
    assert a == {"core": 1.0, "mid": 4.0, "foot": 16.0}


def test_memoised_interpolation_gives_bit_identical_maps():
    """Runs in a fresh interpreter so the matplotlib patch cannot leak into other tests."""
    import subprocess
    import sys
    code = (
        "import sys, numpy as np\n"
        f"sys.path[:0] = [{str(Path(__file__).parent)!r}, {str(Path(__file__).resolve().parents[1] / 'src')!r}]\n"
        "from test_groups_maps import synthetic\n"
        "from analysis.receptive_field_mapping.groups import group_map as GM\n"
        "s, t = synthetic()\n"
        "rule = GM.LegacyCoverageRule(25, 'ceil')\n"
        "m = [np.array([0, 2, 3, 5, 7]), np.array([1, 2, 4, 6, 8]), np.array([0, 1, 2, 3, 4])]\n"
        "plain = [GM.build_group_map(s, t, x, rule).z for x in m]\n"
        "GM.install_interpolation_memo(); GM.install_interpolation_memo()\n"
        "memo = [GM.build_group_map(s, t, x, rule).z for x in m]\n"
        "again = [GM.build_group_map(s, t, x, rule).z for x in m]\n"
        "assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(plain, memo))\n"
        "assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(plain, again))\n"
        "print('identical')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "identical" in r.stdout, r.stdout + r.stderr
