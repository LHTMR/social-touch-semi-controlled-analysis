"""Stroke table of one neuron from the final data: direction, hotspot, first and last contact point of every stroke of the touch table, in mm on the aligned SLIM-UV map.

Arm axis = principal axis of the displacement vectors of the neuron's valid small-contact strokes; the elbow end is the one that agrees with the old (2026-11-19, researcher-drawn
elbow end) proximal/distal labels of the same strokes (raises below the configured agreement). Direction from the line-fitted start-to-end displacement of the stroke
(repo compute_stroke_uv_motion): at least min_stroke_length_mm, within acos(min_cos_to_axis) of the axis."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analysis.receptive_field_mapping.groups.single_touch_inputs import SingleTouchInputs, load_session, load_touch_data
from analysis.receptive_field_mapping.metrics.rf_stroke_axis import compute_stroke_uv_motion
from analysis.receptive_field_mapping.surface.forearm_slim_uv import barycentric_uv_lookup

from .config import REPO_ROOT
from .geometry import classify_direction, hotspot_of_stroke, orient_axis, principal_axis

KEY = ["block_order_id", "trial_id", "single_touch_id"]
PREP_COLS = KEY + ["type_metadata", "gesture_type", "contact_location_x", "contact_location_y", "contact_location_z"]


def store_inputs(cfg: dict, data_root: Path) -> SingleTouchInputs:
    i = cfg["inputs"]
    return SingleTouchInputs(Path(data_root), i["single_touch_store_dir"], i["population_cache_dir"], i["population_cache_suffix"], i["geometry_dir"], i["geometry_method"],
                             float(i["max_slim_to_raw_distance_mm"]))


def orient_by_old_labels(neuron: str, S: pd.DataFrame, u_axis, cfg: dict):
    """Sign of the motion axis such that it points to the elbow: the strokes with an old direction label that move toward the positive end must be the old 'proximal' ones.
    Returns (sign, agreement, number of strokes compared)."""
    sel = cfg["selection"]
    old = pd.read_csv(REPO_ROOT / cfg["inputs"]["old_direction_labels"], usecols=["neuron_id", *KEY, "direction"])
    old = old[(old.neuron_id == neuron) & old.direction.isin(["proximal", "distal"])]
    q = S[S.valid_motion].merge(old[KEY + ["direction"]].rename(columns={"direction": "old_direction"}), on=KEY, how="inner", validate="one_to_one")
    q = q[np.hypot(q.fit_vu, q.fit_vv) >= sel["min_stroke_length_mm"]]
    if len(q) < sel["min_old_label_strokes"]:
        raise ValueError(f"{neuron}: only {len(q)} strokes carry an old direction label")
    along = q[["fit_vu", "fit_vv"]].to_numpy(float) @ u_axis
    agree_plus = float(np.mean((along > 0) == (q.old_direction == "proximal")))
    agree = max(agree_plus, 1 - agree_plus)
    if agree < sel["min_old_label_agreement"]:
        raise ValueError(f"{neuron}: the old direction labels agree with the new axis only {agree:.2f}")
    return orient_axis(u_axis, agree_plus), agree, len(q)


def build_neuron(neuron: str, session: str, cfg: dict, data_root: Path) -> dict:
    """Stroke table plus axis information for one neuron (see the module doc). Raises on any inconsistency of the inputs."""
    sel = cfg["selection"]
    data_root = Path(data_root)
    inp = store_inputs(cfg, data_root)
    td = load_touch_data(inp, neuron)
    sess = load_session(inp, neuron, "stroke")
    v = sess["vertex"]
    k2mm = float(sess["uv_to_mm"])
    uvmm = v["uv"] * k2mm
    keys = td["touch_keys"].astype(np.int64)
    row_of = {tuple(k): i for i, k in enumerate(keys.tolist())}
    T = pd.read_csv(data_root / cfg["inputs"]["touch_table"])
    S = T[(T.neuron_id == neuron) & (T.contact_type == "stroke")].copy().reset_index(drop=True)
    if len(S) == 0 or S.touch_id.duplicated().any():
        raise ValueError(f"{neuron}: no strokes, or duplicate touch ids, in the touch table")
    rows = [row_of.get((int(a), int(b), int(c))) for a, b, c in S[KEY].to_numpy()]
    if any(r is None for r in rows):
        raise ValueError(f"{neuron}: strokes of the table missing in the single-touch store")
    S["row"] = rows
    if not all(str(td["gtypes"][r]).startswith("stroke") for r in rows):
        raise ValueError(f"{neuron}: a table stroke is not a stroke in the store")
    S["speed"] = S.stroke_contact_speed
    small = float(sel["small_contact_mm2"])
    S["size"] = np.where(S.touch_area < small, "small", np.where(S.touch_area >= small, "large", "nan"))
    if not (S.loc[S.valid, "size"] != "nan").all():
        raise ValueError(f"{neuron}: valid stroke without contact area")
    prep = pd.read_csv(data_root / cfg["inputs"]["prepared_sessions_dir"] / f"{session}_prepared.csv", usecols=PREP_COLS)
    mapcache = SimpleNamespace(V=v["V"], F=v["faces"], uv=v["uv"])
    mot = compute_stroke_uv_motion(mapcache, prep)
    mk = pd.DataFrame(mot.touch_keys, columns=KEY)
    mk["valid_motion"] = mot.valid_mask
    mk["fit_vu"], mk["fit_vv"] = mot.vectors[:, 0] * k2mm, mot.vectors[:, 1] * k2mm
    mk["fit_su"], mk["fit_sv"] = mot.start_uv[:, 0] * k2mm, mot.start_uv[:, 1] * k2mm
    mk["fit_eu"], mk["fit_ev"] = mot.end_uv[:, 0] * k2mm, mot.end_uv[:, 1] * k2mm
    mk["camera_label"] = mot.current_labels
    if mk.duplicated(KEY).any():
        raise ValueError(f"{neuron}: duplicate stroke keys in motion")
    # first / last contact row (1 kHz) of every stroke
    st = prep[(prep.single_touch_id != 0) & (prep.type_metadata == "stroke")].dropna(subset=["contact_location_x", "contact_location_y", "contact_location_z"])
    g = st.groupby(KEY, sort=False)
    fl = pd.concat([g.head(1).assign(end="first"), g.tail(1).assign(end="last")])
    uvfl = barycentric_uv_lookup(mapcache, fl[["contact_location_x", "contact_location_y", "contact_location_z"]].to_numpy(float)) * k2mm
    fl["u"], fl["v"] = uvfl[:, 0], uvfl[:, 1]
    f1 = fl[fl.end == "first"][KEY + ["u", "v"]].rename(columns={"u": "first_u", "v": "first_v"})
    f2 = fl[fl.end == "last"][KEY + ["u", "v"]].rename(columns={"u": "last_u", "v": "last_v"})
    for f_ in (f1, f2):
        f_[KEY] = f_[KEY].astype(np.int64)
    mk = mk.merge(f1, on=KEY, how="left", validate="one_to_one").merge(f2, on=KEY, how="left", validate="one_to_one")
    S = S.merge(mk, on=KEY, how="left", validate="one_to_one")
    if not S.valid_motion.notna().all():
        raise ValueError(f"{neuron}: strokes of the table without a stroke key in the prepared file")
    S["valid_motion"] = S.valid_motion.astype(bool)
    if not S.loc[S.valid_motion, ["first_u", "last_u"]].notna().all().all():
        raise ValueError(f"{neuron}: valid-motion stroke without first / last contact row")
    # axis
    ok = S[S.valid & (S["size"] == "small") & S.valid_motion].copy()
    ok = ok[np.hypot(ok.fit_vu, ok.fit_vv) >= sel["min_stroke_length_mm"]]
    if len(ok) < sel["min_axis_strokes"]:
        raise ValueError(f"{neuron}: only {len(ok)} strokes to fit the arm axis")
    u_axis, share = principal_axis(ok[["fit_vu", "fit_vv"]].to_numpy(float))
    sgn, agree, n_agree = orient_by_old_labels(neuron, S, u_axis, cfg)
    u_elbow = u_axis * sgn
    d, ln, cos = classify_direction(S[["fit_vu", "fit_vv"]].to_numpy(float), u_elbow, S.valid_motion.to_numpy(), sel["min_stroke_length_mm"], sel["min_cos_to_axis"])
    S["direction"], S["len_mm"], S["cos_axis"] = d, ln, cos
    # hotspot per valid stroke
    R_, M_ = td["R"].tocsr(), td["M"].tocsr()
    hot = np.full((len(S), 2), np.nan)
    nties = np.zeros(len(S), int)
    hval = np.full(len(S), np.nan)
    for i in np.flatnonzero(S.valid.to_numpy()):
        r = int(S.row[i])
        sl = slice(R_.indptr[r], R_.indptr[r + 1])
        idx, val = R_.indices[sl], R_.data[sl]
        if set(M_.indices[M_.indptr[r]:M_.indptr[r + 1]].tolist()) != set(idx.tolist()):
            raise ValueError(f"{neuron} row {r}: value and support vertex sets differ")
        if len(idx) == 0:
            continue
        hot[i], nties[i], hval[i] = hotspot_of_stroke(idx, val, uvmm, sel["max_hotspot_ties"])
    S["hot_u"], S["hot_v"], S["n_tied"], S["hot_value"] = hot[:, 0], hot[:, 1], nties, hval
    S["neuron_id"] = neuron
    return dict(strokes=S, neuron=neuron, w_wrist=-u_elbow, axis_share=share, axis_n_strokes=len(ok), orient_agreement=agree, orient_n=n_agree, uv_to_mm=k2mm)
