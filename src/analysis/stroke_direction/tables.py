"""Result tables of the stroke-direction analysis from the per-neuron stroke tables (strokes.build_neuron). Each neuron is analysed on its own; nothing is pooled.

Position along the arm a = (hotspot - average hotspot) . w, mm, positive toward the wrist; the average hotspot is the mean of the neuron's analysed single-stroke hotspots (both directions).
Gap = mean(a | distal) - mean(a | proximal)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst

from .geometry import along_arm, average_hotspot
from .stats import bootstrap_gap_interval, freedman_lane, holm, label_shuffle_p, t_interval


def analysed_strokes(res: dict, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Strokes of one neuron that enter the analysis (valid, contact area below the small limit, direction known, hotspot found) with their along-arm positions, and the count table."""
    S = res["strokes"]
    v = S[S.valid]
    sc = v[v["size"] == "small"]
    cnt = dict(neuron=res["neuron"], strokes_in_table=len(S), invalid=int((~S.valid).sum()), valid=len(v), valid_large_left_out=int((v["size"] != "small").sum()), scope_strokes=len(sc))
    for k in ("x_no_motion", "x_too_short", "x_ambiguous"):
        cnt[k] = int((sc.direction == k).sum())
    d = sc[sc.direction.isin(["proximal", "distal"])]
    cnt["no_hotspot"] = int((~np.isfinite(d.hot_u)).sum())
    d = d[np.isfinite(d.hot_u)].copy()
    cnt["proximal"], cnt["distal"] = int((d.direction == "proximal").sum()), int((d.direction == "distal").sum())
    w = res["w_wrist"]
    H = d[["hot_u", "hot_v"]].to_numpy(float)
    Hb = average_hotspot(H)
    St = d[["first_u", "first_v"]].to_numpy(float)
    En = d[["last_u", "last_v"]].to_numpy(float)
    spd = d.speed.to_numpy(float)
    if not (np.isfinite(spd).all() and (spd > 0).all()):
        raise ValueError(f"{res['neuron']}: stroke contact speed missing")
    out = pd.DataFrame(dict(neuron=res["neuron"], touch_id=d.touch_id.to_numpy(), direction=d.direction.to_numpy(), speed=spd, area=d.touch_area.to_numpy(),
                            start_along=along_arm(St, Hb, w), end_along=along_arm(En, Hb, w), hot_along=along_arm(H, Hb, w)))
    if abs(out.hot_along.mean()) > 1e-9:
        raise ValueError(f"{res['neuron']}: the mean hotspot shift is not zero")
    return out, cnt


def groups_table(strokes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per neuron and direction (and both together): n, mean hotspot position along the arm and its t interval."""
    conf = cfg["statistics"]["confidence"]
    rows = []
    for n, q in strokes.groupby("neuron", sort=False):
        a = q.hot_along.to_numpy(float)
        for g, sel in (("proximal", (q.direction == "proximal").to_numpy()), ("distal", (q.direction == "distal").to_numpy()), ("both", np.ones(len(q), bool))):
            lo, hi = t_interval(a[sel], conf)
            rows.append(dict(neuron=n, group=g, n=int(sel.sum()), shift_mean=float(a[sel].mean()), shift_lo=lo, shift_hi=hi))
    return pd.DataFrame(rows)


def direction_difference_table(strokes: pd.DataFrame, cfg: dict, neuron_order) -> pd.DataFrame:
    """Per neuron: gap distal minus proximal with bootstrap interval, label-shuffle p, Welch p, location-controlled test, effect size; Holm over the neurons tested.
    A neuron with fewer than min_strokes_per_direction strokes in a direction is not tested (NaN, tested = False) and stays out of the Holm family."""
    st, sel = cfg["statistics"], cfg["selection"]
    rng_boot = np.random.default_rng(st["seed"] + st["bootstrap"]["seed_offset"])     # bootstrap, then Freedman-Lane, neuron after neuron
    rng_lab = np.random.default_rng(st["seed"] + st["label_shuffle"]["seed_offset"])
    rows = []
    for n in neuron_order:
        q = strokes[strokes.neuron == n]
        a = q.hot_along.to_numpy(float)
        isd = (q.direction == "distal").to_numpy()
        mid = ((q.start_along + q.end_along) / 2).to_numpy(float)
        ad, ap = a[isd], a[~isd]
        r = dict(neuron=n, n_distal=int(isd.sum()), n_proximal=int((~isd).sum()), diff_mm=float(ad.mean() - ap.mean()) if len(ad) and len(ap) else np.nan,
                 ci_lo=np.nan, ci_hi=np.nan, p_perm=np.nan, p_welch=np.nan, t_welch=np.nan, hot_sd=float(a.std(ddof=1)), effect_sd=np.nan,
                 mid_diff_mm=np.nan, mid_sd=float(mid.std(ddof=1)), loc_diff_mm=np.nan, loc_t=np.nan, p_loc=np.nan,
                 tested=bool(len(ad) >= sel["min_strokes_per_direction"] and len(ap) >= sel["min_strokes_per_direction"]))
        if r["tested"]:
            r["ci_lo"], r["ci_hi"] = bootstrap_gap_interval(ad, ap, rng_boot, st["bootstrap"]["draws"], st["bootstrap"]["chunk"], st["confidence"])
            w = sst.ttest_ind(ad, ap, equal_var=False)
            r["p_welch"], r["t_welch"] = float(w.pvalue), float(w.statistic)
            r["loc_diff_mm"], r["loc_t"], r["p_loc"] = freedman_lane(a, isd.astype(float), mid, rng_boot, st["location_control"]["draws"], st["location_control"]["chunk"])
            r["p_perm"] = label_shuffle_p(a, isd, rng_lab, st["label_shuffle"]["draws"], st["label_shuffle"]["chunk"])
            r["effect_sd"] = r["diff_mm"] / r["hot_sd"]
            r["mid_diff_mm"] = float(mid[isd].mean() - mid[~isd].mean())
        rows.append(r)
    R = pd.DataFrame(rows)
    for p, h in (("p_perm", "p_perm_holm"), ("p_welch", "p_welch_holm"), ("p_loc", "p_loc_holm")):
        R[h] = np.nan
        t = R.tested.to_numpy()
        if t.any():
            R.loc[t, h] = holm(R.loc[t, p])
    return R
