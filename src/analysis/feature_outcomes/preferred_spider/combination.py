"""Preferred and not preferred combination of velocity, depth and area per neuron x contact type (no drawing).

For every neuron x contact type the groups of 5 single touches of the final run are ranked by the outcome (mean peak IFF, the instantaneous firing frequency).
PREFERRED = the group features (mean velocity, mean depth, geometric-mean contact area) averaged over the top share of the groups (default 10 %, at least
``min_groups``); NOT PREFERRED = the same over the bottom share. Area is averaged as a geometric mean. Each unit is analysed alone (no pooling).
Every unexpected input raises.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.feature_outcomes.preferred_spider.config import SpiderConfig

CONTACTS = ("stroke", "tap")
FEATS = ("mean_velocity_mm_s", "mean_depth_mm", "geomean_area_mm2")
FSHORT = {"mean_velocity_mm_s": "velocity", "mean_depth_mm": "depth", "geomean_area_mm2": "area"}
KEYS = ("preferred", "not_preferred")


def geometric_mean(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0 or (x <= 0).any() or not np.isfinite(x).all():
        raise ValueError("geometric mean needs positive finite values")
    return float(np.exp(np.mean(np.log(x))))


def combine(sub: pd.DataFrame) -> dict:
    """Mean velocity, mean depth and geometric-mean area of a set of groups."""
    return {"mean_velocity_mm_s": float(sub.mean_velocity_mm_s.mean()), "mean_depth_mm": float(sub.mean_depth_mm.mean()),
            "geomean_area_mm2": geometric_mean(sub.geomean_area_mm2.to_numpy(float))}


def select_sets(y: np.ndarray, share: float, min_groups: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Positions of the top and the bottom share of the outcomes y: k = max(min_groups, ceil(share * n)). Ties keep their input order (stable sort)."""
    y = np.asarray(y, float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("outcomes must be a finite 1-D array")
    k = max(min_groups, int(np.ceil(round(share * len(y), 9))))  # rounding keeps 0.1 * 70 = 7.000000000000001 at 7
    if 2 * k > len(y):
        raise ValueError(f"{len(y)} groups are too few for two sets of {k}")
    order = np.argsort(y, kind="mergesort")
    return order[-k:], order[:k], k


def load_group_tables(cfg: SpiderConfig) -> pd.DataFrame:
    """group_outcomes.csv joined to groups.csv (1:1), checked against the expected groups per unit of the feature-outcomes config."""
    for p in (cfg.group_outcomes_csv, cfg.groups_csv):
        if not p.is_file():
            raise FileNotFoundError(p)
    suffix = cfg.feature_outcomes.scope.output_suffix
    if not cfg.group_outcomes_csv.parent.name.endswith(suffix) or not cfg.groups_csv.parent.name.endswith(suffix):
        raise ValueError(f"input folders do not carry the run suffix {suffix!r} of {cfg.feature_outcomes.path.name}")
    d = pd.read_csv(cfg.group_outcomes_csv)
    g = pd.read_csv(cfg.groups_csv)
    if d.duplicated(["unit", "group_id"]).any():
        raise ValueError("duplicate unit + group_id in group_outcomes.csv")
    m = d.merge(g[["unit", "group_id", *FEATS]], on=["unit", "group_id"], suffixes=("", "_g"), validate="1:1")
    if len(m) != len(d) or len(g) != len(d):
        raise ValueError("groups.csv and group_outcomes.csv differ in rows")
    for c in FEATS:
        if not np.allclose(m[c], m[c + "_g"], rtol=0, atol=1e-9):
            raise ValueError(f"{c} differs between the two tables")
        if d[c].isna().any() or (d[c] <= 0).any():
            raise ValueError(f"{c}: blank or non-positive value")
    if cfg.outcome_column not in d.columns:
        raise ValueError(f"outcome column {cfg.outcome_column!r} is not in group_outcomes.csv")
    counts = {str(k): int(v) for k, v in d.groupby("unit").size().items()}
    expected = {str(k): int(v) for k, v in cfg.feature_outcomes.expected.groups_per_unit.items()}
    if counts != expected:
        raise ValueError(f"groups per unit differ from the feature-outcomes config: {counts} vs {expected}")
    return d


def build_table(d: pd.DataFrame, cfg: SpiderConfig) -> pd.DataFrame:
    """One row per neuron x contact type: the preferred and not preferred means of the three features, the mean outcome of both sets and each feature's range
    over all groups of the unit."""
    label_of = {v: k for k, v in cfg.neuron_labels.items()}
    types = {str(k): str(v) for k, v in cfg.feature_outcomes.neuron_types.items()}
    rows = []
    for unit, u in d.groupby("unit", sort=True):
        neuron, contact = unit.split()
        if contact not in CONTACTS:
            raise ValueError(f"{unit}: unknown contact type")
        u = u.reset_index(drop=True)
        ok = u[cfg.outcome_column].notna().to_numpy()
        if ok.sum() < cfg.min_finite_groups:
            raise ValueError(f"{unit}: only {int(ok.sum())} groups with a {cfg.outcome_column} value")
        idx = np.flatnonzero(ok)
        y = u.loc[idx, cfg.outcome_column].to_numpy(float)
        top, bot, k = select_sets(y, cfg.share, cfg.min_groups)
        row = dict(unit=unit, label=label_of[neuron], neuron_type=types[neuron], contact=contact, n_groups=len(u), n_finite=int(ok.sum()), k=k,
                   iff_preferred=float(y[top].mean()), iff_not_preferred=float(y[bot].mean()))
        means = {"preferred": combine(u.loc[idx[top]]), "not_preferred": combine(u.loc[idx[bot]])}
        for f in FEATS:
            s = FSHORT[f]
            v = u[f].to_numpy(float)
            row[f"{s}_all_lo"], row[f"{s}_all_hi"] = float(v.min()), float(v.max())
            for key in KEYS:
                row[f"{s}_{key}"] = means[key][f]
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t) != 2 * len(cfg.neuron_labels):
        raise ValueError(f"{len(t)} neuron x contact type rows, expected {2 * len(cfg.neuron_labels)}")
    return t
