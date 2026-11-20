"""Frozen input tables of the 2026-11-19 run (Phase 1 only): the 22 neuron x contact type units and their single-touch feature matrices.

20 neurons come from the old 7145-row table, ST18-01 (both contact types) from the table of the reprocessed scan. 'row' is the position in the source file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.receptive_field_mapping.groups.config import GroupsSearchConfig


def load_old_valid(cfg: GroupsSearchConfig) -> pd.DataFrame:
    """Valid rows of the old table (velocity > 0, depth and area present), with 'row' = position in the csv file."""
    path = cfg.inputs.frozen_table_old
    if not path.is_file():
        raise FileNotFoundError(path)
    d = pd.read_csv(path)
    d["row"] = np.arange(len(d))
    d["vel"] = np.where(d.contact_type == "tap", d.tap_fall_speed, d.stroke_contact_speed)
    d = d[(d.vel > 0) & d.touch_depth_along_normal.notna() & d.touch_area.notna()].copy()
    if len(d) != cfg.inputs.expected_valid_old_table:
        raise ValueError(f"old table: {len(d)} valid single touches, expected {cfg.inputs.expected_valid_old_table}")
    return d


def load_reprocessed(cfg: GroupsSearchConfig) -> pd.DataFrame:
    path = cfg.inputs.frozen_table_st1801
    if not path.is_file():
        raise FileNotFoundError(path)
    t = pd.read_csv(path, float_precision="round_trip")
    neuron = cfg.inputs.reprocessed_neuron
    if not (t.valid.all() and (t.neuron_id == neuron).all()):
        raise ValueError(f"reprocessed table is not all valid single touches of {neuron}")
    if len(t) != sum(cfg.inputs.expected_valid_st1801.values()):
        raise ValueError(f"reprocessed table has {len(t)} rows")
    for g, n in cfg.inputs.expected_valid_st1801.items():
        if int((t.contact_type == g).sum()) != n:
            raise ValueError(f"reprocessed table: {g} count differs from {n}")
    t = t.reset_index(drop=True)
    t["row"] = t.index.to_numpy()
    return t


def unit_tables(cfg: GroupsSearchConfig) -> dict[str, tuple[str, pd.DataFrame]]:
    """{unit label 'ST13-01 tap': (source 'old' or 'new', valid single touches of that unit with 'row')}, sorted by label."""
    old = load_old_valid(cfg)
    new = load_reprocessed(cfg)
    neuron = cfg.inputs.reprocessed_neuron
    out: dict[str, tuple[str, pd.DataFrame]] = {}
    for (sid, g), d in old[old.neuron_id != neuron].groupby(["neuron_id", "contact_type"], sort=True):
        out[f"{sid} {g}"] = ("old", d.copy())
    for g in ("tap", "stroke"):
        out[f"{neuron} {g}"] = ("new", new[new.contact_type == g].copy())
    if len(out) != cfg.inputs.expected_units:
        raise ValueError(f"{len(out)} units, expected {cfg.inputs.expected_units}")
    if sum(len(v[1]) for v in out.values()) != cfg.inputs.expected_valid_total:
        raise ValueError("valid single touches over all units differ from the expected total")
    return dict(sorted(out.items()))


def features(tab: pd.DataFrame, contact: str) -> np.ndarray:
    """(velocity, depth along the normal, log10 area) of one contact type, one row per single touch."""
    if contact not in ("tap", "stroke"):
        raise ValueError(f"unknown contact type {contact!r}")
    vel = tab.tap_fall_speed if contact == "tap" else tab.stroke_contact_speed
    P = np.column_stack([vel.to_numpy(float), tab.touch_depth_along_normal.to_numpy(float), np.log10(tab.touch_area.to_numpy(float))])
    if not np.isfinite(P).all():
        raise ValueError("non-finite feature value in a valid single touch")
    return P
