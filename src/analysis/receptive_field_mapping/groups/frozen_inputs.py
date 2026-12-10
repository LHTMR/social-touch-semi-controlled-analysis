"""Input tables of the units: the 22 neuron x contact type units and their single-touch feature matrices.

table_source frozen_2026_11_19 (LEGACY, phase-1 equivalence only): 20 neurons come from the old 7145-row table, ST18-01 (both contact types) from the table of the
reprocessed scan; 'row' is the position in the source file.
table_source repo_built: the valid single touches of touch_table_all.csv, written by the repo's table stage (the 'valid' column decides); 'row' is the position in
that file (valid and invalid single touches). Every unit present must have exactly the valid count of inputs.expected_valid_by_unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.receptive_field_mapping.groups.config import TABLE_SOURCE_FROZEN, TABLE_SOURCE_REPO, GroupsSearchConfig


def _repo_table(cfg: GroupsSearchConfig) -> pd.DataFrame:
    """touch_table_all.csv with 'row' = position in the file and 'vel'; only the rows flagged valid are returned."""
    path = cfg.inputs.repo_table
    if path is None:
        raise ValueError("inputs.table_source is repo_built but no repo_table was set (groups.config.with_repo_table)")
    if not path.is_file():
        raise FileNotFoundError(path)
    d = pd.read_csv(path, float_precision="round_trip")
    d["row"] = np.arange(len(d))
    if d.touch_id.duplicated().any():
        raise ValueError(f"{path}: duplicate touch_id")
    if d.valid.dtype != bool:
        raise ValueError(f"{path}: column 'valid' is not boolean")
    d["vel"] = np.where(d.contact_type == "tap", d.tap_fall_speed, d.stroke_contact_speed)
    d = d[d.valid].copy()
    if not ((d.vel > 0) & (d.touch_depth_along_normal > 0) & (d.touch_area > 0)).all():
        raise ValueError(f"{path}: a single touch flagged valid has a velocity, depth or area that is not above 0")
    return d


def _check_repo_units(cfg: GroupsSearchConfig, valid: pd.DataFrame) -> None:
    expected = cfg.inputs.expected_valid_by_unit
    got = {f"{n} {g}": len(d) for (n, g), d in valid.groupby(["neuron_id", "contact_type"])}
    unknown = sorted(set(got) - set(expected))
    if unknown:
        raise ValueError(f"units in the table but not in inputs.expected_valid_by_unit: {unknown}")
    for unit, n in got.items():
        if n != expected[unit]:
            raise ValueError(f"{unit}: {n} valid single touches in the table, expected {expected[unit]}")


def load_old_valid(cfg: GroupsSearchConfig) -> pd.DataFrame:
    """Valid rows of the neurons scanned once (frozen source: the old table; repo source: every neuron but the reprocessed one), with 'row' = position in the csv file."""
    if cfg.inputs.table_source == TABLE_SOURCE_REPO:
        d = _repo_table(cfg)
        return d[d.neuron_id != cfg.inputs.reprocessed_neuron].copy()
    if cfg.inputs.table_source != TABLE_SOURCE_FROZEN:
        raise ValueError(f"unknown table_source {cfg.inputs.table_source!r}")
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
    if cfg.inputs.table_source == TABLE_SOURCE_REPO:
        d = _repo_table(cfg)
        return d[d.neuron_id == cfg.inputs.reprocessed_neuron].copy()
    if cfg.inputs.table_source != TABLE_SOURCE_FROZEN:
        raise ValueError(f"unknown table_source {cfg.inputs.table_source!r}")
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
        part = new[new.contact_type == g]
        if cfg.inputs.table_source == TABLE_SOURCE_REPO and part.empty:
            continue   # the repo table of a partial run may not hold the reprocessed neuron; the unit checks below name every unit it does hold
        out[f"{neuron} {g}"] = ("new", part.copy())
    if cfg.inputs.table_source == TABLE_SOURCE_REPO:
        _check_repo_units(cfg, pd.concat([old, new], ignore_index=True))
        return dict(sorted(out.items()))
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
