"""Stage glue of the group search: every unit is searched alone with the fixed step budget, the result is the groups table (groups.csv)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import pandas as pd

from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups import search as K
from analysis.receptive_field_mapping.groups.config import GroupsSearchConfig

SOURCE_LABEL = {"old": "old 7145-row table (touch_table_depth_along_normal_7145.csv)",
                "new": "new ST18-01 table (touch_table_valid_ST18-01.csv)"}


def search_one_unit(args: tuple[GroupsSearchConfig, str]) -> tuple[str, list[list[int]], dict]:
    """Search one unit alone (worker entry point). Returns (unit, groups as positions in the unit's table, info)."""
    cfg, unit = args
    tabs = FI.unit_tables(cfg)
    if unit not in tabs:
        raise ValueError(f"unknown unit {unit!r}")
    _, d = tabs[unit]
    neuron, contact = unit.split()
    P = FI.features(d, contact)
    groups, info = K.search_unit(P, cfg.spread_limits, neuron, contact, cfg.search_steps)
    return unit, groups, info


def groups_frame(cfg: GroupsSearchConfig, unit: str, groups: list[list[int]]) -> pd.DataFrame:
    """One row per group, the columns of the 2026-11-19 groups.csv."""
    src, d = FI.unit_tables(cfg)[unit]
    neuron, contact = unit.split()
    P = FI.features(d, contact)
    K.validate(groups, P, cfg.spread_limits)
    vel = d.tap_fall_speed if contact == "tap" else d.stroke_contact_speed
    rows = []
    for k, gr in enumerate(groups):
        q = d.iloc[gr]
        rng = P[gr].max(0) - P[gr].min(0)
        rows.append(dict(unit=unit, neuron=neuron, contact=contact, group_id=k,
                         row_indices=" ".join(str(int(d.row.to_numpy()[i])) for i in gr), touch_ids=" ".join(q.touch_id),
                         touches=" ".join(map(str, q.touch.astype(int))), range_velocity=rng[0], range_depth=rng[1], range_logarea=rng[2],
                         mean_velocity_mm_s=float(vel.iloc[gr].mean()), mean_depth_mm=float(P[gr, 1].mean()),
                         geomean_area_mm2=float(10 ** P[gr, 2].mean()), row_table=SOURCE_LABEL[src]))
    return pd.DataFrame(rows)


def search_units(cfg: GroupsSearchConfig, units: list[str], workers: int,
                 initializer: Callable[[], None] | None = None) -> pd.DataFrame:
    """Groups table of the given units. Largest units first; the result does not depend on the worker count or on the order."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    tabs = FI.unit_tables(cfg)
    unknown = [u for u in units if u not in tabs]
    if unknown:
        raise ValueError(f"unknown units {unknown}")
    order = sorted(units, key=lambda u: -len(tabs[u][1]))
    with ProcessPoolExecutor(workers, initializer=initializer) as ex:
        res = {u: g for u, g, _ in ex.map(search_one_unit, [(cfg, u) for u in order], chunksize=1)}
    parts = [groups_frame(cfg, u, res[u]) for u in sorted(units)]
    out = pd.concat(parts, ignore_index=True)
    allt = [t for s in out.touch_ids for t in s.split()]
    if not (len(allt) == len(set(allt)) == 5 * len(out)):
        raise ValueError("single touches are not distinct across groups")
    return out
