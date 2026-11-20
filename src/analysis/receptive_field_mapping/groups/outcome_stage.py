"""Stage glue of the group outcomes: one outcome row and one outline-info row per group of the groups table.

Per unit only that unit's own small-contact foot outline, group maps, single-touch tables and single-touch maps are read. Units are processed by a worker
pool; the result does not depend on the worker count. Writing the tables to the DAG output folder is the stage's job.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import outcomes as OC
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups.map_stage import GroupRecord
from analysis.receptive_field_mapping.groups.outcome_config import GroupOutcomesConfig

START_SMALL_FOOT = "small_foot"
START_UNRESTRICTED = "unrestricted_start_by_config"
MEAN_COLUMN = {"core": "fix__mean_core_iff_hz__basic__own", "ring_mid": "fix__mean_ring_mid_iff_hz__basic__own", "ring_foot": "fix__mean_ring_foot_iff_hz__basic__own"}
RAW_COLUMN = "own__max_iff_raw_hz"
GROUP_COLUMNS = ["unit", "neuron", "contact", "group_id", "group_key", "touch_ids", "row_indices", "touches", "mean_velocity_mm_s", "mean_depth_mm", "geomean_area_mm2"]
OUTCOME_COLUMNS = [RAW_COLUMN, "n_finite__" + RAW_COLUMN] + [c for k in OC.ZONES for c in (MEAN_COLUMN[k], "n_finite__" + MEAN_COLUMN[k])]


def check_start_rule(cfg: GroupOutcomesConfig, unit: str, small_status: str) -> str:
    """Start rule of a unit, checked in both directions against the declared legacy list."""
    declared = unit in cfg.unrestricted_start_units
    has_outline = small_status == SL.STATUS_OK
    if declared and has_outline:
        raise ValueError(f"{unit} is declared in unrestricted_start_units but has a small-contact outline")
    if not declared and not has_outline:
        raise ValueError(f"{unit} has no small-contact outline (status {small_status}) and is not declared in unrestricted_start_units")
    return START_UNRESTRICTED if declared else START_SMALL_FOOT


class SingleTouchMaps:
    """Frozen per-single-touch basic maps of one unit. Keeps every opened npz of the unit (at most one per source)."""

    def __init__(self, cfg: GroupOutcomesConfig):
        self.cfg = cfg
        self._open_files: dict = {}

    def _file(self, neuron: str, contact: str, source: str | None):
        key = (neuron, contact, source)
        if key in self._open_files:
            return self._open_files[key]
        m = self.cfg.maps
        if neuron == self.cfg.global_rf.search.inputs.reprocessed_neuron:
            path, prefix = m.reprocessed_file.format(neuron=neuron, contact=contact), m.reprocessed_array_prefix
            z = np.load(path)
            if len(z["bad"]) != 0:
                raise ValueError(f"{path}: single touches without a map")
            have = {int(k[len(prefix):]) for k in z.files if k.startswith(prefix)}
        else:
            if source not in m.file_by_source:
                raise ValueError(f"unknown single-touch map source {source!r}")
            path, prefix = str(m.sandbox_cache_dir / m.file_by_source[source].format(neuron=neuron, contact=contact)), m.array_prefix
            z = np.load(path)
            have = {int(x) for x in z["touches"]}
        self._open_files[key] = (z, have, prefix)
        return self._open_files[key]

    def get(self, neuron: str, contact: str, source: str | None, touch: int) -> np.ndarray:
        z, have, prefix = self._file(neuron, contact, source)
        if int(touch) not in have:
            raise ValueError(f"{neuron} {contact}: no stored map for single touch {touch}")
        return z[f"{prefix}{int(touch)}"].astype(np.float32).astype(float)


def _raw_max(cfg: GroupOutcomesConfig, neuron: str, q: pd.DataFrame, vertex_cache: dict) -> np.ndarray:
    if neuron == cfg.global_rf.search.inputs.reprocessed_neuron:
        if neuron not in vertex_cache:
            Z = np.load(cfg.raw_max.reprocessed_vertex_file.format(neuron=neuron), allow_pickle=True)
            pert = pd.DataFrame(Z["pert"], columns=[str(c) for c in Z["pert_cols"]]).set_index("touch")
            pert.index = pert.index.astype(int)
            if not pert.index.is_unique:
                raise ValueError(f"{neuron}: per-touch table index is not unique")
            vertex_cache[neuron] = pert
        pert = vertex_cache[neuron]
        return np.array([pert.loc[int(t), cfg.raw_max.reprocessed_column] for t in q.touch], float)
    return q[cfg.raw_max.table_column].to_numpy(float)


@dataclass(frozen=True)
class UnitInput:
    """What one unit job needs besides the config: its group rows, group maps and the foot of its small-contact outline."""
    unit: str
    groups: pd.DataFrame            # rows of groups.csv of this unit (columns of the sandbox table)
    maps: Sequence[GroupRecord]     # same order as groups
    foot: np.ndarray | None         # small-contact foot mask, None for a declared unrestricted-start unit
    u_mm: np.ndarray
    v_mm: np.ndarray
    start_rule: str


def unit_job(args: tuple[GroupOutcomesConfig, UnitInput]) -> tuple[list[dict], list[dict]]:
    cfg, ui = args
    neuron, contact = ui.unit.split()
    search = cfg.global_rf.search
    full = FI.load_reprocessed(search) if neuron == search.inputs.reprocessed_neuron else FI.load_old_valid(search)
    full = full.set_index("row", drop=False)
    session = GM.load_session(cfg.global_rf.maps.results_dir_of(neuron), neuron, contact)
    u_mm, v_mm = SL.grid_axes_mm(session)
    if not (np.allclose(u_mm, ui.u_mm) and np.allclose(v_mm, ui.v_mm)):
        raise ValueError(f"{ui.unit}: outline grid axes differ from the group-map grid")
    cell = (float(session["cell_mm"][0]), float(session["cell_mm"][1]))
    store, vcache = SingleTouchMaps(cfg), {}
    rows, infos = [], []
    for r, rec in zip(ui.groups.itertuples(), ui.maps):
        where = f"{ui.unit} group {r.group_id}"
        if rec.unit != ui.unit or rec.group_id != int(r.group_id):
            raise ValueError(f"{where}: group map belongs to {rec.unit} group {rec.group_id}")
        ri = np.array(str(r.row_indices).split(), dtype=np.int64)
        q = full.loc[ri]
        if not (q.touch_id.to_numpy() == np.array(str(r.touch_ids).split())).all():
            raise ValueError(f"{where}: single-touch ids differ from the table rows")
        maps = [store.get(neuron, contact, getattr(t, "source", None), int(t.touch)) for t in q.itertuples()]
        out = OC.compute_outcome(rec.z, cell, cfg.global_rf.maps.area_curve, ui.foot, u_mm, v_mm, maps, _raw_max(cfg, neuron, q, vcache), where)
        row = {c: getattr(r, c) for c in GROUP_COLUMNS if c != "group_key"}
        row["group_key"] = rec.key
        row.update(map_status=rec.map_status, footseed_status=out.status, start_rule=ui.start_rule,
                   area_core_mm2=out.area_mm2["core"], area_mid_mm2=out.area_mm2["mid"], area_foot_mm2=out.area_mm2["foot"])
        row[RAW_COLUMN], row["n_finite__" + RAW_COLUMN] = out.max_raw_iff, len(q)
        for k in OC.ZONES:
            row[MEAN_COLUMN[k]], row["n_finite__" + MEAN_COLUMN[k]] = out.zone_mean[k], out.zone_n_finite[k]
        rows.append(row)
        infos.append(dict(unit=ui.unit, group_id=int(r.group_id), group_key=rec.key, status=out.status, reason=out.reason, outline_changed=out.outline_changed,
                          seed_moved=out.seed_moved, move_mm=out.move_mm, area_core_new=out.area_mm2["core"], area_mid_new=out.area_mm2["mid"],
                          area_foot_new=out.area_mm2["foot"]))
    return rows, infos


def build_group_outcomes(cfg: GroupOutcomesConfig, groups: pd.DataFrame, records: Mapping[tuple[str, int], GroupRecord],
                         unit_rfs: Mapping[str, SL.UnitRf], workers: int, initializer: Callable[[], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(outcomes, outline info) of every row of 'groups' (columns of groups.csv), in the order of the table.
    records: group maps by (unit, group_id). unit_rfs: global small / large outlines by unit label."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if groups.duplicated(["unit", "group_id"]).any():
        raise ValueError("duplicate (unit, group_id) rows in the groups table")
    jobs, order = [], []
    for unit, g in groups.groupby("unit", sort=False):
        if unit not in unit_rfs:
            raise ValueError(f"no global receptive field for {unit}")
        ur = unit_rfs[unit]
        rule = check_start_rule(cfg, unit, ur.small.status)
        foot = None if rule == START_UNRESTRICTED else ur.small.masks["foot"]
        missing = [int(i) for i in g.group_id if (unit, int(i)) not in records]
        if missing:
            raise ValueError(f"{unit}: no group map for groups {missing[:5]}")
        jobs.append((cfg, UnitInput(unit, g.reset_index(drop=True), [records[(unit, int(i))] for i in g.group_id], foot, ur.u_mm, ur.v_mm, rule)))
        order.append(g.index.to_numpy())
    jobs_sorted = sorted(range(len(jobs)), key=lambda i: -len(jobs[i][1].groups))
    with ProcessPoolExecutor(workers, initializer=initializer) as ex:
        res = list(ex.map(unit_job, [jobs[i] for i in jobs_sorted], chunksize=1))
    by_unit = {jobs[i][1].unit: r for i, r in zip(jobs_sorted, res)}
    rows = [x for u in groups.unit.unique() for x in by_unit[u][0]]
    infos = [x for u in groups.unit.unique() for x in by_unit[u][1]]
    out = pd.DataFrame(rows)
    inf = pd.DataFrame(infos)
    key = groups[["unit", "group_id"]].reset_index(drop=True)
    out = key.merge(out, on=["unit", "group_id"], how="left", validate="one_to_one")
    inf = key.merge(inf, on=["unit", "group_id"], how="left", validate="one_to_one")
    if len(out) != len(groups) or out.group_key.isna().any():
        raise ValueError("outcome rows do not cover the groups table")
    cols = GROUP_COLUMNS + ["map_status", "footseed_status", "start_rule", "area_core_mm2", "area_mid_mm2", "area_foot_mm2"] + OUTCOME_COLUMNS
    return out[cols], inf


def missing_zone_values(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Groups with a blank zone mean (no single touch of the group pressed the zone, or the outline does not exist), one flag column per zone."""
    flags = {f"missing__mean_{k}": outcomes[MEAN_COLUMN[k]].isna() for k in OC.ZONES}
    f = pd.DataFrame(flags)
    sel = f.any(axis=1)
    cols = ["unit", "group_id", "group_key", "touch_ids", "mean_velocity_mm_s", "mean_depth_mm", "geomean_area_mm2"]
    return pd.concat([outcomes.loc[sel, cols], f[sel]], axis=1).reset_index(drop=True)


def outcome_status_counts(infos: pd.DataFrame) -> dict[str, int]:
    """Counted statuses of the outline growth over all groups (nothing dropped silently)."""
    return {str(k): int(v) for k, v in infos.status.value_counts().items()}
