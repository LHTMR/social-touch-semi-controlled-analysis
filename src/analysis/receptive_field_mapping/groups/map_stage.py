"""Stage glue of the group maps: one map and one area-curve outline per group of the groups table (groups.csv), every group alone.

A worker process loads the single-touch matrices and the published session of one neuron x contact type once and reuses them for all of that unit's
groups. The result does not depend on the worker count. Returns plain records; writing them to the DAG output folder is the stage's job.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups.map_config import GroupMapConfig, load_config

_STATE: dict = {}


@dataclass(frozen=True)
class GroupRecord:
    """Map, outline and zone areas of one group. Masks are bit-packed (outline.pack_mask)."""
    unit: str
    group_id: int
    key: str
    n: int
    threshold: int
    z: np.ndarray                      # float32, as the sandbox stored the map
    valid: tuple                       # packed mask
    masks: dict                        # {'core'|'mid'|'foot': packed mask}
    peaks: tuple
    area_mm2: dict                     # {'core'|'mid'|'foot': mm2}
    vertex_count: np.ndarray
    map_status: str                    # 'ok': the map and its area-curve outline exist (any failure raises)


def init_worker(memoise: bool) -> None:
    if memoise:
        GM.install_interpolation_memo()


def _unit_state(cfg: GroupMapConfig, neuron: str, contact: str) -> tuple[dict, dict]:
    key = (neuron, contact)
    if _STATE.get("key") != key:
        _STATE.clear()
        rd = cfg.results_dir_of(neuron)
        _STATE.update(key=key, session=GM.load_session(rd, neuron, contact), touch=GM.load_touch_data(rd, neuron))
    return _STATE["session"], _STATE["touch"]


def compute_group(args: tuple[GroupMapConfig, str, int, str]) -> GroupRecord:
    """Worker entry point: args = (config, unit label 'ST13-01 tap', group_id, single-touch indices as 'a b c d e')."""
    cfg, unit, group_id, touches = args
    neuron, contact = unit.split()
    members = np.array(touches.split(), dtype=np.int64)
    session, touch = _unit_state(cfg, neuron, contact)
    try:
        gm = GM.build_group_map(session, touch, members, cfg.coverage)
        res = OL.area_curve_outline(gm.z, gm.cell_mm, cfg.area_curve)
    except ValueError as e:
        raise ValueError(f"{unit} group {group_id} (single touches {touches}): {e}") from e
    return GroupRecord(unit=unit, group_id=int(group_id), key=GM.group_key(neuron, contact, members), n=gm.n, threshold=gm.threshold,
                       z=gm.z_stored, valid=OL.pack_mask(gm.valid), masks={L: OL.pack_mask(res.masks[L]) for L in OL.LEVELS},
                       peaks=tuple(tuple(int(i) for i in p) for p in res.peaks), area_mm2=OL.zone_areas_mm2(res.masks, gm.cell_mm),
                       vertex_count=gm.vertex_count, map_status="ok")


def build_group_maps(cfg: GroupMapConfig, groups: pd.DataFrame, workers: int,
                     initializer: Callable[[bool], None] | None = None) -> list[GroupRecord]:
    """Records of every row of ``groups`` (columns unit, group_id, touches), in the order of the table. Units are not interleaved inside a worker."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    need = {"unit", "group_id", "touches"}
    if not need <= set(groups.columns):
        raise ValueError(f"groups table lacks columns {sorted(need - set(groups.columns))}")
    jobs = [(cfg, str(r.unit), int(r.group_id), str(r.touches)) for r in groups.itertuples()]
    if len({(j[1], j[2]) for j in jobs}) != len(jobs):
        raise ValueError("duplicate (unit, group_id) rows in the groups table")
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][1], jobs[i][2]))   # same unit adjacent -> one session load per chunk
    chunk = max(1, len(jobs) // (workers * 8))
    init = initializer if initializer is not None else init_worker
    with ProcessPoolExecutor(workers, initializer=init, initargs=(cfg.memoise_interpolation,)) as ex:
        out = list(ex.map(compute_group, [jobs[i] for i in order], chunksize=chunk))
    by = {(r.unit, r.group_id): r for r in out}
    return [by[(j[1], j[2])] for j in jobs]


def load_and_build(config_path: str | Path, groups_csv: str | Path, units: list[str] | None, workers: int) -> list[GroupRecord]:
    cfg = load_config(config_path)
    g = pd.read_csv(groups_csv, dtype=str, keep_default_na=False)
    if units is not None:
        missing = sorted(set(units) - set(g.unit))
        if missing:
            raise ValueError(f"units not in the groups table: {missing}")
        g = g[g.unit.isin(units)]
    return build_group_maps(cfg, g, workers)
