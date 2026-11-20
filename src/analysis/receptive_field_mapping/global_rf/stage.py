"""Stage glue of the global receptive field: one UnitRf per neuron x contact type of the frozen single-touch tables (Phase 1 inputs)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.global_rf.config import GlobalRfConfig
from analysis.receptive_field_mapping.groups import frozen_inputs as FI
from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import single_touch_inputs as SI


def init_worker(memoise: bool) -> None:
    if memoise:
        GM.install_interpolation_memo()


def unit_job(args: tuple[GlobalRfConfig, str]) -> SL.UnitRf:
    """Worker entry point: args = (config, unit label 'ST13-01 tap'). Loads the unit's tables and single-touch data and builds both outlines."""
    cfg, unit = args
    neuron, contact = unit.split()
    _, tab = FI.unit_tables(cfg.search)[unit]
    session = SI.load_session(cfg.maps.inputs, neuron, contact)
    touch = SI.load_touch_data(cfg.maps.inputs, neuron)
    return SL.build_unit_rf(cfg, unit, session, touch, tab["touch"].to_numpy(), tab["touch_area"].to_numpy(float))


def build_unit_rfs(cfg: GlobalRfConfig, units: list[str], workers: int, initializer: Callable[[bool], None] | None = None) -> list[SL.UnitRf]:
    """UnitRf of every listed unit, in the order given. The result does not depend on the worker count."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    known = FI.unit_tables(cfg.search)
    unknown = sorted(set(units) - set(known))
    if unknown:
        raise ValueError(f"unknown units {unknown}")
    init = initializer if initializer is not None else init_worker
    with ProcessPoolExecutor(workers, initializer=init, initargs=(cfg.maps.memoise_interpolation,)) as ex:
        return list(ex.map(unit_job, [(cfg, u) for u in units], chunksize=1))
