"""Headless precomputation of the viewer caches (no window): one bundle per neuron x contact type, written to the cache folder.

Each worker process limits itself to the configured cores and Idle priority first. The 2-of-5 previews are not part of this: they are computed per group when
the layer is switched on in the window.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Sequence

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import load_viewer_config
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.cpu import limit_process
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import ViewerStore


def _init(config: str, cache_dir: str) -> None:
    limit_process(load_viewer_config(config, cache_dir))


def _build_one(config: str, cache_dir: str, unit: str) -> str:
    store = ViewerStore(load_viewer_config(config, cache_dir))
    t = time.time()
    if store.is_cached(unit):
        return f"{unit}: already cached"
    b = store.get(unit)
    return f"{unit}: built {len(b.groups)} groups in {time.time() - t:.0f} s"


def prebuild(config: Path, cache_dir: Path, units: Sequence[str], workers: int, say: Callable[[str], None] = print) -> list[str]:
    """Build the caches of `units` (or every unit of the run when units == ['all']) with `workers` processes; one line per finished unit."""
    cfg = load_viewer_config(config, cache_dir)
    store = ViewerStore(cfg)
    chosen = list(store.units) if list(units) == ["all"] else list(units)
    unknown = [u for u in chosen if u not in store.units]
    if unknown:
        raise ValueError(f"unknown units {unknown}; the run has {list(store.units)}")
    cfg.compute.check_workers(workers)
    lines: list[str] = []
    if workers == 1:
        limit_process(cfg)
        for u in chosen:
            lines.append(_build_one(str(config), str(cache_dir), u))
            say(lines[-1])
        return lines
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(config), str(cache_dir))) as ex:
        futures = [ex.submit(_build_one, str(config), str(cache_dir), u) for u in chosen]
        for f in as_completed(futures):
            lines.append(f.result())                 # a failed build raises here, with its unit in the traceback
            say(lines[-1])
    return lines
