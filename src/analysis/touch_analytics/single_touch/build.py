"""Orchestration of the single-touch table: per session (one process each) the single touches, tap fall speeds, stroke contact speeds, depth and area; then
the merge, the carried legacy columns, the validity rule, the count checks and the exported tables.

BLAS threads are set to 1 for the worker processes and every worker runs at Idle priority (Windows only, other platforms raise), as the sandbox runs did.
"""
from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analysis.pipeline.compute_limits import HARD_MAX_WORKERS
from analysis.touch_analytics.single_touch import table as T
from analysis.touch_analytics.single_touch import validity as VAL
from analysis.touch_analytics.single_touch import velocity as V
from analysis.touch_analytics.single_touch.config import SingleTouchTableConfig
from analysis.touch_analytics.single_touch.session_io import KEY, SessionFiles, resolve_data_root, session_files, touches_of_session

MAX_WORKERS = HARD_MAX_WORKERS   # the stage checks the configured cap (compute_limits); this is the ceiling of any configuration
BLAS_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def set_idle_priority() -> None:
    if sys.platform != "win32":
        raise OSError("Idle priority is implemented for Windows only")
    import ctypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not k.SetPriorityClass(k.GetCurrentProcess(), 0x40):
        raise OSError("could not set Idle priority")


@dataclass(frozen=True)
class SessionResult:
    neuron: str
    taps: pd.DataFrame
    strokes: pd.DataFrame
    depth_area: pd.DataFrame


def session_job(args: tuple[SingleTouchTableConfig, SessionFiles, pd.DataFrame]) -> SessionResult:
    cfg, files, touches = args
    taps = V.tap_fall_speed(files, touches[touches.contact_type == "tap"], cfg.tap_fall_speed, cfg.normal)
    strokes = V.stroke_contact_speed(files, touches[touches.contact_type == "stroke"], cfg.stroke_contact_speed)
    return SessionResult(files.neuron, taps, strokes, T.depth_area(files, cfg.depth_area_mean_rows))


@dataclass(frozen=True)
class BuildResult:
    table: pd.DataFrame           # every single touch, with the 'valid' flag
    invalid: pd.DataFrame         # the invalid single touches with their reason (validity.LIST_COLUMNS)
    taps: pd.DataFrame
    strokes: pd.DataFrame
    written: dict                 # name -> (path, sha256)


def build_table(cfg: SingleTouchTableConfig, neurons: tuple[str, ...], workers: int, data_root: Path | None = None) -> BuildResult:
    """All single touches of the given neurons (no files written)."""
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    unknown = set(neurons) - set(cfg.neurons)
    if unknown:
        raise ValueError(f"unknown neurons {sorted(unknown)}")
    root = data_root if data_root is not None else resolve_data_root(cfg)
    files = [session_files(cfg, root, n) for n in neurons]
    touches, frozen, unfrozen = T.select_single_touches(cfg, pd.concat([touches_of_session(cfg, f) for f in files], ignore_index=True))   # cheap, before any heavy work
    jobs = [(cfg, f, touches[touches.neuron_id == f.neuron].reset_index(drop=True)) for f in files]
    for v in BLAS_VARIABLES:
        os.environ[v] = "1"   # inherited by the spawned workers before numpy loads its BLAS
    with ProcessPoolExecutor(min(workers, len(jobs)), initializer=set_idle_priority) as ex:
        results = list(ex.map(session_job, jobs, chunksize=1))
    taps = pd.concat([r.taps for r in results], ignore_index=True)
    strokes = pd.concat([r.strokes for r in results], ignore_index=True)
    da = pd.concat([r.depth_area.assign(neuron_id=r.neuron) for r in results], ignore_index=True)
    t = touches.merge(da, on=["neuron_id", *KEY], how="left", validate="one_to_one")
    if t.n_contact_frames.isna().any():
        raise ValueError("single touches without a series row")
    t = t.merge(taps[["touch_id", "tap_fall_speed"]], on="touch_id", how="left", validate="one_to_one")
    t = t.merge(strokes[["touch_id", "stroke_contact_speed"]], on="touch_id", how="left", validate="one_to_one")
    t = t.merge(frozen[["touch_id", *cfg.frozen_touch_list.carried_columns]], on="touch_id", how="left", validate="one_to_one")
    if cfg.validity_rule != "depth_area_velocity_above_zero":
        raise ValueError(f"validity_rule {cfg.validity_rule!r} is not implemented")
    t = t.sort_values(["neuron_id", "contact_type", "touch"], kind="stable").reset_index(drop=True)
    t["valid"] = VAL.valid_single_touch(t)
    invalid = VAL.invalid_single_touches(t)
    # single touches the frozen list of the 2026-11-19 run does not hold (the four taps without any contact row) are in the table only because the rule removes them
    leaked = t[t.touch_id.isin(unfrozen) & t.valid].touch_id.tolist()
    if leaked:
        raise ValueError(f"single touches that are not in the frozen list but pass the validity rule: {leaked}")
    return BuildResult(t, invalid, taps, strokes, {})


def check_counts(cfg: SingleTouchTableConfig, table: pd.DataFrame) -> None:
    """The expected counts of the config; any difference raises so that a human decides."""
    for g, n in cfg.expected.touches.items():
        got = int((table.contact_type == g).sum())
        if got != n:
            raise ValueError(f"{got} {g} single touches, expected {n}")
    got_invalid = VAL.count_by_reason(VAL.invalid_single_touches(table))
    if got_invalid != cfg.expected.invalid_by_reason:
        raise ValueError(f"invalid single touches by contact type and reason {got_invalid}, expected {cfg.expected.invalid_by_reason}")
    for neuron, counts in cfg.expected.valid_by_neuron_and_contact_type.items():
        for g, n in counts.items():
            got = int(((table.neuron_id == neuron) & (table.contact_type == g) & table.valid).sum())
            if got != n:
                raise ValueError(f"{neuron} {g}: {got} valid single touches, expected {n}")
    if int(table.valid.sum()) != cfg.expected.valid_total:
        raise ValueError(f"{int(table.valid.sum())} valid single touches, expected {cfg.expected.valid_total}")


def _write_with_sha(df: pd.DataFrame, path: Path) -> str:
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    df.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    return digest


def check_counts_subset(cfg: SingleTouchTableConfig, table: pd.DataFrame, neurons: tuple[str, ...]) -> None:
    """Partial run: only the expected valid counts of the built neurons that the config names are checked (the totals belong to the full run)."""
    for neuron, counts in cfg.expected.valid_by_neuron_and_contact_type.items():
        if neuron not in neurons:
            continue
        for g, n in counts.items():
            got = int(((table.neuron_id == neuron) & (table.contact_type == g) & table.valid).sum())
            if got != n:
                raise ValueError(f"{neuron} {g}: {got} valid single touches, expected {n}")


def build_tables(cfg: SingleTouchTableConfig, out_dir: Path, workers: int, data_root: Path | None = None, neurons: tuple[str, ...] | None = None) -> BuildResult:
    """Build the single touches of the neurons (None = every neuron of the config, with all expected counts checked; a partial run checks only the counts
    the config names for the built neurons) and write per_tap_fall_speed.csv, per_stroke_contact_speed.csv, touch_table_all.csv and the exports of the
    config (each with a .sha256 file; an export whose neurons are not all built holds the built ones, and an export with none of them is not written)."""
    if neurons is None:
        res = build_table(cfg, cfg.neurons, workers, data_root)
        check_counts(cfg, res.table)
    else:
        if not neurons or set(neurons) - set(cfg.neurons):
            raise ValueError(f"neurons must be a non-empty subset of the configured neurons, got {neurons}")
        res = build_table(cfg, tuple(neurons), workers, data_root)
        check_counts_subset(cfg, res.table, tuple(neurons))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {"per_tap_fall_speed": out_dir / "per_tap_fall_speed.csv", "per_stroke_contact_speed": out_dir / "per_stroke_contact_speed.csv",
               "touch_table_all": out_dir / "touch_table_all.csv"}
    frames = {"per_tap_fall_speed": res.taps.sort_values(["neuron_id", "touch"]), "per_stroke_contact_speed": res.strokes.sort_values(["neuron_id", "touch"]),
              "touch_table_all": res.table}
    written["invalid_single_touches"] = out_dir / "invalid_single_touches.csv"
    frames["invalid_single_touches"] = res.invalid
    out = {k: (p, _write_with_sha(frames[k], p)) for k, p in written.items()}
    for x in cfg.exports:
        part = res.table[res.table.neuron_id.isin(x.neurons)]
        if neurons is not None and len(part) == 0:
            continue
        if x.valid_only:
            part = part[part.valid]
        out[x.name] = (out_dir / x.file, _write_with_sha(part[list(x.columns)], out_dir / x.file))
    return BuildResult(res.table, res.invalid, res.taps, res.strokes, out)
