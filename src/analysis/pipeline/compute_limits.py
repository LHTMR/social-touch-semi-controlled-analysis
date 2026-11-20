"""Compute limits of the heavy stages: worker cap, Idle priority, one BLAS thread per worker.

Limits come from a config (configs/feature_outcomes.yaml, block `compute`); there are no defaults. Exceeding a limit raises, nothing is clamped.
Idle priority and the switch-off of Windows power throttling are implemented for Windows only; any other platform raises when Idle priority is required
(the stage would otherwise run silently at normal priority).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Mapping

#: Hard ceiling on worker processes, whatever a config says (12 of the 16 cores of the analysis machine).
HARD_MAX_WORKERS = 12
BLAS_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

_IDLE_PRIORITY_CLASS = 0x40
_PROCESS_POWER_THROTTLING = 4


@dataclass(frozen=True)
class ComputeLimits:
    max_workers: int
    idle_priority: bool

    def __post_init__(self) -> None:
        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int) or not 1 <= self.max_workers <= HARD_MAX_WORKERS:
            raise ValueError(f"compute.max_workers must be an integer in 1..{HARD_MAX_WORKERS}, got {self.max_workers!r}")
        if not isinstance(self.idle_priority, bool):
            raise ValueError(f"compute.idle_priority must be true or false, got {self.idle_priority!r}")
        if self.idle_priority and sys.platform != "win32":
            raise OSError("compute.idle_priority is true but Idle priority is implemented for Windows only; refusing to run at normal priority")

    def check_workers(self, workers: Any) -> int:
        """The requested worker count, or a raise when it is not an integer in 1..max_workers (never clamped)."""
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive integer, got {workers!r}")
        if workers > self.max_workers:
            raise ValueError(f"{workers} workers requested, the limit is {self.max_workers}")
        return workers


def limits_from_mapping(raw: Mapping[str, Any]) -> ComputeLimits:
    """Parse the `compute` block: exactly the keys max_workers and idle_priority."""
    if not isinstance(raw, Mapping) or set(raw) != {"max_workers", "idle_priority"}:
        raise ValueError(f"compute block must hold exactly max_workers and idle_priority, got {sorted(raw) if isinstance(raw, Mapping) else raw!r}")
    return ComputeLimits(max_workers=raw["max_workers"], idle_priority=raw["idle_priority"])


def set_blas_single_thread() -> None:
    """One BLAS thread per process. Set in the parent before the pool is created: spawned workers inherit it before numpy loads its BLAS."""
    for v in BLAS_VARIABLES:
        os.environ[v] = "1"


def apply_idle_priority() -> None:
    """Idle priority class and Windows power throttling off for this process. Raises on any other platform or when a call fails."""
    if sys.platform != "win32":
        raise OSError("Idle priority is implemented for Windows only")
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    handle = k32.GetCurrentProcess()
    if not k32.SetPriorityClass(handle, _IDLE_PRIORITY_CLASS):
        raise OSError("SetPriorityClass(IDLE) failed")

    class _Throttling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    state = _Throttling(1, 1, 0)   # execution-speed throttling: controlled by us, state off
    if not k32.SetProcessInformation(handle, _PROCESS_POWER_THROTTLING, ctypes.addressof(state), ctypes.sizeof(state)):
        raise OSError("SetProcessInformation(ProcessPowerThrottling) failed")


def prepare_parent(limits: ComputeLimits, workers: int) -> int:
    """Check the worker count and make spawned workers single-threaded in BLAS. Returns the checked count."""
    n = limits.check_workers(workers)
    set_blas_single_thread()
    return n


def worker_process_setup(limits: ComputeLimits) -> None:
    """Initializer body of every worker process: Idle priority when the limits ask for it."""
    if limits.idle_priority:
        apply_idle_priority()
