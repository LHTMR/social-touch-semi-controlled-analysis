"""Limit this process to the configured cores and to Idle priority (Windows). Raises when a call fails or on another platform."""
from __future__ import annotations

import ctypes
import sys

from analysis.pipeline.compute_limits import apply_idle_priority
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import ViewerConfig


def limit_process(cfg: ViewerConfig) -> None:
    if sys.platform != "win32":
        raise OSError("the core limit and Idle priority are implemented for Windows only")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), cfg.cpu_affinity_mask):
        raise OSError(f"SetProcessAffinityMask({cfg.cpu_affinity_mask:#x}) failed (error {ctypes.get_last_error()})")
    if cfg.compute.idle_priority:
        apply_idle_priority()
