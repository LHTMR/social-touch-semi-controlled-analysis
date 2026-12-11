"""Instructed labels against measured values: the 66 stacked histograms, summary, README and page.

Runs at Windows Idle priority and opens no window.

Usage:
    python scripts/run_touch_labels_vs_measured.py {labels,figures,all} [--config <yaml>]
"""

import argparse
import ctypes
from pathlib import Path

from analysis.touch_response_curves.figures.touch_labels_vs_measured import (
    read_config,
    write_figures_stage,
    write_labels_stage,
)


def set_idle_priority() -> None:
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x40):
        raise OSError("SetPriorityClass failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["labels", "figures", "all"])
    parser.add_argument("--config", type=Path, default=Path("configs/legacy/touch_labels_vs_measured_contact_speed.yaml"))
    args = parser.parse_args()
    set_idle_priority()
    config = read_config(args.config)
    if args.stage in ("labels", "all"):
        print(write_labels_stage(config))
    if args.stage in ("figures", "all"):
        print(write_figures_stage(config)["n_figures"], "figures in", config["output"]["folder"])


if __name__ == "__main__":
    main()
