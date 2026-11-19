"""QThread worker that runs the SLIM UV pipeline in the background.

Used by the per-session SLIM UV config GUI to keep the main thread responsive
during mesh build, cleaning, and SLIM flattening. Only numpy arrays and
:class:`SlimStep` dataclass instances cross the thread boundary — no VTK or
PyVista objects are ever instantiated inside :meth:`run`.

The pipeline logic lives in the Qt-free :func:`run_slim_process` so it can be
tested without a ``QApplication``.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Callable

from PyQt5.QtCore import QObject, QThread, pyqtSignal

from analysis.receptive_field_mapping.surface.forearm_slim_uv import (
    build_partial_slim_steps,
    build_slim_steps,
    run_slim_pipeline_core,
)
from analysis.receptive_field_mapping.surface.slim_uv_config_io import (
    SlimUvConfig,
)

logger = logging.getLogger(__name__)


def run_slim_process(
    forearm_ply_path: Path,
    rf_maps_npz: Path,
    config: SlimUvConfig,
    progress: Callable[[str], None],
) -> dict:
    """Run ``run_slim_pipeline_core`` + step building; never raises.

    Returns a dict with keys ``ok`` (bool), ``result`` (the core dict from
    :func:`run_slim_pipeline_core` or ``None``), ``steps`` (list of
    :class:`SlimStep`), ``error`` (formatted exception string or ``None``) and
    ``failed_stage`` (pipeline stage name or ``None``).

    On failure ``ok`` is ``False`` and ``steps`` holds the snapshots of the
    stages that completed before the raise (possibly empty), built by
    :func:`build_partial_slim_steps`. If building those snapshots itself
    raises, ``steps`` is empty and both tracebacks are reported in ``error``.
    """
    clean_diag_capture: dict = {"clean_steps": []}
    slim_diag_capture: dict = {}
    partial_capture: dict = {"stage": "worker setup"}
    try:
        progress("Starting SLIM UV pipeline...")

        # YAML sentinel 0.0 means "auto" — translate to None for the core.
        max_edge_mm = (
            None if config.max_edge_mm == 0.0
            else float(config.max_edge_mm)
        )

        progress(f"Building and cleaning mesh ({config.mesh_method})...")
        core_result = run_slim_pipeline_core(
            forearm_ply_path,
            rf_maps_npz,
            mesh_method=config.mesh_method,
            max_edge_mm=max_edge_mm,
            clean_steps=config.clean_steps.to_dict(),
            n_iter=config.n_iter,
            collect_diagnostics=True,
            clean_diag_out=clean_diag_capture,
            slim_diag_out=slim_diag_capture,
            partial_out=partial_capture,
            # Viewer runs keep the strict behaviour: no degenerate face is removed.
            max_degenerate_faces_removed=0,
            session_id=config.session_id,
        )
        progress("SLIM flatten complete; building step list...")

        steps = build_slim_steps(
            V_raw=core_result["V_raw"],
            F_raw=core_result["F_raw"],
            clean_diag=core_result["clean_diag"],
            V_clean=core_result["V_clean"],
            F_clean=core_result["F_clean"],
            centre_3d=core_result["centre_3d"],
            bloop_pre=core_result["bloop_pre"],
            slim_diag=core_result["slim_diag"],
            V_final=core_result["V_final"],
            F_final=core_result["F_final"],
            uv_final=core_result["uv_final"],
            raw_mesh_colors=core_result["raw_mesh_colors"],
            clean_mesh_colors=core_result["clean_mesh_colors"],
            mesh_method=config.mesh_method,
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        logger.exception("SLIM UV pipeline failed")
        # run_slim_pipeline_core overwrites "stage" before each of its stages.
        failed_stage = partial_capture["stage"]
        try:
            partial_steps = build_partial_slim_steps(
                partial=partial_capture,
                clean_diag=clean_diag_capture,
                slim_diag=slim_diag_capture,
                mesh_method=config.mesh_method,
            )
        except Exception as cap_exc:
            logger.exception("Building pre-failure SLIM steps failed")
            msg += (
                "\n\nAdditionally, building the steps completed before the "
                f"failure raised {type(cap_exc).__name__}: {cap_exc}\n\n"
                f"{traceback.format_exc()}"
            )
            partial_steps = []
        progress(
            f"Error at {failed_stage}: {exc} — "
            f"{len(partial_steps)} completed step(s) available."
        )
        return {
            "ok": False,
            "result": None,
            "steps": partial_steps,
            "error": msg,
            "failed_stage": failed_stage,
        }

    progress(f"Ready — {len(steps)} step(s) available.")
    return {
        "ok": True,
        "result": core_result,
        "steps": steps,
        "error": None,
        "failed_stage": None,
    }


class SlimUvProcessWorker(QThread):
    """Run :func:`run_slim_process` off the GUI thread.

    Signals
    -------
    result_ready(object)
        Emitted exactly once when ``run()`` finishes (success or failure). The
        payload is the dict returned by :func:`run_slim_process`.
    progress(str)
        Emitted periodically with human-readable status messages for the
        GUI status label.

    Note
    ----
    Named ``result_ready`` rather than ``finished`` to avoid colliding with
    ``QThread.finished``, which is a built-in parameterless signal.
    """

    result_ready = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(
        self,
        forearm_ply_path: Path,
        rf_maps_npz: Path,
        config: SlimUvConfig,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._forearm_ply_path = forearm_ply_path
        self._rf_maps_npz = rf_maps_npz
        self._config = config

    def run(self) -> None:
        self.result_ready.emit(run_slim_process(
            self._forearm_ply_path,
            self._rf_maps_npz,
            self._config,
            self.progress.emit,
        ))
