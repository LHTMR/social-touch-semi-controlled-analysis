"""Verification layer for the ``spatial_extract_boundaries`` stage.

Two responsibilities, both fail-fast:

* validate the run parameters against their allowed sets, and
* decide whether a session's output is stale relative to its upstream inputs,
  using the same ``should_process_task`` mtime checker the sibling RF pipelines
  use (replaces the old bare ``sentinel.exists()`` check that never noticed
  regenerated upstream artifacts).
"""

from pathlib import Path
from typing import Any, List, Mapping

from _vendor.should_process_task import should_process_task
from analysis.pipeline.shared_constants import IFF_METRICS
from analysis.receptive_field_mapping.boundary.registry import get_method


def validate_boundary_params(iff_metric: str, boundary_method: str) -> None:
    """Raise ``ValueError`` if either option is outside its allowed set.

    ``boundary_method`` is validated through the boundary-method registry: an
    unregistered name raises ``ValueError`` (listing the registered methods). The
    registry is the single source of truth for which algorithms exist, so this
    replaces the former hardcoded ``_VALID_BOUNDARY_METHODS`` tuple.
    """
    if iff_metric not in IFF_METRICS:
        raise ValueError(
            f"run_population_response_field_extraction: invalid iff_metric "
            f"{iff_metric!r}. Expected one of {IFF_METRICS}."
        )
    get_method(boundary_method)  # fail-fast on an unregistered boundary method


BOUNDARY_BARRIER_TASK = "spatial_extract_boundaries"


def _metrics_of(task_name: str, options: Mapping[str, Any]) -> frozenset:
    """The iff metrics a task's ``iff_metric`` option names (``both`` = mean + max)."""
    if "iff_metric" not in options:
        raise ValueError(
            f"DAG config: tasks.{task_name}.options.iff_metric is not set; the boundary "
            f"stage and every task reading its outputs must name their metric explicitly."
        )
    value = options["iff_metric"]
    if value == "both":
        return frozenset(IFF_METRICS)
    if value not in IFF_METRICS:
        raise ValueError(
            f"DAG config: tasks.{task_name}.options.iff_metric={value!r}; expected one "
            f"of {IFF_METRICS + ('both',)}."
        )
    return frozenset({value})


def validate_boundary_iff_metrics(tasks: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise if an enabled task reads boundary outputs for a metric that is not extracted.

    ``tasks`` is the ``tasks`` mapping of a DAG config (task name -> task entry with
    ``enabled``, ``options`` and ``depends_on``). The barrier
    ``spatial_extract_boundaries`` writes ``iff_<metric>/`` trees only for the
    metric(s) its ``iff_metric`` names; every enabled task depending on it must ask
    for a subset of those, or it fails deep inside its pipeline on a missing
    ``iff_<metric>`` directory. The error names both config keys. Does nothing when
    the barrier is absent or disabled (no boundary outputs are produced or read).
    """
    barrier = tasks.get(BOUNDARY_BARRIER_TASK)
    if barrier is None or not barrier.get("enabled"):
        return
    barrier_options = barrier.get("options") or {}
    produced = _metrics_of(BOUNDARY_BARRIER_TASK, barrier_options)
    for name, task in tasks.items():
        if not task.get("enabled"):
            continue
        if BOUNDARY_BARRIER_TASK not in (task.get("depends_on") or []):
            continue
        options = task.get("options") or {}
        wanted = _metrics_of(name, options)
        missing = sorted(wanted - produced)
        if missing:
            raise ValueError(
                f"DAG config: tasks.{name}.options.iff_metric={options['iff_metric']!r} "
                f"reads boundary outputs for {missing}, but "
                f"tasks.{BOUNDARY_BARRIER_TASK}.options.iff_metric="
                f"{barrier_options['iff_metric']!r} only extracts {sorted(produced)}. "
                f"Make the two agree."
            )


def boundary_stage_is_up_to_date(
    input_paths: List[Path],
    sentinel: Path,
    force: bool,
    extra_input_paths: List[Path] = [],
) -> bool:
    """Return True when the session sentinel is newer than every upstream input.

    Wraps ``should_process_task`` (inputs = the four resolved upstream artifacts,
    output = the per-session sentinel). Raises ``FileNotFoundError`` via
    ``should_process_task`` if any input is missing.

    ``extra_input_paths`` extends the staleness inputs with soft inputs that are
    not part of the loaded 4-tuple — used to feed the existing per-(session,
    gesture) contour-params JSONs when ``use_tuned_params`` is on, so editing a
    tuned JSON (a newer mtime) marks the boundary stage stale and regenerates it.
    """
    return not should_process_task(
        input_paths=list(input_paths) + list(extra_input_paths),
        output_paths=[sentinel],
        force=force,
    )
