"""Loader of the per-touch contact footprints (``spatial_map_single_touch``).

``single_touch_rf_maps_<metric>.npz`` holds, for every touch of a session, the
raw-scan vertices that were pressed in and the per-touch value at each of them:

* ``mean`` file: ``sum_frames(w * IFF) / n_pen`` (the settled estimator,
  ``SINGLE_TOUCH_RF_ESTIMATOR``), ``w`` the depth weight of the frame;
* ``max`` file: the largest IFF over the same frames.

Beside the value the file carries, per touch and vertex, the number of pressed-in
frames (``rf_n_penetrating_frames``, the divisor of the mean), the weight sum
and the effective frame count. The loader refuses a file written by another
estimator, exponent or neuron mode, and returns everything as flat arrays in
compressed-row layout: touch ``i`` owns ``[indptr[i], indptr[i + 1])``.

A touch may own no entry at all (a touch with no pressed-in vertex). It keeps
its row, with an empty slice.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy import ndarray

from analysis.pipeline.shared_constants import (
    IFF_METRICS,
    SINGLE_TOUCH_RF_ESTIMATOR,
    require_single_touch_rf_estimator,
)

logger = logging.getLogger(__name__)

#: Exact key set of ``single_touch_rf_maps_<metric>.npz``.
SINGLE_TOUCH_NPZ_KEYS: frozenset[str] = frozenset({
    "touch_id_map", "rf_data", "neuron_mode", "rf_estimator", "rf_weight_sum",
    "rf_n_eff", "rf_n_penetrating_frames", "depth_weight_alpha",
})

#: Keys of ``single_touch_rf_summary.json`` this loader checks the maps against.
SUMMARY_REQUIRED_KEYS: tuple[str, ...] = (
    "session_id", "neuron_mode", "n_touches", "n_vertices", "rf_estimator",
    "depth_weight_alpha", "no_estimate_vertices",
)

# Slack on "weight sum <= frame count" and "effective frames <= frame count":
# both are sums of floats in (0, 1] per frame.
_COUNT_SLACK = 1e-6


@dataclass(frozen=True)
class SingleTouchMaps:
    """Per-touch, per-vertex values of one session (compressed-row layout)."""

    session_id: str
    iff_metric: str                 # 'mean' or 'max'
    neuron_mode: str                # 'iff' or 'spike'
    rf_estimator: str
    depth_weight_alpha: float
    n_vertices: int                 # raw scan vertices the ids index
    touch_keys: ndarray             # (T, 3) int64: block_order_id, trial_id, single_touch_id
    indptr: ndarray                 # (T + 1,) int64
    vertex_ids: ndarray             # (nnz,) int64 raw-scan vertex ids, unique within a touch
    values: ndarray                 # (nnz,) float64 per-touch value (Hz for neuron_mode 'iff')
    n_penetrating_frames: ndarray   # (nnz,) int64, >= 1
    weight_sum: ndarray             # (nnz,) float64, in (0, n_penetrating_frames]
    n_eff: ndarray                  # (nnz,) float64 effective frame count
    #: contacted vertex-touches left out of the file because no estimate exists
    no_estimate_vertex_touches: int

    @property
    def n_touches(self) -> int:
        return len(self.touch_keys)

    @property
    def footprint_sizes(self) -> ndarray:
        """Number of vertices with an estimate, per touch."""
        return np.diff(self.indptr)

    @property
    def touch_index_of_entry(self) -> ndarray:
        """(nnz,) row (touch) index of every stored entry."""
        return np.repeat(np.arange(self.n_touches, dtype=np.int64), self.footprint_sizes)

    def touch_slice(self, touch_index: int) -> slice:
        if not 0 <= touch_index < self.n_touches:
            raise ValueError(f"touch_index {touch_index} outside [0, {self.n_touches}).")
        return slice(int(self.indptr[touch_index]), int(self.indptr[touch_index + 1]))


def _pairs_to_arrays(pairs: object, where: str) -> tuple[ndarray, ndarray]:
    """``[(vertex_id, value), ...]`` -> (int64 ids, float64 values)."""
    if not isinstance(pairs, list):
        raise ValueError(f"{where}: expected a list of (vertex_id, value) pairs, got {type(pairs).__name__}.")
    if len(pairs) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    array = np.asarray(pairs, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{where}: expected (vertex_id, value) pairs, got array shape {array.shape}.")
    ids = array[:, 0]
    if not np.all(np.isfinite(ids)) or np.any(ids != np.round(ids)):
        raise ValueError(f"{where}: vertex ids are not integers.")
    return ids.astype(np.int64), array[:, 1].copy()


def _load_summary(summary_json_path: Path) -> dict:
    with open(summary_json_path, "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise ValueError(f"{summary_json_path}: expected a JSON object.")
    missing = [key for key in SUMMARY_REQUIRED_KEYS if key not in summary]
    if missing:
        raise ValueError(f"{summary_json_path}: missing key(s) {missing}.")
    no_estimate = summary["no_estimate_vertices"]
    if not isinstance(no_estimate, dict) or "total" not in no_estimate:
        raise ValueError(f"{summary_json_path}: 'no_estimate_vertices' must hold a 'total'.")
    return summary


def load_single_touch_maps(
    npz_path: Path,
    summary_json_path: Path,
    *,
    session_id: str,
    iff_metric: str,
    expected_rf_estimator: str,
    expected_depth_weight_alpha: float,
    expected_neuron_mode: str,
    expected_n_touches: int,
    value_range: tuple[float, float],
) -> SingleTouchMaps:
    """Read and validate one session's per-touch maps.

    ``value_range`` is the inclusive unit check on the per-touch values (Hz for
    ``neuron_mode='iff'``). Everything named ``expected_*`` is compared for
    equality with what the file and its summary declare; any difference raises.
    """
    npz_path = Path(npz_path)
    summary_json_path = Path(summary_json_path)
    for path in (npz_path, summary_json_path):
        if not path.is_file():
            raise FileNotFoundError(f"{session_id}: single-touch input not found: {path}")
    if iff_metric not in IFF_METRICS:
        raise ValueError(f"iff_metric must be one of {IFF_METRICS}, got {iff_metric!r}.")
    if expected_rf_estimator != SINGLE_TOUCH_RF_ESTIMATOR:
        raise ValueError(
            f"expected_rf_estimator {expected_rf_estimator!r} is not this code base's "
            f"estimator {SINGLE_TOUCH_RF_ESTIMATOR!r}."
        )

    summary = _load_summary(summary_json_path)

    # The per-touch dicts are pickled Python objects: this file cannot be read otherwise.
    with np.load(npz_path, allow_pickle=True) as npz:
        keys = set(npz.keys())
        if keys != SINGLE_TOUCH_NPZ_KEYS:
            raise ValueError(
                f"{npz_path}: unexpected key set. Missing {sorted(SINGLE_TOUCH_NPZ_KEYS - keys)}, "
                f"unknown {sorted(keys - SINGLE_TOUCH_NPZ_KEYS)}."
            )
        require_single_touch_rf_estimator(npz, npz_path)
        rf_estimator = str(npz["rf_estimator"])
        neuron_mode = str(npz["neuron_mode"])
        alpha = float(npz["depth_weight_alpha"])
        touch_id_map = npz["touch_id_map"].item()
        per_touch = {
            name: npz[name].item()
            for name in ("rf_data", "rf_n_penetrating_frames", "rf_weight_sum", "rf_n_eff")
        }

    if neuron_mode != expected_neuron_mode:
        raise ValueError(f"{npz_path}: neuron_mode {neuron_mode!r}, expected {expected_neuron_mode!r}.")
    if alpha != expected_depth_weight_alpha:
        raise ValueError(
            f"{npz_path}: depth_weight_alpha {alpha!r}, expected {expected_depth_weight_alpha!r}."
        )
    declared = {
        "session_id": session_id, "neuron_mode": neuron_mode, "rf_estimator": rf_estimator,
        "depth_weight_alpha": alpha, "n_touches": expected_n_touches,
    }
    for key, value in declared.items():
        if summary[key] != value:
            raise ValueError(
                f"{summary_json_path}: {key} = {summary[key]!r}, but the maps and the config "
                f"say {value!r}."
            )
    n_vertices = summary["n_vertices"]
    if isinstance(n_vertices, bool) or not isinstance(n_vertices, int) or n_vertices <= 0:
        raise ValueError(f"{summary_json_path}: n_vertices must be a positive integer, got {n_vertices!r}.")

    for name, mapping in (("touch_id_map", touch_id_map), *per_touch.items()):
        if not isinstance(mapping, dict):
            raise ValueError(f"{npz_path}: {name} must be a dict, got {type(mapping).__name__}.")
    n_touches = len(touch_id_map)
    if n_touches != expected_n_touches:
        raise ValueError(f"{npz_path}: {n_touches} touches, expected {expected_n_touches}.")

    # Touch keys: the block id is stored as the CSV's zero-padded label ('04').
    touch_keys = np.full((n_touches, 3), -1, dtype=np.int64)
    for key, row in touch_id_map.items():
        row = int(row)
        if len(key) != 3 or not 0 <= row < n_touches or touch_keys[row, 0] != -1:
            raise ValueError(
                f"{npz_path}: touch_id_map entry {key!r} -> {row} is not a unique row in [0, {n_touches})."
            )
        touch_keys[row] = (int(key[0]), int(key[1]), int(key[2]))
    if np.any(touch_keys < 0):
        raise ValueError(f"{npz_path}: touch_id_map holds negative touch ids.")
    if len(np.unique(touch_keys, axis=0)) != n_touches:
        raise ValueError(f"{npz_path}: touch keys collide once block ids are read as numbers.")
    for name, mapping in per_touch.items():
        if set(mapping) != set(range(n_touches)):
            raise ValueError(f"{npz_path}: {name} rows are not exactly 0..{n_touches - 1}.")

    ids_parts, columns = [], {name: [] for name in per_touch}
    sizes = np.zeros(n_touches, dtype=np.int64)
    for row in range(n_touches):
        where = f"{npz_path} touch row {row}"
        ids, values = _pairs_to_arrays(per_touch["rf_data"][row], f"{where} rf_data")
        if len(ids) and (ids.min() < 0 or ids.max() >= n_vertices):
            raise ValueError(f"{where}: vertex id outside [0, {n_vertices}).")
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{where}: a vertex is listed twice.")
        ids_parts.append(ids)
        columns["rf_data"].append(values)
        sizes[row] = len(ids)
        for name in ("rf_n_penetrating_frames", "rf_weight_sum", "rf_n_eff"):
            other_ids, other_values = _pairs_to_arrays(per_touch[name][row], f"{where} {name}")
            if not np.array_equal(other_ids, ids):
                raise ValueError(f"{where}: {name} is not vertex-aligned with rf_data.")
            columns[name].append(other_values)

    indptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    vertex_ids = np.concatenate(ids_parts) if ids_parts else np.empty(0, dtype=np.int64)
    flat = {name: np.concatenate(parts) for name, parts in columns.items()}
    values, n_pen_float = flat["rf_data"], flat["rf_n_penetrating_frames"]
    weight_sum, n_eff = flat["rf_weight_sum"], flat["rf_n_eff"]

    if len(values) == 0:
        raise ValueError(f"{npz_path}: no touch has any vertex with an estimate.")
    low, high = value_range
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{npz_path}: {int(np.sum(~np.isfinite(values)))} non-finite per-touch values; "
            f"vertices without an estimate must be absent from the file."
        )
    if values.min() < low or values.max() > high:
        raise ValueError(
            f"{npz_path}: per-touch values span [{values.min():.4g}, {values.max():.4g}], "
            f"outside [{low}, {high}]."
        )
    if np.any(n_pen_float != np.round(n_pen_float)) or n_pen_float.min() < 1:
        raise ValueError(f"{npz_path}: rf_n_penetrating_frames must be integers >= 1.")
    if not np.all(np.isfinite(weight_sum)) or weight_sum.min() <= 0 or np.any(
            weight_sum > n_pen_float + _COUNT_SLACK):
        raise ValueError(f"{npz_path}: rf_weight_sum must lie in (0, n_penetrating_frames].")
    if not np.all(np.isfinite(n_eff)) or n_eff.min() <= 0 or np.any(n_eff > n_pen_float + _COUNT_SLACK):
        raise ValueError(f"{npz_path}: rf_n_eff must lie in (0, n_penetrating_frames].")

    n_empty = int(np.sum(sizes == 0))
    logger.info(
        "[RF drivers] %s: %d touches (%d with an empty footprint), %d vertex-touch values, "
        "estimator %s, alpha %s.",
        session_id, n_touches, n_empty, len(values), rf_estimator, alpha,
    )
    return SingleTouchMaps(
        session_id=session_id,
        iff_metric=iff_metric,
        neuron_mode=neuron_mode,
        rf_estimator=rf_estimator,
        depth_weight_alpha=alpha,
        n_vertices=int(n_vertices),
        touch_keys=touch_keys,
        indptr=indptr,
        vertex_ids=vertex_ids,
        values=values,
        n_penetrating_frames=n_pen_float.astype(np.int64),
        weight_sum=weight_sum,
        n_eff=n_eff,
        no_estimate_vertex_touches=int(summary["no_estimate_vertices"]["total"]),
    )
