"""Loader of the stored RF maps (``spatial_build_response_fields``).

``<sid>_response_fields.npz`` holds, on the cleaned mesh, one map per gesture
subset: ``heatmap_pre_threshold_<g>`` (mean over the subset's touches of the
per-touch value, each touch weight 1), ``unique_count_<g>`` (touches whose
contact listed the vertex, grazing included) and ``n_touches_<g>``.

In the stored map ``NaN`` means *no touch of the subset has an estimate at this
vertex*. It is never a measured zero. The loader keeps the array as stored and
exposes the complement as :meth:`StoredResponseFields.has_estimate`, so callers
select on the mask instead of testing for NaN.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from numpy import ndarray

logger = logging.getLogger(__name__)

#: Gesture subsets the stage can write, in its canonical order. ``stroke`` is
#: ``stroke_proximal`` + ``stroke_distal``; ``all`` is every touch.
RESPONSE_FIELD_GESTURES: tuple[str, ...] = (
    "all", "stroke", "tap", "stroke_proximal", "stroke_distal",
)

#: Support rules of a stored map: every vertex with a value, or those the
#: pipeline keeps when it thresholds the map (``min_overlap_pct``).
SUPPORT_RULES: tuple[str, ...] = ("stored", "min_overlap")

_BASE_KEYS: frozenset[str] = frozenset({
    "forearm_uv", "forearm_faces", "forearm_V", "session_id", "gesture_types",
})
_PER_GESTURE_PREFIXES: tuple[str, ...] = ("heatmap_pre_threshold_", "unique_count_", "n_touches_")


@dataclass(frozen=True)
class StoredResponseFields:
    """Stored per-gesture RF maps of one session, on the cleaned mesh."""

    session_id: str
    gestures: tuple[str, ...]
    vertices: ndarray                           # (N, 3) mm
    faces: ndarray                              # (M, 3) int64
    uv: ndarray                                 # (N, 2)
    heatmap_pre_threshold: Mapping[str, ndarray]  # (N,) float64; NaN = no estimate
    unique_count: Mapping[str, ndarray]         # (N,) int64
    n_touches: Mapping[str, int]

    def _require_gesture(self, gesture: str) -> None:
        if gesture not in self.gestures:
            raise ValueError(
                f"{self.session_id}: no stored map for gesture {gesture!r} (stored: {self.gestures})."
            )

    def has_estimate(self, gesture: str) -> ndarray:
        """(N,) bool: the stored map of *gesture* holds a value at the vertex."""
        self._require_gesture(gesture)
        return ~np.isnan(self.heatmap_pre_threshold[gesture])

    def min_overlap_threshold(self, gesture: str, min_overlap_pct: float) -> int:
        """Touches a vertex needs under the pipeline's rule: ``max(1, round(pct / 100 * n_touches))``
        (``rf_population_heatmap.compute_threshold_from_ratio``)."""
        self._require_gesture(gesture)
        if not 0 < min_overlap_pct <= 100:
            raise ValueError(f"min_overlap_pct must be in (0, 100], got {min_overlap_pct}.")
        return max(1, round(min_overlap_pct / 100 * self.n_touches[gesture]))

    def support(self, gesture: str, rule: str, *, min_overlap_pct: float) -> ndarray:
        """(N,) bool support of the stored map of *gesture* under *rule*.

        ``'stored'``: every vertex that holds a value (at least one touch has an
        estimate there). ``'min_overlap'``: those of them contacted by at least
        :meth:`min_overlap_threshold` touches, the vertices the pipeline keeps
        when it thresholds the map. ``min_overlap_pct`` is read by the second
        rule only, and is required so that no value is implied.
        """
        if rule not in SUPPORT_RULES:
            raise ValueError(f"support rule must be one of {SUPPORT_RULES}, got {rule!r}.")
        estimated = self.has_estimate(gesture)
        if rule == "stored":
            return estimated
        return estimated & (self.unique_count[gesture] >= self.min_overlap_threshold(gesture, min_overlap_pct))


def load_response_fields(
    npz_path: Path,
    *,
    session_id: str,
    expected_n_touches_all: int,
    value_range: tuple[float, float],
) -> StoredResponseFields:
    """Read and validate one session's stored per-gesture RF maps.

    ``expected_n_touches_all`` is the session's touch count: the ``all`` map
    must have been built from exactly that many touches. ``value_range`` is the
    inclusive unit check on the map values (Hz).
    """
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"{session_id}: response-fields NPZ not found: {npz_path}")

    # ``session_id`` and ``gesture_types`` are object arrays: pickle is required.
    with np.load(npz_path, allow_pickle=True) as npz:
        keys = set(npz.keys())
        if not _BASE_KEYS <= keys:
            raise ValueError(f"{npz_path}: missing key(s) {sorted(_BASE_KEYS - keys)}.")
        gestures = tuple(str(g) for g in npz["gesture_types"].tolist())
        expected_keys = _BASE_KEYS | {p + g for g in gestures for p in _PER_GESTURE_PREFIXES}
        if keys != expected_keys:
            raise ValueError(
                f"{npz_path}: unexpected key set for gestures {gestures}. Missing "
                f"{sorted(expected_keys - keys)}, unknown {sorted(keys - expected_keys)}."
            )
        stored_session_id = str(npz["session_id"].item())
        vertices = npz["forearm_V"]
        faces = npz["forearm_faces"]
        uv = npz["forearm_uv"]
        heatmaps = {g: npz[f"heatmap_pre_threshold_{g}"] for g in gestures}
        counts = {g: npz[f"unique_count_{g}"] for g in gestures}
        n_touches = {g: npz[f"n_touches_{g}"] for g in gestures}

    if stored_session_id != session_id:
        raise ValueError(f"{npz_path}: holds session {stored_session_id!r}, expected {session_id!r}.")
    if len(set(gestures)) != len(gestures) or "all" not in gestures:
        raise ValueError(f"{npz_path}: gesture_types {gestures} must be unique and contain 'all'.")
    unknown = [g for g in gestures if g not in RESPONSE_FIELD_GESTURES]
    if unknown:
        raise ValueError(f"{npz_path}: unknown gesture subset(s) {unknown}.")
    if tuple(g for g in RESPONSE_FIELD_GESTURES if g in gestures) != gestures:
        raise ValueError(f"{npz_path}: gesture_types {gestures} are not in canonical order.")

    if vertices.dtype != np.float64 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"{npz_path}: forearm_V must be float64 (N, 3), got {vertices.dtype} {vertices.shape}.")
    n = len(vertices)
    if uv.dtype != np.float64 or uv.shape != (n, 2):
        raise ValueError(f"{npz_path}: forearm_uv must be float64 ({n}, 2), got {uv.dtype} {uv.shape}.")
    if not (np.all(np.isfinite(vertices)) and np.all(np.isfinite(uv))):
        raise ValueError(f"{npz_path}: forearm_V / forearm_uv contain non-finite values.")
    if (not np.issubdtype(faces.dtype, np.integer) or faces.ndim != 2 or faces.shape[1] != 3
            or len(faces) == 0 or faces.min() < 0 or faces.max() >= n):
        raise ValueError(f"{npz_path}: forearm_faces must be integer (M, 3) indexing {n} vertices.")

    low, high = value_range
    touch_counts: dict[str, int] = {}
    for gesture in gestures:
        heatmap, count, n_gesture = heatmaps[gesture], counts[gesture], n_touches[gesture]
        if heatmap.dtype != np.float64 or heatmap.shape != (n,):
            raise ValueError(
                f"{npz_path}: heatmap_pre_threshold_{gesture} must be float64 ({n},), got "
                f"{heatmap.dtype} {heatmap.shape}."
            )
        if count.dtype != np.int64 or count.shape != (n,):
            raise ValueError(
                f"{npz_path}: unique_count_{gesture} must be int64 ({n},), got {count.dtype} {count.shape}."
            )
        if n_gesture.dtype != np.int64 or n_gesture.shape != ():
            raise ValueError(f"{npz_path}: n_touches_{gesture} must be an int64 scalar.")
        n_gesture = int(n_gesture)
        if n_gesture <= 0:
            raise ValueError(f"{npz_path}: n_touches_{gesture} = {n_gesture}; empty subsets are not stored.")
        defined = ~np.isnan(heatmap)
        if not defined.any():
            raise ValueError(f"{npz_path}: heatmap_pre_threshold_{gesture} holds no value at all.")
        if np.any(np.isinf(heatmap)) or heatmap[defined].min() < low or heatmap[defined].max() > high:
            raise ValueError(
                f"{npz_path}: heatmap_pre_threshold_{gesture} spans "
                f"[{heatmap[defined].min():.4g}, {heatmap[defined].max():.4g}], outside [{low}, {high}]."
            )
        if count.min() < 0 or count.max() > n_gesture:
            raise ValueError(
                f"{npz_path}: unique_count_{gesture} spans [{count.min()}, {count.max()}], "
                f"outside [0, n_touches = {n_gesture}]."
            )
        if np.any(defined & (count == 0)):
            raise ValueError(
                f"{npz_path}: {int(np.sum(defined & (count == 0)))} vertices of the {gesture!r} "
                f"map hold a value although no touch contacted them."
            )
        touch_counts[gesture] = n_gesture

    if touch_counts["all"] != expected_n_touches_all:
        raise ValueError(
            f"{npz_path}: the 'all' map was built from {touch_counts['all']} touches, "
            f"expected {expected_n_touches_all}."
        )
    oversized = [g for g in gestures if touch_counts[g] > touch_counts["all"]]
    if oversized:
        raise ValueError(f"{npz_path}: subset(s) {oversized} hold more touches than 'all'.")

    logger.info(
        "[RF drivers] %s: stored maps for %s; 'all' from %d touches, defined on %d of %d vertices.",
        session_id, gestures, touch_counts["all"], int(np.sum(~np.isnan(heatmaps["all"]))), n,
    )
    return StoredResponseFields(
        session_id=session_id,
        gestures=gestures,
        vertices=vertices,
        faces=faces.astype(np.int64),
        uv=uv,
        heatmap_pre_threshold=heatmaps,
        unique_count=counts,
        n_touches=touch_counts,
    )
