"""Touch-keyed, self-describing store of one per-touch RF map variant.

``spatial_map_single_touch`` writes four of these per session, one per cell of
statistic (``mean`` | ``max``) x depth weighting (``basic`` | ``depthw``), named
by ``single_touch_rf_store_filename``. Each is an independent ``.npz`` (no
pickle) holding every touch's sparse map in CSR layout:

``touch_keys``  (T, 3) int64
    The touch UID: ``(block_order_id, trial_id, single_touch_id)`` as read from
    the prepared session CSV (``block_order_id`` as an integer). Unique within
    the session (checked on write and read); ``single_touch_id`` is already
    unique within a block, ``trial_id`` is carried because every other consumer
    (rf-driver analysis, similarity boxes, ``excluded_touches.csv``) keys on the
    same triple. The row order is not an identifier.
``touch_gesture_type`` (T,) str, ``touch_n_frames`` (T,) int64
    Descriptive columns. They are a tripwire, not part of the key: an upstream
    re-segmentation renumbers ``single_touch_id``, and a UID that now names a
    touch of a different gesture or length shows up here.
``offsets`` (T + 1,) int64
    Touch ``t`` occupies entries ``offsets[t]:offsets[t + 1]``.
``vertex_index`` (N,) int32, ``value`` (N,) float64, ``n_penetrating_frames`` (N,) int32
    Per entry: 0-based vertex row of the forearm PLY named in the metadata, the
    map value, and ``n_pen`` (frames in which the vertex was pressed in).
``metadata`` 0-d str
    JSON: statistic, weighting, formula, role, units, estimator, alpha, neuron
    mode, session, source commit and the mesh reference (PLY path, SHA-256,
    vertex count, numbering).

A touch with no estimate at any vertex is present with zero entries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, NamedTuple, Optional, Tuple

import numpy as np

from analysis.pipeline.shared_constants import (
    SINGLE_TOUCH_RF_STATISTICS,
    SINGLE_TOUCH_RF_WEIGHTINGS,
    single_touch_rf_store_filename,
)

__all__ = [
    "STORE_FORMAT",
    "TouchUID",
    "TouchRF",
    "variant_definition",
    "write_touch_rf_store",
    "read_store_metadata",
    "load_touch_rf",
    "load_touch_rfs",
]

STORE_FORMAT = "single_touch_rf_store/1"

#: ``(block_order_id, trial_id, single_touch_id)``, all ``int``.
TouchUID = Tuple[int, int, int]

_FORMULAS = {
    ("mean", "depthw"): "sum_{f: p_f(v) > 0} w_f(v) * x_f / n_pen(v)",
    ("mean", "basic"): "sum_{f: p_f(v) > 0} x_f / n_pen(v)",
    ("max", "depthw"): "max_{f: p_f(v) > 0} w_f(v) * x_f",
    ("max", "basic"): "max_{f: p_f(v) > 0} x_f",
}
_ROLES = {
    "depthw": "SHAPE of the RF: localisation, perimeter, area.",
    "basic": (
        "How EXCITED the neuron was by the touch; depth weighting would alter "
        "this magnitude because it scales each frame's value by w <= 1."
    ),
}
_UNITS = {"iff": "Hz (instantaneous firing frequency)", "spike": "spikes per 1 kHz sample"}
_ARRAY_KEYS = (
    "touch_keys", "touch_gesture_type", "touch_n_frames", "offsets",
    "vertex_index", "value", "n_penetrating_frames", "metadata",
)


class TouchRF(NamedTuple):
    """One touch's map: vertex rows, values and ``n_pen``, aligned."""

    vertex_index: np.ndarray
    value: np.ndarray
    n_penetrating_frames: np.ndarray


def variant_definition(statistic: str, weighting: str, neuron_mode: str) -> dict:
    """The self-description of one variant: formula, terms, role, units."""
    single_touch_rf_store_filename(statistic, weighting)  # validates both
    if neuron_mode not in _UNITS:
        raise ValueError(f"variant_definition: unknown neuron_mode {neuron_mode!r}.")
    return {
        "statistic": statistic,
        "weighting": weighting,
        "formula": _FORMULAS[(statistic, weighting)],
        "terms": {
            "x_f": f"frame f's neuron value ({neuron_mode})",
            "p_f(v)": "penetration of vertex v on frame f (-signed_depth_mm); "
                      "duplicate entries of v on f collapsed to the deepest",
            "w_f(v)": "(p_f(v) / max_u p_f(u)) ** depth_weight_alpha; deepest vertex of the frame = 1",
            "n_pen(v)": "number of frames f with p_f(v) > 0",
        },
        "role": _ROLES[weighting],
        "units": _UNITS[neuron_mode],
        "no_estimate": "vertices with n_pen = 0, or whose mean is NaN, are absent",
    }


def _require_int64_keys(touch_keys, where: str) -> np.ndarray:
    keys = np.asarray(touch_keys)
    if keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype.kind not in ("i", "u"):
        raise ValueError(f"{where}: touch_keys must be an integer (T, 3) array, got "
                         f"{keys.dtype} {keys.shape}.")
    keys = keys.astype(np.int64)
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError(f"{where}: duplicate touch UIDs in touch_keys.")
    if keys.size and int(keys.min()) < 0:
        raise ValueError(f"{where}: negative touch UID component.")
    return keys


def _validate_layout(arrays: dict, where: str) -> None:
    keys = arrays["touch_keys"]
    n_t = len(keys)
    off = arrays["offsets"]
    if off.shape != (n_t + 1,) or off[0] != 0 or np.any(np.diff(off) < 0):
        raise ValueError(f"{where}: offsets must be ({n_t + 1},), start at 0, non-decreasing.")
    n = int(off[-1])
    for name in ("vertex_index", "value", "n_penetrating_frames"):
        if arrays[name].shape != (n,):
            raise ValueError(f"{where}: {name} has shape {arrays[name].shape}, expected ({n},).")
    for name in ("touch_gesture_type", "touch_n_frames"):
        if arrays[name].shape != (n_t,):
            raise ValueError(f"{where}: {name} has shape {arrays[name].shape}, expected ({n_t},).")
    if n and int(arrays["n_penetrating_frames"].min()) < 1:
        raise ValueError(f"{where}: an entry has n_penetrating_frames < 1.")
    if np.isnan(arrays["value"]).any():
        raise ValueError(f"{where}: NaN value; a vertex without estimate must be absent.")


def write_touch_rf_store(
    path: Path,
    *,
    statistic: str,
    weighting: str,
    touch_keys,
    touch_gesture_type,
    touch_n_frames,
    offsets,
    vertex_index,
    value,
    n_penetrating_frames,
    provenance: dict,
) -> None:
    """Validate and write one store. ``provenance`` must carry ``session_id``,
    ``neuron_mode``, ``mesh`` (with ``n_vertices``) and the run's estimator keys;
    the variant's definition is added here."""
    path = Path(path)
    expected_name = single_touch_rf_store_filename(statistic, weighting)
    if path.name != expected_name:
        raise ValueError(f"write_touch_rf_store: {path.name!r} must be named {expected_name!r}.")
    for key in ("session_id", "neuron_mode", "mesh"):
        if key not in provenance:
            raise ValueError(f"write_touch_rf_store: provenance lacks {key!r}.")
    n_vertices = int(provenance["mesh"]["n_vertices"])
    arrays = {
        "touch_keys": _require_int64_keys(touch_keys, str(path)),
        "touch_gesture_type": np.asarray(touch_gesture_type, dtype=str),
        "touch_n_frames": np.asarray(touch_n_frames, dtype=np.int64),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "vertex_index": np.asarray(vertex_index, dtype=np.int32),
        "value": np.asarray(value, dtype=np.float64),
        "n_penetrating_frames": np.asarray(n_penetrating_frames, dtype=np.int32),
    }
    _validate_layout(arrays, str(path))
    vi = arrays["vertex_index"]
    if vi.size and (int(vi.min()) < 0 or int(vi.max()) >= n_vertices):
        raise ValueError(f"{path}: vertex_index outside [0, {n_vertices}).")
    metadata = {
        "format": STORE_FORMAT,
        **provenance,
        "definition": variant_definition(statistic, weighting, provenance["neuron_mode"]),
        "touch_uid": "(block_order_id, trial_id, single_touch_id) from the prepared session CSV",
        "n_touches": int(len(arrays["touch_keys"])),
    }
    arrays["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _store_path(session_dir: Path, statistic: str, weighting: str) -> Path:
    path = Path(session_dir) / single_touch_rf_store_filename(statistic, weighting)
    if not path.is_file():
        raise FileNotFoundError(
            f"Per-touch RF store not found: {path}. Run 'spatial_map_single_touch'."
        )
    return path


def _read(path: Path) -> Tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        missing = set(_ARRAY_KEYS) - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}.")
        arrays = {k: z[k] for k in _ARRAY_KEYS}
    meta = json.loads(str(arrays.pop("metadata")))
    if meta.get("format") != STORE_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r}, expected {STORE_FORMAT!r}.")
    arrays["touch_keys"] = _require_int64_keys(arrays["touch_keys"], str(path))
    _validate_layout(arrays, str(path))
    return arrays, meta


def _check_variant(meta: dict, path: Path, statistic: str, weighting: str) -> None:
    d = meta["definition"]
    if (d["statistic"], d["weighting"]) != (statistic, weighting):
        raise ValueError(f"{path}: holds {d['statistic']}/{d['weighting']}, "
                         f"asked for {statistic}/{weighting}.")
    if meta["session_id"] != Path(path).parent.name:
        raise ValueError(f"{path}: session_id {meta['session_id']!r} does not match its folder.")


def read_store_metadata(session_dir: Path, statistic: str, weighting: str) -> dict:
    """The JSON metadata of one store."""
    path = _store_path(session_dir, statistic, weighting)
    _, meta = _read(path)
    _check_variant(meta, path, statistic, weighting)
    return meta


def _uid(touch_uid) -> TouchUID:
    if (not isinstance(touch_uid, tuple) or len(touch_uid) != 3
            or not all(isinstance(c, (int, np.integer)) and not isinstance(c, bool)
                       for c in touch_uid)):
        raise TypeError(
            f"touch_uid must be a tuple of three ints (block_order_id, trial_id, "
            f"single_touch_id), got {touch_uid!r}."
        )
    return tuple(int(c) for c in touch_uid)


def load_touch_rfs(
    session_dir: Path,
    statistic: str,
    weighting: str,
    touch_uids: Optional[Iterable[TouchUID]] = None,
) -> Dict[TouchUID, TouchRF]:
    """Bulk load: ``{touch_uid: TouchRF}`` for *touch_uids* (all touches if ``None``).

    *session_dir* is ``.../10_map_single_touch/<session_id>``. One file read
    for any number of touches. Raises ``KeyError`` naming every requested UID
    the store does not hold, and ``ValueError`` on a duplicate request.
    """
    path = _store_path(session_dir, statistic, weighting)
    arrays, meta = _read(path)
    _check_variant(meta, path, statistic, weighting)
    row_of = {tuple(int(c) for c in k): i for i, k in enumerate(arrays["touch_keys"])}
    if touch_uids is None:
        wanted = list(row_of)
    else:
        wanted = [_uid(u) for u in touch_uids]
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"load_touch_rfs: duplicate touch UIDs requested from {path}.")
        missing = [u for u in wanted if u not in row_of]
        if missing:
            raise KeyError(f"{path}: no touch with UID(s) {missing}.")
    off = arrays["offsets"]
    out: Dict[TouchUID, TouchRF] = {}
    for uid in wanted:
        r = row_of[uid]
        s = slice(int(off[r]), int(off[r + 1]))
        out[uid] = TouchRF(arrays["vertex_index"][s], arrays["value"][s],
                           arrays["n_penetrating_frames"][s])
    return out


def load_touch_rf(
    session_dir: Path, touch_uid: TouchUID, statistic: str, weighting: str,
) -> TouchRF:
    """One touch's map from ``session_dir`` (``.../10_map_single_touch/<session_id>``)."""
    return load_touch_rfs(session_dir, statistic, weighting, [touch_uid])[_uid(touch_uid)]

