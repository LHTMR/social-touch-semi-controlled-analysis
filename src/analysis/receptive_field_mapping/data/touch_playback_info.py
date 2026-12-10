"""Qt-free data helpers of the Touch Playback Explorer: contact trimming, the per-touch RF map, and the info-panel record.

Contact definition (one, used for the playback range, the left view and the RF map)
-----------------------------------------------------------------------------------
A frame (1 kHz row) of a single touch is a **contact frame** when the interpolated contact depth field has at least one entry on it,
i.e. ``len(touch.frame_vertex_indices[i]) > 0``. This is the definition the loader documents ("a row without entries has no contact") and the
one ``_compute_touch_rf`` uses (it skips a frame without entries), so trimming to the first and last contact frame cannot change the RF map:
every frame cut away is a frame the map ignores anyway.

The feature table counts a *contact row* differently (``contact_area > 0``, ``analysis.touch_analytics.contact_rows``); those rows lie inside the
depth-field range (the depth field extends a few rows beyond them at both ends). The info panel shows both counts and names each.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from analysis.receptive_field_mapping.data.touch_playback_data import TouchEvent
from analysis.touch_analytics.single_touch.validity import valid_single_touch, velocity_of

#: Key of a single touch inside a session: (block_order_id as int, trial_id, single_touch_id).
TouchKey = Tuple[int, int, int]

LABEL_COLUMNS = ("speed_metadata", "contact_area_metadata", "force_metadata", "type_metadata")
SERIES_COLUMNS = LABEL_COLUMNS + ("gesture_type",)
TABLE_COLUMNS = (
    "touch_id", "neuron_id", "contact_type", "block_order_id", "trial_id", "single_touch_id", "touch_depth_along_normal", "touch_area",
    "n_contact_rows", "n_contact_frames", "tap_fall_speed", "stroke_contact_speed", "valid",
)
_NOT_LABELLED = "not labelled"


class NoContactError(ValueError):
    """A single touch without any contact frame (no entry of the interpolated depth field on any of its rows)."""


def touch_key(touch: TouchEvent) -> TouchKey:
    return (int(touch.block_order_id), int(touch.trial_id), int(touch.single_touch_id))


def touch_name(touch: TouchEvent) -> str:
    return f"block {touch.block_order_id}, trial {touch.trial_id}, single touch {touch.single_touch_id}"


def contact_frame_range(touch: TouchEvent) -> Tuple[int, int]:
    """(first, last) index of the contact frames of *touch*, both inclusive. Raises NoContactError when it has none."""
    has = np.fromiter((len(v) > 0 for v in touch.frame_vertex_indices), dtype=bool, count=len(touch.frame_vertex_indices))
    if not has.any():
        raise NoContactError(
            f"single touch ({touch_name(touch)}, {touch.gesture_type}) has no contact frame: none of its {len(has)} rows has an entry of the "
            f"interpolated contact depth field, so there is nothing to play back."
        )
    idx = np.flatnonzero(has)
    return int(idx[0]), int(idx[-1])


def trim_touch_to_contact(touch: TouchEvent) -> TouchEvent:
    """*touch* cut to ``[first contact frame, last contact frame]``; every per-frame field is sliced alike. Raises NoContactError."""
    first, last = contact_frame_range(touch)
    sl = slice(first, last + 1)
    return dataclasses.replace(
        touch,
        frame_contact_pts=None if touch.frame_contact_pts is None else touch.frame_contact_pts[sl],
        frame_vertex_indices=touch.frame_vertex_indices[sl],
        frame_depths=touch.frame_depths[sl],
        frame_is_measured=None if touch.frame_is_measured is None else touch.frame_is_measured[sl],
        frame_spikes=touch.frame_spikes[sl],
        frame_iff=touch.frame_iff[sl],
    )


def touch_rf_map(touch: TouchEvent, n_vertices: int, depth_weight_alpha: float) -> np.ndarray:
    """The depth-weighted mean IFF map (``mean_depthw``, Hz) of *touch* as an ``(n_vertices,)`` array, NaN = no estimate.

    Computed by the pipeline's own function (``_compute_touch_rf`` of the ``spatial_map_single_touch`` stage, neuron mode ``iff``), whose
    ``mean_pairs`` are what the stage writes to ``single_touch_rf_mean_depthw.npz``.
    """
    from analysis.receptive_field_mapping.pipelines.rf_single_touch_pipeline import _compute_touch_rf

    maps = _compute_touch_rf(touch, n_vertices, "iff", depth_weight_alpha)
    out = np.full(n_vertices, np.nan, dtype=np.float64)
    if maps.mean_pairs:
        idx = np.array([i for i, _ in maps.mean_pairs], dtype=np.int64)
        out[idx] = np.array([v for _, v in maps.mean_pairs], dtype=np.float64)
    return out


def load_neuron_labels(path: Path) -> Dict[str, str]:
    """``{study id: 'N<k>'}`` from configs/neuron_labels.yaml (key ``neuron_labels``). Raises unless it holds exactly N1..N11, each study id once."""
    data = YAML(typ="rt").load(Path(path).read_text(encoding="utf-8"))
    if "neuron_labels" not in data:
        raise ValueError(f"{path}: key 'neuron_labels' missing")
    labels = {str(k): str(v) for k, v in data["neuron_labels"].items()}
    expected = {f"N{k}" for k in range(1, 12)}
    if set(labels) != expected or len(set(labels.values())) != 11:
        raise ValueError(f"{path}: neuron_labels must map N1..N11 to 11 distinct study ids, got {labels}")
    return {study: label for label, study in labels.items()}


@dataclass(frozen=True)
class SingleTouchInfo:
    touch_id: str
    neuron_label: str
    contact_type: str                # 'tap' | 'stroke' (feature table)
    speed_label: object              # protocol velocity label (series CSV speed_metadata), None when the CSV holds none
    area_label: Optional[str]        # protocol area label (contact_area_metadata)
    depth_label: Optional[str]       # protocol depth label (force_metadata)
    type_label: Optional[str]        # type_metadata
    velocity_mm_s: float             # tap fall speed | stroke contact speed (NaN when undefined)
    depth_mm: float                  # mean depth along the skin normal over the contact rows
    area_mm2: float
    n_contact_rows: int              # rows with contact_area > 0 (feature table)
    n_contact_frames: int            # Kinect frames in contact (feature table)
    valid: bool
    # False: a single touch of a gesture type outside the analysis table's scope (e.g. stroke_unknown): played and labelled, but it has no table row, so
    # no measured values and no validity (the numeric fields are NaN / 0 and are never shown).
    in_table: bool = True
    gesture_type: Optional[str] = None
    # Set when the single touch is listed under excluded_single_touches of the table settings: the configured reason (shown in the banner).
    excluded_reason: Optional[str] = None


def _label_of(group: pd.Series, name: str):
    values = group.dropna().unique()
    if len(values) > 1:
        raise ValueError(f"single touch carries several {name} values {list(values)}; a protocol label must be constant within a single touch")
    return values[0] if len(values) else None


def excluded_keys_of_session(table_cfg, session_id: str, series_csv: Path) -> Dict[TouchKey, Tuple[str, str]]:
    """(block, trial, id) -> (touch_id, reason) of the single touches of *session_id* listed under ``excluded_single_touches`` of the table settings.

    The mapping is the table builder's own: ``touches_of_session`` (touch_id = ``<neuron>_<contact type>_<row in the touch summary CSV>``). A listed
    touch that is not a summary row of the session raises."""
    from analysis.touch_analytics.single_touch.session_io import resolve_data_root, session_files, touches_of_session

    neuron = session_id.split("_", 1)[1]
    listed = {x.touch_id: x.reason for x in table_cfg.excluded_single_touches if x.touch_id.split("_")[0] == neuron}
    if not listed:
        return {}
    files = session_files(table_cfg, resolve_data_root(table_cfg), neuron)
    if Path(files.series) != Path(series_csv):
        raise ValueError(f"series of the table settings {files.series} is not the viewer's series {series_csv}")
    touches = touches_of_session(table_cfg, files).set_index("touch_id")
    missing = sorted(set(listed) - set(touches.index))
    if missing:
        raise ValueError(f"{files.summary}: excluded single touches {missing} are not summary rows")
    return {
        (int(touches.loc[t, "block_order_id"]), int(touches.loc[t, "trial_id"]), int(touches.loc[t, "single_touch_id"])): (t, reason)
        for t, reason in listed.items()
    }


def load_touch_infos(
    session_id: str, series_csv: Path, table_csv: Path, neuron_label: str, table_gesture_types: Sequence[str],
    *, excluded: Mapping[TouchKey, Tuple[str, str]],
) -> Dict[TouchKey, SingleTouchInfo]:
    """Info of every single touch of *session_id*: measured values from the single-touch table, protocol labels from the series CSV.

    *table_gesture_types* are the gesture types the table builder keeps (``tap_gesture_types`` + ``stroke_gesture_types`` of the single-touch table
    config). A single touch of one of these types must be in the table (else raises); a single touch of any other type (e.g. ``stroke_unknown``)
    is by design not in it and gets an ``in_table=False`` info that carries its protocol labels only.

    *excluded* maps (block, trial, id) to (touch_id, reason) of the single touches the table settings exclude by configuration (see
    ``excluded_keys_of_session``). Each must be in the series and absent from the table (else raises); it is played and flagged with its reason.

    Raises when the table lacks a column or holds no row of the session, when its ``valid`` column disagrees with the pipeline's validity rule, or
    when a protocol label varies inside one single touch.
    """
    table = pd.read_csv(table_csv, dtype={"block_order_id": str})
    missing = [c for c in TABLE_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{table_csv}: columns missing {missing}")
    neuron = session_id.split("_", 1)[1]
    table = table[table.neuron_id == neuron].reset_index(drop=True)
    if table.empty:
        raise ValueError(f"{table_csv}: no single touch of neuron {neuron} (session {session_id})")
    rule = valid_single_touch(table)
    if not (rule.to_numpy() == table["valid"].astype(bool).to_numpy()).all():
        raise ValueError(f"{table_csv}: the 'valid' column disagrees with the pipeline's validity rule (depth, area, velocity > 0)")
    velocity = velocity_of(table)

    key_cols = ["block_order_id", "trial_id", "single_touch_id"]
    series = pd.read_csv(series_csv, usecols=key_cols + list(SERIES_COLUMNS), dtype={"block_order_id": str})
    series = series[(series.trial_id > 0) & (series.single_touch_id > 0)]
    series["block_order_id"] = series["block_order_id"].astype(int)
    grouped = series.groupby(key_cols, sort=False)
    labels = {key: {c: _label_of(g[c], c) for c in SERIES_COLUMNS} for key, g in grouped}

    infos: Dict[TouchKey, SingleTouchInfo] = {}
    for i, row in table.iterrows():
        key = (int(row.block_order_id), int(row.trial_id), int(row.single_touch_id))
        if key not in labels:
            raise ValueError(f"{series_csv}: no rows for single touch {row.touch_id} {key} of the table")
        lab = labels[key]
        infos[key] = SingleTouchInfo(
            touch_id=str(row.touch_id), neuron_label=neuron_label, contact_type=str(row.contact_type),
            speed_label=lab["speed_metadata"], area_label=lab["contact_area_metadata"], depth_label=lab["force_metadata"],
            type_label=lab["type_metadata"], velocity_mm_s=float(velocity.iloc[i]) if pd.notna(velocity.iloc[i]) else float("nan"),
            depth_mm=float(row.touch_depth_along_normal), area_mm2=float(row.touch_area),
            n_contact_rows=int(row.n_contact_rows), n_contact_frames=int(row.n_contact_frames), valid=bool(row["valid"]),
        )
    for key, (excluded_id, reason) in excluded.items():
        if key in infos:
            raise ValueError(f"{table_csv}: single touch {excluded_id} {key} is excluded by configuration but is in the single-touch table")
        if key not in labels:
            raise ValueError(f"{series_csv}: no rows for the excluded single touch {excluded_id} {key}")
        lab = labels[key]
        infos[key] = SingleTouchInfo(
            touch_id=excluded_id, neuron_label=neuron_label, contact_type=str(excluded_id.split("_")[1]),
            speed_label=lab["speed_metadata"], area_label=lab["contact_area_metadata"], depth_label=lab["force_metadata"], type_label=lab["type_metadata"],
            velocity_mm_s=float("nan"), depth_mm=float("nan"), area_mm2=float("nan"), n_contact_rows=0, n_contact_frames=0, valid=False,
            in_table=False, gesture_type=str(lab["gesture_type"]), excluded_reason=reason,
        )
    for key, lab in labels.items():
        if key in infos:
            continue
        gesture = lab["gesture_type"]
        if gesture in table_gesture_types:
            raise ValueError(
                f"{series_csv}: single touch {key} of gesture type {gesture!r} is in the playback data but not in the single-touch table {table_csv}; "
                f"only types outside {sorted(table_gesture_types)} may be absent"
            )
        infos[key] = SingleTouchInfo(
            touch_id=f"{neuron}_{gesture}_{key[0]}-{key[1]}-{key[2]}", neuron_label=neuron_label, contact_type=str(gesture),
            speed_label=lab["speed_metadata"], area_label=lab["contact_area_metadata"], depth_label=lab["force_metadata"], type_label=lab["type_metadata"],
            velocity_mm_s=float("nan"), depth_mm=float("nan"), area_mm2=float("nan"), n_contact_rows=0, n_contact_frames=0, valid=False,
            in_table=False, gesture_type=str(gesture),
        )
    return infos


def not_in_analysis_banner(info: SingleTouchInfo) -> str:
    if info.excluded_reason is not None:
        return f"NOT IN THE ANALYSIS: excluded by configuration - {info.excluded_reason}"
    reason = "stroke direction unknown" if info.gesture_type == "stroke_unknown" else f"gesture type {info.gesture_type!r} is outside the analysis table"
    return f"NOT IN THE ANALYSIS: {reason}"


OUTWARD_NEIGHBOURS = 30        # k of the local plane fit at a touched vertex
OUTWARD_MAX_PATCHES = 2000     # touched vertices sampled (evenly) for the mean normal
OUTWARD_MIN_CONVEXITY = 0.1    # |correlation| of height against squared distance from the scan centre that fixes the outward sign
OUTWARD_MIN_ALIGNMENT = 0.5    # the mean touched normal must agree with the scan's overall outward normal at least this much


def outward_view(vertices: np.ndarray, touched_vertex_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Default camera of the 3-D views: (outward normal, view-up, alignment) from the session's own geometry.

    The hand approaches the skin from the outward side (penetration depth is measured into the skin, along -normal), so the camera belongs on the
    outward side of the region the session's contacts touch. The scans are open surface patches (a forearm seen from one side), without faces or
    normals here, so:

    * overall normal = smallest-variance principal axis of all vertices; its outward sign is the one under which height above the fitted plane
      falls with squared in-plane distance from the centre (a convex skin bulges towards the outside); a scan without that curvature raises;
    * mean outward normal of the touched vertices = the mean of local plane normals (k nearest vertices of each touched vertex, sampled), each
      oriented to the overall outward side;
    * view-up = the scan's longest in-plane axis, with its component along the normal removed.

    ``alignment`` is the dot product of the mean touched normal with the overall outward normal; it must exceed OUTWARD_MIN_ALIGNMENT.
    """
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=np.float64)
    ids = np.unique(np.asarray(touched_vertex_ids, dtype=np.int64))
    if len(ids) < 3:
        raise ValueError(f"outward_view: {len(ids)} touched vertices, at least 3 are needed to define a surface normal")
    if ids.min() < 0 or ids.max() >= len(vertices):
        raise ValueError("outward_view: touched vertex id outside the forearm vertex array")
    centre = vertices.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((vertices - centre).T))
    overall, long_axis = axes[:, 0], axes[:, 2]
    rel = vertices - centre
    height = rel @ overall
    inplane_sq = ((rel - np.outer(height, overall)) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):    # a perfectly flat scan has constant height: correlation NaN, rejected below
        convexity = float(np.corrcoef(height, inplane_sq)[0, 1])
    if not np.isfinite(convexity) or abs(convexity) < OUTWARD_MIN_CONVEXITY:
        raise ValueError(f"outward_view: the scan shows no convex curvature (correlation {convexity:.2f}); its outward side is undefined")
    if convexity > 0:          # height rises towards the rim: the chosen sign points inward
        overall = -overall
    sample = ids[np.linspace(0, len(ids) - 1, min(len(ids), OUTWARD_MAX_PATCHES)).astype(np.int64)]
    k = min(OUTWARD_NEIGHBOURS, len(vertices))
    _, neighbours = cKDTree(vertices).query(vertices[sample], k=k)
    patches = vertices[neighbours]                                   # (m, k, 3)
    patches = patches - patches.mean(axis=1, keepdims=True)
    local = np.linalg.eigh(np.einsum("mki,mkj->mij", patches, patches))[1][:, :, 0]   # (m, 3) smallest-variance axis of each patch
    local = local * np.sign(local @ overall)[:, None]
    mean = local.mean(axis=0)
    mean /= np.linalg.norm(mean)
    alignment = float(mean @ overall)
    if alignment <= OUTWARD_MIN_ALIGNMENT:
        raise ValueError(f"outward_view: mean touched normal and overall outward normal disagree (alignment {alignment:.2f})")
    up = long_axis - mean * float(long_axis @ mean)
    up /= np.linalg.norm(up)
    if up[np.argmax(np.abs(up))] < 0:
        up = -up
    return mean, up, alignment


def _num(value: float, fmt: str) -> str:
    return "undefined" if not np.isfinite(value) else format(value, fmt)


def _label(value) -> str:
    return _NOT_LABELLED if value is None else str(value)


def info_text(info: SingleTouchInfo, touch: TouchEvent, n_contact_frames_played: Optional[int], rf_map: Optional[np.ndarray]) -> str:
    """Plain text of the info panel for *touch*. ``n_contact_frames_played`` None = the touch has no contact frame."""
    if not info.in_table:
        none = "\u2014 (not measured in the analysis table)"
        lines = [
            not_in_analysis_banner(info),
            "",
            f"Neuron {info.neuron_label}   single touch {info.touch_id}",
            f"Block {touch.block_order_id}, trial {touch.trial_id}, single touch {touch.single_touch_id}",
            f"Gesture type: {touch.gesture_type}",
            "",
            "Protocol labels (instructed)",
            f"  velocity label: {_label(info.speed_label)}",
            f"  depth label: {_label(info.depth_label)}",
            f"  area label: {_label(info.area_label)}",
            f"  type label: {_label(info.type_label)}",
            "",
            "Measured values (analysis table)",
            f"  velocity: {none}",
            f"  depth: {none}",
            f"  area: {none}",
            f"  valid: {none}",
            "",
            "Duration",
            "  NO CONTACT FRAME: nothing to play back" if n_contact_frames_played is None
            else f"  {n_contact_frames_played} contact frames (1 kHz rows with contact points) = {n_contact_frames_played} ms",
        ]
        if rf_map is not None:
            est = np.isfinite(rf_map)
            lines += ["", "RF map of this single touch (depth-weighted mean IFF)"]
            lines.append(f"  {int(est.sum())} vertices with an estimate" + (f", maximum {np.nanmax(rf_map):.1f} Hz" if est.any() else ""))
        return "\n".join(lines)
    vel_name = "tap fall speed" if info.contact_type == "tap" else "stroke contact speed"
    lines = [
        f"Neuron {info.neuron_label}   single touch {info.touch_id}",
        f"Block {touch.block_order_id}, trial {touch.trial_id}, single touch {touch.single_touch_id}",
        f"Contact type: {info.contact_type} ({touch.gesture_type})",
        "",
        "Protocol labels (instructed)",
        f"  velocity label: {_label(info.speed_label)}",
        f"  depth label: {_label(info.depth_label)}",
        f"  area label: {_label(info.area_label)}",
        f"  type label: {_label(info.type_label)}",
        "",
        "Measured values (used by the analysis)",
        f"  velocity ({vel_name}): {_num(info.velocity_mm_s, '.1f')} mm/s",
        f"  depth (along the skin normal, mean over contact rows): {_num(info.depth_mm, '.2f')} mm",
        f"  area (mean over contact rows): {_num(info.area_mm2, '.1f')} mm²",
        f"  valid (depth, area and velocity all > 0): {'yes' if info.valid else 'NO'}",
        "",
        "Duration",
    ]
    if n_contact_frames_played is None:
        lines.append("  NO CONTACT FRAME: nothing to play back")
    else:
        lines.append(f"  {n_contact_frames_played} contact frames (1 kHz rows with contact points) = {n_contact_frames_played} ms")
    lines.append(f"  feature table: {info.n_contact_rows} contact rows (contact area > 0), {info.n_contact_frames} Kinect frames in contact")
    if rf_map is not None:
        est = np.isfinite(rf_map)
        lines += ["", "RF map of this single touch (depth-weighted mean IFF)"]
        lines.append(f"  {int(est.sum())} vertices with an estimate" + (f", maximum {np.nanmax(rf_map):.1f} Hz" if est.any() else ""))
    return "\n".join(lines)


def timeline_series(touch: TouchEvent) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Native-rate signals of a (trimmed) single touch for the time-series plot, x in ms from its first frame (1 kHz rows, 1 row = 1 ms).

    Returns ``(t_depth_ms, depth_mm, t_iff_ms, iff_hz)``, nothing resampled:

    * depth: one sample per **Kinect-measured** frame (a frame with at least one entry whose ``is_measured`` flag is True), the deepest penetration
      of that frame in mm (``frame_penetration_mm`` quantity of the 3D depth view: the interpolated depth field's ``signed_depth_mm`` negated once by
      ``penetration_from_signed_mm``). Interpolated rows between Kinect frames are not plotted.
    * IFF: every row, ``Nerve_freq`` as the pipeline carries it (``frame_iff``), untouched.
    """
    from analysis.receptive_field_mapping.data.contact_depth_field_io import penetration_from_signed_mm

    if touch.frame_is_measured is None:
        raise ValueError("timeline_series: the touch was read without is_measured flags")
    t_depth, depth = [], []
    for i, (signed, measured) in enumerate(zip(touch.frame_depths, touch.frame_is_measured)):
        measured = np.asarray(measured, dtype=bool)
        if measured.any():
            t_depth.append(i)
            depth.append(float(penetration_from_signed_mm(np.asarray(signed)[measured]).max()))
    n = len(touch.frame_iff)
    return (np.asarray(t_depth, dtype=np.float64), np.asarray(depth, dtype=np.float64),
            np.arange(n, dtype=np.float64), np.asarray(touch.frame_iff, dtype=np.float64))
