"""Frame table of the strokes: the input of the touch-level encoding model.

Built from the 1 kHz series ``<sid>_series_augmented.csv`` (design 4.1).
Strokes only. For every usable stroke the table keeps the 1 kHz rows (contact
position in the session's stroke plane, contact area, spikes) and one row of
per-touch covariates; :func:`bin_design` cuts them into spike-count bins for a
given response lag.

Definitions
-----------
* **Stroke plane**: principal axes of all tracked stroke contact positions of
  the session (assumption A-1). ``u`` runs along the strokes (first axis), ``v``
  across (second axis). The sign of each axis is fixed by making its largest
  component positive. The RMS distance of the positions to the plane is reported
  and raises above ``max_out_of_plane_rms_mm``.
* **Tracked row**: ``contact_detected == 1`` with a finite contact location.
* **Speed** of a stroke: mean ``hand_velocity_amplitude`` over the rows with
  ``contact_detected == 1`` (the design's choice; equal to
  ``hand_speed_mm_s_contact`` of the touch table, which is asserted). It is the
  speed of the tracked hand marker. ``z = log2(speed / speed_reference)``.
* **Footprint**: ``rho^2 = contact_area / (4 pi)`` per row (assumption A-2). The
  tracker reports no area on 2 to 11 % of the contact rows; on a tracked row
  without an area the value is interpolated linearly in time between the
  neighbouring rows of the same stroke that have one (held constant before the
  first and after the last). The number of such rows is carried per stroke
  (``n_area_filled_rows``); a stroke with no area at all is dropped and counted.
* **Direction**: ``motion`` is the unit vector, in the plane, from the mean
  position of the first third of the tracked rows to that of the last third;
  ``direction`` is the sign of its ``u`` component.
* **Contact-size score**: mean of the within-contactor z-scores of the stroke's
  mean contact area and mean contact depth (they are one dimension).
* **Bins**: a stroke of ``n`` rows gives ``n // bin`` bins from its first row;
  bin ``k`` covers rows ``[k * bin, (k + 1) * bin)`` and is located at its
  centre row. For a lag ``tau`` the position is read ``tau`` rows earlier. A bin
  whose lagged row is a row of the same stroke without contact
  (``contact_detected == 0``) is an *off* bin: the model gives it the baseline
  rate only. A bin whose lagged row is a tracker dropout (contact detected, no
  location) is *excluded* from the likelihood: what the skin received then is
  not known. One kind of dropout is bridged first: a run of at most
  ``max_bridged_dropout_ms`` rows with a tracked row on each side in the same
  gap-free run (in the recordings: the single video frame lost at each
  reversal) gets its position and area by linear interpolation between the two.
  ``n_bridged_runs`` / ``n_bridged_rows`` count them and ``bridged_spike_share``
  is the share of the session's stroke spikes that fall on bridged rows. A
  dropout that cannot be bridged follows ``unbridgeable_dropout``: ``exclude``
  (its bins leave the likelihood; ``n_unbridged_runs`` / ``n_unbridged_rows``
  count them) or ``raise``. The lagged row may lie before the first row of the stroke: real
  strokes are segmented from contact to contact (the hand reverses without
  leaving the skin), so the position ``tau`` earlier is then that of the
  preceding stroke. It is read from there when the 1 kHz rows run without a gap
  back to it (``run_start``); a bin whose lagged row lies before that is
  excluded too.

Parity: every usable stroke must be in the touch table
(:func:`analysis.rf_drivers.io.touch_table.load_touch_table`) with the same row
count, contact-row count, spike count, speed and labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy import ndarray

from analysis.pipeline.shared_constants import NERVE_SPIKE_COL, TOUCH_ID_COLS
from analysis.rf_drivers.encoding_config import FrameSettings
from analysis.rf_drivers.io.touch_table import (
    GESTURE_TYPE_LABELS,
    INSTRUCTED_CONTACTORS,
    INSTRUCTED_FORCES,
    INSTRUCTED_SPEEDS_CM_S,
    SAMPLING_RATE_HZ,
)

logger = logging.getLogger(__name__)

LOCATION_COLUMNS: tuple[str, ...] = ("contact_location_x", "contact_location_y", "contact_location_z")

#: Columns read from the series CSV.
FRAME_SERIES_COLUMNS: tuple[str, ...] = (
    "time", *TOUCH_ID_COLS, "type_metadata", "speed_metadata", "contact_area_metadata",
    "force_metadata", "gesture_type", "contact_detected", *LOCATION_COLUMNS, "contact_depth",
    "contact_area", "hand_velocity_amplitude", NERVE_SPIKE_COL,
)

STROKE_TABLE_COLUMNS: tuple[str, ...] = (
    *TOUCH_ID_COLS, "trial", "speed_instructed_cm_s", "contactor_instructed", "force_instructed",
    "gesture_type", "n_rows", "n_contact_rows", "n_tracked_rows", "n_area_filled_rows", "n_bins",
    "spike_count", "spikes_in_bins", "speed_mm_s", "z_speed", "direction", "motion_u", "motion_v",
    "path_speed_mm_s", "mean_v_mm", "span_u_mm", "contact_area_mm2", "contact_depth_mm",
    "rho_median_mm", "contact_size_score", "row_start", "row_stop", "bin_start",
)

DROP_REASONS: tuple[str, ...] = ("too_few_tracked_rows", "no_contact_area", "too_few_bins")

_SPEED_PARITY_RTOL = 1e-9


@dataclass(frozen=True)
class StrokeFrames:
    """1 kHz rows and per-stroke covariates of the usable strokes of one session."""

    session_id: str
    bin_width_ms: int
    strokes: pd.DataFrame      # STROKE_TABLE_COLUMNS, one row per usable stroke, in file order
    uv: ndarray                # (N, 2) position in the stroke plane, mm; NaN where not tracked
    tracked: ndarray           # (N,) bool
    contact: ndarray           # (N,) bool: contact_detected == 1 (tracked or not)
    run_start: ndarray         # (N,) first row of the gap-free 1 kHz run of stroke rows each row belongs to
    n_bridged_rows: int        # dropout rows whose position was interpolated (they count as tracked)
    n_bridged_runs: int        # number of bridged dropouts (lost video frames)
    bridged_spike_share: float  # spikes on bridged rows / spikes on all stroke rows
    n_unbridged_runs: int      # dropouts left out of the likelihood (rule 'exclude')
    n_unbridged_rows: int
    area_mm2: ndarray          # (N,) contact area on tracked rows (gaps filled); NaN elsewhere
    spikes: ndarray            # (N,) spikes per 1 kHz row (0 / 1)
    plane_origin: ndarray      # (3,)
    plane_axes: ndarray        # (2, 3): u and v unit vectors
    out_of_plane_rms_mm: float
    dropped: pd.DataFrame      # touch key + reason, strokes not used
    counts: ndarray            # (n_bins_total,) spike count of every bin, strokes concatenated

    @property
    def n_strokes(self) -> int:
        return len(self.strokes)

    @property
    def n_bins(self) -> int:
        return int(self.strokes["n_bins"].sum())


@dataclass(frozen=True)
class BinDesign:
    """Geometry of the bins for one lag. ``bin_index`` addresses the session's bin vector."""

    lag_ms: int
    bin_index: ndarray         # (K,) driven bins: lagged row is a tracked row
    stroke: ndarray            # (K,) stroke row of each driven bin
    u: ndarray                 # (K,) lagged position, mm
    v: ndarray
    rho2: ndarray              # (K,) footprint variance at the lagged row, mm^2
    off_bin_index: ndarray     # bins that receive the baseline only (lagged row without contact)
    off_stroke: ndarray
    excluded_bin_index: ndarray  # bins left out of the likelihood (tracker dropout, or before the stroke)
    n_bins_total: int


def read_stroke_series(series_csv_path: Path) -> pd.DataFrame:
    """Read the columns of :data:`FRAME_SERIES_COLUMNS` for the stroke rows of a session."""
    series_csv_path = Path(series_csv_path)
    if not series_csv_path.is_file():
        raise FileNotFoundError(f"Series CSV not found: {series_csv_path}")
    header = pd.read_csv(series_csv_path, nrows=0).columns
    missing = [c for c in FRAME_SERIES_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{series_csv_path}: missing column(s) {missing}.")
    df = pd.read_csv(series_csv_path, usecols=list(FRAME_SERIES_COLUMNS), low_memory=False)
    if df["type_metadata"].isna().any():
        raise ValueError(f"{series_csv_path}: type_metadata has missing values.")
    strokes = df.loc[df["type_metadata"] == "stroke"].reset_index(drop=True)
    if len(strokes) == 0:
        raise ValueError(f"{series_csv_path}: no stroke row.")
    return strokes


def _require_subset(values: ndarray, allowed: tuple, where: str) -> None:
    unknown = sorted(set(np.unique(values).tolist()) - set(allowed), key=str)
    if unknown:
        raise ValueError(f"{where}: unknown value(s) {unknown}; expected a subset of {allowed}.")


def _fill_area(area: ndarray, tracked: ndarray) -> tuple[ndarray, int]:
    """Area on the tracked rows of one stroke, gaps interpolated in time. NaN elsewhere."""
    if np.any(tracked & np.isfinite(area) & (area <= 0)):
        raise ValueError("A tracked contact row reports a contact area <= 0.")
    have = tracked & np.isfinite(area)
    need = tracked & ~have
    filled = np.full(len(area), np.nan)
    filled[have] = area[have]
    if need.any() and have.any():
        rows = np.arange(len(area))
        filled[need] = np.interp(rows[need], rows[have], area[have])
    return filled, int(need.sum())


def _within_group_z(values: ndarray, groups: ndarray, where: str) -> ndarray:
    """Z-score of *values* inside each group. A group of a single stroke raises: it has no scale."""
    out = np.zeros(len(values))
    for group in np.unique(groups):
        member = groups == group
        if member.sum() == 1:
            raise ValueError(f"{where}: {group!r} holds a single stroke; its within-group score is undefined.")
        sd = values[member].std()
        if not sd > 0:
            raise ValueError(f"{where}: no variation among the {int(member.sum())} strokes of {group!r}.")
        out[member] = (values[member] - values[member].mean()) / sd
    return out


def build_stroke_frames(
    series: pd.DataFrame, *, session_id: str, settings: FrameSettings, touch_table: pd.DataFrame,
) -> StrokeFrames:
    """Validate the stroke rows of a session and build its :class:`StrokeFrames`.

    *series* is the output of :func:`read_stroke_series`; *touch_table* the
    session's validated per-touch table, against which every stroke is checked.
    """
    where = f"{session_id} stroke frames"
    missing = [c for c in FRAME_SERIES_COLUMNS if c not in series.columns]
    if missing:
        raise ValueError(f"{where}: missing column(s) {missing}.")
    keys = list(TOUCH_ID_COLS)
    required = ["time", *keys, "speed_metadata", "contact_area_metadata", "force_metadata",
                "gesture_type", "contact_detected", "hand_velocity_amplitude", NERVE_SPIKE_COL]
    for column in required:
        if series[column].isna().any():
            raise ValueError(f"{where}: column {column!r} has {int(series[column].isna().sum())} missing value(s).")
    if (series["type_metadata"] != "stroke").any():
        raise ValueError(f"{where}: non-stroke rows were passed.")
    key_values = series[keys].to_numpy(dtype=np.float64)
    if np.any(key_values != np.round(key_values)):
        raise ValueError(f"{where}: touch key columns are not integer-valued.")
    key_values = key_values.astype(np.int64)
    _require_subset(series["speed_metadata"].to_numpy(), INSTRUCTED_SPEEDS_CM_S, f"{where} speed_metadata")
    _require_subset(series["contact_area_metadata"].to_numpy(), INSTRUCTED_CONTACTORS,
                    f"{where} contact_area_metadata")
    _require_subset(series["force_metadata"].to_numpy(), INSTRUCTED_FORCES, f"{where} force_metadata")
    _require_subset(series["gesture_type"].to_numpy(), GESTURE_TYPE_LABELS[1:], f"{where} gesture_type")
    _require_subset(series["contact_detected"].to_numpy(), (0, 1), f"{where} contact_detected")
    _require_subset(series[NERVE_SPIKE_COL].to_numpy(), (0, 1), f"{where} {NERVE_SPIKE_COL}")

    # -- strokes are contiguous runs of rows -------------------------------
    change = np.any(key_values[1:] != key_values[:-1], axis=1)
    starts = np.concatenate([[0], np.flatnonzero(change) + 1])
    stops = np.concatenate([starts[1:], [len(series)]])
    run_keys = [tuple(k) for k in key_values[starts]]
    if len(set(run_keys)) != len(run_keys):
        raise ValueError(f"{where}: the rows of a stroke are not contiguous in the file.")
    time = series["time"].to_numpy(dtype=np.float64)
    span = time[stops - 1] - time[starts]
    off = np.abs(span - (stops - starts - 1) / SAMPLING_RATE_HZ) > 2e-3
    if off.any():
        raise ValueError(f"{where}: {int(off.sum())} stroke(s) are not contiguous 1 kHz (first: {run_keys[int(np.argmax(off))]}).")

    # Gap-free runs of 1 kHz rows across consecutive strokes (a tap or a pause between two strokes breaks one).
    gap = np.abs(np.diff(time) - 1.0 / SAMPLING_RATE_HZ) > 0.5 / SAMPLING_RATE_HZ
    run_start = np.concatenate([[0], np.flatnonzero(gap) + 1])[np.concatenate([[0], np.cumsum(gap)])]

    contact = series["contact_detected"].to_numpy() == 1
    xyz = series[list(LOCATION_COLUMNS)].to_numpy(dtype=np.float64)
    located = np.isfinite(xyz).all(axis=1)
    tracked = contact & located
    if not tracked.any():
        raise ValueError(f"{where}: no contact row carries a contact location.")
    n_contact_without_location = int((contact & ~located).sum())

    # -- stroke plane (assumption A-1) ---------------------------------------
    origin = xyz[tracked].mean(axis=0)
    centred = xyz[tracked] - origin
    eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred / len(centred))
    axes = eigenvectors[:, ::-1].T[:2].copy()                     # largest variance first
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1.0
    out_of_plane_rms = float(np.sqrt(max(eigenvalues[0], 0.0)))
    if out_of_plane_rms > settings.max_out_of_plane_rms_mm:
        raise ValueError(
            f"{where}: stroke contact positions lie {out_of_plane_rms:.2f} mm RMS off their plane, "
            f"above {settings.max_out_of_plane_rms_mm} mm; a planar chart is not usable (assumption A-1).")
    uv = np.full((len(series), 2), np.nan)
    uv[tracked] = centred @ axes.T

    raw_area = series["contact_area"].to_numpy(dtype=np.float64).copy()
    # Bridge the short dropouts that have a tracked row on each side in the same gap-free run.
    dropout = contact & ~located
    edges = np.diff(np.concatenate([[0], dropout.astype(np.int8), [0]]))
    n_bridged = n_bridged_runs = n_unbridged = n_unbridged_runs = 0
    bridged_rows = np.zeros(len(series), dtype=bool)
    for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        before, after = first - 1, stop
        bridgeable = (
            stop - first <= settings.max_bridged_dropout_ms and first > 0 and stop < len(series)
            and bool(tracked[before]) and bool(tracked[after]) and run_start[before] == run_start[after]
            and bool(np.isfinite(raw_area[before])) and bool(np.isfinite(raw_area[after])))
        if not bridgeable:
            if settings.unbridgeable_dropout == "raise":
                raise ValueError(
                    f"{where}: tracker dropout of {int(stop - first)} ms at rows {int(first)}-{int(stop) - 1} cannot "
                    f"be bridged (limit {settings.max_bridged_dropout_ms} ms, a tracked row is needed on each side "
                    f"in the same gap-free run) and frames.unbridgeable_dropout is 'raise'.")
            n_unbridged += int(stop - first)
            n_unbridged_runs += 1
            continue
        bridged_rows[first:stop] = True
        n_bridged_runs += 1
        weight = (np.arange(first, stop) - before) / float(after - before)
        uv[first:stop] = uv[before] + weight[:, None] * (uv[after] - uv[before])
        raw_area[first:stop] = raw_area[before] + weight * (raw_area[after] - raw_area[before])
        tracked[first:stop] = True
        n_bridged += int(stop - first)
    raw_depth = series["contact_depth"].to_numpy(dtype=np.float64)
    speed_rows = series["hand_velocity_amplitude"].to_numpy(dtype=np.float64)
    spikes = series[NERVE_SPIKE_COL].to_numpy(dtype=np.float64)
    area = np.full(len(series), np.nan)
    bin_width = settings.bin_width_ms

    table_keys = touch_table.set_index(keys)
    rows, dropped = [], []
    for run, (start, stop) in enumerate(zip(starts, stops)):
        key = run_keys[run]
        if key not in table_keys.index:
            raise ValueError(f"{where}: stroke {key} is not in the touch table.")
        reference = table_keys.loc[key]
        segment = slice(start, stop)
        n_rows = int(stop - start)
        n_contact = int(contact[segment].sum())
        spike_count = int(spikes[segment].sum())
        labels = {
            "speed_instructed_cm_s": float(series["speed_metadata"].iat[start]),
            "contactor_instructed": str(series["contact_area_metadata"].iat[start]),
            "force_instructed": str(series["force_metadata"].iat[start]),
            "gesture_type": str(series["gesture_type"].iat[start]),
        }
        for column, source in (("speed_instructed_cm_s", "speed_metadata"),
                               ("contactor_instructed", "contact_area_metadata"),
                               ("force_instructed", "force_metadata"), ("gesture_type", "gesture_type")):
            if series[source].iloc[segment].nunique() != 1:
                raise ValueError(f"{where}: {source!r} changes inside stroke {key}.")
            if reference[column] != labels[column]:
                raise ValueError(f"{where}: stroke {key} has {column} {labels[column]!r}, touch table {reference[column]!r}.")
        if reference["gesture"] != "stroke":
            raise ValueError(f"{where}: touch {key} is a {reference['gesture']!r} in the touch table.")
        for name, mine in (("n_rows", n_rows), ("n_contact_rows", n_contact), ("spike_count", spike_count)):
            if int(reference[name]) != mine:
                raise ValueError(f"{where}: stroke {key} has {name} {mine}, touch table {int(reference[name])}.")

        tracked_rows = tracked[segment]
        n_tracked = int(tracked_rows.sum())
        if n_tracked < settings.min_contact_rows:
            dropped.append((*key, "too_few_tracked_rows"))
            continue
        filled, n_filled = _fill_area(raw_area[segment], tracked_rows)
        if n_filled == n_tracked:
            dropped.append((*key, "no_contact_area"))
            continue
        n_bins = n_rows // bin_width
        if n_bins < settings.min_bins:
            dropped.append((*key, "too_few_bins"))
            continue
        area[segment] = filled

        speed = float(speed_rows[segment][contact[segment]].mean())
        if not speed > 0:
            raise ValueError(f"{where}: stroke {key} has contact-row speed {speed}.")
        if abs(speed - float(reference["hand_speed_mm_s_contact"])) > _SPEED_PARITY_RTOL * speed:
            raise ValueError(
                f"{where}: stroke {key} has speed {speed!r}, touch table {float(reference['hand_speed_mm_s_contact'])!r}.")
        path = uv[segment][tracked_rows]
        third = max(n_tracked // 3, 1)
        motion = path[-third:].mean(axis=0) - path[:third].mean(axis=0)
        norm = float(np.linalg.norm(motion))
        if not norm > 0 or motion[0] == 0:
            raise ValueError(f"{where}: stroke {key} does not move along the stroke axis.")
        motion = motion / norm
        have_depth = contact[segment] & np.isfinite(raw_depth[segment]) & np.isfinite(raw_area[segment])
        if not have_depth.any():
            raise ValueError(f"{where}: stroke {key} has an area but no contact row with depth and area.")
        path_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        rows.append({
            **dict(zip(keys, key)), **labels,
            "n_rows": n_rows, "n_contact_rows": n_contact, "n_tracked_rows": n_tracked,
            "n_area_filled_rows": n_filled, "n_bins": n_bins, "spike_count": spike_count,
            "spikes_in_bins": int(spikes[start:start + n_bins * bin_width].sum()),
            "speed_mm_s": speed, "z_speed": float(np.log2(speed / settings.speed_reference_mm_s)),
            "direction": int(np.sign(motion[0])), "motion_u": float(motion[0]), "motion_v": float(motion[1]),
            "path_speed_mm_s": path_length / (n_tracked / SAMPLING_RATE_HZ),
            "mean_v_mm": float(path[:, 1].mean()), "span_u_mm": float(np.ptp(path[:, 0])),
            "contact_area_mm2": float(raw_area[segment][have_depth].mean()),
            "contact_depth_mm": float(raw_depth[segment][have_depth].mean()),
            "rho_median_mm": float(np.sqrt(np.median(filled[tracked_rows]) / (4.0 * np.pi))),
            "row_start": int(start), "row_stop": int(stop),
        })
    if not rows:
        raise ValueError(f"{where}: no usable stroke ({len(dropped)} dropped).")
    strokes = pd.DataFrame(rows)
    trial_keys = list(zip(strokes["block_order_id"], strokes["trial_id"]))
    order = {key: i for i, key in enumerate(dict.fromkeys(trial_keys))}
    strokes["trial"] = [order[key] for key in trial_keys]
    contactor = strokes["contactor_instructed"].to_numpy()
    strokes["contact_size_score"] = 0.5 * (
        _within_group_z(strokes["contact_area_mm2"].to_numpy(), contactor, f"{where} contact area")
        + _within_group_z(strokes["contact_depth_mm"].to_numpy(), contactor, f"{where} contact depth"))
    strokes["bin_start"] = np.concatenate([[0], np.cumsum(strokes["n_bins"].to_numpy())[:-1]])
    strokes = strokes[list(STROKE_TABLE_COLUMNS)]
    if strokes.isna().any().any():
        raise ValueError(f"{where}: missing values in {strokes.columns[strokes.isna().any()].tolist()}.")

    counts = np.concatenate([
        spikes[s:s + n * bin_width].reshape(n, bin_width).sum(axis=1)
        for s, n in zip(strokes["row_start"], strokes["n_bins"])])
    dropped_table = pd.DataFrame(dropped, columns=[*keys, "reason"])
    logger.info(
        "[RF drivers] %s: %d usable strokes (%d dropped), %d bins of %d ms, %d spikes in bins, "
        "%d contact rows without a location (%d bridged), plane RMS %.2f mm.",
        session_id, len(strokes), len(dropped_table), len(counts), bin_width, int(counts.sum()),
        n_contact_without_location, n_bridged, out_of_plane_rms)
    return StrokeFrames(
        session_id=session_id, bin_width_ms=bin_width, strokes=strokes, uv=uv, tracked=tracked, contact=contact,
        run_start=run_start, n_bridged_rows=n_bridged, n_bridged_runs=n_bridged_runs,
        bridged_spike_share=float(spikes[bridged_rows].sum() / spikes.sum()) if spikes.sum() > 0 else 0.0,
        n_unbridged_runs=n_unbridged_runs, n_unbridged_rows=n_unbridged,
        area_mm2=area, spikes=spikes, plane_origin=origin, plane_axes=axes,
        out_of_plane_rms_mm=out_of_plane_rms, dropped=dropped_table, counts=counts)


def bin_design(frames: StrokeFrames, lag_ms: int) -> BinDesign:
    """Bins of every stroke with the position read ``lag_ms`` rows before each bin centre."""
    if isinstance(lag_ms, bool) or not isinstance(lag_ms, (int, np.integer)) or lag_ms < 0:
        raise ValueError(f"lag_ms must be a non-negative whole number of 1 kHz rows, got {lag_ms!r}.")
    width = frames.bin_width_ms
    starts = frames.strokes["row_start"].to_numpy()
    n_bins = frames.strokes["n_bins"].to_numpy()
    stroke = np.repeat(np.arange(len(starts)), n_bins)
    within = np.arange(len(stroke)) - np.repeat(frames.strokes["bin_start"].to_numpy(), n_bins)
    lagged = starts[stroke] + within * width + width // 2 - int(lag_ms)
    inside = lagged >= frames.run_start[starts[stroke]]
    driven = inside.copy()
    # A row of a stroke that was dropped carries no area: it is not a usable position.
    driven[inside] = frames.tracked[lagged[inside]] & np.isfinite(frames.area_mm2[lagged[inside]])
    rows = lagged[driven]
    rho2 = frames.area_mm2[rows] / (4.0 * np.pi)
    if not np.isfinite(rho2).all() or not np.isfinite(frames.uv[rows]).all():
        raise ValueError(f"{frames.session_id}: a driven bin has no position or no area at lag {lag_ms} ms.")
    index = np.arange(len(stroke))
    off = inside.copy()
    off[inside] = ~frames.contact[lagged[inside]]
    return BinDesign(
        lag_ms=int(lag_ms), bin_index=index[driven], stroke=stroke[driven], u=frames.uv[rows, 0],
        v=frames.uv[rows, 1], rho2=rho2, off_bin_index=index[off], off_stroke=stroke[off],
        excluded_bin_index=index[~driven & ~off], n_bins_total=len(stroke))


def bin_table(frames: StrokeFrames, lag_ms: int) -> pd.DataFrame:
    """The driven bins at one lag as a table (one row per bin), for inspection and export."""
    design = bin_design(frames, lag_ms)
    strokes = frames.strokes.iloc[design.stroke].reset_index(drop=True)
    table = strokes[[*TOUCH_ID_COLS, "trial", "speed_instructed_cm_s", "contactor_instructed",
                     "force_instructed", "direction", "speed_mm_s"]].copy()
    table.insert(0, "bin", design.bin_index)
    table["spike_count"] = frames.counts[design.bin_index]
    table["u_mm"], table["v_mm"] = design.u, design.v
    table["rho_mm"] = np.sqrt(design.rho2)
    return table


def feasibility_row(frames: StrokeFrames) -> dict:
    """Per-session counts of design 4.6 (strokes, blocks, levels, spikes per stroke, path spread)."""
    strokes = frames.strokes
    levels = sorted(strokes["speed_instructed_cm_s"].unique())
    by_level = strokes.groupby("speed_instructed_cm_s")
    contactors = sorted(strokes["contactor_instructed"].unique())
    return {
        "session_id": frames.session_id, "n_strokes": len(strokes), "n_strokes_dropped": len(frames.dropped),
        "n_bins": frames.n_bins, "n_trials": int(strokes["trial"].nunique()),
        "n_blocks": int(strokes["block_order_id"].nunique()),
        "levels_cm_s": "/".join(f"{level:g}" for level in levels),
        "contactors": "/".join(contactors),
        "strokes_by_level": "/".join(str(int(by_level.size()[level])) for level in levels),
        "blocks_by_level": "/".join(str(int(by_level["block_order_id"].nunique()[level])) for level in levels),
        "median_spikes_per_stroke_by_level": "/".join(
            f"{by_level['spike_count'].median()[level]:g}" for level in levels),
        "spikes_in_bins": int(frames.counts.sum()),
        "path_spread_across_mm": float(strokes["mean_v_mm"].std(ddof=1)),
        "out_of_plane_rms_mm": frames.out_of_plane_rms_mm,
        "area_filled_row_share": float(strokes["n_area_filled_rows"].sum() / strokes["n_tracked_rows"].sum()),
        "dropout_row_share_of_contact": float((frames.contact & ~frames.tracked).sum() / frames.contact.sum()),
        "bridged_row_share_of_contact": float(frames.n_bridged_rows / frames.contact.sum()),
        "n_bridged_frames": frames.n_bridged_runs, "bridged_spike_share": frames.bridged_spike_share,
        "n_unbridged_dropouts": frames.n_unbridged_runs, "n_unbridged_rows": frames.n_unbridged_rows,
        "median_path_to_hand_speed": float((strokes["path_speed_mm_s"] / strokes["speed_mm_s"]).median()),
        "direction_label_agreement": direction_label_agreement(strokes),
    }


def direction_label_agreement(strokes: pd.DataFrame) -> float:
    """Share of strokes whose path direction matches the upstream proximal / distal label.

    The sign of the stroke axis is arbitrary, so the larger of the two possible
    agreements is returned. Strokes labelled ``stroke_unknown`` are left out.
    """
    labelled = strokes.loc[strokes["gesture_type"] != "stroke_unknown"]
    if len(labelled) == 0:
        raise ValueError("No stroke carries a proximal / distal label.")
    same = float(((labelled["gesture_type"] == "stroke_proximal") == (labelled["direction"] > 0)).mean())
    return max(same, 1.0 - same)
