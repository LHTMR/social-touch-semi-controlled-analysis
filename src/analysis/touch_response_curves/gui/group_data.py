"""Read the group maps, references, outcomes and box definitions of the valid-touch group run. No Qt here.

The run writes one map pickle and one coverage-matched pickle per group, and the outcome table of a neuron x contact
type only once all its groups are done. So a finished group has outcomes in one of two places:

* the run's CSV (``groups_outcomes.csv``, else ``_partial/<neuron>_<contact type>.csv``), when it exists;
* before that, ``derive_outcomes`` here, which applies the run's formulas to the same pickles. It is a copy of
  ``moving_window.characteristics``, ``covmatch.cm_chars`` and ``vt_compute.outcome_status``; the test suite checks it
  equals the run's CSV. The run's code is not imported: it would pull in its whole method stack.

A group the run could not map leaves no pickle, and its reason is only in that CSV. Until the CSV exists such a group
cannot be told apart from one still to be computed, and the viewer says so.

The run writes map pickles without a temporary name, so a read can catch one half written. That raises
``MapReadError`` like a corrupt file and is never cached: the next read tries again.
"""
from __future__ import annotations

import enum
import hashlib
import os
import pickle
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from analysis.touch_response_curves.retired_velocity import raise_if_retired_velocity

LEVELS = ("core", "mid", "foot")
PAIRS = ("velocityxdepth", "velocityxarea", "depthxarea")
AXIS_UNITS = {"velocity": "mm/s", "depth": "mm", "area": "mm²"}
N_TOUCHES = "n_touches"
# name, plain label, unit
OUTCOMES: Tuple[Tuple[str, str, str], ...] = (
    ("area_core_mm2", "core area", "mm²"),
    ("area_mid_mm2", "mid area", "mm²"),
    ("area_foot_mm2", "foot area", "mm²"),
    ("foot_area_ratio_cm", "foot area / coverage-matched reference foot area", "ratio"),
    ("foot_dice", "foot Dice vs reference foot", "0 to 1"),
    ("foot_dice_cm", "foot Dice vs coverage-matched reference foot", "0 to 1"),
    ("peak_dist_mm", "peak distance to reference peak", "mm"),
    ("peak_dist_cm_mm", "peak distance to coverage-matched reference peak", "mm"),
    ("coverage_mm2", "coverage", "mm²"),
)
OUTCOME_NAMES = tuple(o[0] for o in OUTCOMES)
CM_PENDING = "cm_not_computed_yet"
CM_OUTCOMES = ("foot_area_ratio_cm", "foot_dice_cm", "peak_dist_cm_mm")
CM_DROPPED = "coverage_matched_dropped"   # status of the coverage-matched outcomes of a run that has none (results.cm_dir null; dropped 2026-11-03)
# What a truncated or foreign pickle, or an unexpected structure inside one, can raise.
_READ_ERRORS = (OSError, EOFError, pickle.PickleError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                ImportError)


class MapReadError(Exception):
    """A file that should hold a map or reference is missing, half written or corrupt."""


class GroupState(enum.Enum):
    NOT_COMPUTED = "not computed yet"
    COMPUTED = "computed"
    FAILED = "failed"
    INCONSISTENT = "inconsistent"


# ------------------------------------------------------------------------------------------------ config
@dataclass(frozen=True)
class ViewerConfig:
    groups_csv: Path
    axes_csv: Path
    touch_table_csv: Path
    results_dir: Path
    references_dir: str       # folder of the unit sessions and references inside results_dir (e.g. references_contact_speed)
    cm_dir: Optional[str]     # folder of the coverage-matched files inside results_dir; None (null in the config) = the run has none and its outcomes are read from groups_outcomes.csv only
    fixed_new_npz: Path
    fixed_old_npz: Path
    fixed_change_csv: Path
    method_name: str
    hash_key: str
    n_groups: int
    n_units: int
    velocity_column: Dict[str, str]
    depth_column: str
    area_column: str
    map_cache_size: int
    unit_cache_size: int
    map_margin_mm: float
    map_colormap: str
    grid_colormap: str
    manual_scale_hz: Tuple[float, float]
    perimeter_colours: Dict[str, str]
    window_size: Tuple[int, int]
    # From the optional on_screen section. Without it the depth axis is called depth and no note is shown.
    depth_label: str
    note: str


_CONFIG_KEYS = {
    "input": {"groups_csv", "axes_csv", "touch_table_csv"},
    "results": {"results_dir", "references_dir", "cm_dir"},
    "fixed_perimeters": {"new_masks_npz", "old_masks_npz", "change_csv"},
    "method": {"name", "hash_key"},
    "expected": {"n_groups", "n_neuron_contact_types"},
    "touch_table": {"velocity_column", "depth_column", "area_column"},
    "display": {"map_cache_size", "unit_cache_size", "map_margin_mm", "map_colormap", "grid_colormap",
                "manual_scale_hz", "perimeter_colours", "window_size"},
}
# A run on another depth names it here, with both keys; existing configs have no such section.
_ON_SCREEN_KEYS = {"depth_label", "note"}


def read_viewer_config(path: Path, inputs_root: Path) -> ViewerConfig:
    """Parse the YAML. A missing or unknown key, or an input file that does not exist, raises.

    Every input path of the file is relative to `inputs_root` (the folder that holds the box run and its tables; the launcher requires it as --inputs-root, so a
    config names no machine-specific folder). An absolute path in the file is used as it is."""
    inputs_root = Path(inputs_root)
    if not inputs_root.is_dir():
        raise FileNotFoundError(f"inputs root {inputs_root} is not a folder")
    with open(path, "r", encoding="utf-8") as fh:
        y = YAML(typ="rt").load(fh)
    raise_if_retired_velocity(y, f"viewer config {path}")
    on_screen = y["on_screen"] if "on_screen" in y else {"depth_label": "depth", "note": ""}
    if set(on_screen) != _ON_SCREEN_KEYS:
        raise ValueError(f"{path} [on_screen]: keys {sorted(on_screen)}, expected {sorted(_ON_SCREEN_KEYS)}")
    if set(y) - {"on_screen"} != set(_CONFIG_KEYS):
        raise ValueError(f"{path}: sections {sorted(y)}, expected {sorted(_CONFIG_KEYS)}")
    for section, keys in _CONFIG_KEYS.items():
        if set(y[section]) != keys:
            raise ValueError(f"{path} [{section}]: keys {sorted(y[section])}, expected {sorted(keys)}")
    d = y["display"]
    if set(d["perimeter_colours"]) != set(LEVELS):
        raise ValueError(f"{path}: perimeter_colours must name {LEVELS}")
    colours = {k: str(d["perimeter_colours"][k]) for k in LEVELS}
    if len(set(colours.values())) != 3:
        raise ValueError(f"{path}: the three perimeter colours must differ, got {colours}")
    return ViewerConfig(
        groups_csv=_existing(y["input"]["groups_csv"], inputs_root), axes_csv=_existing(y["input"]["axes_csv"], inputs_root),
        touch_table_csv=_existing(y["input"]["touch_table_csv"], inputs_root), results_dir=_existing(y["results"]["results_dir"], inputs_root),
        references_dir=_existing_name(y["results"]["references_dir"], _existing(y["results"]["results_dir"], inputs_root)),
        cm_dir=None if y["results"]["cm_dir"] is None else _existing_name(y["results"]["cm_dir"], _existing(y["results"]["results_dir"], inputs_root)),
        fixed_new_npz=_existing(y["fixed_perimeters"]["new_masks_npz"], inputs_root),
        fixed_old_npz=_existing(y["fixed_perimeters"]["old_masks_npz"], inputs_root),
        fixed_change_csv=_existing(y["fixed_perimeters"]["change_csv"], inputs_root),
        method_name=str(y["method"]["name"]), hash_key=str(y["method"]["hash_key"]),
        n_groups=int(y["expected"]["n_groups"]), n_units=int(y["expected"]["n_neuron_contact_types"]),
        velocity_column={str(k): str(v) for k, v in y["touch_table"]["velocity_column"].items()},
        depth_column=str(y["touch_table"]["depth_column"]), area_column=str(y["touch_table"]["area_column"]),
        map_cache_size=int(d["map_cache_size"]), unit_cache_size=int(d["unit_cache_size"]),
        map_margin_mm=float(d["map_margin_mm"]), map_colormap=str(d["map_colormap"]),
        grid_colormap=str(d["grid_colormap"]),
        manual_scale_hz=(float(d["manual_scale_hz"][0]), float(d["manual_scale_hz"][1])),
        perimeter_colours=colours, window_size=(int(d["window_size"][0]), int(d["window_size"][1])),
        depth_label=str(on_screen["depth_label"]), note=str(on_screen["note"]))


def _existing(p, root: Path) -> Path:
    path = root / str(p)
    if not path.exists():
        raise FileNotFoundError(f"configured path does not exist: {path}")
    return path


def _existing_name(name, folder: Path) -> str:
    if not (folder / str(name)).is_dir():
        raise FileNotFoundError(f"configured folder does not exist: {folder / str(name)}")
    return str(name)


# ------------------------------------------------------------------------------------------------ groups and boxes
@dataclass(frozen=True)
class Group:
    neuron: str
    contact: str
    set_id: int
    members: np.ndarray = field(repr=False, compare=False)
    labels: Tuple[str, ...]
    key: str
    cm_key: str

    @property
    def n_touches(self) -> int:
        return len(self.members)

    @property
    def unit(self) -> Tuple[str, str]:
        return self.neuron, self.contact


@dataclass(frozen=True)
class AxisSpec:
    name: str
    tmin: float
    h: float
    n: int
    label: str  # the axis as written on screen

    @property
    def unit(self) -> str:
        return AXIS_UNITS[self.name]

    def centre(self, i: int) -> float:
        return self.tmin + i * self.h

    def box_range(self, i: int) -> Tuple[float, float]:
        c = self.centre(i)
        return c - self.h, c + self.h


@dataclass
class GridModel:
    """One neuron x contact type x pair of axes; cells maps (i, j) to the group that the box holds."""
    neuron: str
    contact: str
    pair: str
    x: AxisSpec
    y: AxisSpec
    cells: Dict[Tuple[int, int], Group]

    def label(self, i: int, j: int) -> str:
        return f"{self.pair}:{i}:{j}"

    def cell_of_group(self, group: Group) -> Optional[Tuple[int, int]]:
        for lab in group.labels:
            pair, i, j = lab.split(":")
            if pair == self.pair:
                return int(i), int(j)
        return None


def group_hash(members: np.ndarray, hash_key: str, suffix: bytes) -> str:
    """The run's file name: moving_window.run_map (suffix b"sub") and mw_compute._cm_hash (suffix b"cm1")."""
    return hashlib.sha1(np.ascontiguousarray(members).tobytes() + hash_key.encode() + suffix).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ maps
@dataclass
class MapRecord:
    """One group or reference map as stored in its pickle; the masks are the file's, never recomputed."""
    n: int
    map: np.ndarray
    valid: np.ndarray
    status: str
    error: str
    masks: Optional[Dict[str, np.ndarray]]
    invalid: Optional[np.ndarray]
    peaks: Optional[List[Tuple[int, int]]]


@dataclass(frozen=True)
class UnitGeometry:
    """The skin grid of one neuron x contact type, and the view that every map of it is drawn in."""
    u_mm: np.ndarray
    v_mm: np.ndarray
    extent_mm: Tuple[float, float, float, float]
    cell_area_mm2: float
    xlim: Tuple[float, float]
    ylim: Tuple[float, float]


@dataclass
class FixedPerimeters:
    """A neuron's fixed perimeters as stored (tap and stroke pooled), and its row of the change table."""
    neuron: str
    new: Dict[str, np.ndarray]
    old: Dict[str, np.ndarray]
    change: Dict[str, float]


@dataclass
class UnitContext:
    geometry: UnitGeometry
    reference: MapRecord
    fixed: FixedPerimeters


@dataclass
class OutcomeRecord:
    values: Dict[str, float]
    statuses: Dict[str, str]
    status: str
    reason: str
    source: str  # "run CSV" or "viewer, from the pickles"


def _unpack(packed) -> np.ndarray:
    bits, shape = packed
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)


def _read_pickle(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def read_map_file(path: Path, method: str) -> MapRecord:
    """Read a group map or reference pickle; anything wrong with the file raises MapReadError."""
    try:
        o = _read_pickle(path)
        z = np.asarray(o["map"], dtype=float)
        valid = _unpack(o["valid"])
        r = o["results"][method]
        status, error = str(r["status"]), str(r["error"])
        masks, invalid, peaks = None, None, None
        if status == "ok":
            masks = {L: _unpack(r["masks"][L]) for L in LEVELS}
            invalid = _unpack(r["invalid"])
            peaks = [tuple(int(x) for x in p) for p in r["peaks"]]
        for name, arr in [("valid", valid), ("invalid", invalid)] + list((masks or {}).items()):
            if arr is not None and arr.shape != z.shape:
                raise ValueError(f"{name} shape {arr.shape} differs from the map's {z.shape}")
        return MapRecord(int(o["n"]), z, valid, status, error, masks, invalid, peaks)
    except _READ_ERRORS as e:
        raise MapReadError(f"cannot read {path}: {type(e).__name__}: {e}") from e


def read_cm_file(path: Path) -> dict:
    try:
        o = _read_pickle(path)
        if not isinstance(o, dict) or "results" not in o:
            raise ValueError("no results in the coverage-matched pickle")
        return o
    except _READ_ERRORS as e:
        raise MapReadError(f"cannot read {path}: {type(e).__name__}: {e}") from e


def read_fixed_perimeters(new_npz: Path, old_npz: Path, change_csv: Path, neuron: str,
                          cell_area_mm2: float, shape: Tuple[int, int]) -> FixedPerimeters:
    """The stored masks of one neuron. Their areas and Dice must equal the change table, else MapReadError."""
    try:
        with np.load(new_npz, allow_pickle=False) as z:
            new = {L: z[f"{neuron}__all__{L}"] for L in LEVELS}
        with np.load(old_npz, allow_pickle=False) as z:
            old = {L: z[f"{neuron}__all__{L}"] for L in LEVELS}
        df = pd.read_csv(change_csv, float_precision="round_trip")
        rows = df[df.neuron_id == neuron]
        if len(rows) != 1:
            raise ValueError(f"{len(rows)} rows for {neuron} in {change_csv}")
        change = {k: float(rows.iloc[0][k]) for k in fixed_change_columns()}
    except _READ_ERRORS as e:
        raise MapReadError(f"cannot read the fixed perimeters of {neuron}: {type(e).__name__}: {e}") from e
    for name, masks in (("new", new), ("old", old)):
        for L, m in masks.items():
            if m.dtype != bool or m.shape != shape:
                raise MapReadError(f"{neuron} {name} {L}: mask {m.dtype} {m.shape}, expected bool {shape}")
    for L in LEVELS:
        checks = ((f"{L}_area_old_mm2", old[L].sum() * cell_area_mm2), (f"{L}_area_new_mm2", new[L].sum() * cell_area_mm2),
                  (f"{L}_dice", _dice(new[L], old[L])))
        for col, val in checks:
            if not np.isclose(val, change[col], rtol=1e-9, atol=1e-9):
                raise MapReadError(f"{neuron}: {col} is {change[col]} in {change_csv} but {val} from the stored masks")
    return FixedPerimeters(neuron, new, old, change)


def fixed_change_columns() -> List[str]:
    cols = []
    for name in LEVELS + ("ring_mid", "ring_foot"):
        cols += [f"{name}_area_old_mm2", f"{name}_area_new_mm2", f"{name}_dice"]
    return cols


def read_unit_context(results_dir: Path, references_dir: str, neuron: str, contact: str, method: str, margin_mm: float,
                      fixed_paths: Tuple[Path, Path, Path]) -> UnitContext:
    """Grid + fixed view + reference + fixed perimeters of a neuron x contact type."""
    refs = results_dir / references_dir
    sp = refs / f"{neuron}_{contact}_session.pkl"
    try:
        s = _read_pickle(sp)
        scale = float(s["uv_to_mm"])
        u_mm, v_mm = s["grid_u"][:, 0] * scale, s["grid_v"][0, :] * scale
        # Any group's observed area lies in the area reached by some valid touch of this neuron x contact type.
        reached = np.isfinite(s["vertex"]["heatmap_pre_threshold"])
        if not reached.any():
            raise ValueError("no vertex reached by any touch")
        uv = np.asarray(s["vertex"]["uv"])[reached] * scale
        cell_area = float(np.prod(s["cell_mm"]))
        fixed = read_fixed_perimeters(*fixed_paths, neuron, cell_area, (len(u_mm), len(v_mm)))
        # The fixed perimeters pool both contact types, so they can reach outside this contact type's touches. They
        # count for the view whether shown or not: the toggle must not move the coordinates.
        pts = [uv]
        for m in list(fixed.new.values()) + list(fixed.old.values()):
            iu, iv = np.nonzero(m)
            pts.append(np.column_stack([u_mm[iu], v_mm[iv]]))
        pts = np.concatenate(pts)
        x0, x1 = pts[:, 0].min() - margin_mm, pts[:, 0].max() + margin_mm
        y0, y1 = pts[:, 1].min() - margin_mm, pts[:, 1].max() + margin_mm
        half = max(x1 - x0, y1 - y0) / 2
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        geo = UnitGeometry(u_mm, v_mm, tuple(float(x) for x in s["extent_mm"]), cell_area,
                           (float(cx - half), float(cx + half)), (float(cy - half), float(cy + half)))
    except _READ_ERRORS as e:
        raise MapReadError(f"cannot read {sp}: {type(e).__name__}: {e}") from e
    ref = read_map_file(refs / f"{neuron}_{contact}_ref.pkl", method)
    if ref.status != "ok":
        raise MapReadError(f"{neuron} {contact}: reference Area curve status {ref.status}: {ref.error}")
    check_in_view(ref, geo, "reference")
    return UnitContext(geo, ref, fixed)


def check_in_view(rec: MapRecord, geo: UnitGeometry, name: str) -> None:
    """The view is fixed before the maps are known: a map reaching outside it must not be cropped silently."""
    if rec.map.shape != (len(geo.u_mm), len(geo.v_mm)):
        raise MapReadError(f"{name}: map shape {rec.map.shape} differs from the session grid "
                           f"{(len(geo.u_mm), len(geo.v_mm))}")
    if not rec.valid.any():
        raise MapReadError(f"{name}: the map has no observed cell")
    iu, iv = np.nonzero(rec.valid)
    if (geo.u_mm[iu.min()] < geo.xlim[0] or geo.u_mm[iu.max()] > geo.xlim[1]
            or geo.v_mm[iv.min()] < geo.ylim[0] or geo.v_mm[iv.max()] > geo.ylim[1]):
        raise MapReadError(f"{name}: observed cells reach outside the fixed view {geo.xlim} {geo.ylim}")


# ------------------------------------------------------------------------------------------------ outcomes
def _dice(a: np.ndarray, b: np.ndarray) -> float:
    n = a.sum() + b.sum()
    return float("nan") if n == 0 else float(2 * (a & b).sum() / n)


def derive_outcomes(rec: MapRecord, cm: Optional[dict], ref: MapRecord, geo: UnitGeometry,
                    method: str) -> OutcomeRecord:
    """The 9 outcomes from a group's pickles; `cm` is None when its coverage-matched pickle does not exist yet."""
    cell = geo.cell_area_mm2
    vals = {k: float("nan") for k in OUTCOME_NAMES}
    vals["coverage_mm2"] = float(rec.valid.sum() * cell)

    def peak(peaks) -> np.ndarray:
        return np.array([geo.u_mm[peaks[0][0]], geo.v_mm[peaks[0][1]]])

    ref_foot = ref.masks["foot"]
    if rec.status == "ok":
        for L in LEVELS:
            vals[f"area_{L}_mm2"] = float(rec.masks[L].sum() * cell)
        foot = rec.masks["foot"]
        vals["peak_dist_mm"] = float(np.linalg.norm(peak(rec.peaks) - peak(ref.peaks)))
        vals["foot_dice"] = _dice(foot, ref_foot) if foot.any() and ref_foot.any() else float("nan")
    status_cm, error_cm = CM_PENDING, ""
    cm_res = None
    if cm is not None:
        if "error" in cm:
            status_cm, error_cm = "failed", str(cm["error"])
        else:
            cm_res = cm["results"][method]
            status_cm, error_cm = str(cm_res["status"]), str(cm_res["error"])
            if status_cm == "ok" and rec.status == "ok":
                cm_foot, foot = _unpack(cm_res["foot"]), rec.masks["foot"]
                cm_peaks = [tuple(int(x) for x in p) for p in cm_res["peaks"]]
                vals["peak_dist_cm_mm"] = float(np.linalg.norm(peak(rec.peaks) - peak(cm_peaks)))
                vals["foot_dice_cm"] = _dice(foot, cm_foot) if foot.any() and cm_foot.any() else float("nan")
                vals["foot_area_ratio_cm"] = float(foot.sum() / cm_foot.sum()) if cm_foot.any() else float("nan")
    statuses = {k: _outcome_status(k, vals[k], rec.status, cm, cm_res) for k in OUTCOME_NAMES}
    bad = sorted({v for v in statuses.values() if v != "ok"})
    why = []
    if rec.status != "ok":
        why.append(f"area_curve_failed: {rec.error}")
    if status_cm not in ("ok", CM_PENDING):
        why.append(f"cm_failed: {error_cm}")
    why += [b for b in bad if b in ("empty_foot", "empty_cm_foot")]
    if status_cm == CM_PENDING:
        why.append("coverage-matched reference not computed yet")
    status = "ok" if not bad else ("cm_pending" if bad == [CM_PENDING] else "partial")
    return OutcomeRecord(vals, statuses, status, "; ".join(why), "viewer, from the pickles")


def _outcome_status(name: str, val: float, area_status: str, cm: Optional[dict], cm_res: Optional[dict]) -> str:
    if np.isfinite(val):
        return "ok"
    if name == "coverage_mm2":
        raise ValueError("non-finite coverage on an existing map")
    if area_status != "ok":
        return "area_curve_failed"
    if name in ("area_core_mm2", "area_mid_mm2", "area_foot_mm2", "peak_dist_mm"):
        raise ValueError(f"{name} NaN although Area curve is ok")
    if name == "foot_dice":
        return "empty_foot"
    if cm is None:
        return CM_PENDING
    if "error" in cm:
        return "cm_no_coverage_overlap"
    if cm_res["status"] != "ok":
        return "cm_area_curve_failed"
    if name == "foot_area_ratio_cm":
        return "empty_cm_foot"
    if name == "foot_dice_cm":
        return "empty_foot"
    raise ValueError(f"{name} NaN with both Area curve runs ok")


def _read_outcome_csv(path: Path, with_cm: bool) -> pd.DataFrame:
    """with_cm False (results.cm_dir null): the three coverage-matched outcomes are not in the table and are not required."""
    df = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""], low_memory=False)
    if "group_key" in df.columns:  # the final table names it group_key, the per-unit tables key
        df = df.rename(columns={"group_key": "key"})
    names = [n for n in OUTCOME_NAMES if with_cm or n not in CM_OUTCOMES]
    need = {"key", "status", "reason"} | set(names) | {f"status__{c}" for c in names}
    if need - set(df.columns):
        raise ValueError(f"{path} lacks columns {sorted(need - set(df.columns))}")
    if df.key.duplicated().any():
        raise ValueError(f"{path}: duplicated group keys")
    return df


def _row_to_record(row, with_cm: bool) -> OutcomeRecord:
    reason = row["reason"]
    values = {k: (float(row[k]) if with_cm or k not in CM_OUTCOMES else float("nan")) for k in OUTCOME_NAMES}
    statuses = {k: (str(row[f"status__{k}"]) if with_cm or k not in CM_OUTCOMES else CM_DROPPED) for k in OUTCOME_NAMES}
    return OutcomeRecord(values, statuses,
                         str(row["status"]), "" if pd.isna(reason) else str(reason), "run CSV")


# ------------------------------------------------------------------------------------------------ the store
class GroupStore:
    """Everything the window asks for. Reads on demand; holds a limited number of maps in memory."""

    def __init__(self, config: ViewerConfig) -> None:
        self.config = config
        self.groups: Dict[str, Group] = {}
        self.unit_groups: Dict[Tuple[str, str], List[Group]] = {}
        self._cm_keys: Dict[str, Group] = {}
        self._read_groups()
        self._read_axes()
        self._read_touch_table()
        self._map_files: set = set()
        self._cm_files: set = set()
        self._csv_rows: Dict[str, OutcomeRecord] = {}
        self._derived: Dict[str, OutcomeRecord] = {}
        self._maps: "OrderedDict[str, MapRecord]" = OrderedDict()
        self._units: "OrderedDict[Tuple[str, str], UnitContext]" = OrderedDict()
        self.refresh()

    # ------------------------------------------------------------------ static inputs
    def _read_groups(self) -> None:
        c = self.config
        df = pd.read_csv(c.groups_csv)
        if len(df) != c.n_groups:
            raise ValueError(f"{c.groups_csv}: {len(df)} groups, expected {c.n_groups}")
        self._label_to_group: Dict[Tuple[str, str, str], Group] = {}
        for r in df.itertuples():
            members = np.array(r.members.split(), dtype=np.int64)
            if len(members) != r.n_touches or not np.array_equal(members, np.unique(members)):
                raise ValueError(f"{r.neuron_id} {r.contact_type} set {r.set_id}: members disagree with n_touches "
                                 f"{r.n_touches} or are not sorted and unique")
            labels = tuple(r.labels.split())
            if len(labels) != r.n_boxes:
                raise ValueError(f"{r.neuron_id} {r.contact_type} set {r.set_id}: {len(labels)} labels, "
                                 f"n_boxes {r.n_boxes}")
            prefix = f"{r.neuron_id}_{r.contact_type}_"
            g = Group(r.neuron_id, r.contact_type, int(r.set_id), members, labels,
                      prefix + group_hash(members, c.hash_key, b"sub"), prefix + group_hash(members, c.hash_key, b"cm1"))
            if g.key in self.groups or g.cm_key in self._cm_keys:
                raise ValueError(f"group file name not unique: {g.key}")
            self.groups[g.key] = g
            self._cm_keys[g.cm_key] = g
            self.unit_groups.setdefault(g.unit, []).append(g)
            for lab in labels:
                k = (g.neuron, g.contact, lab)
                if k in self._label_to_group:
                    raise ValueError(f"box {k} belongs to two groups")
                self._label_to_group[k] = g
        if len(self.unit_groups) != c.n_units:
            raise ValueError(f"{len(self.unit_groups)} neuron x contact type, expected {c.n_units}")

    def _read_axes(self) -> None:
        df = pd.read_csv(self.config.axes_csv, float_precision="round_trip")
        depth_label = self.config.depth_label
        self._axes = {(r.neuron_id, r.contact_type, r.axis): AxisSpec(r.axis, float(r.tmin), float(r.h), int(r.n),
                                                                      depth_label if r.axis == "depth" else r.axis)
                      for r in df.itertuples()}
        for (neuron, contact, lab), g in self._label_to_group.items():
            pair, i, j = lab.split(":")
            if pair not in PAIRS:
                raise ValueError(f"unknown grid in label {lab}")
            a, b = pair.split("x")
            if not (0 <= int(i) < self._axes[(neuron, contact, a)].n and 0 <= int(j) < self._axes[(neuron, contact, b)].n):
                raise ValueError(f"{neuron} {contact}: box {lab} outside the axes in {self.config.axes_csv}")

    def _read_touch_table(self) -> None:
        c = self.config
        df = pd.read_csv(c.touch_table_csv, float_precision="round_trip", low_memory=False)
        self._touches = {}
        for (neuron, contact), t in df.groupby(["neuron_id", "contact_type"]):
            self._touches[(neuron, contact)] = pd.DataFrame(
                {"velocity": t[c.velocity_column[contact]].to_numpy(float), "depth": t[c.depth_column].to_numpy(float),
                 "area": t[c.area_column].to_numpy(float)}, index=t.touch.to_numpy(np.int64))

    # ------------------------------------------------------------------ what exists on disk
    def refresh(self) -> None:
        """Rescan the run's folders. Called at start and by the Refresh button."""
        rd = self.config.results_dir
        map_files = self._scan(rd / "_cache", self.groups)
        cm_files = set() if self.config.cm_dir is None else self._scan(rd / self.config.cm_dir, self._cm_keys)
        self._csv_rows = self._read_csv_rows(rd)
        self._map_files, self._cm_files = map_files, cm_files
        # A derived record is final once its coverage-matched file was there; else derive it again.
        self._derived = {k: v for k, v in self._derived.items()
                         if self.groups[k].cm_key in cm_files and k in map_files and k not in self._csv_rows}

    @staticmethod
    def _scan(folder: Path, known: dict) -> set:
        with os.scandir(folder) as it:
            found = {e.name[:-4] for e in it if e.name.endswith(".pkl")}
        unknown = found - set(known)
        if unknown:
            raise ValueError(f"{folder}: {len(unknown)} pickles match no group, for example {sorted(unknown)[:3]}. "
                             "groups_csv or method.hash_key does not fit this run.")
        return found

    def _read_csv_rows(self, rd: Path) -> Dict[str, OutcomeRecord]:
        final = rd / "groups_outcomes.csv"
        paths = [final] if final.is_file() else sorted((rd / "_partial").glob("*.csv"))
        rows: Dict[str, OutcomeRecord] = {}
        for p in paths:
            with_cm = self.config.cm_dir is not None
            df = _read_outcome_csv(p, with_cm)
            for row in df.to_dict("records"):
                if row["key"] not in self.groups:
                    raise ValueError(f"{p}: key {row['key']} matches no group")
                rows[row["key"]] = _row_to_record(row, with_cm)
        return rows

    # ------------------------------------------------------------------ state of a group
    def state(self, g: Group) -> GroupState:
        has_map = g.key in self._map_files
        row = self._csv_rows.get(g.key)
        if row is None:
            return GroupState.COMPUTED if has_map else GroupState.NOT_COMPUTED
        if row.status == "failed":
            return GroupState.INCONSISTENT if has_map else GroupState.FAILED
        return GroupState.COMPUTED if has_map else GroupState.INCONSISTENT

    def inconsistency(self, g: Group) -> str:
        row = self._csv_rows[g.key]
        path = self.map_path(g)
        return (f"the run's CSV says status {row.status} but {path} "
                f"{'exists' if g.key in self._map_files else 'does not exist'}")

    def counts(self, unit: Optional[Tuple[str, str]] = None) -> Dict[GroupState, int]:
        groups = self.unit_groups[unit] if unit else self.groups.values()
        out = {s: 0 for s in GroupState}
        for g in groups:
            out[self.state(g)] += 1
        return out

    def has_cm_file(self, g: Group) -> bool:
        return g.cm_key in self._cm_files

    def map_path(self, g: Group) -> Path:
        return self.config.results_dir / "_cache" / f"{g.key}.pkl"

    def cm_path(self, g: Group) -> Path:
        if self.config.cm_dir is None:
            raise ValueError("this run has no coverage-matched folder (results.cm_dir is null): its outcomes come from groups_outcomes.csv only")
        return self.config.results_dir / self.config.cm_dir / f"{g.cm_key}.pkl"

    # ------------------------------------------------------------------ grids and box text
    def units(self) -> List[Tuple[str, str]]:
        return sorted(self.unit_groups)

    def grid(self, neuron: str, contact: str, pair: str) -> GridModel:
        if pair not in PAIRS:
            raise ValueError(f"unknown grid {pair}")
        a, b = pair.split("x")
        cells = {}
        for g in self.unit_groups[(neuron, contact)]:
            for lab in g.labels:
                p, i, j = lab.split(":")
                if p == pair:
                    cells[(int(i), int(j))] = g
        return GridModel(neuron, contact, pair, self._axes[(neuron, contact, a)], self._axes[(neuron, contact, b)], cells)

    def medians(self, g: Group) -> Dict[str, float]:
        """Medians over the members; velocity over those with usable velocity (finite, > 0), as the run does."""
        t = self._touches[g.unit].loc[g.members]
        v = t.velocity.to_numpy()
        use = v[np.isfinite(v) & (v > 0)]
        return {"velocity": float(np.median(use)) if len(use) else float("nan"),
                "depth": float(np.median(t.depth)), "area": float(np.median(t.area))}

    # ------------------------------------------------------------------ maps, on demand
    def unit_context(self, neuron: str, contact: str) -> UnitContext:
        k = (neuron, contact)
        if k in self._units:
            self._units.move_to_end(k)
            return self._units[k]
        c = self.config
        ctx = read_unit_context(c.results_dir, c.references_dir, neuron, contact, c.method_name, c.map_margin_mm,
                                (c.fixed_new_npz, c.fixed_old_npz, c.fixed_change_csv))
        self._units[k] = ctx
        while len(self._units) > c.unit_cache_size:
            self._units.popitem(last=False)
        return ctx

    def load_map(self, g: Group) -> MapRecord:
        if g.key in self._maps:
            self._maps.move_to_end(g.key)
            return self._maps[g.key]
        rec = read_map_file(self.map_path(g), self.config.method_name)
        if rec.n != g.n_touches:
            raise MapReadError(f"{self.map_path(g)} holds n = {rec.n} touches, the group has {g.n_touches}")
        self._maps[g.key] = rec
        while len(self._maps) > self.config.map_cache_size:
            self._maps.popitem(last=False)
        return rec

    # ------------------------------------------------------------------ outcomes
    def outcomes_ready(self, g: Group) -> Optional[OutcomeRecord]:
        """Outcomes already in memory; never reads a pickle."""
        return self._csv_rows.get(g.key) or self._derived.get(g.key)

    def outcomes(self, g: Group, ctx: UnitContext) -> Optional[OutcomeRecord]:
        """Outcomes of one group, reading its pickles if needed; None when it has no map and no CSV row."""
        ready = self.outcomes_ready(g)
        if ready is not None or g.key not in self._map_files:
            return ready
        rec = self._derive(g, ctx, self.load_map(g))
        return rec

    def _derive(self, g: Group, ctx: UnitContext, rec: MapRecord) -> OutcomeRecord:
        cm = read_cm_file(self.cm_path(g)) if self.has_cm_file(g) else None
        out = derive_outcomes(rec, cm, ctx.reference, ctx.geometry, self.config.method_name)
        if cm is not None:
            self._derived[g.key] = out
        return out

    def groups_to_derive(self, unit: Tuple[str, str]) -> List[Group]:
        """Finished groups of a unit whose outcomes are not in memory yet."""
        return [g for g in self.unit_groups[unit] if g.key in self._map_files and self.outcomes_ready(g) is None]

    def derive_many(self, groups: List[Group], ctx: UnitContext, progress: Callable[[int, int], None],
                    cancelled: Callable[[], bool]) -> Dict[str, str]:
        """Outcomes of many groups (background thread): bypasses the map cache so that it stays with the selection.
        Returns the groups whose files could not be read, with the message; they are tried again next time."""
        errors: Dict[str, str] = {}
        for k, g in enumerate(groups):
            if cancelled():
                break
            try:
                self._derive(g, ctx, read_map_file(self.map_path(g), self.config.method_name))
            except MapReadError as e:
                errors[g.key] = str(e)
            progress(k + 1, len(groups))
        return errors
