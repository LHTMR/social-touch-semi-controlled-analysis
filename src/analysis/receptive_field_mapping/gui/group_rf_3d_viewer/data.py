"""Data of the 3-D groups-of-5 viewer: no Qt, no drawing.

One UnitBundle per neuron x contact type holds everything the window shows: the skin mesh and its UV grid, the neuron's reference (small- and
large-contact half) without the coverage rule (0 %, read from the stored run) and with it (25 %), and for every group of 5 single touches the group
map, the 2-of-5 preview map, and the outline at 0 % and at 25 %. A bundle is built on demand and cached to disk (one pickle per unit and source).

0 %   the stored run: reference = global_rf/unit_<neuron>_<contact>.pkl; group map = maps/_cache/<group_key>.pkl; the group outline is regrown inside the
      reference small-contact foot and its status must equal the stored footseed_groups.csv (raises otherwise).
25 %  source 'computed': reference maps rebuilt with tests/legacy_coverage.legacy_half_map, outlines regrown (large half starts at the small core centre,
      as in the pipeline), every group outline regrown inside the 25 % foot.
      source 'run_folder': the reference pickles and outcome tables of the 25 % run folders are read (raises when missing); the group outline is regrown
      inside their foot and its status must equal the stored footseed_groups.csv of that run.
The group map itself is the same at 0 % and 25 % (the pipeline has no coverage rule on group maps). The 2-of-5 map is a preview of an old rule, not in the pipeline.
"""
from __future__ import annotations

import logging
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from analysis.feature_outcomes.common import StageFolders, StepConfigs, folders_for, load_steps, split_unit
from analysis.feature_outcomes.config import FeatureOutcomesConfig, load_config
from analysis.receptive_field_mapping.global_rf import small_large as SL
from analysis.receptive_field_mapping.groups import group_map as GM
from analysis.receptive_field_mapping.groups import outline as OL
from analysis.receptive_field_mapping.groups import single_touch_inputs as SI
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import SOURCE_COMPUTED, SOURCE_RUN_FOLDER, ZONES, ViewerConfig

log = logging.getLogger(__name__)

CODE_VERSION = 1

STATUS_OK = "ok"
STATUS_BLANK = "no_value_inside_reference"
STATUS_FAILED = "outline_failed"
STATUS_NO_REFERENCE = "no_reference_outline"
STATUS_WORDS = {
    STATUS_OK: "outline ok",
    STATUS_BLANK: "blank: no point of the group inside the reference foot",
    STATUS_FAILED: "outline could not be grown",
    STATUS_NO_REFERENCE: "no outline: the neuron x contact type has no reference outline",
}
HALF_STATUS_WORDS = {SL.STATUS_OK: "outline ok", SL.STATUS_NO_OUTLINE: "no outline"}
HALVES = ("small", "large")


def status_words(status: str) -> str:
    if status not in STATUS_WORDS:
        raise ValueError(f"unknown group outline status {status!r}")
    return STATUS_WORDS[status]


# ------------------------------------------------------------------ data classes
@dataclass(frozen=True)
class MeshData:
    """Skin mesh of the neuron's session and its 150 x 150 UV grid (axis 0 = U, axis 1 = V)."""
    V: np.ndarray            # (n, 3) vertices, mm
    faces: np.ndarray        # (m, 3)
    uv: np.ndarray           # (n, 2) UV of every vertex
    grid_u: np.ndarray       # (150,) U value of the grid rows
    grid_v: np.ndarray       # (150,) V value of the grid columns
    uv_to_mm: float


@dataclass(frozen=True)
class HalfView:
    """One half (small or large contact) of the neuron's reference."""
    half: str
    n: int                                          # single touches of the half
    status: str                                     # SL.STATUS_OK | SL.STATUS_NO_OUTLINE
    reason: str
    z: np.ndarray | None                            # (150, 150) float64 map, NaN outside
    masks: dict[str, np.ndarray] | None             # core / mid / foot bool grids
    start: tuple[int, int] | None


@dataclass(frozen=True)
class ReferenceView:
    small: HalfView
    large: HalfView

    def half(self, name: str) -> HalfView:
        if name not in HALVES:
            raise ValueError(f"unknown half {name!r}")
        return getattr(self, name)


@dataclass(frozen=True)
class OutlineView:
    """Outline of one group at one coverage setting."""
    status: str
    reason: str
    seed: tuple[int, int] | None
    masks: dict[str, np.ndarray] | None


@dataclass(frozen=True)
class GroupRec:
    group_id: int
    group_key: str
    touches: tuple[int, ...]
    n_small: int                                    # single touches of the group that belong to the neuron's small-contact half
    velocity_mm_s: float
    depth_mm: float
    area_mm2: float
    z: np.ndarray                                   # (150, 150) float32 group map (same at 0 % and 25 %)
    out0: OutlineView
    out25: OutlineView
    zone0: Mapping[str, float] | None               # mean firing per zone from the 0 % run
    zone25: Mapping[str, float] | None              # from the 25 % run folder; None with source 'computed'

    @property
    def pressed(self) -> np.ndarray:
        return np.isfinite(self.z)

    @property
    def changed(self) -> bool:
        a, b = self.out0, self.out25
        if a.status != b.status or a.seed != b.seed:
            return True
        if a.masks is None or b.masks is None:
            return False
        return any(not np.array_equal(a.masks[z], b.masks[z]) for z in ZONES)


@dataclass(frozen=True)
class UnitBundle:
    unit: str
    cell_mm: tuple[float, float]
    u_mm: np.ndarray
    v_mm: np.ndarray
    mesh: MeshData
    ref0: ReferenceView
    ref25: ReferenceView
    groups: tuple[GroupRec, ...]
    source_25: str
    coverage_percent: int

    def group(self, group_id: int) -> GroupRec:
        for g in self.groups:
            if g.group_id == group_id:
                return g
        raise KeyError(f"{self.unit}: no group {group_id}")

    def start_distance_mm(self, g: GroupRec, which: str) -> float | None:
        """Distance in mm between the group's start cell and the start cell of the reference small-contact outline (same coverage setting)."""
        out, ref = (g.out0, self.ref0) if which == "0" else (g.out25, self.ref25)
        if out.seed is None or ref.small.start is None:
            return None
        return float(np.hypot(self.u_mm[out.seed[0]] - self.u_mm[ref.small.start[0]], self.v_mm[out.seed[1]] - self.v_mm[ref.small.start[1]]))

    def zone_areas_mm2(self, out: OutlineView) -> dict[str, float] | None:
        return None if out.masks is None else OL.zone_areas_mm2(out.masks, self.cell_mm)


# ------------------------------------------------------------------ store: folders, cache, build
def _import_legacy(cfg: ViewerConfig):
    d = str(cfg.legacy_coverage_dir)
    if not (cfg.legacy_coverage_dir / "legacy_coverage.py").is_file():
        raise FileNotFoundError(f"{cfg.legacy_coverage_dir / 'legacy_coverage.py'} (config key legacy_coverage_dir)")
    if d not in sys.path:
        sys.path.insert(0, d)
    import legacy_coverage as LC
    return LC


def _stamp(p: Path) -> tuple[int, int]:
    if not p.is_file():
        raise FileNotFoundError(p)
    s = p.stat()
    return (s.st_size, s.st_mtime_ns)


def _half_from_outline(h: SL.HalfOutline) -> HalfView:
    return HalfView(h.half, int(h.n), h.status, h.reason, None if h.z is None else np.asarray(h.z, float),
                    None if h.masks is None else {k: np.asarray(h.masks[k], bool) for k in ZONES}, None if h.start is None else (int(h.start[0]), int(h.start[1])))


def _outline_view(z: np.ndarray, cell: tuple[float, float], params, ref: HalfView) -> OutlineView:
    """Group outline regrown inside the reference small-contact foot, exactly as the outcome stage does."""
    if ref.status != SL.STATUS_OK:
        return OutlineView(STATUS_NO_REFERENCE, "the unit has no small-contact outline", None, None)
    g = OL.grow(np.asarray(z, float), cell, params, allowed=ref.masks["foot"])
    if g.status not in (STATUS_OK, STATUS_BLANK, STATUS_FAILED):
        raise ValueError(f"unknown outline status {g.status!r}")
    return OutlineView(g.status, g.reason, None if g.seed is None else (int(g.seed[0]), int(g.seed[1])),
                       None if g.masks is None else {k: np.asarray(g.masks[k], bool) for k in ZONES})


class ViewerStore:
    """Opens the configured run, lists its units and builds or loads the bundle of one unit on demand."""

    def __init__(self, cfg: ViewerConfig) -> None:
        self.cfg = cfg
        self.fo_cfg: FeatureOutcomesConfig = load_config(cfg.feature_outcomes_config)
        self.folders: StageFolders = folders_for(self.fo_cfg, cfg.data_root)
        self.steps: StepConfigs = load_steps(self.fo_cfg, self.folders)
        self.folders25: StageFolders | None = None
        if cfg.source_25 == SOURCE_RUN_FOLDER:
            f = self.folders
            self.folders25 = StageFolders(f.table, f.global_rf.with_name(f.global_rf.name + cfg.global_rf_suffix), f.inputs, f.search, f.maps,
                                          f.outcomes.with_name(f.outcomes.name + cfg.outcomes_suffix), f.fits, f.chance, f.collect, f.verify, f.report)
            for what, p in (("global receptive field", self.folders25.global_rf), ("group outcomes", self.folders25.outcomes)):
                if not p.is_dir():
                    raise FileNotFoundError(f"source_25 is 'run_folder' but the 25 % {what} folder does not exist: {p}")
        self.units: tuple[str, ...] = tuple(self.fo_cfg.scope.units)
        self._bundles: dict[str, UnitBundle] = {}
        self._raw: tuple[str, dict, dict | None] | None = None      # session and single-touch data of the last unit that needed them

    # -- paths
    def cache_file(self, unit: str) -> Path:
        tag = self.cfg.source_25 + (f"{self.cfg.global_rf_suffix}{self.cfg.outcomes_suffix}" if self.cfg.source_25 == SOURCE_RUN_FOLDER else "")
        return self.cfg.cache_dir / f"{unit.replace(' ', '_')}__{tag}__{self.cfg.coverage_percent}.pkl"

    def _inputs_of(self, unit: str) -> dict[str, Path]:
        neuron, contact = split_unit(unit)
        files = {"ref0": self.folders.global_rf / f"unit_{neuron}_{contact}.pkl", "groups": self.folders.search / "groups.csv",
                 "status0": self.folders.outcomes / "footseed_groups.csv", "outcomes0": self.folders.outcomes / "group_outcomes.csv"}
        if self.folders25 is not None:
            files |= {"ref25": self.folders25.global_rf / f"unit_{neuron}_{contact}.pkl", "status25": self.folders25.outcomes / "footseed_groups.csv",
                      "outcomes25": self.folders25.outcomes / "group_outcomes.csv"}
        return files

    def fingerprint(self, unit: str) -> dict[str, Any]:
        return {"version": CODE_VERSION, "source_25": self.cfg.source_25, "coverage_percent": self.cfg.coverage_percent,
                "files": {k: _stamp(p) for k, p in self._inputs_of(unit).items()}}

    # -- readiness and the lazy 2-of-5 preview
    def is_cached(self, unit: str) -> bool:
        """True when a cache file of this unit exists and matches the current inputs."""
        path = self.cache_file(unit)
        if not path.is_file():
            return False
        side = path.with_name(path.name + ".fp")
        if not side.is_file():                      # cache written before the sidecar existed: read its fingerprint once and write the sidecar
            with open(path, "rb") as f:
                self._write_sidecar(side, pickle.load(f)["fingerprint"])
        with open(side, "rb") as f:
            return pickle.load(f) == self.fingerprint(unit)

    @staticmethod
    def _write_sidecar(side: Path, fp: dict) -> None:
        with open(side, "wb") as f:
            pickle.dump(fp, f)

    def preview_file(self, unit: str, g: GroupRec) -> Path:
        return self.cfg.cache_dir / "two_of_five" / f"{unit.replace(' ', '_')}__{self.cfg.coverage_percent}" / f"{g.group_key}.npy"

    def cached_preview(self, unit: str, g: GroupRec) -> np.ndarray | None:
        p = self.preview_file(unit, g)
        return np.load(p) if p.is_file() else None

    def two_of_five(self, unit: str, g: GroupRec) -> np.ndarray:
        """Group map with the 2-of-5 rule (preview, not in the pipeline): from the per-group disk cache, else computed now (loads the unit's single-touch data once)."""
        hit = self.cached_preview(unit, g)
        if hit is not None:
            return hit
        neuron, contact = split_unit(unit)
        if self._raw is None or self._raw[0] != unit or self._raw[2] is None:
            inp = self.steps.global_rf.maps.inputs
            self._raw = (unit, SI.load_session(inp, neuron, contact), SI.load_touch_data(inp, neuron))
        LC = _import_legacy(self.cfg)
        GM.install_interpolation_memo()
        z = np.asarray(LC.legacy_group_map(self._raw[1], self._raw[2], np.asarray(g.touches, np.int64), self.cfg.coverage_percent).z, np.float32)
        p = self.preview_file(unit, g)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp.npy")
        np.save(tmp, z)
        tmp.replace(p)
        return z

    # -- bundle
    def get(self, unit: str, progress: Callable[[int, int, str], None] | None = None) -> UnitBundle:
        if unit not in self.units:
            raise ValueError(f"unit {unit!r} is not in this run: {list(self.units)}")
        if unit in self._bundles:
            return self._bundles[unit]
        fp, path = self.fingerprint(unit), self.cache_file(unit)
        bundle = None
        if path.is_file():
            with open(path, "rb") as f:
                stored = pickle.load(f)
            if stored["fingerprint"] == fp:
                bundle = stored["bundle"]
            else:
                log.warning("cache %s is stale (inputs or code changed); rebuilding", path)
        if bundle is None:
            bundle = self.build(unit, progress)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"fingerprint": fp, "bundle": bundle}, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
            self._write_sidecar(path.with_name(path.name + ".fp"), fp)
        self._bundles[unit] = bundle
        return bundle

    def build(self, unit: str, progress: Callable[[int, int, str], None] | None = None) -> UnitBundle:
        """Build the bundle of one unit from the run outputs (takes about a minute: it loads the single-touch data once)."""
        say = progress if progress is not None else (lambda done, total, text: None)
        neuron, contact = split_unit(unit)
        cfg, folders = self.cfg, self.folders
        LC = _import_legacy(cfg)
        GM.install_interpolation_memo()
        inp, params = self.steps.global_rf.maps.inputs, self.steps.global_rf.maps.area_curve
        files = self._inputs_of(unit)
        say(0, 1, f"{unit}: reading the stored run")
        with open(files["ref0"], "rb") as f:
            ur0: SL.UnitRf = pickle.load(f)
        if ur0.unit != unit:
            raise ValueError(f"{files['ref0']}: holds {ur0.unit!r}, expected {unit!r}")
        sess = SI.load_session(inp, neuron, contact)
        if not (np.array_equal(sess["grid_u"][:, 0] * float(sess["uv_to_mm"]), ur0.u_mm) and np.array_equal(sess["grid_v"][0, :] * float(sess["uv_to_mm"]), ur0.v_mm)):
            raise ValueError(f"{unit}: the session grid differs from the stored reference")
        cell = (float(sess["cell_mm"][0]), float(sess["cell_mm"][1]))
        if tuple(map(float, ur0.cell_mm)) != cell:
            raise ValueError(f"{unit}: cell size {ur0.cell_mm} of the stored reference differs from the session {cell}")
        td = None
        if cfg.source_25 == SOURCE_COMPUTED:
            say(0, 1, f"{unit}: loading the single-touch data (slow, once per unit)")
            td = SI.load_touch_data(inp, neuron)
        self._raw = (unit, sess, td)
        vx = sess["vertex"]
        mesh = MeshData(np.asarray(vx["V"], float), np.asarray(vx["faces"], np.int64), np.asarray(vx["uv"], float), np.asarray(sess["grid_u"][:, 0], float),
                        np.asarray(sess["grid_v"][0, :], float), float(sess["uv_to_mm"]))

        ref0 = ReferenceView(_half_from_outline(ur0.small), _half_from_outline(ur0.large))
        if ur0.small.status == SL.STATUS_OK:       # the stored outline must be what a fresh growth gives (same check as the blank-groups page)
            g = OL.grow(ur0.small.z, cell, params)
            if not (g.status == STATUS_OK and g.seed == ur0.small.start and all(np.array_equal(g.masks[k], ur0.small.masks[k]) for k in ZONES)):
                raise ValueError(f"{unit}: the stored small-contact outline differs from a fresh growth on the stored map")

        if cfg.source_25 == SOURCE_RUN_FOLDER:
            with open(files["ref25"], "rb") as f:
                ur25: SL.UnitRf = pickle.load(f)
            if ur25.unit != unit or not (np.array_equal(ur25.u_mm, ur0.u_mm) and np.array_equal(ur25.v_mm, ur0.v_mm)):
                raise ValueError(f"{files['ref25']}: holds another unit or another grid than the 0 % run")
            ref25 = ReferenceView(_half_from_outline(ur25.small), _half_from_outline(ur25.large))
        else:
            say(0, 1, f"{unit}: rebuilding the reference with the {cfg.coverage_percent} % rule")
            ref25 = self._computed_reference(LC, sess, td, ur0, cell, params, ref0)

        status0 = pd.read_csv(files["status0"])
        status0 = status0[status0.unit == unit].set_index("group_id")
        gt = pd.read_csv(files["groups"])
        gt = gt[gt.unit == unit].sort_values("group_id")
        if gt.empty:
            raise ValueError(f"{unit}: no group in {files['groups']}")
        if set(gt.group_id) != set(status0.index):
            raise ValueError(f"{unit}: groups of the search table and of footseed_groups.csv differ")
        out0 = pd.read_csv(files["outcomes0"])
        out0 = out0[out0.unit == unit].set_index("group_id")
        status25 = out25 = None
        if cfg.source_25 == SOURCE_RUN_FOLDER:
            status25 = pd.read_csv(files["status25"])
            status25 = status25[status25.unit == unit].set_index("group_id")
            out25 = pd.read_csv(files["outcomes25"])
            out25 = out25[out25.unit == unit].set_index("group_id")
        for col in cfg.zone_firing_columns.values():
            if col not in out0.columns:
                raise ValueError(f"{files['outcomes0']}: column {col!r} (config zone_firing_columns) is missing")

        small_set = set(int(t) for t in ur0.small.touches)
        recs: list[GroupRec] = []
        total = len(gt)
        for k, r in enumerate(gt.itertuples()):
            say(k, total, f"{unit}: group {r.group_id} ({k + 1} of {total})")
            gid = int(r.group_id)
            key = str(status0.loc[gid, "group_key"])
            tids = tuple(int(t) for t in str(r.touches).split())
            if len(tids) != GM.GROUP_SIZE:
                raise ValueError(f"{unit} group {gid}: {len(tids)} single touches, expected {GM.GROUP_SIZE}")
            with open(folders.maps / "_cache" / f"{key}.pkl", "rb") as f:
                z = np.asarray(pickle.load(f).z, np.float32)
            if z.shape != (150, 150):
                raise ValueError(f"{unit} group {gid}: map shape {z.shape}")
            o0 = _outline_view(z, cell, params, ref0.small)
            if o0.status != status0.loc[gid, "status"]:
                raise ValueError(f"{unit} group {gid}: stored status {status0.loc[gid, 'status']!r} but regrowth gives {o0.status!r}")
            o25 = _outline_view(z, cell, params, ref25.small)
            if status25 is not None and o25.status != status25.loc[gid, "status"]:
                raise ValueError(f"{unit} group {gid}: stored 25 % status {status25.loc[gid, 'status']!r} but regrowth gives {o25.status!r}")
            recs.append(GroupRec(gid, key, tids, sum(t in small_set for t in tids), float(r.mean_velocity_mm_s), float(r.mean_depth_mm), float(r.geomean_area_mm2),
                                 z, o0, o25, self._zones(out0, gid, key), None if out25 is None else self._zones(out25, gid, key)))
        say(total, total, f"{unit}: done")
        return UnitBundle(unit, cell, np.asarray(ur0.u_mm), np.asarray(ur0.v_mm), mesh, ref0, ref25, tuple(recs), cfg.source_25, cfg.coverage_percent)

    def _zones(self, table: pd.DataFrame, gid: int, key: str) -> dict[str, float]:
        if gid not in table.index:
            raise ValueError(f"group {gid}: missing from the group outcomes table")
        if table.loc[gid, "group_key"] != key:
            raise ValueError(f"group {gid}: group key {table.loc[gid, 'group_key']!r} in the outcomes table, expected {key!r}")
        return {z: float(table.loc[gid, c]) for z, c in self.cfg.zone_firing_columns.items()}

    def _computed_reference(self, LC, sess, td, ur0: SL.UnitRf, cell, params, ref0: ReferenceView) -> ReferenceView:
        pct = self.cfg.coverage_percent
        small = ur0.small
        if small.status != SL.STATUS_OK:
            return ReferenceView(ref0.small, ref0.large)
        hm = LC.legacy_half_map(sess, td, small.touches, pct)
        g = OL.grow(hm.z, cell, params) if np.isfinite(hm.z).any() else None
        if g is None:
            s25 = HalfView("small", int(small.n), SL.STATUS_NO_OUTLINE, "the map has no value left", np.asarray(hm.z, float), None, None)
        elif g.status != STATUS_OK:
            s25 = HalfView("small", int(small.n), SL.STATUS_NO_OUTLINE, f"outline could not be grown: {g.reason}", np.asarray(hm.z, float), None, None)
        elif not g.masks["core"].any():
            s25 = HalfView("small", int(small.n), SL.STATUS_NO_OUTLINE, "outline has no core", np.asarray(hm.z, float), None, None)
        else:
            s25 = HalfView("small", int(small.n), SL.STATUS_OK, "", np.asarray(hm.z, float), {k: np.asarray(g.masks[k], bool) for k in ZONES}, (int(g.seed[0]), int(g.seed[1])))
        large = ur0.large
        if s25.status != SL.STATUS_OK:
            l25 = HalfView("large", int(large.n), SL.STATUS_NO_OUTLINE, f"small half has no outline ({s25.reason})", None, None, None)
        elif large.n < self.steps.global_rf.min_single_touches:
            l25 = ref0.large
        else:
            hl = LC.legacy_half_map(sess, td, large.touches, pct)
            u_mm, v_mm = SL.grid_axes_mm(sess)
            if not np.isfinite(hl.z).any():
                return ReferenceView(s25, HalfView("large", int(large.n), SL.STATUS_NO_OUTLINE, "the map has no value left", np.asarray(hl.z, float), None, None))
            try:
                start, _ = SL.core_centre_start(s25.masks["core"], u_mm, v_mm)
            except ValueError as e:
                l25 = HalfView("large", int(large.n), SL.STATUS_NO_OUTLINE, f"large outline could not start: {e}", np.asarray(hl.z, float), None, None)
            else:
                gl = OL.grow(hl.z, cell, params, seed=start)
                if gl.status != STATUS_OK:
                    l25 = HalfView("large", int(large.n), SL.STATUS_NO_OUTLINE, f"outline could not be grown: {gl.status} {gl.reason}", np.asarray(hl.z, float), None, None)
                elif not gl.masks["core"].any():
                    l25 = HalfView("large", int(large.n), SL.STATUS_NO_OUTLINE, "outline has no core", np.asarray(hl.z, float), None, None)
                else:
                    l25 = HalfView("large", int(large.n), SL.STATUS_OK, "", np.asarray(hl.z, float), {k: np.asarray(gl.masks[k], bool) for k in ZONES},
                                   (int(gl.seed[0]), int(gl.seed[1])))
        return ReferenceView(s25, l25)
