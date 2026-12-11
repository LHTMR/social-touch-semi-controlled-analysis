"""Synthetic sessions, written in the schema the ``io`` loaders read.

A synthetic session is a small skin patch with known curvature (plane, cylinder
or saddle), a neuron with a known receptive field, and trials of taps and
strokes delivered at 1 kHz. Everything the real pipeline leaves on disk for a
session is produced from it, so the package can be exercised end to end without
the experimental data.

Model
-----
* **Skin**: a patch of :mod:`analysis.rf_drivers.synthetic_surfaces`. Its
  parameter coordinates ``(a, b)`` in mm are the chart every position below is
  given in (isometric for the plane and the cylinder, whose axis is ``b``).
* **Neuron**: ``g(x) = background + peak * exp(-d^2 / 2)``, ``d`` the
  Mahalanobis distance to the field centre (:class:`GroundTruthRF`).
* **Contactor**: a disc of radius ``R`` in the chart, pressed to depth ``D(t)``.
  Vertex ``v`` at chart distance ``r < R`` from its centre is pressed in by
  ``p = D(t) * (1 - (r / R)^2)``; vertices with ``r >= R`` are not in contact.
  A stroke moves the centre along ``b`` at constant speed and depth (so a
  centre-line vertex dwells ``2 R / speed`` seconds under it); a tap stays in
  place while ``D`` follows a half sine.
* **Response**: the firing rate at time ``t`` is driven by where the contactor
  was at ``t - lag``: ``x(t) = background + (g(c(t - lag)) - background) *
  D(t - lag) / D_max``, and the background before contact.
* **Spikes / IFF**: ``iff_mode='rate'`` writes the rate itself as the IFF
  (noise-free; the per-touch values are then exact functionals of ``g``) and
  integrate-and-fire spikes; ``iff_mode='spikes'`` draws Poisson spikes at
  1 kHz and writes the instantaneous frequency as the recordings hold it:
  between two spikes, ``1 /`` their interval (it does not trail the firing).
* **Per-touch maps**: the settled estimator, per touch and vertex,
  ``sum_frames(w * IFF) / n_pen`` with ``w = (p / max_u p) ** alpha``, and the
  maximum IFF over the same frames; written with their frame counts and weights.
* **Frame table**: every 1 kHz sample of every touch with the contact entries
  it was computed from (raw vertex id, ``signed_depth_mm`` = minus the
  penetration), in the layout of the pipeline's playback cache. Beside the
  pressed-in vertices a frame lists the vertices of a thin ring just outside
  the contactor as grazing entries (positive signed depth), and its deepest
  vertex a second time at half its depth: the reduction to one entry per
  pressed-in vertex is the reader's job, as in the recordings.
* **Scan clouds**: the raw scan as a PLY in the session's frame and the same
  points in the frame of a depth camera placed ``CAMERA_DISTANCE_MM`` outside
  the skin (camera at the origin, looking along +z), as the merged folders hold.

Nothing here reads or writes the experimental data: :func:`write_synthetic_dataset`
refuses any root that already holds a file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy import ndarray
from openpyxl import Workbook
from ruamel.yaml import YAML
from scipy.spatial import cKDTree

from analysis.pipeline.output_dirs import (
    ANALYSED_ROOT,
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_MAP_SINGLE_TOUCH,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    TOUCH_COMPUTE_SERIES,
    TOUCH_PREPARE_SESSIONS,
)
from analysis.pipeline.shared_constants import (
    IFF_METRICS,
    SINGLE_TOUCH_RF_ESTIMATOR,
    single_touch_npz_filename,
)
from analysis.rf_drivers.config import SINGLE_TOUCH_SUMMARY_FILENAME, RFDriverConfig
from analysis.rf_drivers.curvature import Surface
from analysis.rf_drivers.io.frames import FRAME_CACHE_SCHEMA_VERSION
from analysis.rf_drivers.io.neuron_table import (
    AFFERENTS_SHEET,
    NEURON_SUMMARY_SHEET,
    UNIT_TYPE_CSV_COLUMNS,
    UNIT_TYPES,
    unit_name_and_participant,
)
from analysis.rf_drivers.io.response_fields import RESPONSE_FIELD_GESTURES
from analysis.rf_drivers.io.scan_cloud import PLY_FORMAT, ply_hash
from analysis.rf_drivers.io.touch_table import (
    GESTURES,
    INSTRUCTED_CONTACTORS,
    INSTRUCTED_FORCES,
    INSTRUCTED_SPEEDS_CM_S,
    SAMPLING_RATE_HZ,
    SERIES_COLUMNS,
)
from analysis.rf_drivers.synthetic_surfaces import make_patch

SURFACE_KINDS: tuple[str, ...] = ("plane", "cylinder", "saddle")
IFF_MODES: tuple[str, ...] = ("rate", "spikes")
#: What the firing rate follows beside the position of the contactor.
#: ``contact_locked``: scaled by the depth of the press (background outside contact);
#: ``stationary``: the field value at the contactor position whatever the contact (for an untuned
#: field: homogeneous firing); ``onset_burst``: contact-locked, times ``1 + 3 exp(-t / 30 ms)`` from
#: the onset of contact (a burst that adapts, with no spatial meaning).
RATE_DYNAMICS: tuple[str, ...] = ("contact_locked", "stationary", "onset_burst")
ONSET_BURST_GAIN = 3.0
#: How the contact footprint depends on the depth of the press.
#: ``fixed_radius``: a disc of the trial's radius whatever the depth (penetration scales with depth);
#: ``grows_with_depth``: a rounded indenter, penetration ``D(t) - D_nominal (r / R)^2``: the footprint
#: has radius ``R sqrt(D(t) / D_nominal)``, so it grows as the press deepens, and the centre is pressed
#: longer than the rim. A tap then follows a half sine on a pedestal of ``TAP_DEPTH_PEDESTAL`` of its
#: depth, so that its first and last samples still press a vertex.
FOOTPRINTS: tuple[str, ...] = ("fixed_radius", "grows_with_depth")
TAP_DEPTH_PEDESTAL = 0.15
ONSET_BURST_TAU_MS = 30.0

MERGED_ROOT = "3_merged"
UNIT_TYPE_CSV_RELPATH = "1_primary/nerve/semicontrol_unit-name_to_unit-type.csv"
AFFERENTS_XLSX_RELPATH = "2_processed/Descriptive_stats_Participants_Afferents.xlsx"
NEURON_SUMMARY_XLSX_RELPATH = "metadata/MNG-DataSummary.xlsx"
OUTPUT_ANALYSED_DIRNAME = "4_analysed - rf_drivers"
CONFIG_FILENAME = "rf_driver_analysis.yaml"

# Non-contact samples written before and after the contact of every touch (ms).
_PADDING_FRAMES = 20

#: Distance of the synthetic depth camera from the patch centre, on the outer side (mm).
CAMERA_DISTANCE_MM = 450.0
# The camera is not on the patch normal: it sits off-axis by these chart offsets (mm).
_CAMERA_OFFSET_AB = (15.0, -25.0)


# ---------------------------------------------------------------------------
# Specifications
# ---------------------------------------------------------------------------

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class GroundTruthRF:
    """Receptive field in chart coordinates (mm): Gaussian bump on a background."""

    background_hz: float
    peak_hz: float                      # height of the bump above the background
    centre_ab: tuple[float, float]
    sd_major_mm: float
    sd_minor_mm: float
    angle_deg: float                    # major axis, anticlockwise from the chart +a axis

    def __post_init__(self) -> None:
        _require(self.background_hz >= 0 and self.peak_hz > 0, "RF needs background_hz >= 0 and peak_hz > 0.")
        _require(self.sd_major_mm >= self.sd_minor_mm > 0, "RF needs sd_major_mm >= sd_minor_mm > 0.")
        _require(len(self.centre_ab) == 2, "RF centre_ab must be (a, b).")

    def rate(self, ab: ndarray) -> ndarray:
        """Firing rate (Hz) for a contactor centred at chart position(s) ``ab`` (..., 2)."""
        ab = np.asarray(ab, dtype=np.float64)
        delta = ab - np.asarray(self.centre_ab, dtype=np.float64)
        cos, sin = np.cos(np.radians(self.angle_deg)), np.sin(np.radians(self.angle_deg))
        along = cos * delta[..., 0] + sin * delta[..., 1]
        across = -sin * delta[..., 0] + cos * delta[..., 1]
        d2 = (along / self.sd_major_mm) ** 2 + (across / self.sd_minor_mm) ** 2
        return self.background_hz + self.peak_hz * np.exp(-0.5 * d2)


@dataclass(frozen=True)
class TrialSpec:
    """One trial: touches that share gesture, speed, contactor and instructions."""

    block_order_id: int
    gesture: str                        # 'tap' or 'stroke'
    n_touches: int
    speed_mm_s: float                   # stroke: contactor speed; tap: reported hand speed
    contactor_radius_mm: float          # radius of the contact footprint
    max_depth_mm: float
    stroke_length_mm: Optional[float]   # strokes only
    tap_duration_s: Optional[float]     # taps only
    speed_instructed_cm_s: float
    contactor_instructed: str
    force_instructed: str
    n_no_contact_touches: int           # extra touches in which the tracker reports no contact

    def __post_init__(self) -> None:
        _require(self.gesture in GESTURES, f"gesture must be one of {GESTURES}, got {self.gesture!r}.")
        _require(self.block_order_id >= 1 and self.n_touches >= 1 and self.n_no_contact_touches >= 0,
                 "TrialSpec needs block_order_id >= 1, n_touches >= 1, n_no_contact_touches >= 0.")
        _require(self.speed_mm_s > 0 and self.contactor_radius_mm > 0 and self.max_depth_mm > 0,
                 "speed_mm_s, contactor_radius_mm and max_depth_mm must be > 0.")
        if self.gesture == "stroke":
            _require(self.stroke_length_mm is not None and self.stroke_length_mm > 0
                     and self.tap_duration_s is None,
                     "A stroke trial needs stroke_length_mm > 0 and tap_duration_s None.")
        else:
            _require(self.tap_duration_s is not None and self.tap_duration_s > 0
                     and self.stroke_length_mm is None,
                     "A tap trial needs tap_duration_s > 0 and stroke_length_mm None.")
        _require(self.speed_instructed_cm_s in INSTRUCTED_SPEEDS_CM_S,
                 f"speed_instructed_cm_s must be one of {INSTRUCTED_SPEEDS_CM_S}.")
        _require(self.contactor_instructed in INSTRUCTED_CONTACTORS,
                 f"contactor_instructed must be one of {INSTRUCTED_CONTACTORS}.")
        _require(self.force_instructed in INSTRUCTED_FORCES,
                 f"force_instructed must be one of {INSTRUCTED_FORCES}.")

    @property
    def contact_frames(self) -> int:
        """Number of 1 kHz contact samples of one touch of this trial."""
        duration_s = (self.stroke_length_mm / self.speed_mm_s if self.gesture == "stroke"
                      else self.tap_duration_s)
        return int(round(duration_s * SAMPLING_RATE_HZ))


@dataclass(frozen=True)
class SessionSpec:
    """Everything that defines one synthetic session."""

    session_id: str
    unit_type: str
    site: str                           # 'contact position' of the neuron summary
    site_afferents_sheet: str           # 'Location' of the afferents sheet
    surface_kind: str                   # 'plane', 'cylinder' or 'saddle'
    surface_radius_mm: float            # cylinder radius; first saddle radius; unused value must still be > 0
    saddle_second_radius_mm: float
    surface_half_width_mm: float        # radius of the patch in the chart
    surface_strip_half_width_mm: Optional[float]  # keep |a| <= this (a digit-like strip); None = whole disc
    surface_pitch_mm: float
    scan_noise_sd_mm: float
    rf: GroundTruthRF
    trials: tuple[TrialSpec, ...]
    touch_position_sd_mm: float         # scatter of the touch centres around the RF centre
    response_lag_ms: float
    depth_weight_alpha: float
    iff_mode: str                       # 'rate' or 'spikes'
    rate_dynamics: str                  # one of RATE_DYNAMICS
    footprint: str                      # one of FOOTPRINTS
    touch_depth_log_sd: float           # SD of ln(depth of a touch / depth of its trial); 0: every touch as deep
    depth_dropout_fraction: float       # share of contact samples whose depth / area the tracker drops
    seed: int

    def __post_init__(self) -> None:
        unit_name_and_participant(self.session_id)
        _require(self.unit_type in UNIT_TYPES, f"unit_type must be one of {UNIT_TYPES}.")
        _require(self.surface_kind in SURFACE_KINDS, f"surface_kind must be one of {SURFACE_KINDS}.")
        _require(self.surface_radius_mm > 0 and self.saddle_second_radius_mm > 0
                 and self.surface_half_width_mm > 0 and self.surface_pitch_mm > 0,
                 "Surface radii, half width and pitch must be > 0.")
        _require(self.surface_strip_half_width_mm is None or self.surface_strip_half_width_mm > 0,
                 "surface_strip_half_width_mm must be > 0 or None.")
        _require(self.scan_noise_sd_mm >= 0 and self.touch_position_sd_mm >= 0
                 and self.response_lag_ms >= 0 and self.depth_weight_alpha >= 0,
                 "Noise, scatter, lag and alpha must be >= 0.")
        _require(float(self.response_lag_ms) == round(self.response_lag_ms),
                 "response_lag_ms must be a whole number of 1 kHz samples.")
        _require(self.iff_mode in IFF_MODES, f"iff_mode must be one of {IFF_MODES}.")
        _require(self.rate_dynamics in RATE_DYNAMICS, f"rate_dynamics must be one of {RATE_DYNAMICS}.")
        _require(self.footprint in FOOTPRINTS, f"footprint must be one of {FOOTPRINTS}.")
        _require(self.touch_depth_log_sd >= 0, "touch_depth_log_sd must be >= 0.")
        _require(0 <= self.depth_dropout_fraction < 1, "depth_dropout_fraction must be in [0, 1).")
        _require(len(self.trials) > 0, "A session needs at least one trial.")
        _require(len(self.site.strip()) > 0 and len(self.site_afferents_sheet.strip()) > 0,
                 "site and site_afferents_sheet must be non-empty.")


@dataclass(frozen=True)
class SyntheticSession:
    """A generated session: the arrays of every file plus the ground truth."""

    spec: SessionSpec
    vertices: ndarray                   # (N, 3) cleaned mesh, mm
    faces: ndarray                      # (M, 3) int64
    chart_ab: ndarray                   # (N, 2) chart coordinates of the cleaned vertices, mm
    raw_vertices: ndarray               # (N, 3) raw scan: the cleaned vertices in another order
    clean_to_raw: ndarray               # (N,) raw vertex id of each cleaned vertex
    true_k1: float                      # principal curvatures at the patch centre, 1/mm
    true_k2: float
    interior_xyz: ndarray               # a point on the inner side of the skin
    camera_position_xyz: ndarray        # depth camera, on the outer side
    camera_rotation: ndarray            # (3, 3): session frame = camera frame @ rotation.T + camera position
    true_rate_hz: ndarray               # (N,) g at every cleaned vertex
    touches: pd.DataFrame               # one row per touch: key, trial index, labels, geometry, frame counts
    series: pd.DataFrame                # the 1 kHz table (SERIES_COLUMNS)
    touch_id_map: dict                  # {(block label, trial, touch): row}
    rf_data: dict                       # {metric: {row: [(raw vertex id, value), ...]}}
    rf_n_penetrating_frames: dict       # {row: [(raw vertex id, n_pen), ...]}
    rf_weight_sum: dict
    rf_n_eff: dict
    response_fields: dict               # arrays of <sid>_response_fields.npz
    frame_table: dict                   # arrays of <sid>_prepared_playback_cache.npz (io.frames layout)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _drop_unreferenced(points: ndarray, faces: ndarray, chart: ndarray) -> tuple[ndarray, ndarray, ndarray]:
    used = np.zeros(len(points), dtype=bool)
    used[faces.ravel()] = True
    remap = -np.ones(len(points), dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    return points[used], remap[faces], chart[used]


def _spike_train(rate_hz: ndarray, iff_mode: str, rng: np.random.Generator) -> tuple[ndarray, ndarray]:
    """(spikes 0/1, IFF in Hz) for one touch sampled at 1 kHz."""
    if rate_hz.max() >= SAMPLING_RATE_HZ:
        raise ValueError(f"Rate {rate_hz.max():.1f} Hz cannot be sampled at {SAMPLING_RATE_HZ:g} Hz.")
    if iff_mode == "rate":
        # Integrate-and-fire: one spike each time the integrated rate passes an integer.
        phase = np.floor(np.cumsum(rate_hz) / SAMPLING_RATE_HZ)
        spikes = np.diff(np.concatenate([[0.0], phase])) > 0
        return spikes.astype(np.float64), rate_hz.astype(np.float64)
    spikes = rng.random(len(rate_hz)) < rate_hz / SAMPLING_RATE_HZ
    iff = np.zeros(len(rate_hz))
    times = np.flatnonzero(spikes)
    # As in the recordings: between two spikes the frequency is 1 / their interval, written from the
    # frame after the first spike to the frame of the second; 0 before the first and after the last.
    for previous, current in zip(times[:-1], times[1:]):
        iff[previous + 1:current + 1] = SAMPLING_RATE_HZ / (current - previous)
    return spikes.astype(np.float64), iff


def _camera_pose() -> tuple[ndarray, ndarray]:
    """(position, rotation) of the synthetic camera in the session frame.

    The patches have their outward normal along +z at the origin. The camera
    looks at the origin: its +z axis points from the camera to the patch, so
    every scan point has a positive depth.
    """
    position = np.array([_CAMERA_OFFSET_AB[0], _CAMERA_OFFSET_AB[1], CAMERA_DISTANCE_MM])
    z_axis = -position / np.linalg.norm(position)
    x_axis = np.cross([0.0, 1.0, 0.0], z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return position, np.stack([x_axis, y_axis, z_axis], axis=1)


def camera_frame_points(points: ndarray, camera_position_xyz: ndarray, camera_rotation: ndarray) -> ndarray:
    """Session-frame points expressed in the camera frame (inverse of ``p = c @ R.T + t``)."""
    return (np.asarray(points, dtype=np.float64) - camera_position_xyz) @ camera_rotation


def simulate_session(spec: SessionSpec) -> SyntheticSession:
    """Generate one session from *spec*. Deterministic given ``spec.seed``."""
    rng = np.random.default_rng(spec.seed)
    strip = spec.surface_strip_half_width_mm
    patch = make_patch(
        spec.surface_kind, rng, radius_a=spec.surface_radius_mm, radius_b=spec.saddle_second_radius_mm,
        half_width=spec.surface_half_width_mm, pitch=spec.surface_pitch_mm, noise_sd=spec.scan_noise_sd_mm,
        cut_offset=strip, cut_low=None if strip is None else -strip,
    )
    vertices, faces, chart = _drop_unreferenced(patch.points, patch.faces, patch.chart_ab)
    surface = Surface(vertices, faces)
    n_vertices = len(vertices)
    # The raw scan lists the same points in another order, so that vertex ids differ.
    raw_of_clean = rng.permutation(n_vertices)
    raw_vertices = np.empty_like(vertices)
    raw_vertices[raw_of_clean] = vertices
    chart_tree = cKDTree(chart)
    lag = int(round(spec.response_lag_ms))

    touch_rows, series_parts = [], []
    frame_parts = {name: [] for name in ("block", "trial_touch", "n_frames", "iff", "spikes", "counts",
                                          "vertex", "depth")}
    touch_id_map: dict = {}
    rf_data = {metric: {} for metric in IFF_METRICS}
    rf_n_pen: dict = {}
    rf_weight_sum: dict = {}
    rf_n_eff: dict = {}
    clock = 0
    trial_counter: dict[int, int] = {}
    row = 0
    stroke_counter = 0
    for trial_index, trial in enumerate(spec.trials):
        trial_counter[trial.block_order_id] = trial_counter.get(trial.block_order_id, 0) + 1
        trial_id = trial_counter[trial.block_order_id]
        n_contact = trial.contact_frames
        _require(n_contact >= 2, f"{spec.session_id}: a touch needs at least 2 contact samples, got {n_contact}.")
        for touch_number in range(1, trial.n_touches + trial.n_no_contact_touches + 1):
            has_contact = touch_number <= trial.n_touches
            centre = np.asarray(spec.rf.centre_ab) + rng.normal(0.0, spec.touch_position_sd_mm, size=2)
            # Depth of this touch; the firing drive stays relative to the trial's nominal depth.
            touch_depth = trial.max_depth_mm * (
                float(np.exp(rng.normal(0.0, spec.touch_depth_log_sd))) if spec.touch_depth_log_sd > 0 else 1.0)
            grows = spec.footprint == "grows_with_depth"
            tau = np.arange(n_contact, dtype=np.float64)                 # ms since contact onset
            if trial.gesture == "stroke":
                direction = 1.0 if stroke_counter % 2 == 0 else -1.0
                stroke_counter += 1
                half = 0.5 * trial.stroke_length_mm
                start_b = centre[1] - direction * half
                step = direction * trial.speed_mm_s / SAMPLING_RATE_HZ
                gesture_type = "stroke_proximal" if direction > 0 else "stroke_distal"

                def position(t_ms: ndarray, _c=centre, _s=start_b, _k=step) -> ndarray:
                    return np.stack([np.full(len(t_ms), _c[0]), _s + _k * t_ms], axis=1)

                def depth(t_ms: ndarray, _n=n_contact, _d=touch_depth) -> ndarray:
                    return np.where((t_ms >= 0) & (t_ms < _n), _d, 0.0)
            else:
                direction = 0.0
                gesture_type = "tap"

                def position(t_ms: ndarray, _c=centre) -> ndarray:
                    return np.tile(_c, (len(t_ms), 1))

                def depth(t_ms: ndarray, _n=n_contact, _d=touch_depth,
                          _p=TAP_DEPTH_PEDESTAL if grows else 0.0) -> ndarray:
                    inside = (t_ms >= 0) & (t_ms < _n)
                    return np.where(inside, _d * (_p + (1.0 - _p) * np.sin(np.pi * (t_ms + 0.5) / _n)), 0.0)

            # Samples of the touch: padding, contact, padding long enough for the lagged response.
            t_all = np.arange(-_PADDING_FRAMES, n_contact + lag + _PADDING_FRAMES, dtype=np.float64)
            in_contact = (t_all >= 0) & (t_all < n_contact) & has_contact
            drive = depth(t_all - lag) / trial.max_depth_mm if has_contact else np.zeros(len(t_all))
            if spec.rate_dynamics == "stationary":
                drive = np.ones(len(t_all))
            elif spec.rate_dynamics == "onset_burst":
                since_onset = np.maximum(t_all - lag, 0.0)
                drive = drive * (1.0 + ONSET_BURST_GAIN * np.exp(-since_onset / ONSET_BURST_TAU_MS))
            rate = spec.rf.background_hz + (spec.rf.rate(position(t_all - lag)) - spec.rf.background_hz) * drive
            spikes, iff = _spike_train(rate, spec.iff_mode, rng)

            contact_depth = np.full(len(t_all), np.nan)
            contact_area = np.full(len(t_all), np.nan)
            entry_counts = np.zeros(len(t_all), dtype=np.int64)
            entry_vertex, entry_depth = [], []
            pairs = {name: [] for name in ("mean", "max", "n_pen", "weight_sum", "n_eff")}
            if has_contact:
                centres = position(tau)
                # Every vertex the contactor can reach lies within (radius + path length) of an end.
                # Radius of the footprint at every contact sample.
                radius = (trial.contactor_radius_mm * np.sqrt(depth(tau) / trial.max_depth_mm) if grows
                          else np.full(n_contact, trial.contactor_radius_mm))[:, None]
                reach = float(radius.max()) + (
                    trial.stroke_length_mm if trial.gesture == "stroke" else 0.0)
                candidates = np.unique(np.concatenate(
                    chart_tree.query_ball_point(centres[[0, -1]], reach))).astype(np.int64)
                distance = np.linalg.norm(chart[candidates][None, :, :] - centres[:, None, :], axis=2)
                penetration = depth(tau)[:, None] * (1.0 - (distance / radius) ** 2)
                pressed = (distance < radius) & (penetration > 0)
                _require(bool(pressed.any(axis=1).all()),
                         f"{spec.session_id}: a contact sample of trial {trial_id} presses no vertex; "
                         f"the contactor left the mesh or is smaller than the mesh pitch.")
                penetration = np.where(pressed, penetration, 0.0)
                deepest = penetration.max(axis=1)
                weight = np.where(pressed, (penetration / deepest[:, None]) ** spec.depth_weight_alpha, 0.0)
                x = iff[in_contact]
                touched = pressed.any(axis=0)
                n_pen = pressed[:, touched].sum(axis=0)
                weight_touched = weight[:, touched]
                value_sum = (weight_touched * x[:, None]).sum(axis=0)
                weight_sum = weight_touched.sum(axis=0)
                largest = np.where(pressed[:, touched], x[:, None], -np.inf).max(axis=0)
                raw_ids = raw_of_clean[candidates[touched]]
                order = np.argsort(raw_ids)
                columns = {
                    "mean": value_sum / n_pen, "max": largest, "n_pen": n_pen,
                    "weight_sum": weight_sum, "n_eff": weight_sum ** 2 / (weight_touched ** 2).sum(axis=0),
                }
                for name, column in columns.items():
                    cast = int if name == "n_pen" else float
                    pairs[name] = [(int(raw_ids[i]), cast(column[i])) for i in order]
                # Frame table: pressed-in entries, a grazing ring, and the deepest vertex listed twice.
                grazing = (distance >= radius) & (distance < 1.1 * radius)
                raw_candidates = raw_of_clean[candidates]
                listed = pressed | grazing
                frame_of_entry, candidate = np.nonzero(listed)             # frame by frame
                top = np.argmax(penetration, axis=1)                       # deepest vertex of each frame
                every_frame = np.arange(n_contact)
                frame_of_entry = np.concatenate([frame_of_entry, every_frame])
                signed_depth = np.concatenate([
                    np.where(pressed[listed], -penetration[listed], 0.05), -0.5 * penetration[every_frame, top]])
                in_frame_order = np.argsort(frame_of_entry, kind="stable")
                entry_vertex.append(raw_candidates[np.concatenate([candidate, top])][in_frame_order])
                entry_depth.append(signed_depth[in_frame_order])
                entry_counts[in_contact] = listed.sum(axis=1) + 1
                contact_depth[in_contact] = deepest
                contact_area[in_contact] = (pressed * surface.vertex_area[candidates][None, :]).sum(axis=1)
                dropped = in_contact & (rng.random(len(t_all)) < spec.depth_dropout_fraction)
                contact_depth[dropped] = np.nan
                contact_area[dropped] = np.nan

            frame_parts["block"].append(f"{trial.block_order_id:02d}")
            frame_parts["trial_touch"].append((trial_id, touch_number))
            frame_parts["n_frames"].append(len(t_all))
            frame_parts["iff"].append(iff)
            frame_parts["spikes"].append(spikes.astype(bool))
            frame_parts["counts"].append(entry_counts)
            frame_parts["vertex"].extend(entry_vertex)
            frame_parts["depth"].extend(entry_depth)
            touch_id_map[(f"{trial.block_order_id:02d}", trial_id, touch_number)] = row
            rf_data["mean"][row], rf_data["max"][row] = pairs["mean"], pairs["max"]
            rf_n_pen[row], rf_weight_sum[row], rf_n_eff[row] = pairs["n_pen"], pairs["weight_sum"], pairs["n_eff"]
            series_parts.append(pd.DataFrame({
                "time": (clock + np.arange(len(t_all))) / SAMPLING_RATE_HZ,
                "block_order_id": trial.block_order_id,
                "trial_id": float(trial_id),
                "single_touch_id": float(touch_number),
                "type_metadata": trial.gesture,
                "speed_metadata": trial.speed_instructed_cm_s,
                "contact_area_metadata": trial.contactor_instructed,
                "force_metadata": trial.force_instructed,
                "gesture_type": gesture_type,
                "contact_detected": in_contact.astype(np.int64),
                "contact_depth": contact_depth,
                "contact_area": contact_area,
                "hand_velocity_amplitude": trial.speed_mm_s,
                "Nerve_freq": iff,
                "Nerve_spike": spikes,
            })[list(SERIES_COLUMNS)])
            touch_rows.append({
                "row": row, "trial_index": trial_index, "block_order_id": trial.block_order_id, "trial_id": trial_id,
                "single_touch_id": touch_number, "gesture": trial.gesture, "gesture_type": gesture_type,
                "has_contact": has_contact, "direction": direction, "centre_a": centre[0], "centre_b": centre[1],
                "speed_mm_s": trial.speed_mm_s, "contactor_radius_mm": trial.contactor_radius_mm,
                "n_contact_frames": n_contact if has_contact else 0, "n_samples": len(t_all),
                "n_footprint_vertices": len(pairs["mean"]),
            })
            clock += len(t_all) + 100                                   # touches are not contiguous in time
            row += 1

    touches = pd.DataFrame(touch_rows)
    response_fields = _build_response_fields(spec.session_id, vertices, faces, chart, raw_of_clean,
                                             rf_data["mean"], touches)
    camera_position, camera_rotation = _camera_pose()
    return SyntheticSession(
        spec=spec, vertices=vertices, faces=faces, chart_ab=chart, raw_vertices=raw_vertices,
        clean_to_raw=raw_of_clean, true_k1=patch.k1, true_k2=patch.k2, interior_xyz=patch.interior_xyz,
        camera_position_xyz=camera_position, camera_rotation=camera_rotation,
        true_rate_hz=spec.rf.rate(chart), touches=touches, series=pd.concat(series_parts, ignore_index=True),
        touch_id_map=touch_id_map, rf_data=rf_data, rf_n_penetrating_frames=rf_n_pen,
        rf_weight_sum=rf_weight_sum, rf_n_eff=rf_n_eff, response_fields=response_fields,
        frame_table={
            "cache_schema_version": np.array(FRAME_CACHE_SCHEMA_VERSION, dtype=np.int64),
            "touch_keys": np.array(frame_parts["trial_touch"], dtype=np.int64).reshape(-1, 2),
            "touch_block_ids": np.array(frame_parts["block"], dtype=str),
            "frame_spikes_counts": np.array(frame_parts["n_frames"], dtype=np.int64),
            "frame_spikes_data": np.concatenate(frame_parts["spikes"]),
            "frame_iff_data": np.concatenate(frame_parts["iff"]).astype(np.float64),
            "cp_counts": np.concatenate(frame_parts["counts"]),
            "cp_vtx": (np.concatenate(frame_parts["vertex"]).astype(np.int32) if frame_parts["vertex"]
                       else np.empty(0, dtype=np.int32)),
            "cp_depth": (np.concatenate(frame_parts["depth"]).astype(np.float64) if frame_parts["depth"]
                         else np.empty(0, dtype=np.float64)),
        },
    )


def _build_response_fields(session_id, vertices, faces, chart, raw_of_clean, mean_pairs, touches) -> dict:
    """The stage-40 arrays: per gesture subset, the mean over touches on the cleaned mesh.

    Written as a dense touch x vertex table on purpose: it shares no code with
    ``parity.mean_over_touches``, which it is compared with.
    """
    n = len(vertices)
    dense = np.full((len(touches), n), np.nan)
    for row, pairs in mean_pairs.items():
        for raw_id, value in pairs:
            dense[row, raw_id] = value
    labels = touches.sort_values("row")["gesture_type"].to_numpy()
    subsets = {
        "all": np.ones(len(labels), dtype=bool),
        "stroke": np.isin(labels, ("stroke_proximal", "stroke_distal")),
        "tap": labels == "tap",
        "stroke_proximal": labels == "stroke_proximal",
        "stroke_distal": labels == "stroke_distal",
    }
    gestures = [g for g in RESPONSE_FIELD_GESTURES if subsets[g].any()]
    arrays = {
        "forearm_uv": chart.astype(np.float64),
        "forearm_faces": faces.astype(np.int32),
        "forearm_V": vertices.astype(np.float64),
        "session_id": np.array(session_id, dtype=object),
        "gesture_types": np.array(gestures, dtype=object),
    }
    for gesture in gestures:
        block = dense[subsets[gesture]]
        count = np.sum(~np.isnan(block), axis=0)
        total = np.nansum(block, axis=0)
        raw_map = np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)
        arrays[f"heatmap_pre_threshold_{gesture}"] = raw_map[raw_of_clean].astype(np.float64)
        arrays[f"unique_count_{gesture}"] = count[raw_of_clean].astype(np.int64)
        arrays[f"n_touches_{gesture}"] = np.int64(subsets[gesture].sum())
    return arrays


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _sha256(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def write_ply_points(ply_path: Path, points: ndarray, *, with_normals: bool) -> None:
    """Write a point cloud as Open3D does: doubles ``x y z`` (then ``nx ny nz``), then ``uchar`` colours."""
    points = np.asarray(points, dtype=np.float64)
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if with_normals:
        fields += [("nx", "<f8"), ("ny", "<f8"), ("nz", "<f8")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    table = np.zeros(len(points), dtype=np.dtype(fields))
    table["x"], table["y"], table["z"] = points[:, 0], points[:, 1], points[:, 2]
    if with_normals:
        table["nz"] = -1.0                      # towards the camera; no reader of this package uses it
    for channel in ("red", "green", "blue"):
        table[channel] = 180
    type_names = {"<f8": "double", "u1": "uchar"}
    header = ["ply", f"format {PLY_FORMAT}", "comment Created by Open3D", f"element vertex {len(points)}"]
    header += [f"property {type_names[kind]} {name}" for name, kind in fields]
    header.append("end_header")
    with open(ply_path, "wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        handle.write(table.tobytes())


def _write_session(session: SyntheticSession, data_root: Path) -> None:
    spec, sid = session.spec, session.spec.session_id
    analysed = data_root / ANALYSED_ROOT

    merged = data_root / MERGED_ROOT / sid
    merged.mkdir(parents=True)
    np.save(merged / f"{sid}_forearm_vertices.npy", session.raw_vertices)
    scan_ply = merged / f"{sid}_forearm.ply"
    write_ply_points(scan_ply, session.raw_vertices, with_normals=False)
    (merged / "forearm_deduped").mkdir()
    write_ply_points(
        merged / "forearm_deduped" / f"{sid}_forearm.ply",
        camera_frame_points(session.raw_vertices, session.camera_position_xyz, session.camera_rotation),
        with_normals=True)

    slim = analysed / SPATIAL_PRECOMPUTE_SLIM_UV / sid
    slim.mkdir(parents=True)
    centre_vid = int(np.argmin(np.linalg.norm(session.chart_ab, axis=1)))
    np.savez(
        slim / f"{sid}_slim_uv.npz",
        V=session.vertices, F=session.faces.astype(np.int32), uv=session.chart_ab,
        center_vid=np.int32(centre_vid), boundary_vid=np.int32(0), ply_mtime=np.float64(0.0),
        ply_hash=ply_hash(scan_ply), rf_npz_mtime=np.float64(0.0),
        centroid_3d=session.vertices[centre_vid], mesh_method="bpa",
        config_hash=_sha256(repr(spec).encode("utf-8")),
    )

    single = analysed / SPATIAL_MAP_SINGLE_TOUCH / sid
    single.mkdir(parents=True)
    for metric in IFF_METRICS:
        np.savez(
            single / single_touch_npz_filename(metric),
            touch_id_map=session.touch_id_map, rf_data=session.rf_data[metric], neuron_mode="iff",
            rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR, rf_weight_sum=session.rf_weight_sum,
            rf_n_eff=session.rf_n_eff, rf_n_penetrating_frames=session.rf_n_penetrating_frames,
            depth_weight_alpha=float(spec.depth_weight_alpha),
        )
    with open(single / SINGLE_TOUCH_SUMMARY_FILENAME, "w", encoding="utf-8") as handle:
        json.dump({
            "session_id": sid, "neuron_mode": "iff", "n_touches": len(session.touches),
            "n_vertices": len(session.raw_vertices), "rf_estimator": SINGLE_TOUCH_RF_ESTIMATOR,
            "depth_weight_alpha": float(spec.depth_weight_alpha),
            "no_estimate_vertices": {"no_penetrating_frame": 0, "nan_neuron_value": 0, "total": 0,
                                     "touches_with_no_penetrating_frame": 0},
        }, handle, indent=1)

    fields = analysed / SPATIAL_BUILD_RESPONSE_FIELDS / sid
    fields.mkdir(parents=True)
    np.savez(fields / f"{sid}_response_fields.npz", **session.response_fields)

    prepared_dir = analysed / TOUCH_PREPARE_SESSIONS
    prepared_dir.mkdir(parents=True, exist_ok=True)
    np.savez(prepared_dir / f"{sid}_prepared_playback_cache.npz", **session.frame_table)

    series_dir = analysed / TOUCH_COMPUTE_SERIES
    series_dir.mkdir(parents=True, exist_ok=True)
    session.series.to_csv(series_dir / f"{sid}_series_augmented.csv", index=False)


def _write_neuron_metadata(specs: tuple[SessionSpec, ...], root: Path, data_root: Path) -> None:
    units = [(unit_name_and_participant(s.session_id)[0], s) for s in specs]

    csv_path = data_root / UNIT_TYPE_CSV_RELPATH
    csv_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [[unit, s.unit_type, 50.0, 40] for unit, s in units], columns=list(UNIT_TYPE_CSV_COLUMNS),
    ).to_csv(csv_path, index=False)

    # Neuron summary: type in a first column without a header; one row per touch
    # paradigm, the site typed on the first of them only.
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = NEURON_SUMMARY_SHEET
    sheet.append([None, "unit name", None, "touch paradigm", "# of trails", "contact position"])
    for unit, s in units:
        sheet.append([s.unit_type, unit, None, "emotion", 1, s.site])
        sheet.append([s.unit_type, unit, None, "semi-controlled", len(s.trials), None])
    summary_path = root / NEURON_SUMMARY_XLSX_RELPATH
    summary_path.parent.mkdir(parents=True)
    workbook.save(summary_path)

    afferents_path = data_root / AFFERENTS_XLSX_RELPATH
    afferents_path.parent.mkdir(parents=True)
    afferents = pd.DataFrame(
        [{"Unit_name": unit, "Unit_type": s.unit_type, "Location": s.site_afferents_sheet,
          "Nerve": "Radial", "Zoom_file": recording}
         for unit, s in units for recording in (1, 2)]
    )
    with pd.ExcelWriter(afferents_path, engine="openpyxl") as writer:
        afferents.to_excel(writer, sheet_name=AFFERENTS_SHEET, index=False)


def write_synthetic_dataset(root: Path, specs: tuple[SessionSpec, ...], template: RFDriverConfig) -> Path:
    """Generate every session of *specs* under *root* and return the config path.

    ``root`` must be empty or absent: nothing existing is ever overwritten. The
    written config points at ``root``; its unit checks, curvature settings and
    parity tolerances are copied from *template* (the shipped config), its
    estimator settings and touch counts come from what was generated.
    """
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Refusing to write a synthetic data set into non-empty folder {root}.")
    _require(len(specs) > 0, "At least one session is needed.")
    session_ids = [s.session_id for s in specs]
    _require(len(set(session_ids)) == len(session_ids), f"Duplicate session ids: {session_ids}.")
    units = [unit_name_and_participant(sid)[0] for sid in session_ids]
    _require(len(set(units)) == len(units), f"Two sessions share a unit name: {units}.")
    alphas = {float(s.depth_weight_alpha) for s in specs}
    _require(len(alphas) == 1, f"All sessions must share one depth_weight_alpha, got {sorted(alphas)}.")

    data_root = root / "data"
    data_root.mkdir(parents=True)
    counts: dict[str, int] = {}
    for spec in specs:
        session = simulate_session(spec)
        _write_session(session, data_root)
        counts[spec.session_id] = len(session.touches)
    _write_neuron_metadata(specs, root, data_root)

    ranges = template.plausible_ranges

    def section(settings) -> dict:
        return {name: (list(value) if isinstance(value, tuple) else value)
                for name, value in ((n, getattr(settings, n)) for n in settings.__dataclass_fields__)}
    config = {
        "data_root": data_root.resolve().as_posix(),
        "input_analysed_dir": ANALYSED_ROOT,
        "merged_dir": MERGED_ROOT,
        "output_analysed_dir": OUTPUT_ANALYSED_DIRNAME,
        "unit_type_csv": UNIT_TYPE_CSV_RELPATH,
        "neuron_summary_xlsx": (root / NEURON_SUMMARY_XLSX_RELPATH).resolve().as_posix(),
        "afferents_xlsx": AFFERENTS_XLSX_RELPATH,
        "iff_metric": "mean",
        "expected_rf_estimator": SINGLE_TOUCH_RF_ESTIMATOR,
        "expected_depth_weight_alpha": alphas.pop(),
        "expected_neuron_mode": "iff",
        "clean_to_raw_max_distance_mm": template.clean_to_raw_max_distance_mm,
        "parity_max_abs_difference_hz": template.parity_max_abs_difference_hz,
        "parity_max_definition_mismatch_fraction": template.parity_max_definition_mismatch_fraction,
        "plausible_ranges": {name: list(getattr(ranges, name)) for name in ranges.__dataclass_fields__},
        "curvature": section(template.curvature),
        "descriptors": section(template.descriptors),
        "location": section(template.location),
        "descriptive_maps": section(template.descriptive_maps),
        "iff_statistics": {**section(template.iff_statistics), "sessions_read_from_depth_field": []},
        "descriptor_sensitivity": section(template.descriptor_sensitivity),
        "stationarity_null": section(template.stationarity_null),
        "session_touch_counts": counts,
    }
    config_path = root / CONFIG_FILENAME
    with open(config_path, "w", encoding="utf-8") as handle:
        YAML(typ="rt").dump(config, handle)
    return config_path


def write_depth_field_source(session: SyntheticSession, data_root: Path, depth_blocks_dirname: str) -> None:
    """Write what the frame table is built from: per-block depth fields and the prepared series.

    One parquet per block (``row``, ``vertex_id``, ``signed_depth_mm``, sorted by
    row, with the vertex count of the scan in its metadata) and
    ``<sid>_prepared.csv`` with one line per frame. Rows of a block start at 5
    and leave a gap of 3 between touches, so that a reader cannot take a row
    for a position in the file. Not called by :func:`write_synthetic_dataset`.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    sid, table = session.spec.session_id, session.frame_table
    blocks_dir = Path(data_root) / MERGED_ROOT / sid / depth_blocks_dirname
    blocks_dir.mkdir(parents=True)
    frame_offsets = np.concatenate([[0], np.cumsum(table["frame_spikes_counts"])])
    entry_offsets = np.concatenate([[0], np.cumsum(table["cp_counts"])])
    next_row: dict[str, int] = {}
    lines, per_block = [], {}
    for touch, block in enumerate(table["touch_block_ids"].tolist()):
        f0, f1 = int(frame_offsets[touch]), int(frame_offsets[touch + 1])
        first = next_row.get(block, 5)
        rows = np.arange(first, first + (f1 - f0))
        next_row[block] = int(rows[-1]) + 1 + 3
        source = f"{sid}_semicontrolled_block-order-{block}_merged_data_pca-xyz.csv"
        counts = table["cp_counts"][f0:f1]
        e0, e1 = int(entry_offsets[f0]), int(entry_offsets[f1])
        store = per_block.setdefault(block, {"row": [], "vertex_id": [], "signed_depth_mm": []})
        store["row"].append(np.repeat(rows, counts))
        store["vertex_id"].append(table["cp_vtx"][e0:e1])
        store["signed_depth_mm"].append(table["cp_depth"][e0:e1])
        lines.append(pd.DataFrame({
            "block_order_id": block, "trial_id": int(table["touch_keys"][touch, 0]),
            "single_touch_id": int(table["touch_keys"][touch, 1]), "block_row": rows,
            "source_block_file": source, "Nerve_spike": table["frame_spikes_data"][f0:f1].astype(int),
            "Nerve_freq": table["frame_iff_data"][f0:f1]}))
    for block, store in per_block.items():
        arrays = {name: np.concatenate(parts) for name, parts in store.items()}
        order = np.argsort(arrays["row"], kind="stable")
        frame = pa.table({"row": arrays["row"][order].astype(np.int64),
                          "vertex_id": arrays["vertex_id"][order].astype(np.int32),
                          "signed_depth_mm": arrays["signed_depth_mm"][order].astype(np.float64)})
        frame = frame.replace_schema_metadata({"reference_ply_vertex_count": str(len(session.raw_vertices))})
        pq.write_table(frame, blocks_dir / (
            f"{sid}_semicontrolled_block-order-{block}_contact_depth_field_interpolated_pca-xyz.parquet"))
    prepared_dir = Path(data_root) / ANALYSED_ROOT / TOUCH_PREPARE_SESSIONS
    prepared_dir.mkdir(parents=True, exist_ok=True)
    # A leading row outside any touch, as in the recordings.
    outside = pd.DataFrame({"block_order_id": [lines[0]["block_order_id"].iloc[0]], "trial_id": [0],
                            "single_touch_id": [0], "block_row": [0],
                            "source_block_file": [lines[0]["source_block_file"].iloc[0]], "Nerve_spike": [0],
                            "Nerve_freq": [0.0]})
    pd.concat([outside] + lines, ignore_index=True).to_csv(prepared_dir / f"{sid}_prepared.csv", index=False)
