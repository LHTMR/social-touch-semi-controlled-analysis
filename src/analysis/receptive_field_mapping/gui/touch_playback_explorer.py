"""Touch Playback Explorer GUI — triple 3D view for per-touch animation.

Every single touch is trimmed to its contact (first to last frame with contact points, see
``data.touch_playback_info``); Left / Right arrow keys step to the previous / next single touch of the session.

Presents three side-by-side PyVista 3D forearm views:
  - Left:  current-frame contact points on the forearm point cloud (PLY vertex
           colours when available, grey otherwise), coloured by **penetration
           depth in millimetres** on a ``cool`` colourmap with its own
           colourbar.  The scale is fixed for the whole of the selected touch,
           so pressing harder mid-stroke visibly brightens the patch, and it is
           computed straight from ``TouchEvent.frame_depths`` — the raw input to
           the depth weighting, never its output, so it is identical at every
           ``depth_weight_alpha``.
  - Right: heatmap accumulating from touch start (jet colormap, NaN=grey);
           mode toggleable between spike density and mean IFF (Hz).  Grey means
           **no estimate** — never contacted, contacted only grazingly (zero
           total weight), or no neural value — and never "zero response".  The
           toolbar counts the contacted vertices in that state, because grey
           alone cannot distinguish an excluded vertex from an untouched one.
  - Third: the RF map of the whole single touch (depth-weighted mean IFF in Hz,
           the pipeline's ``mean_depthw`` map, computed by the pipeline's own
           ``_compute_touch_rf``), static for the selected single touch, with a
           colour bar in Hz.  An info dock lists labels, measured values,
           validity and duration of the single touch.

A toolbar provides session / trial / touch dropdowns, playback controls
(Play, Play All, Stop), a speed spinbox, a heatmap mode combo, and a frame
counter.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pyvista as pv
import vtk
from PyQt5.QtCore import QElapsedTimer, QEvent, QObject, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from analysis.receptive_field_mapping.gui.touch_timeline_plot import TouchTimelinePlot

from analysis.receptive_field_mapping.data.contact_depth_field_io import (
    penetration_from_signed_mm,
)
from analysis.receptive_field_mapping.data.touch_playback_data import PlaybackData, TouchEvent
from analysis.receptive_field_mapping.data.touch_playback_info import (
    NoContactError,
    SingleTouchInfo,
    TouchKey,
    info_text,
    outward_view,
    touch_key,
    touch_rf_map,
    trim_touch_to_contact,
)
from analysis.receptive_field_mapping.data.touch_frame_weights import (
    touch_frame_penetrating_contacts,
    touch_label,
)
from analysis.receptive_field_mapping.data.vertex_accumulator import (
    AccumResult,
    accumulate_vertex_values_into,
    empty_accumulator,
)
from analysis.receptive_field_mapping.data.vertex_estimate import (
    NoEstimateCounts,
    count_no_estimate,
    weighted_sum_over_penetrating_frames_or_nan,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Heatmap accumulation — module-level and free of Qt, so the numbers this
# window draws can be pinned by a test without a running event loop.
#
# The window keeps one accumulator per displayed channel (IFF and spike).
# Both are fed the same contact points with the same weights, so their
# ``point_count`` arrays are identical and either one is *the* per-vertex
# count of penetrating frames ``n_pen``; ``iff_accum.point_count`` is used
# throughout.
#
# The heatmap drawn here is the **same estimator** the pipeline writes to
# ``single_touch_rf_maps_mean.npz`` (``sum(w * value) / n_pen``): same frame
# reduction and depth -> weight conversion (``touch_frame_penetrating_contacts``),
# same reduction (``vertex_accumulator``) and same estimator
# (``vertex_estimate``), at the same ``depth_weight_alpha``. That
# agreement is the entire reason the nine duplicated accumulator blocks were
# merged in the first place — a viewer drawing a different map from the one on
# disk is the failure mode that actively misleads — so nothing in this module may
# re-spell any of the three steps.
#
# The third step was the last to be shared, and it was shared because the two
# sides had in fact disagreed: the pipeline *raised* on a contacted vertex whose
# weights all came out zero while this window quietly painted it grey, so the
# viewer rendered sessions the pipeline refused. Both now exclude that vertex and
# count it.
# ----------------------------------------------------------------------

def accumulate_touch_frame(
    iff_accum: AccumResult,
    spike_accum: AccumResult,
    touch: TouchEvent,
    frame_idx: int,
    depth_weight_alpha: float,
) -> None:
    """Credit frame ``frame_idx``'s IFF and spike value to every vertex it pressed in.

    The frame's neuron value is a single scalar broadcast across the frame's
    **penetrating** vertices, one entry per vertex (duplicates collapsed to the
    deepest), each carrying the weight ``touch_frame_penetrating_contacts``
    derives from its penetration depth: a vertex pressed to 47% of the frame's
    maximum depth is credited with 47% of that frame's firing rate at
    ``depth_weight_alpha = 1``, and counted once towards its ``n_pen``. A vertex
    listed but not pressed in (grazing) is credited nothing and not counted.

    ``depth_weight_alpha`` is **required** — there is no default at any level of
    this call chain, so a viewer that forgot to thread it through is a
    ``TypeError`` rather than a window silently drawing a different map from the
    saved one. ``0.0`` gives every penetrating vertex weight ``1.0``, so the
    heatmap is the plain mean over the frames in which each vertex was pressed in.

    An empty frame is a no-op: it has no maximum depth, so there are no weights
    to ask for (``vertex_weights`` raises on an empty array by design).
    """
    verts = touch.frame_vertex_indices[frame_idx]
    if len(verts) == 0:
        return
    contacts = touch_frame_penetrating_contacts(touch, frame_idx, depth_weight_alpha)
    accumulate_vertex_values_into(
        iff_accum,
        contacts.vertex_idx,
        float(touch.frame_iff[frame_idx]),
        contacts.weights,
    )
    accumulate_vertex_values_into(
        spike_accum,
        contacts.vertex_idx,
        float(touch.frame_spikes[frame_idx]),
        contacts.weights,
    )


def replay_touch_frames(
    touch: TouchEvent, n_frames: int, n_verts: int, depth_weight_alpha: float
) -> Tuple[AccumResult, AccumResult]:
    """Fresh ``(iff_accum, spike_accum)`` holding frames ``[0, n_frames)`` of *touch*."""
    iff_accum = empty_accumulator(n_verts)
    spike_accum = empty_accumulator(n_verts)
    for fi in range(n_frames):
        accumulate_touch_frame(iff_accum, spike_accum, touch, fi, depth_weight_alpha)
    return iff_accum, spike_accum


def mean_heatmap_scalars(
    value_sum: np.ndarray, n_penetrating: np.ndarray
) -> np.ndarray:
    """Per-vertex ``sum(w * value) / n_pen``; NaN wherever there is **no estimate**.

    Delegates to
    ``data.vertex_estimate.weighted_sum_over_penetrating_frames_or_nan`` — the
    same function ``_compute_touch_rf`` divides with — so the map on screen and
    the map on disk cannot drift apart, and the vertices this leaves NaN are
    exactly the vertices the pipeline omits from the saved ``.npz``.

    The divisor is ``n_pen``, the number of frames replayed so far in which the
    vertex was pressed in (the accumulator's ``point_count``), not the weight sum:
    shallow presses attenuate the value rather than being normalised away.

    NaN is painted grey by the right-hand plotter (``nan_color``) and means **no
    estimate** — never "zero response". Three facts land on it, and the plotter
    cannot tell them apart because none of them is a measurement: the vertex was
    never contacted; it was listed but never pressed in (``n_pen == 0``); or
    every contributing frame's neuron value was NaN. The window's "no estimate"
    counter reports the second and third cases, which are the two the pipeline
    also counts.
    """
    return weighted_sum_over_penetrating_frames_or_nan(value_sum, n_penetrating)


def contacted_vertices(touch: TouchEvent, n_frames: int) -> np.ndarray:
    """Vertices touched at least once in frames ``[0, n_frames)`` of *touch*.

    Read off the frame vertex lists — grazing entries included — never from
    ``point_count > 0``: telling "never contacted" apart from "listed but never
    pressed in" is the entire point of asking. Same rule as ``_compute_touch_rf``'s contacted set, so the counts
    below and the pipeline's counts are over the same population.
    """
    lists = [
        np.asarray(touch.frame_vertex_indices[fi])
        for fi in range(min(n_frames, len(touch.frame_vertex_indices)))
    ]
    lists = [v for v in lists if len(v) > 0]
    if not lists:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(lists))


def no_estimate_summary(
    value_sum: np.ndarray,
    n_penetrating: np.ndarray,
    touch: TouchEvent,
    n_frames: int,
) -> NoEstimateCounts:
    """How many *contacted* vertices the heatmap is painting grey, and why.

    The viewer paints "no estimate" and "never touched" the same grey, which is
    correct — neither is a measurement — but it also makes an excluded vertex
    invisible. This is what the window puts a number on, using the same
    ``count_no_estimate`` the pipeline aggregates into
    ``single_touch_rf_summary.json``, so the screen and the artifact report the
    same thing.
    """
    idx = contacted_vertices(touch, n_frames)
    return count_no_estimate(value_sum[idx], n_penetrating[idx])


# ----------------------------------------------------------------------
# Left panel — penetration-depth colouring
#
# The left panel answers a different question from the right one: *how deeply
# was the skin pressed at this instant*, in millimetres, straight off
# ``TouchEvent.frame_depths``. It is the **raw input** to the depth weighting,
# never its output, so nothing below takes ``depth_weight_alpha`` and nothing
# below may ever be given one — the patch must look identical at alpha 0 and
# alpha 1, which is the cleanest statement of what this panel is. The right
# panel's weighting, accumulation and estimator are untouched by any of it.
#
# Two rules the functions here enforce rather than assume:
#
# * ``penetration_from_signed_mm`` is the single documented negation point in
#   the codebase. It is called once, here, and ``-x`` is never spelled again.
# * The colour scale is fixed **per touch**, not per frame. A per-frame scale
#   would pin every frame's deepest point to full brightness, so pressing
#   harder mid-stroke would change nothing on screen — destroying exactly the
#   comparison the panel exists to make.
# ----------------------------------------------------------------------

# The left panel's colormap. Deliberately NOT the right panel's ``inferno``:
# the two panels show different physical quantities (mm of indentation vs Hz of
# firing) and must not be readable as one. ``cool`` is a cyan -> magenta ramp
# that shares no hue with inferno's black/red/orange/yellow, stays fully
# saturated at both ends so every contact point remains legible against the
# black background, and is far enough from the desaturated pale-pink forearm
# cloud that the patch reads as a patch. Its top end (magenta) is the deepest
# indentation, so a harder press visibly brightens the patch.
DEPTH_CMAP: str = "cool"

# Scalar-bar title for the left panel. **Constant across touches** on purpose:
# PyVista keys its scalar bars by title, so a title that varied with the data
# would leave a stale bar behind on every selection change. The below-zero
# convention is stated in the toolbar label instead (``depth_scale_text``),
# which is free to change.
DEPTH_SCALAR_BAR_TITLE: str = "Penetration (mm)"

# Name of the point-data array carrying penetration on the left-panel contact
# cloud. Distinct from the right panel's "heatmap" so a mesh can never be handed
# to the wrong plotter and silently coloured by the wrong quantity.
DEPTH_SCALARS_NAME: str = "penetration_mm"

# Third view: the RF map of the whole single touch (pipeline ``mean_depthw``, Hz).
# Same colormap as the right panel (both are firing rate in Hz), its own array and
# scalar-bar title (constant across touches, see DEPTH_SCALAR_BAR_TITLE).
RF_MAP_CMAP: str = "inferno"
RF_MAP_SCALARS_NAME: str = "rf_map_hz"
RF_MAP_SCALAR_BAR_TITLE: str = "RF map: mean IFF (Hz)"

# Middle view colour scale. Log mode colours on log10 of the IFF in Hz (colour-bar ticks stay in Hz); a cell with exactly 0 Hz cannot be logged and gets
# ZERO_HZ_COLOR (legend swatch "0 Hz"), distinct from the grey of "no estimate". Display only: the data are unchanged.
HEATMAP_CMAP: str = "inferno"
ZERO_HZ_COLOR: str = "#2b6cb0"
ZERO_HZ_LEGEND: str = "0 Hz"
IFF_BAR_TITLE_LINEAR: str = "IFF (Hz)"
IFF_BAR_TITLE_LOG: str = "IFF (Hz), log scale"
SPIKE_BAR_TITLE: str = "Spike density"


def log_color_range(positive_min: Optional[float], session_max: float) -> Tuple[float, float]:
    """Fixed log colour range ``(lo, hi)`` in Hz of one single touch: ``hi`` = the session's maximum IFF (as in linear mode); ``lo`` = the smallest
    positive value of the touch's RF map, but at least one decade below ``hi`` (``lo <= hi / 10``); with no positive value, ``hi / 1000``.
    """
    if not np.isfinite(session_max) or session_max <= 0.0:
        raise ValueError(f"log_color_range: the session maximum IFF must be positive, got {session_max}")
    hi = float(session_max)
    if positive_min is None:
        return hi / 1000.0, hi
    return min(float(positive_min), hi / 10.0), hi


def log_display_scalars(values: np.ndarray, lo: float) -> np.ndarray:
    """Display values for the log scale: NaN stays NaN (no estimate); positive values are clipped up to *lo* (a colour-range floor, drawn in the lowest
    colour); exactly 0 goes to ``lo / 10``, below the range, which the mapper paints with ``ZERO_HZ_COLOR``. Negative values raise."""
    v = np.array(values, dtype=np.float64)
    finite = np.isfinite(v)
    if (v[finite] < 0).any():
        raise ValueError("log_display_scalars: negative IFF value")
    out = v.copy()
    pos = finite & (v > 0)
    out[pos] = np.maximum(v[pos], lo)
    out[finite & (v == 0)] = lo / 10.0
    return out


# Playback runs on a wall clock: one tick every PLAYBACK_TICK_MS (~30 fps) shows the row at ``origin + elapsed * speed`` (data rows are 1 kHz, so
# 1 row = 1 ms), skipping rows as needed; every skipped row is still accumulated into the heatmap. Speed 1x = real time.
PLAYBACK_TICK_MS: int = 33
PLAYBACK_SPEEDS: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
DEFAULT_PLAYBACK_SPEED: float = 1.0
ROWS_PER_MS: float = 1.0
VIDEO_FPS: int = 30

# View titles (drawn as text inside each plotter).
LEFT_VIEW_TITLE: str = "Contact depth, current frame"
RIGHT_VIEW_TITLE: str = "Heatmap accumulating from contact start"
MAP_VIEW_TITLE: str = "RF map of this single touch (depth-weighted)"


def frame_penetration_mm(touch: TouchEvent, frame_idx: int) -> np.ndarray:
    """Return frame *frame_idx*'s ``(K_i,)`` penetration depths in millimetres.

    Positive means pressed into the skin. The conversion from the stored
    ``signed_depth_mm`` goes through ``penetration_from_signed_mm``, the single
    documented negation point; this module does not own a second one.

    The returned array is aligned element-for-element with
    ``touch.frame_contact_pts[frame_idx]``, which is what makes it usable as
    per-point scalars on the left panel's contact cloud.

    Raises ``ValueError`` when the frame's depth array does not align with its
    vertex array or with its contact-point array. There is no fallback to flat
    colour: a desynchronised depth channel would paint every point the wrong
    depth and still look entirely plausible.
    """
    verts = np.asarray(touch.frame_vertex_indices[frame_idx])
    pts = np.asarray(touch.frame_contact_pts[frame_idx])
    signed = np.asarray(touch.frame_depths[frame_idx])
    if signed.shape[0] != verts.shape[0]:
        raise ValueError(
            f"frame_penetration_mm: touch {touch_label(touch)} frame {frame_idx} "
            f"has {verts.shape[0]} contact vertices but {signed.shape[0]} depths. "
            f"Both are read off the same sidecar rows in the same loop, so a "
            f"mismatch means the two channels have desynchronised upstream."
        )
    if pts.shape[0] != signed.shape[0]:
        raise ValueError(
            f"frame_penetration_mm: touch {touch_label(touch)} frame {frame_idx} "
            f"plots {pts.shape[0]} contact point(s) but carries {signed.shape[0]} "
            f"depth(s). The left panel colours those points by those depths, so "
            f"they must be the same length."
        )
    return penetration_from_signed_mm(signed)


def touch_penetration_clim(touch: TouchEvent) -> Tuple[float, float]:
    """Return the ``(min, max)`` penetration in mm over **every** frame of *touch*.

    This is the left panel's colour range, computed once per touch and held fixed
    for all of its frames, so that a frame pressed twice as deep as another looks
    twice as deep. Recomputed only when the Session / Block / Trial / Touch
    selection changes.

    The lower bound is **not clamped at zero**. Grazing contacts sit just above
    the surface and carry a small *negative* penetration; they are real data, and
    clipping them would quietly assert that the touch pressed in everywhere it
    registered. When the minimum is negative the colourbar shows a negative
    millimetre value and ``depth_scale_text`` says what it means.

    A touch whose every contact point sits at one identical depth yields a
    zero-width range. That is left as it is rather than padded: a flat patch is
    the truthful rendering of a perfectly uniform press, and widening the range
    would invent a gradient that the data does not contain.

    Raises ``ValueError`` when the touch's per-frame lists disagree in length,
    when any depth is non-finite, or when the touch has no contact point in any
    frame at all — a touch that carries no depth has no scale, and painting it a
    flat colour instead would hide the fact that the depth channel is missing.
    """
    n_frames = len(touch.frame_depths)
    if n_frames != len(touch.frame_vertex_indices) or n_frames != len(
        touch.frame_contact_pts
    ):
        raise ValueError(
            f"touch_penetration_clim: touch {touch_label(touch)} has "
            f"{len(touch.frame_contact_pts)} contact-point frame(s), "
            f"{len(touch.frame_vertex_indices)} vertex frame(s) and {n_frames} "
            f"depth frame(s); all three are per-frame lists and must be the same "
            f"length."
        )

    lo = np.inf
    hi = -np.inf
    n_points = 0
    for frame_idx in range(n_frames):
        pen = frame_penetration_mm(touch, frame_idx)
        if pen.size == 0:
            continue
        if not np.isfinite(pen).all():
            bad = np.flatnonzero(~np.isfinite(pen))
            raise ValueError(
                f"touch_penetration_clim: touch {touch_label(touch)} frame "
                f"{frame_idx} holds non-finite penetration at position(s) "
                f"{bad.tolist()[:10]} of {pen.size}. Missing depth is rejected at "
                f"the loader boundary; by here it would silently widen or destroy "
                f"the colour scale of every other frame."
            )
        lo = min(lo, float(pen.min()))
        hi = max(hi, float(pen.max()))
        n_points += int(pen.size)

    if n_points == 0:
        raise ValueError(
            f"touch_penetration_clim: touch {touch_label(touch)} has no contact "
            f"point in any of its {n_frames} frame(s), so it carries no "
            f"penetration depth and has no colour scale. This is not a touch to "
            f"paint flat — it is a touch whose depth channel is absent."
        )
    return (lo, hi)


def depth_scale_text(clim: Tuple[float, float]) -> str:
    """One-line toolbar summary of the left panel's fixed per-touch depth scale.

    Spells the range in millimetres, and when the touch contains grazing contact
    says so in words — the colourbar's negative tick is honest but terse, and a
    reader must not have to infer that below zero means *not pressed in*.
    """
    lo, hi = clim
    text = f"Depth: {lo:.3g} to {hi:.3g} mm"
    if lo < 0.0:
        text += "  (<0 = not pressed in)"
    return text


def add_contact_patch(
    plotter,
    cloud: pv.PolyData,
    clim: Tuple[float, float],
    *,
    point_size: int = 8,
) -> None:
    """Draw *cloud* as the left panel's contact patch, coloured by penetration.

    *cloud* must already carry the ``DEPTH_SCALARS_NAME`` point array in
    millimetres; *clim* is the touch-wide range from :func:`touch_penetration_clim`.
    Written once and used by both the interactive left plotter and the off-screen
    left plotter of the video export, so an exported frame cannot be coloured
    differently from the frame on screen.

    The mapper's scalar range is re-asserted after the mesh is added. PyVista
    shares one scalar bar between every mapper registered under the same title
    and **widens** that bar to the union of their ranges; the previous touch's
    actor is removed before the new bar is built, so the union does not in fact
    arise today, but a per-touch scale that silently grew across a session would
    be invisible on screen and is worth one assignment to make impossible.
    """
    actor = plotter.add_mesh(
        cloud,
        scalars=DEPTH_SCALARS_NAME,
        cmap=DEPTH_CMAP,
        clim=clim,
        nan_color="black",
        point_size=point_size,
        render_points_as_spheres=point_size > 1,
        show_scalar_bar=True,
        scalar_bar_args={
            "title": DEPTH_SCALAR_BAR_TITLE,
            "n_labels": 5,
            "color": "white",
            "fmt": "%.3g",
        },
        name="contacts",
        copy_mesh=False,
    )
    actor.mapper.scalar_range = clim
    return actor


def _ordered_touches(data: PlaybackData) -> List[TouchEvent]:
    """Every single touch of *data* in session order: block (numeric) -> trial -> single touch id."""
    out: List[TouchEvent] = []
    for bid in data.block_order_ids:
        for tid in data.trial_ids_by_block[bid]:
            out.extend(data.touches_by_block_trial[(bid, tid)])
    return out


class _ArrowKeyFilter(QObject):
    """Application-level Left / Right handler: previous / next single touch, whichever widget of *window* has the focus.

    Installed on the ``QApplication`` so a focused combo box, spin box, slider or 3D view cannot swallow the key. The slider stays operable by
    mouse, Up / Down, PageUp / PageDown, Home and End. An open combo-box popup keeps its own arrow keys.
    """

    def __init__(self, window: "TouchPlaybackExplorer") -> None:
        super().__init__(window)
        self._window = window

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() != QEvent.KeyPress or event.key() not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Space):
            return False
        if event.modifiers() != Qt.NoModifier or QApplication.activePopupWidget() is not None:
            return False
        if not isinstance(obj, QWidget) or obj.window() is not self._window:
            return False
        if event.key() == Qt.Key_Space:
            # Swallowed here, so a focused button or check box never sees it; a held key does not toggle repeatedly.
            if not event.isAutoRepeat():
                self._window.toggle_play_stop()
            return True
        self._window.step_single_touch(-1 if event.key() == Qt.Key_Left else 1)
        return True


class TouchPlaybackExplorer(QMainWindow):
    """QMainWindow with dual 3D views for animating per-touch contact + spike data.

    Parameters
    ----------
    playback_data:
        Pre-loaded data for the initial session.
    depth_weight_alpha:
        Depth-weighting exponent for the right-hand heatmap, **keyword-only and
        required**.  It must be the same value the ``spatial_map_single_touch``
        stage ran with, because this window and that stage draw/write the same
        quantity; the viewers DAG config carries its own copy of the key beside
        the processing DAG's, and both scripts read it with no default.  Passing
        ``0.0`` reproduces the unweighted heatmap this window drew before depth
        weighting existed.
    touch_infos:
        **Keyword-only and required.** ``session label -> {(block_order_id, trial_id,
        single_touch_id): SingleTouchInfo}`` (``data.touch_playback_info.load_touch_infos``):
        labels and measured values of every single touch for the info panel.
        Every single touch of every session must have an entry; one without raises.
    sessions:
        Optional list of ``(label, PlaybackData)`` tuples for the session
        selector.  If ``None``, defaults to ``[("Session 1", playback_data)]``.
    title:
        Window title override.
    parent:
        Optional Qt parent widget.
    """

    def __init__(
        self,
        playback_data: PlaybackData,
        *,
        depth_weight_alpha: float,
        touch_infos: Mapping[str, Mapping[TouchKey, SingleTouchInfo]],
        sessions: Optional[List[Tuple[str, PlaybackData]]] = None,
        title: str = "Touch Playback Explorer",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)

        self._depth_weight_alpha = float(depth_weight_alpha)
        self._data = playback_data
        self._sessions: List[Tuple[str, PlaybackData]] = (
            sessions if sessions is not None else [("Session 1", playback_data)]
        )
        self._touch_infos = touch_infos
        for label, data in self._sessions:
            if label not in touch_infos:
                raise ValueError(f"TouchPlaybackExplorer: no single-touch info for session {label!r}")
            missing = [
                touch_key(te) for touches in data.touches_by_block_trial.values() for te in touches
                if touch_key(te) not in touch_infos[label]
            ]
            if missing:
                raise ValueError(
                    f"TouchPlaybackExplorer: {len(missing)} single touch(es) of session {label!r} are missing from the single-touch "
                    f"table, first (block, trial, single touch) = {missing[0]}"
                )
        self._session_label: str = self._sessions[0][0]
        self._touch_order: List[TouchEvent] = _ordered_touches(self._data)
        self._initialized = False
        # The touch as loaded (all frames) and the one played (trimmed to its contact frames).
        self._full_touch: Optional[TouchEvent] = None
        self._current_touch: Optional[TouchEvent] = None
        self._rf_map: Optional[np.ndarray] = None
        self._no_contact_message: Optional[str] = None
        self._forearm_cloud_map: Optional[pv.PolyData] = None
        self._rf_map_actor = None
        # Left view: one contact actor + scalar bar per session, updated in place every frame (never re-created per frame).
        self._contact_actor = None
        self._contact_cloud: Optional[pv.PolyData] = None
        # Middle view colour scale (display only).
        self._log_scale: bool = False
        self._log_lo: float = 1.0
        self._heat_bar_title: Optional[str] = None
        self._displayed_frame: int = 0
        self._current_frame: int = 0
        self._syncing: bool = False  # camera link re-entrancy guard
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance_frame)
        self._clock = QElapsedTimer()
        self._clock_origin_row: int = 0
        self._play_queue: list[TouchEvent] = []  # for Play All
        self._forearm_cloud_left: Optional[pv.PolyData] = None
        self._forearm_cloud_right: Optional[pv.PolyData] = None

        # Running spike + IFF accumulators — reset in _load_touch().
        n_verts = len(self._data.session_data.forearm_vertices)
        self._iff_accum = empty_accumulator(n_verts)
        self._spike_accum = empty_accumulator(n_verts)

        # Left-panel penetration-depth colour range, in millimetres. Fixed for
        # the whole of the selected touch and recomputed in _load_touch() — i.e.
        # exactly when the Session / Block / Trial / Touch selection changes.
        # ``None`` only before the first touch is loaded.
        self._depth_clim: Optional[Tuple[float, float]] = None

        # Heatmap mode: "spike" or "iff" (default).
        self._heatmap_mode: str = "iff"
        # Stable IFF upper clim for the entire session (set in _deferred_start / _on_session_changed).
        self._session_max_iff: float = 1.0

        self._build_ui()
        self._arrow_filter = _ArrowKeyFilter(self)
        QApplication.instance().installEventFilter(self._arrow_filter)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self._build_toolbar()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(0)

        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(4, 0, 4, 0)
        slider_row.addWidget(QLabel("Frame:"))
        self._frame_slider = QSlider(Qt.Horizontal)
        self._frame_slider.setRange(0, 0)
        self._frame_slider.setValue(0)
        self._frame_slider.setEnabled(False)
        slider_row.addWidget(self._frame_slider)
        self._slider_value_label = QLabel("0 / 0")
        self._slider_value_label.setFixedWidth(80)
        slider_row.addWidget(self._slider_value_label)
        root.addLayout(slider_row)
        self._frame_slider.valueChanged.connect(self._on_slider_changed)

        # Row 1 (about 80 %): three 3D views + the info panel. Row 2 (about 20 %): time series of the single touch.
        splitter = QSplitter(Qt.Horizontal)

        self._plotter_left = QtInteractor(self)
        splitter.addWidget(self._plotter_left.interactor)

        self._plotter_right = QtInteractor(self)
        splitter.addWidget(self._plotter_right.interactor)

        self._plotter_map = QtInteractor(self)
        splitter.addWidget(self._plotter_map.interactor)

        # Info panel of the current single touch.
        self._info_label = QLabel("")
        self._info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._info_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._info_label.setWordWrap(True)
        self._info_label.setMargin(6)
        self._info_label.setMinimumWidth(330)
        info_scroll = QScrollArea()  # scrolls instead of forcing row 1 taller than its 80 %
        info_scroll.setWidgetResizable(True)
        info_scroll.setMinimumWidth(350)
        info_scroll.setWidget(self._info_label)
        splitter.addWidget(info_scroll)

        for i in range(3):
            splitter.setStretchFactor(i, 1)
        splitter.setStretchFactor(3, 0)

        self._timeline = TouchTimelinePlot(self)
        self._rows = QSplitter(Qt.Vertical)
        self._rows.addWidget(splitter)
        self._rows.addWidget(self._timeline)
        self._rows.setChildrenCollapsible(False)
        self._rows.setStretchFactor(0, 4)
        self._rows.setStretchFactor(1, 1)
        self._rows.setSizes([800, 200])
        root.addWidget(self._rows, 1)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # Session combo
        toolbar.addWidget(QLabel("Session:"))
        self._session_combo = QComboBox()
        self._session_combo.setMinimumWidth(160)
        for label, _ in self._sessions:
            self._session_combo.addItem(label)
        self._session_combo.currentIndexChanged.connect(self._on_session_changed)
        toolbar.addWidget(self._session_combo)

        toolbar.addSeparator()

        # Block combo
        toolbar.addWidget(QLabel("Block:"))
        self._block_combo = QComboBox()
        self._block_combo.setMinimumWidth(80)
        self._block_combo.currentIndexChanged.connect(self._on_block_changed)
        toolbar.addWidget(self._block_combo)

        toolbar.addSeparator()

        # Trial combo
        toolbar.addWidget(QLabel("Trial:"))
        self._trial_combo = QComboBox()
        self._trial_combo.setMinimumWidth(100)
        self._trial_combo.currentIndexChanged.connect(self._on_trial_changed)
        toolbar.addWidget(self._trial_combo)

        toolbar.addSeparator()

        # Touch combo
        toolbar.addWidget(QLabel("Touch:"))
        self._touch_combo = QComboBox()
        self._touch_combo.setMinimumWidth(320)
        self._touch_combo.currentIndexChanged.connect(self._on_touch_changed)
        toolbar.addWidget(self._touch_combo)

        toolbar.addSeparator()

        # Heatmap mode combo
        toolbar.addWidget(QLabel("Mode:"))
        self._heatmap_mode_combo = QComboBox()
        self._heatmap_mode_combo.addItem("Spike density")
        self._heatmap_mode_combo.addItem("IFF (Hz)")
        self._heatmap_mode_combo.setCurrentIndex(1)
        self._heatmap_mode_combo.currentIndexChanged.connect(self._on_heatmap_mode_changed)
        toolbar.addWidget(self._heatmap_mode_combo)

        toolbar.addWidget(QLabel("Scale:"))
        self._scale_combo = QComboBox()
        self._scale_combo.addItem("Linear")
        self._scale_combo.addItem("Log")
        self._scale_combo.setToolTip("Colour scale of the middle (IFF) view. Log colours on log10 of the IFF in Hz; cells at exactly 0 Hz get their own colour.")
        self._scale_combo.currentIndexChanged.connect(self._on_scale_changed)
        toolbar.addWidget(self._scale_combo)

        toolbar.addSeparator()

        # Playback buttons
        self._play_btn = QPushButton("▶ Play")
        self._play_btn.clicked.connect(self._play)
        toolbar.addWidget(self._play_btn)

        self._play_all_btn = QPushButton("▶▶ Play All")
        self._play_all_btn.clicked.connect(self._play_all)
        toolbar.addWidget(self._play_all_btn)

        self._stop_btn = QPushButton("■ Stop")
        self._stop_btn.clicked.connect(self._stop)
        toolbar.addWidget(self._stop_btn)

        self._export_btn = QPushButton("Export Video")
        self._export_btn.clicked.connect(self._on_export_video)
        toolbar.addWidget(self._export_btn)

        toolbar.addSeparator()

        # Speed spinbox
        toolbar.addWidget(QLabel("Speed (1\u00d7 = real time):"))
        self._speed_combo = QComboBox()
        for sp in PLAYBACK_SPEEDS:
            self._speed_combo.addItem(f"{sp:g}\u00d7" + (" (real time)" if sp == 1.0 else ""), sp)
        self._speed_combo.setCurrentIndex(PLAYBACK_SPEEDS.index(DEFAULT_PLAYBACK_SPEED))
        self._speed_combo.setToolTip("1\u00d7 = real time (wall time = data time); smaller values are slow motion.")
        self._speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        toolbar.addWidget(self._speed_combo)

        toolbar.addSeparator()

        # Frame label
        self._frame_label = QLabel("Frame: 0 / 0")
        self._frame_label.setFixedWidth(100)
        toolbar.addWidget(self._frame_label)

        toolbar.addSeparator()
        toolbar.addWidget(QLabel("\u2190 \u2192: previous / next single touch"))

        toolbar.addSeparator()

        # No-estimate counter. Grey on the right-hand view means "no estimate",
        # and grey is also what an untouched vertex looks like — so without a
        # number an excluded vertex is invisible on screen exactly as it is
        # invisible in the saved ``.npz``. This is the screen's copy of the
        # ``no_estimate_vertices`` block in ``single_touch_rf_summary.json``.
        self._no_estimate_label = QLabel("No estimate: 0")
        self._no_estimate_label.setFixedWidth(230)
        self._no_estimate_label.setToolTip(
            "Contacted vertices with no estimate, painted grey and omitted "
            "from the saved map. 'never pressed in' = listed on some frame but "
            "never with penetration > 0, so there is no frame to average over; "
            "'no neural value' = every contributing frame's IFF was NaN. Neither "
            "is a zero response — nothing was measured there."
        )
        toolbar.addWidget(self._no_estimate_label)

        toolbar.addSeparator()

        # Left-panel depth scale readout. The colourbar carries the numbers; this
        # says in words what a negative bottom tick means, because "below zero"
        # on a depth bar is exactly the reading a viewer would otherwise get
        # backwards.
        self._depth_scale_label = QLabel("Depth: —")
        self._depth_scale_label.setFixedWidth(260)
        self._depth_scale_label.setToolTip(
            "Penetration-depth colour range of the LEFT panel, fixed for the "
            "whole of the selected touch so that frames can be compared with "
            "each other. Positive millimetres are pressed into the skin; a "
            "negative minimum means the touch contains grazing contact that "
            "never pressed in, and it is shown rather than clipped. This scale "
            "is the raw depth channel and does not depend on depth_weight_alpha."
        )
        toolbar.addWidget(self._depth_scale_label)

    # ------------------------------------------------------------------
    # Combo cascade helpers
    # ------------------------------------------------------------------

    def _populate_block_combo(self, data: PlaybackData) -> None:
        """Repopulate the block combo from *data* and cascade to trial combo."""
        self._block_combo.blockSignals(True)
        self._block_combo.clear()
        for bid in data.block_order_ids:
            self._block_combo.addItem(f"Block {bid}")
        self._block_combo.blockSignals(False)

        if data.block_order_ids:
            self._populate_trial_combo(data, data.block_order_ids[0])

    def _populate_trial_combo(self, data: PlaybackData, block_id: str) -> None:
        """Repopulate the trial combo for *block_id* and cascade to touch combo."""
        self._trial_combo.blockSignals(True)
        self._trial_combo.clear()
        for tid in data.trial_ids_by_block.get(block_id, []):
            self._trial_combo.addItem(f"Trial {tid}")
        self._trial_combo.blockSignals(False)

        trial_ids = data.trial_ids_by_block.get(block_id, [])
        if trial_ids:
            self._populate_touch_combo(data, block_id, trial_ids[0])

    def _populate_touch_combo(self, data: PlaybackData, block_id: str, trial_id: int) -> None:
        """Repopulate the touch combo for *(block_id, trial_id)* and select index 0."""
        self._touch_combo.blockSignals(True)
        self._touch_combo.clear()
        for te in data.touches_by_block_trial.get((block_id, trial_id), []):
            self._touch_combo.addItem(
                f"Touch {te.single_touch_id} ({te.gesture_type})"
            )
        self._touch_combo.blockSignals(False)

        if self._touch_combo.count() > 0:
            self._touch_combo.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Current-selection helpers
    # ------------------------------------------------------------------

    def _current_block_id(self) -> Optional[str]:
        idx = self._block_combo.currentIndex()
        if idx < 0 or idx >= len(self._data.block_order_ids):
            return None
        return self._data.block_order_ids[idx]

    def _current_trial_id(self) -> Optional[int]:
        bid = self._current_block_id()
        if bid is None:
            return None
        trial_ids = self._data.trial_ids_by_block.get(bid, [])
        idx = self._trial_combo.currentIndex()
        if idx < 0 or idx >= len(trial_ids):
            return None
        return trial_ids[idx]

    # ------------------------------------------------------------------
    # Signal handlers
    # ------------------------------------------------------------------

    def _on_slider_changed(self, value: int) -> None:
        if not self._initialized or self._current_touch is None:
            return
        self._stop()
        n_verts = len(self._data.session_data.forearm_vertices)
        self._reset_heatmap()
        # Replay accumulation for preceding frames so the heatmap
        # is persistent, matching Play-mode behaviour.
        self._iff_accum, self._spike_accum = replay_touch_frames(
            self._current_touch, value, n_verts, self._depth_weight_alpha
        )
        self._render_frame(value)

    def _on_session_changed(self, index: int) -> None:
        if index < 0 or index >= len(self._sessions):
            raise ValueError(
                f"TouchPlaybackExplorer: session index {index} out of range "
                f"(have {len(self._sessions)} sessions)"
            )
        label, new_data = self._sessions[index]
        self._data = new_data
        self._session_label = label
        self._touch_order = _ordered_touches(new_data)
        self._session_max_iff = self._compute_session_max_iff()
        self._populate_block_combo(new_data)

        if self._initialized:
            self._render_forearm()
            if new_data.block_order_ids:
                first_block = new_data.block_order_ids[0]
                first_trial_ids = new_data.trial_ids_by_block.get(first_block, [])
                if first_trial_ids:
                    touches = new_data.touches_by_block_trial.get(
                        (first_block, first_trial_ids[0]), []
                    )
                    if touches:
                        self._load_touch(touches[0])
                        self._render_frame(0)

    def _on_block_changed(self, index: int) -> None:
        if not self._initialized or index < 0:
            return
        bid = self._current_block_id()
        if bid is None:
            return
        self._populate_trial_combo(self._data, bid)
        trial_ids = self._data.trial_ids_by_block.get(bid, [])
        if trial_ids:
            touches = self._data.touches_by_block_trial.get((bid, trial_ids[0]), [])
            if touches:
                self._load_touch(touches[0])
                self._render_frame(0)

    def _on_trial_changed(self, index: int) -> None:
        if not self._initialized or index < 0:
            return
        bid = self._current_block_id()
        if bid is None:
            return
        trial_ids = self._data.trial_ids_by_block.get(bid, [])
        if index >= len(trial_ids):
            return
        trial_id = trial_ids[index]
        self._populate_touch_combo(self._data, bid, trial_id)

        touches = self._data.touches_by_block_trial.get((bid, trial_id), [])
        if touches:
            self._load_touch(touches[0])
            self._render_frame(0)

    def _on_touch_changed(self, index: int) -> None:
        if not self._initialized or index < 0:
            return
        bid = self._current_block_id()
        tid = self._current_trial_id()
        if bid is None or tid is None:
            return
        touches = self._data.touches_by_block_trial.get((bid, tid), [])
        if index >= len(touches):
            return
        touch = touches[index]
        self._load_touch(touch)
        self._render_frame(0)

    # ------------------------------------------------------------------
    # Touch loading and frame rendering
    # ------------------------------------------------------------------

    def _load_touch(self, touch: TouchEvent) -> None:
        """Set the current touch and reset all per-touch state.

        This is the single funnel every Session / Block / Trial / Touch change
        goes through. *touch* is the touch as loaded (all frames); the one played
        is trimmed to its contact frames (``trim_touch_to_contact``), and the
        third view's RF map is the pipeline's map of the full touch (identical to
        the trimmed touch's, since the pipeline skips frames without contact).
        The left panel's penetration-depth colour scale is computed once per
        touch over all of its played frames and held fixed. A touch without any
        contact frame is not played: the info panel and the log say so, the views
        are cleared, nothing is defaulted.
        """
        self._full_touch = touch
        self._current_frame = 0
        n_verts = len(self._data.session_data.forearm_vertices)
        self._iff_accum = empty_accumulator(n_verts)
        self._spike_accum = empty_accumulator(n_verts)
        try:
            played = trim_touch_to_contact(touch)
        except NoContactError as exc:
            logger.error("TouchPlaybackExplorer: %s", exc)
            self._current_touch = None
            self._depth_clim = None
            self._rf_map = None
            self._no_contact_message = str(exc)
            self._frame_label.setText("Frame: 0 / 0")
            self._depth_scale_label.setText("Depth: no contact")
            self._frame_slider.blockSignals(True)
            self._frame_slider.setRange(0, 0)
            self._frame_slider.setValue(0)
            self._frame_slider.setEnabled(False)
            self._slider_value_label.setText("0 / 0")
            self._frame_slider.blockSignals(False)
            self._update_info_panel()
            self._timeline.set_touch(None)
            self._clear_views()
            return
        self._no_contact_message = None
        self._current_touch = played
        self._depth_clim = touch_penetration_clim(played)
        self._depth_scale_label.setText(depth_scale_text(self._depth_clim))
        n_frames = len(played.frame_spikes)
        self._frame_label.setText(f"Frame: 0 / {n_frames}")

        self._frame_slider.blockSignals(True)
        self._frame_slider.setRange(0, max(0, n_frames - 1))
        self._frame_slider.setValue(0)
        self._frame_slider.setEnabled(n_frames > 0)
        self._slider_value_label.setText(f"0 / {n_frames}")
        self._frame_slider.blockSignals(False)

        self._rf_map = touch_rf_map(touch, n_verts, self._depth_weight_alpha)
        self._update_rf_map_view()
        self._update_info_panel()
        self._timeline.set_touch(played)
        if self._contact_actor is not None:
            self._contact_actor.mapper.scalar_range = self._depth_clim
        if self._log_active():
            # The log colour range is fixed per single touch: rebuilt once here, not per frame.
            self._update_log_range()
            self._add_heatmap_mesh()

    def _update_info_panel(self) -> None:
        touch = self._full_touch
        if touch is None:
            self._info_label.setText("")
            return
        info = self._touch_infos[self._session_label][touch_key(touch)]
        self._info_label.setStyleSheet("" if info.in_table else "background: #ffe08a; color: #5a3a00;")
        played = None if self._current_touch is None else len(self._current_touch.frame_spikes)
        text = info_text(info, touch, played, self._rf_map)
        if self._no_contact_message is not None:
            text = f"{self._no_contact_message}\n\n{text}"
        self._info_label.setText(text)

    def _update_rf_map_view(self) -> None:
        """Write the current touch's RF map into the third view (NaN = grey = no estimate) and rescale its colour bar to the map."""
        if self._forearm_cloud_map is None or self._rf_map_actor is None:
            return
        rf = self._rf_map
        if rf is None:
            rf = np.full(len(self._data.session_data.forearm_vertices), np.nan, dtype=np.float64)
        self._forearm_cloud_map[RF_MAP_SCALARS_NAME] = rf
        self._forearm_cloud_map.Modified()
        hi = float(np.nanmax(rf)) if np.isfinite(rf).any() else 0.0
        self._rf_map_actor.mapper.scalar_range = (0.0, hi if hi > 0.0 else 1.0)
        self._plotter_map.render()

    def _clear_views(self) -> None:
        """Blank all three views (a touch with no contact frame): no contact patch, no heatmap, no RF map."""
        self._reset_heatmap()
        if self._contact_actor is not None:
            self._contact_actor.SetVisibility(False)
        if DEPTH_SCALAR_BAR_TITLE in self._plotter_left.scalar_bars:
            self._plotter_left.scalar_bars[DEPTH_SCALAR_BAR_TITLE].SetVisibility(False)
        self._plotter_left.render()
        self._update_rf_map_view()

    # ------------------------------------------------------------------
    # Single-touch navigation (Left / Right arrow keys)
    # ------------------------------------------------------------------

    def step_single_touch(self, delta: int) -> None:
        """Move to the previous (-1) / next (+1) single touch of the session, in block -> trial -> touch order; no wrap-around."""
        if not self._initialized or self._full_touch is None:
            return
        order = self._touch_order
        here = next(i for i, t in enumerate(order) if touch_key(t) == touch_key(self._full_touch))
        target = here + delta
        if target < 0 or target >= len(order):
            return
        self._stop()
        self._select_touch_in_ui(order[target])
        self._load_touch(order[target])
        self._render_frame(0)

    def _select_touch_in_ui(self, touch: TouchEvent) -> None:
        """Point the Block / Trial / Touch combos at *touch*, refilling the trial and touch lists, without triggering any handler."""
        data = self._data
        bid, tid = touch.block_order_id, touch.trial_id
        combos = (self._block_combo, self._trial_combo, self._touch_combo)
        for c in combos:
            c.blockSignals(True)
        self._block_combo.setCurrentIndex(data.block_order_ids.index(bid))
        self._trial_combo.clear()
        for t in data.trial_ids_by_block[bid]:
            self._trial_combo.addItem(f"Trial {t}")
        self._trial_combo.setCurrentIndex(data.trial_ids_by_block[bid].index(tid))
        self._touch_combo.clear()
        touches = data.touches_by_block_trial[(bid, tid)]
        for te in touches:
            self._touch_combo.addItem(f"Touch {te.single_touch_id} ({te.gesture_type})")
        self._touch_combo.setCurrentIndex(
            next(i for i, te in enumerate(touches) if te.single_touch_id == touch.single_touch_id)
        )
        for c in combos:
            c.blockSignals(False)

    def _render_forearm(self) -> None:
        """Render the forearm point cloud on both plotters.

        Left plotter: PLY vertex colours when available, grey otherwise.
        Right plotter: scalar cloud for the active heatmap mode (spike density
        or IFF), NaN everywhere initially so the forearm appears grey until
        data arrive.
        """
        self._plotter_left.clear()
        self._plotter_left.set_background("black")
        self._plotter_right.clear()
        self._plotter_right.set_background("black")
        self._plotter_map.clear()
        self._plotter_map.set_background("black")
        self._contact_actor = None
        self._contact_cloud = None
        for plotter, title in (
            (self._plotter_left, LEFT_VIEW_TITLE),
            (self._plotter_right, RIGHT_VIEW_TITLE),
            (self._plotter_map, MAP_VIEW_TITLE),
        ):
            plotter.add_text(title, position="upper_edge", font_size=9, color="white", name="view_title")

        vertices = self._data.session_data.forearm_vertices
        vertex_colors = self._data.session_data.forearm_vertex_colors

        # Left — PLY vertex colours when available, grey otherwise.
        cloud_left = pv.PolyData(vertices)
        self._forearm_cloud_left = cloud_left
        use_vertex_colors = (
            vertex_colors is not None
            and vertex_colors.shape == (len(vertices), 3)
        )
        if use_vertex_colors:
            cloud_left["rgb"] = vertex_colors
            self._plotter_left.add_mesh(
                cloud_left,
                scalars="rgb",
                rgb=True,
                point_size=3,
                name="forearm",
            )
        else:
            self._plotter_left.add_mesh(
                cloud_left,
                color=[0.3, 0.3, 0.3],
                point_size=3,
                name="forearm",
            )

        # Right — scalar cloud for the active heatmap mode.
        cloud_right = pv.PolyData(vertices)
        heatmap_scalars = np.full(len(vertices), np.nan, dtype=np.float64)
        cloud_right["heatmap"] = heatmap_scalars
        self._forearm_cloud_right = cloud_right
        self._heat_bar_title = None
        self._add_heatmap_mesh()

        # Third — the RF map of the selected single touch (static), NaN grey.
        cloud_map = pv.PolyData(vertices)
        cloud_map[RF_MAP_SCALARS_NAME] = np.full(len(vertices), np.nan, dtype=np.float64)
        self._forearm_cloud_map = cloud_map
        self._rf_map_actor = self._plotter_map.add_mesh(
            cloud_map,
            scalars=RF_MAP_SCALARS_NAME,
            cmap=RF_MAP_CMAP,
            clim=(0.0, 1.0),
            nan_color=[0.3, 0.3, 0.3],
            show_scalar_bar=True,
            scalar_bar_args={"title": RF_MAP_SCALAR_BAR_TITLE, "n_labels": 5, "color": "white", "fmt": "%.3g"},
            render_points_as_spheres=False,
            point_size=3,
            name="forearm",
            copy_mesh=False,
        )

        self._apply_default_camera()
        self._plotter_left.render()
        self._plotter_right.render()
        self._plotter_map.render()

    def _reset_heatmap(self) -> None:
        """Reset the right plotter's heatmap to all-NaN without touching cameras."""
        if self._forearm_cloud_right is None:
            return
        n_verts = len(self._data.session_data.forearm_vertices)
        self._forearm_cloud_right["heatmap"] = np.full(n_verts, np.nan, dtype=np.float64)
        self._forearm_cloud_right.Modified()
        self._no_estimate_label.setText("No estimate: 0")
        self._plotter_right.render()

    def _current_heatmap_clim(self) -> Tuple[float, float]:
        """Return the colour-limit pair for the active heatmap mode."""
        if self._heatmap_mode == "iff":
            return (0.0, self._session_max_iff)
        return (0.0, 1.0)

    def _compute_session_max_iff(self) -> float:
        """Return the maximum IFF value across ALL touches in the active session."""
        max_val = 0.0
        for touches in self._data.touches_by_block_trial.values():
            for te in touches:
                if len(te.frame_iff) > 0:
                    max_val = max(max_val, float(np.max(te.frame_iff)))
        return max_val if max_val > 0.0 else 1.0

    def _update_heatmap_scalars(self) -> None:
        """Write the active heatmap mode's mean values into the right-panel mesh."""
        if self._forearm_cloud_right is None:
            return
        channel = (
            self._iff_accum if self._heatmap_mode == "iff" else self._spike_accum
        )
        scalars = mean_heatmap_scalars(channel.value_sum, self._iff_accum.point_count)
        if self._log_active():
            scalars = log_display_scalars(scalars, self._log_lo)
        self._forearm_cloud_right["heatmap"] = scalars
        self._forearm_cloud_right.Modified()
        self._update_no_estimate_label(channel)

    def _update_no_estimate_label(self, channel: AccumResult) -> None:
        """Report how many *contacted* vertices the heatmap is drawing grey.

        Counted over the frames replayed so far, so the number tracks playback
        the same way the heatmap does. A grazing-only vertex may acquire an
        estimate later in the touch, once a frame presses in on it.
        """
        if self._current_touch is None:
            self._no_estimate_label.setText("No estimate: 0")
            return
        counts = no_estimate_summary(
            channel.value_sum,
            self._iff_accum.point_count,
            self._current_touch,
            self._current_frame + 1,
        )
        self._no_estimate_label.setText(
            f"No estimate: {counts.total} vtx "
            f"({counts.no_penetrating_frame} never pressed in, "
            f"{counts.nan_value} no neural value)"
        )

    def _log_active(self) -> bool:
        return self._log_scale and self._heatmap_mode == "iff"

    def _linear_heatmap_clim(self) -> Tuple[float, float]:
        return (0.0, self._session_max_iff) if self._heatmap_mode == "iff" else (0.0, 1.0)

    def _update_log_range(self) -> None:
        """Fixed log colour range of the current single touch (see ``log_color_range``)."""
        rf = self._rf_map
        pos = None
        if rf is not None:
            vals = rf[np.isfinite(rf) & (rf > 0)]
            pos = float(vals.min()) if vals.size else None
        self._log_lo, _ = log_color_range(pos, self._session_max_iff)

    def _add_heatmap_mesh(self) -> None:
        """(Re)create the middle view's mesh, colour bar and legend for the active mode and scale. Not called per frame."""
        if self._forearm_cloud_right is None:
            return
        plotter = self._plotter_right
        log = self._log_active()
        title = SPIKE_BAR_TITLE if self._heatmap_mode == "spike" else (IFF_BAR_TITLE_LOG if log else IFF_BAR_TITLE_LINEAR)
        if self._heat_bar_title is not None and self._heat_bar_title != title and self._heat_bar_title in plotter.scalar_bars:
            plotter.remove_scalar_bar(self._heat_bar_title)
        self._heat_bar_title = title
        extra = {}
        if log:
            clim = (self._log_lo, self._session_max_iff)
            extra = {"log_scale": True, "below_color": ZERO_HZ_COLOR}
        else:
            clim = self._linear_heatmap_clim()
        self._heat_actor = plotter.add_mesh(
            self._forearm_cloud_right,
            scalars="heatmap",
            cmap=HEATMAP_CMAP,
            clim=clim,
            nan_color=[0.3, 0.3, 0.3],
            show_scalar_bar=True,
            scalar_bar_args={"title": title, "n_labels": 5, "color": "white", "fmt": "%.3g"},
            render_points_as_spheres=False,
            point_size=3,
            name="forearm",
            copy_mesh=False,
            **extra,
        )
        if log:
            plotter.add_legend(labels=[(ZERO_HZ_LEGEND, ZERO_HZ_COLOR)], bcolor=None, face="rectangle", loc="lower left", size=(0.14, 0.06))
        else:
            plotter.remove_legend()

    def _on_scale_changed(self, index: int) -> None:
        self._log_scale = index == 1
        self._refresh_heatmap_display()

    def _refresh_heatmap_display(self) -> None:
        if self._initialized and self._forearm_cloud_right is not None:
            self._update_log_range()
            self._add_heatmap_mesh()
            self._recompute_heatmap_from_scratch()

    def _on_heatmap_mode_changed(self, index: int) -> None:
        """Switch the active heatmap mode and rebuild the display."""
        self._heatmap_mode = "iff" if index == 1 else "spike"
        self._scale_combo.setEnabled(self._heatmap_mode == "iff")
        self._refresh_heatmap_display()

    def _recompute_heatmap_from_scratch(self) -> None:
        """Reset accumulators and replay accumulation up to the current frame."""
        if self._current_touch is None:
            return
        n_verts = len(self._data.session_data.forearm_vertices)

        # Replay: accumulate all frames from 0 to current_frame (inclusive).
        self._iff_accum, self._spike_accum = replay_touch_frames(
            self._current_touch, self._current_frame + 1, n_verts,
            self._depth_weight_alpha,
        )

        self._update_heatmap_scalars()
        self._plotter_right.render()

    def _draw_contact_frame(self, frame_idx: int) -> None:
        """Left view: this frame's contact points coloured by penetration, updated **in place**.

        The actor and its colour bar are created once (first frame with contact points) and reused; per frame only the points, the vertex cells and
        the scalars of the same PolyData change. A frame without contact points hides the actor (no dummy point, nothing forward-filled); the
        colour range is fixed per single touch and set in ``_load_touch``.
        """
        pts = np.asarray(self._current_touch.frame_contact_pts[frame_idx], dtype=np.float64)
        if len(pts) == 0:
            if self._contact_actor is not None:
                self._contact_actor.SetVisibility(False)
            return
        pen = frame_penetration_mm(self._current_touch, frame_idx)
        if self._contact_cloud is None:
            cloud = pv.PolyData(pts)
            cloud[DEPTH_SCALARS_NAME] = pen
            self._contact_actor = add_contact_patch(self._plotter_left, cloud, self._depth_clim)
            self._contact_cloud = cloud
        else:
            cloud = self._contact_cloud
            k = len(pts)
            cloud.points = pts
            cloud.verts = np.column_stack([np.ones(k, dtype=np.int64), np.arange(k, dtype=np.int64)]).ravel()
            cloud[DEPTH_SCALARS_NAME] = pen
            cloud.Modified()
        self._contact_actor.SetVisibility(True)
        if DEPTH_SCALAR_BAR_TITLE in self._plotter_left.scalar_bars:
            self._plotter_left.scalar_bars[DEPTH_SCALAR_BAR_TITLE].SetVisibility(True)

    # ------------------------------------------------------------------
    # Space: play / stop
    # ------------------------------------------------------------------

    def toggle_play_stop(self) -> None:
        """Stop when playing; otherwise play the current single touch on from the displayed frame (from the start when it is at its end)."""
        if not self._initialized:
            return
        if self._timer.isActive():
            self._stop()
            return
        if self._current_touch is None:
            return
        n_frames = len(self._current_touch.frame_spikes)
        if self._displayed_frame + 1 >= n_frames:
            self._play()
            return
        self._current_frame = self._displayed_frame + 1
        self._start_clock(self._current_frame)

    def _render_frame(self, frame_idx: int) -> None:
        """Update both 3D views to display *frame_idx* of the current touch.

        The frame index is clamped to the valid range.  The left view shows
        current-frame contact points; the right view accumulates spike density
        incrementally (O(K) per frame).
        """
        if self._current_touch is None:
            return

        n_frames = len(self._current_touch.frame_spikes)
        frame_idx = max(0, min(frame_idx, n_frames - 1))
        self._current_frame = frame_idx
        self._displayed_frame = frame_idx
        self._frame_label.setText(f"Frame: {frame_idx + 1} / {n_frames}")
        self._timeline.set_frame(frame_idx)

        self._frame_slider.blockSignals(True)
        self._frame_slider.setValue(frame_idx)
        self._slider_value_label.setText(f"{frame_idx + 1} / {n_frames}")
        self._frame_slider.blockSignals(False)

        # ---- Left view: contact points, coloured by penetration depth ----
        if self._depth_clim is None:
            raise RuntimeError(
                "TouchPlaybackExplorer._render_frame: no penetration colour scale "
                "is cached. _load_touch() computes it for every touch and is the "
                "only way a touch becomes current, so reaching here means a touch "
                "was set behind its back."
            )
        self._draw_contact_frame(frame_idx)

        # ---- Right view: accumulate spike + IFF heatmap (incremental, O(K)) ----
        accumulate_touch_frame(
            self._iff_accum, self._spike_accum, self._current_touch, frame_idx,
            self._depth_weight_alpha,
        )

        self._update_heatmap_scalars()

        self._plotter_left.render()
        self._plotter_right.render()

    # ------------------------------------------------------------------
    # Camera linking
    # ------------------------------------------------------------------

    def _apply_default_camera(self) -> None:
        """Default view of the three 3-D views: from the outward side of the skin where the session's contacts land (see ``outward_view``)."""
        touched = np.concatenate([
            np.asarray(v, dtype=np.int64)
            for touches in self._data.touches_by_block_trial.values() for t in touches for v in t.frame_vertex_indices if len(v)
        ])
        normal, up, _ = outward_view(self._data.session_data.forearm_vertices, touched)
        for plotter in (self._plotter_left, self._plotter_right, self._plotter_map):
            plotter.view_vector(tuple(normal), viewup=tuple(up))

    def _setup_camera_link(self) -> None:
        """Link the cameras of the three plotters via VTK ModifiedEvent observers.

        A ``_syncing`` flag prevents infinite re-entrancy when one camera
        change triggers the others (same pattern as the Qt blockSignals guard).
        """
        plotters = (self._plotter_left, self._plotter_right, self._plotter_map)

        def make_sync(source):
            def _sync(obj, event):  # noqa: ANN001
                if self._syncing:
                    return
                self._syncing = True
                try:
                    cam = source.camera
                    for other in plotters:
                        if other is source:
                            continue
                        other.camera.SetPosition(cam.GetPosition())
                        other.camera.SetFocalPoint(cam.GetFocalPoint())
                        other.camera.SetViewUp(cam.GetViewUp())
                        other.render()
                finally:
                    self._syncing = False
            return _sync

        for plotter in plotters:
            plotter.camera.AddObserver("ModifiedEvent", make_sync(plotter))

    # ------------------------------------------------------------------
    # Deferred VTK initialisation
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._initialized:
            self._initialized = True
            primary = QApplication.primaryScreen()
            if primary is not None:
                self.move(primary.geometry().topLeft())
            self.showMaximized()
            QTimer.singleShot(0, self._deferred_start)

    def _deferred_start(self) -> None:
        """Finish VTK init after the window is visible and sized.

        PyVista / VTK render windows must be initialised after the Qt widget
        has been painted at least once, so this runs via a zero-delay timer
        from ``showEvent``.
        """
        for plotter in (self._plotter_left, self._plotter_right, self._plotter_map):
            try:
                plotter.interactor.Initialize()
            except Exception:
                pass
            sz = plotter.interactor.size()
            if sz.width() > 0 and sz.height() > 0:
                plotter.render_window.SetSize(sz.width(), sz.height())

        self._populate_block_combo(self._data)
        self._session_max_iff = self._compute_session_max_iff()
        self._render_forearm()

        if self._data.block_order_ids:
            first_block = self._data.block_order_ids[0]
            first_trial_ids = self._data.trial_ids_by_block.get(first_block, [])
            if first_trial_ids:
                touches = self._data.touches_by_block_trial.get(
                    (first_block, first_trial_ids[0]), []
                )
                if touches:
                    self._load_touch(touches[0])
                    self._render_frame(0)

        self._setup_camera_link()

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        QApplication.instance().removeEventFilter(self._arrow_filter)
        self._plotter_left.close()
        self._plotter_right.close()
        self._plotter_map.close()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Playback controls
    # ------------------------------------------------------------------

    def _speed(self) -> float:
        return float(self._speed_combo.currentData())

    def _start_clock(self, origin_row: int) -> None:
        """(Re)start the wall clock so that row *origin_row* is shown now, and start the tick timer."""
        self._clock_origin_row = int(origin_row)
        self._clock.restart()
        self._timer.start(PLAYBACK_TICK_MS)

    def _on_speed_changed(self, _index: int) -> None:
        if self._timer.isActive():
            self._start_clock(self._current_frame)  # re-base so the speed change does not jump

    def _play(self) -> None:
        """Start playback of the current touch from frame 0."""
        self._timer.stop()
        self._play_queue.clear()
        if self._full_touch is None:
            return
        # Restart from frame 0: reset accumulators and heatmap (no camera reset)
        self._load_touch(self._full_touch)
        self._reset_heatmap()
        self._start_clock(0)

    def _play_all(self) -> None:
        """Queue all touches in the selected trial and play sequentially."""
        self._timer.stop()
        self._play_queue.clear()
        bid = self._current_block_id()
        tid = self._current_trial_id()
        if bid is None or tid is None:
            return
        touches = self._data.touches_by_block_trial.get((bid, tid), [])
        if not touches:
            return
        # Load first touch; queue the rest
        self._load_touch(touches[0])
        self._reset_heatmap()
        self._play_queue = list(touches[1:])
        self._start_clock(0)

    def _stop(self) -> None:
        """Stop playback and clear the play queue."""
        self._timer.stop()
        self._play_queue.clear()

    def _advance_frame(self) -> None:
        """Show the row due on the wall clock; called by QTimer on each tick."""
        if self._current_touch is None:
            # The loaded touch has no contact frame (the info panel says so); Play All goes on with the next one.
            if self._play_queue:
                next_touch = self._play_queue.pop(0)
                self._load_touch(next_touch)
                self._reset_heatmap()
                self._sync_combos_to_touch(next_touch)
                self._start_clock(0)
            else:
                self._timer.stop()
            return
        n_frames = len(self._current_touch.frame_spikes)
        if self._current_frame >= n_frames:
            # Current touch finished — load next from queue or stop
            if self._play_queue:
                next_touch = self._play_queue.pop(0)
                self._load_touch(next_touch)
                self._reset_heatmap()
                # Update combos to reflect the new touch (for Play All)
                self._sync_combos_to_touch(next_touch)
                self._start_clock(0)
            else:
                self._timer.stop()
            return
        # Wall-clock driven: the row due now; rows in between are accumulated (not rendered), the last row is never dropped.
        due = self._clock_origin_row + int(self._clock.elapsed() * self._speed() * ROWS_PER_MS)
        target = min(n_frames - 1, due)
        if target < self._current_frame:
            return
        for fi in range(self._current_frame, target):
            accumulate_touch_frame(self._iff_accum, self._spike_accum, self._current_touch, fi, self._depth_weight_alpha)
        self._render_frame(target)
        self._current_frame = target + 1

    def _sync_combos_to_touch(self, touch: TouchEvent) -> None:
        """Update block/trial/touch combos to reflect *touch* without triggering playback."""
        if touch.block_order_id not in self._data.block_order_ids:
            return
        block_idx = self._data.block_order_ids.index(touch.block_order_id)
        self._block_combo.blockSignals(True)
        self._block_combo.setCurrentIndex(block_idx)
        self._block_combo.blockSignals(False)

        trial_ids = self._data.trial_ids_by_block.get(touch.block_order_id, [])
        if touch.trial_id not in trial_ids:
            return
        trial_idx = trial_ids.index(touch.trial_id)
        self._trial_combo.blockSignals(True)
        self._trial_combo.setCurrentIndex(trial_idx)
        self._trial_combo.blockSignals(False)

        touches = self._data.touches_by_block_trial.get(
            (touch.block_order_id, touch.trial_id), []
        )
        touch_idx = next(
            (i for i, t in enumerate(touches) if t.single_touch_id == touch.single_touch_id),
            -1,
        )
        if touch_idx >= 0:
            self._touch_combo.blockSignals(True)
            self._touch_combo.setCurrentIndex(touch_idx)
            self._touch_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Video export
    # ------------------------------------------------------------------

    def _on_export_video(self) -> None:
        """Handle the Export Video button: check deps, open file dialog, render."""
        try:
            import imageio_ffmpeg  # noqa: F401
        except ImportError:
            QMessageBox.critical(
                self,
                "Missing Dependency",
                "The 'imageio-ffmpeg' library is required to export videos.\n\n"
                "Install it via:\n"
                "  pip install imageio-ffmpeg\n"
                "OR\n"
                "  conda install -c conda-forge imageio-ffmpeg",
            )
            return

        bid = self._current_block_id()
        tid = self._current_trial_id()
        if bid is None or tid is None:
            QMessageBox.warning(self, "No trial selected", "Select a block and trial first.")
            return
        touches = self._data.touches_by_block_trial.get((bid, tid), [])
        if not touches:
            QMessageBox.warning(self, "No touches", "The selected trial has no touches.")
            return

        session_label = self._session_combo.currentText().replace(" ", "_")
        proposed = f"{session_label}_block{bid}_trial{tid}_left.mp4"

        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Video (left view)", proposed, "MP4 Files (*.mp4)",
        )
        if not filename:
            return
        if not filename.lower().endswith(".mp4"):
            filename += ".mp4"

        left_path = filename
        if left_path.endswith("_left.mp4"):
            right_path = left_path[:-len("_left.mp4")] + "_right.mp4"
        else:
            base = left_path[:-len(".mp4")]
            right_path = base + "_right.mp4"

        self._generate_videos(left_path, right_path, touches)

    def _generate_videos(
        self,
        left_path: str,
        right_path: str,
        touches: List[TouchEvent],
    ) -> None:
        """Render all *touches* to two off-screen 1920x1080 MP4 files at 120 FPS."""
        skipped = []
        played_touches = []
        for t in touches:
            try:
                played_touches.append(trim_touch_to_contact(t))
            except NoContactError as exc:
                logger.error("TouchPlaybackExplorer export: %s", exc)
                skipped.append(f"single touch {t.single_touch_id}")
        touches = played_touches
        total_frames = sum(len(t.frame_spikes) for t in touches)
        if total_frames == 0:
            return

        vertices = self._data.session_data.forearm_vertices
        vertex_colors = self._data.session_data.forearm_vertex_colors
        n_verts = len(vertices)
        clim = self._linear_heatmap_clim()  # the exported video stays on the linear scale
        use_vertex_colors = (
            vertex_colors is not None
            and vertex_colors.shape == (n_verts, 3)
        )

        progress = QProgressDialog("Rendering video...", "Cancel", 0, total_frames, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        pl_left = pv.Plotter(window_size=[1920, 1080], off_screen=True)
        pl_right = pv.Plotter(window_size=[1920, 1080], off_screen=True)
        pl_left.set_background("black")
        pl_right.set_background("black")

        for src, dst in [
            (self._plotter_left, pl_left),
            (self._plotter_right, pl_right),
        ]:
            dst.camera.position = src.camera.position
            dst.camera.focal_point = src.camera.focal_point
            dst.camera.up = src.camera.up
            dst.camera.view_angle = src.camera.view_angle
            dst.camera.clipping_range = src.camera.clipping_range

        try:
            pl_left.open_movie(left_path, framerate=VIDEO_FPS)
            pl_right.open_movie(right_path, framerate=VIDEO_FPS)
        except Exception as exc:
            QMessageBox.critical(
                self, "Export Error",
                f"Failed to initialise video writer:\n{exc}",
            )
            pl_left.close()
            pl_right.close()
            progress.close()
            return

        # Static left forearm mesh.
        cloud_left = pv.PolyData(vertices)
        if use_vertex_colors:
            cloud_left["rgb"] = vertex_colors
            pl_left.add_mesh(cloud_left, scalars="rgb", rgb=True, point_size=3, name="forearm")
        else:
            pl_left.add_mesh(cloud_left, color=[0.3, 0.3, 0.3], point_size=3, name="forearm")

        # Right heatmap mesh.
        cloud_right = pv.PolyData(vertices)
        heatmap = np.full(n_verts, np.nan, dtype=np.float64)
        cloud_right["heatmap"] = heatmap
        pl_right.add_mesh(
            cloud_right,
            scalars="heatmap",
            cmap="inferno",
            clim=clim,
            nan_color=[0.3, 0.3, 0.3],
            show_scalar_bar=True,
            scalar_bar_args={"title": "", "n_labels": 5, "color": "white", "fmt": "%.3g"},
            render_points_as_spheres=False,
            point_size=3,
            name="forearm",
            copy_mesh=False,
        )

        frame_counter = 0
        cancelled = False

        try:
            for touch in touches:
                iff_accum = empty_accumulator(n_verts)
                spike_accum = empty_accumulator(n_verts)
                cloud_right["heatmap"] = np.full(n_verts, np.nan, dtype=np.float64)

                # Per-touch depth scale, exactly as on screen: one range for all
                # of this touch's frames, recomputed when the touch changes. An
                # exported video whose left panel used a different scale from the
                # window would be worse than no export at all.
                depth_clim = touch_penetration_clim(touch)

                n_frames = len(touch.frame_spikes)
                # One video frame per 1000 / VIDEO_FPS * speed ms of data (1x = real time); every row is accumulated, only these are drawn.
                step = max(1, int(round(1000.0 / VIDEO_FPS * self._speed() * ROWS_PER_MS)))
                for fi in range(n_frames):
                    if progress.wasCanceled():
                        cancelled = True
                        break

                    if not (fi % step == 0 or fi == n_frames - 1):
                        accumulate_touch_frame(iff_accum, spike_accum, touch, fi, self._depth_weight_alpha)
                        frame_counter += 1
                        continue

                    # Left: contact points, coloured by penetration depth.
                    pts = touch.frame_contact_pts[fi]
                    if len(pts) > 0:
                        contact_cloud = pv.PolyData(np.asarray(pts, dtype=np.float64))
                        contact_cloud[DEPTH_SCALARS_NAME] = frame_penetration_mm(touch, fi)
                        add_contact_patch(pl_left, contact_cloud, depth_clim)
                    else:
                        empty = pv.PolyData(np.zeros((1, 3), dtype=np.float64))
                        empty[DEPTH_SCALARS_NAME] = np.array([np.nan], dtype=np.float64)
                        add_contact_patch(pl_left, empty, depth_clim, point_size=1)

                    # Right: accumulate heatmap.
                    accumulate_touch_frame(
                        iff_accum, spike_accum, touch, fi, self._depth_weight_alpha
                    )

                    channel = iff_accum if self._heatmap_mode == "iff" else spike_accum
                    scalars = mean_heatmap_scalars(
                        channel.value_sum, iff_accum.point_count
                    )
                    cloud_right["heatmap"] = scalars
                    cloud_right.Modified()

                    pl_left.write_frame()
                    pl_right.write_frame()

                    frame_counter += 1
                    progress.setValue(frame_counter)
                    QApplication.processEvents()

                if cancelled:
                    break

        except Exception as exc:
            QMessageBox.critical(
                self, "Rendering Error",
                f"An error occurred during rendering:\n{exc}",
            )
        finally:
            pl_left.close()
            pl_right.close()
            progress.close()

        if not cancelled and os.path.exists(left_path) and os.path.exists(right_path):
            QMessageBox.information(
                self, "Export complete",
                f"Videos saved:\n  {left_path}\n  {right_path}"
                + (f"\n\nSkipped (no contact frame): {', '.join(skipped)}" if skipped else ""),
            )
