"""Per-touch receptive field mapping pipeline.

For each session, reads the single touches of the prepared CSV **one block at a
time** via ``open_playback_stream()`` (vertex ids and depths only; no positions,
no playback cache), accumulates per-vertex neuron values (IFF or spike)
using the same pattern as the Touch Playback Explorer, and computes four
per-touch maps in a single pass, statistic (mean | max) x depth weighting
(basic | depthw):

* mean_depthw: ``sum(w * IFF) / n_pen``    * mean_basic: ``sum(IFF) / n_pen``
* max_basic:   ``max(IFF)``                * max_depthw: ``max(w * IFF)``

Each map is written as an independent, touch-keyed store
``single_touch_rf_<stat>_<weighting>.npz`` (``data.single_touch_rf_store``; key
``(block_order_id, trial_id, single_touch_id)``). The historical
``single_touch_rf_maps_mean.npz`` (= mean_depthw) and
``single_touch_rf_maps_max.npz`` (= max_basic) are still written, unchanged, for
their downstream readers.

The depth-weighted maps are for the SHAPE of the RF (localisation, perimeter,
area). The basic maps carry how EXCITED the neuron was by the touch; depth
weighting alters that magnitude, because it scales each frame's IFF by
``w <= 1`` across the pressed vertices.

The **mean** is estimator ``SINGLE_TOUCH_RF_ESTIMATOR``
(``"weighted_sum_over_penetrating_frames"``): per vertex, the sum over the frames
in which it was pressed in (penetration > 0) of ``w * IFF``, divided by the
number of those frames ``n_pen``. ``w`` is how fully the vertex was pressed
relative to the deepest point of its own frame, raised to ``depth_weight_alpha``;
duplicate entries of a vertex on one frame are collapsed to the deepest first.
The **max** is the unweighted maximum over the same frames. Both historical
``.npz`` files also carry the confidence channel —
per-vertex ``weight_sum``, Kish ``n_eff`` and ``n_penetrating_frames`` — and the
estimator name.

A contacted vertex with **no estimate** — never pressed in on any frame
(``n_pen == 0``), or every contributing frame's neuron value NaN — is excluded
from the maps and **counted**. The per-session totals are written into
``single_touch_rf_summary.json`` next to ``depth_weight_alpha`` and
``rf_estimator`` and printed at the end of the session, because an excluded vertex
is otherwise indistinguishable from one that was never touched.

Depends on: ``touch_prepare_sessions`` (reads ``<session>_prepared.csv``).
"""

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply
from analysis.receptive_field_mapping.data.single_touch_rf_store import (
    write_touch_rf_store,
)
from analysis.receptive_field_mapping.data.vertex_accumulator import (
    accumulate_vertex_values_into,
    empty_accumulator,
)
from analysis.receptive_field_mapping.data.vertex_estimate import (
    count_no_estimate,
    weighted_sum_over_penetrating_frames_or_nan,
)
from analysis.receptive_field_mapping.data.touch_frame_weights import (
    touch_frame_penetrating_contacts,
    touch_label as _touch_label,
)
from analysis.receptive_field_mapping.data.interpolated_contacts import (
    require_blocks_stage_dir,
)
from analysis.receptive_field_mapping.data.touch_playback_data import (
    PLAYBACK_CACHE_SCHEMA_VERSION,
    PlaybackBlock,
    TouchEvent,
    open_playback_stream,
)
from analysis.pipeline.session_input_variant import blocks_stage_dir_for_session
from analysis.pipeline.shared_constants import (
    SINGLE_TOUCH_RF_ESTIMATOR,
    SINGLE_TOUCH_RF_STATISTICS,
    SINGLE_TOUCH_RF_WEIGHTINGS,
    single_touch_rf_store_filename,
    session_id_from_path,
    NEURON_MODES,
    single_touch_npz_filename,
)
from _vendor.should_process_task import should_process_task

logger = logging.getLogger(__name__)

_VALID_NEURON_MODES = NEURON_MODES  # re-exported for backward compatibility


class TouchRFMaps(NamedTuple):
    """One touch's per-vertex results, plus a count of what was left out.

    All seven lists cover the **same vertices, in the same order**, so they can
    be zipped positionally. The confidence channel (``weight_sum``, ``n_eff``,
    ``n_penetrating_frames``) describes the evidence behind ``mean_pairs``; it
    never modifies it.

    The two counts are not decoration. A vertex that was contacted but has no
    estimate is *absent* from all of them, and absence is indistinguishable
    from "never touched" once the pairs are on disk. These counts are what makes
    the exclusion visible; they are aggregated into
    ``single_touch_rf_summary.json`` so a run's excluded vertices are readable
    off the artifact rather than only off a log line.
    """

    #: ``mean_depthw``: ``sum(w * x) / n_pen``.
    mean_pairs: List[Tuple[int, float]]
    #: ``max_basic``: ``max(x)``.
    max_pairs: List[Tuple[int, float]]
    weight_sum_pairs: List[Tuple[int, float]]
    n_eff_pairs: List[Tuple[int, float]]
    #: ``n_pen`` per kept vertex: frames in which it was pressed in (p > 0),
    #: each (frame, vertex) counted once. The mean map's divisor.
    n_penetrating_frames_pairs: List[Tuple[int, int]]
    #: ``mean_basic``: ``sum(x) / n_pen`` (every weight 1).
    mean_basic_pairs: List[Tuple[int, float]]
    #: ``max_depthw``: ``max(w * x)``.
    max_depthw_pairs: List[Tuple[int, float]]
    #: Contacted vertices dropped because no frame pressed them in (every frame
    #: that listed them was grazing), so ``n_pen == 0``.
    n_no_estimate_no_penetrating_frame: int
    #: Contacted vertices dropped because every contributing frame's neuron
    #: value was NaN (e.g. the unit was not held during the touch window).
    n_no_estimate_nan_value: int


def _compute_touch_rf(
    touch: TouchEvent,
    n_vertices: int,
    neuron_mode: str,
    depth_weight_alpha: float,
) -> TouchRFMaps:
    """Compute the four RF maps (mean / max x basic / depthw) for one touch event.

    The mean is estimator ``SINGLE_TOUCH_RF_ESTIMATOR``
    (``"weighted_sum_over_penetrating_frames"``)::

        value[v] = sum_{frames with p(v) > 0} (w * neuron_value) / n_pen[v]
        n_pen[v] = number of frames in which vertex v had penetration p > 0

    where ``w`` is how fully vertex ``v`` was pressed relative to the deepest
    point of that same frame, raised to ``depth_weight_alpha`` (see
    ``data.vertex_weights``). Each frame's contacts are first reduced by
    ``touch_frame_penetrating_contacts``: duplicate entries of a vertex are
    collapsed to the deepest one, so a (frame, vertex) pair contributes one
    term and one count, and vertices not pressed in on that frame (grazing,
    ``p <= 0``) are dropped from both sums. The divisor is the **frame count**,
    so shallow presses attenuate the value; at ``depth_weight_alpha = 0`` every
    penetrating weight is ``1`` and the value is the plain mean neuron value
    over the frames in which the vertex was pressed in.

    The max is the **unweighted** maximum neuron value over the same frames --
    those in which the vertex was pressed in -- so a frame that only grazed a
    vertex cannot set that vertex's maximum while contributing nothing to its
    mean.

    Two more maps complete the statistic x weighting design
    (``SINGLE_TOUCH_RF_STATISTICS`` x ``SINGLE_TOUCH_RF_WEIGHTINGS``), over the
    same frames and vertices::

        mean_basic[v] = sum_{frames with p(v) > 0} neuron_value / n_pen[v]
        max_depthw[v] = max_{frames with p(v) > 0} (w * neuron_value)

    so ``mean`` above is ``mean_depthw`` and ``max`` is ``max_basic``. The
    depth-weighted maps are for the SHAPE of the RF (localisation, perimeter,
    area); the basic maps carry how EXCITED the neuron was by the touch, a
    magnitude depth weighting alters because it scales each frame's value by
    ``w <= 1`` across the pressed vertices.

    ``touch.frame_vertex_indices`` holds the ``vertex_id`` of the interpolated
    contact depth field's entries on each CSV row (measured on Kinect rows,
    interpolated between two contacting Kinect frames, absent elsewhere), not a
    nearest-vertex answer computed here, and ``touch.frame_depths`` holds
    ``signed_depth_mm`` off the same entries -- negative = penetrating. The sign
    is flipped once, by ``penetration_from_signed_mm``.

    Parameters
    ----------
    touch:
        ``TouchEvent`` from ``load_playback_data()`` or
        ``PlaybackStream.iter_blocks()`` (positions not needed).
    n_vertices:
        Total number of vertices in the forearm PLY mesh (for accumulator size).
    neuron_mode:
        ``"iff"`` -> use ``frame_iff``; ``"spike"`` -> use ``frame_spikes``.
    depth_weight_alpha:
        Depth-weighting exponent, **required** -- there is no default at any
        level, so an un-passed alpha is a ``TypeError`` rather than a silent
        ``1.0``.

    Returns
    -------
    ``TouchRFMaps`` -- mean, max, mean_basic, max_depthw, ``weight_sum``, Kish
    ``n_eff`` and ``n_pen``
    as ``(vertex_idx, value)`` pairs over the same vertices in the same order,
    plus a count of the contacted vertices that were **excluded** and why.

    Vertices with **no estimate** are excluded from all seven lists and counted:

    * ``n_pen == 0``: the vertex was listed on some frame but never pressed in,
      so it was never part of the contact in the sense this estimator uses. At
      every alpha, including ``0``.
    * mean is NaN: every contributing frame's neuron value was NaN (e.g. the
      unit was not held during the touch window -- see ST13-03 blocks 5-8), so
      there is a press but no neural measurement.

    Raises
    ------
    ValueError
        A frame's depth array does not align with its vertex array, or a frame is
        entirely grazing (``d_max == 0``) -- both raised by
        ``touch_frame_penetrating_contacts``, the reduction this shares with the
        playback viewer. A *frame* in which nothing pressed in is still an error,
        because it says the frame should not have been recorded as a touch at
        all; a *vertex* that was only ever grazed is a legitimate observation
        about one corner of a real press.
    """
    accum = empty_accumulator(n_vertices)
    # Same pass, same reduction, two more inputs: unit weights give the basic
    # sum ``sum(x)``; the pre-weighted values ``w * x`` (unit weights) give the
    # depth-weighted maximum ``max(w * x)`` as that accumulator's ``value_max``.
    accum_basic = empty_accumulator(n_vertices)
    accum_weighted_values = empty_accumulator(n_vertices)

    n_frames = len(touch.frame_vertex_indices)
    if neuron_mode == "iff":
        neuron_values = touch.frame_iff
    elif neuron_mode == "spike":
        neuron_values = touch.frame_spikes.astype(np.float64)
    else:
        raise ValueError(
            f"_compute_touch_rf: unknown neuron_mode {neuron_mode!r}. "
            f"Expected one of {_VALID_NEURON_MODES}."
        )

    touched: List[np.ndarray] = []
    for fi in range(n_frames):
        verts = touch.frame_vertex_indices[fi]
        if len(verts) == 0:
            continue
        # Shared with ``gui.touch_playback_explorer``: the screen and the saved
        # ``.npz`` must be produced by the same frame reduction (duplicates to
        # the deepest, grazing dropped) and depth -> weight conversion.
        contacts = touch_frame_penetrating_contacts(touch, fi, depth_weight_alpha)
        # ``neuron_values[fi]`` is a scalar -- a frame has exactly one
        # instantaneous firing frequency however many vertices it touched. The
        # accumulator broadcasts it across the frame's penetrating vertices, one
        # entry each, so ``point_count`` grows by exactly 1 per pressed vertex.
        accumulate_vertex_values_into(
            accum, contacts.vertex_idx, neuron_values[fi], contacts.weights
        )
        unit_weights = np.ones(contacts.vertex_idx.shape[0], dtype=np.float64)
        accumulate_vertex_values_into(
            accum_basic, contacts.vertex_idx, neuron_values[fi], unit_weights
        )
        accumulate_vertex_values_into(
            accum_weighted_values,
            contacts.vertex_idx,
            np.float64(neuron_values[fi]) * contacts.weights,
            unit_weights,
        )
        touched.append(np.asarray(verts))

    if not touched:
        return TouchRFMaps([], [], [], [], [], [], [], 0, 0)

    # The contacted set comes from the vertex lists -- every vertex listed on some
    # frame, grazing or not -- not from ``point_count > 0``. Both "never listed"
    # and "listed but never pressed in" leave ``point_count == 0``, and only the
    # second is something to report.
    contacted_indices = np.unique(np.concatenate(touched))
    contacted_value_sum = accum.value_sum[contacted_indices]
    contacted_n_pen = accum.point_count[contacted_indices]

    # One estimator, shared with ``gui.touch_playback_explorer``: the vertices
    # this drops and the vertices the viewer paints grey are the same set by
    # construction. NaN out of it means *no estimate* -- never a measured zero.
    mean_values = weighted_sum_over_penetrating_frames_or_nan(
        contacted_value_sum, contacted_n_pen
    )
    no_estimate_counts = count_no_estimate(contacted_value_sum, contacted_n_pen)
    mean_basic_values = weighted_sum_over_penetrating_frames_or_nan(
        accum_basic.value_sum[contacted_indices], contacted_n_pen
    )
    # Every penetrating weight is > 0, so ``w * x`` is NaN exactly where ``x``
    # is: the two means have no estimate at the same vertices. Checked, because
    # the maps must share one vertex set.
    if not np.array_equal(np.isnan(mean_values), np.isnan(mean_basic_values)):
        raise ValueError(
            f"_compute_touch_rf: touch {_touch_label(touch)} -- the depth-weighted "
            f"and basic means have no estimate at different vertices; the four "
            f"maps would not share one vertex set."
        )

    # The same mask is applied to max, ``weight_sum``, ``n_eff`` and ``n_pen``:
    # if the mean does not exist the vertex is not in the map at all, and all
    # seven lists stay vertex-aligned. ``n_pen > 0`` wherever the mean exists, so
    # ``weight_sum`` and ``weight_sq_sum`` are positive there too (every
    # penetrating weight is > 0), which keeps ``n_eff``'s divisor positive.
    estimated = ~np.isnan(mean_values)
    if not estimated.any():
        return TouchRFMaps(
            [], [], [], [], [], [], [],
            no_estimate_counts.no_penetrating_frame,
            no_estimate_counts.nan_value,
        )
    kept_indices = contacted_indices[estimated]
    mean_values = mean_values[estimated]
    max_values = accum.value_max[kept_indices]
    mean_basic_values = mean_basic_values[estimated]
    max_depthw_values = accum_weighted_values.value_max[kept_indices]
    weight_sum_values = accum.weight_sum[kept_indices]
    n_pen_values = accum.point_count[kept_indices]
    # Kish effective sample size over the penetrating frames. Flat weights give
    # ``n_eff == n_pen``; uneven weights give less.
    n_eff_values = (
        weight_sum_values * weight_sum_values
    ) / accum.weight_sq_sum[kept_indices]
    return TouchRFMaps(
        mean_pairs=[(int(i), float(v)) for i, v in zip(kept_indices, mean_values)],
        max_pairs=[(int(i), float(v)) for i, v in zip(kept_indices, max_values)],
        weight_sum_pairs=[
            (int(i), float(v)) for i, v in zip(kept_indices, weight_sum_values)
        ],
        n_eff_pairs=[(int(i), float(v)) for i, v in zip(kept_indices, n_eff_values)],
        n_penetrating_frames_pairs=[
            (int(i), int(v)) for i, v in zip(kept_indices, n_pen_values)
        ],
        mean_basic_pairs=[
            (int(i), float(v)) for i, v in zip(kept_indices, mean_basic_values)
        ],
        max_depthw_pairs=[
            (int(i), float(v)) for i, v in zip(kept_indices, max_depthw_values)
        ],
        n_no_estimate_no_penetrating_frame=no_estimate_counts.no_penetrating_frame,
        n_no_estimate_nan_value=no_estimate_counts.nan_value,
    )


#: ``(statistic, weighting)`` of every per-touch store, from the declared design.
_STORE_VARIANTS = tuple(
    (statistic, weighting)
    for statistic in SINGLE_TOUCH_RF_STATISTICS
    for weighting in SINGLE_TOUCH_RF_WEIGHTINGS
)


class _SessionMaps:
    """Per-session accumulation of every touch's maps, in stage iteration order.

    Touches are numbered ``0, 1, ...`` in block (numeric) -> trial -> touch
    order, the order ``PlaybackStream.iter_blocks`` yields them in.
    """

    def __init__(self) -> None:
        self.touch_id_map: dict = {}
        self.rf_data_mean: dict = {}
        self.rf_data_max: dict = {}
        self.rf_weight_sum: dict = {}
        self.rf_n_eff: dict = {}
        self.rf_n_penetrating_frames: dict = {}
        self.total_touches = 0
        # The touch-keyed stores (``data.single_touch_rf_store``), one array per
        # touch in iteration order: the UID, two descriptive columns, the kept
        # vertex rows, ``n_pen`` and the four map variants' values.
        self.store_touch_keys: List[Tuple[int, int, int]] = []
        self.store_gesture_type: List[str] = []
        self.store_n_frames: List[int] = []
        self.store_vertex_index: List[np.ndarray] = []
        self.store_n_pen: List[np.ndarray] = []
        self.store_values: dict = {variant: [] for variant in _STORE_VARIANTS}
        # Contacted vertices that reached no estimate, summed over touches. A
        # vertex excluded from one touch's map is invisible in the artifact --
        # absent looks exactly like never-touched -- so the exclusion is carried
        # out here and written to the sentinel rather than being dropped.
        self.no_estimate_no_penetrating_frame = 0
        self.no_estimate_nan_value = 0
        self.touches_with_no_penetrating_frame_vertices = 0


def _pair_column(pairs: list, column: int, dtype) -> np.ndarray:
    """One column of a ``(vertex_idx, value)`` pair list as an array."""
    return np.fromiter((p[column] for p in pairs), dtype=dtype, count=len(pairs))


def _accumulate_block(
    acc: _SessionMaps,
    block: PlaybackBlock,
    n_vertices: int,
    neuron_mode: str,
    depth_weight_alpha: float,
    session_id: str,
) -> None:
    """Compute every touch of *block* with ``_compute_touch_rf`` into *acc*.

    Keeps no reference to the block's touches after it returns (the stored
    pairs are plain Python ints/floats), so the caller can release the block's
    contact arrays before the next block is read.
    """
    for touch in block.touches:
        if touch.block_order_id != block.block_order_id:
            raise ValueError(
                f"[Single-Touch RF] {session_id}: touch {_touch_label(touch)} was "
                f"yielded with block {block.block_order_id!r}; a touch must lie in "
                f"exactly one block."
            )
        key = (touch.block_order_id, touch.trial_id, touch.single_touch_id)
        if key in acc.touch_id_map:
            raise ValueError(
                f"[Single-Touch RF] {session_id}: touch {_touch_label(touch)} seen "
                f"twice; a touch must not span blocks."
            )
        touch_id = acc.total_touches
        acc.touch_id_map[key] = touch_id
        maps = _compute_touch_rf(touch, n_vertices, neuron_mode, depth_weight_alpha)
        acc.rf_data_mean[touch_id] = maps.mean_pairs
        acc.rf_data_max[touch_id] = maps.max_pairs
        acc.rf_weight_sum[touch_id] = maps.weight_sum_pairs
        acc.rf_n_eff[touch_id] = maps.n_eff_pairs
        acc.rf_n_penetrating_frames[touch_id] = maps.n_penetrating_frames_pairs
        acc.store_touch_keys.append(
            (int(touch.block_order_id), int(touch.trial_id), int(touch.single_touch_id))
        )
        acc.store_gesture_type.append(str(touch.gesture_type))
        acc.store_n_frames.append(len(touch.frame_vertex_indices))
        # Compact arrays for the stores; the pair lists of the two added maps
        # are not kept past this touch.
        acc.store_vertex_index.append(_pair_column(maps.mean_pairs, 0, np.int32))
        acc.store_n_pen.append(_pair_column(maps.n_penetrating_frames_pairs, 1, np.int32))
        for variant, pairs in (
            (("mean", "depthw"), maps.mean_pairs),
            (("max", "basic"), maps.max_pairs),
            (("mean", "basic"), maps.mean_basic_pairs),
            (("max", "depthw"), maps.max_depthw_pairs),
        ):
            if _pair_column(pairs, 0, np.int32).tolist() != acc.store_vertex_index[-1].tolist():
                raise ValueError(
                    f"[Single-Touch RF] {session_id}: touch {_touch_label(touch)} -- "
                    f"{variant[0]}_{variant[1]} does not cover the mean map's vertices."
                )
            acc.store_values[variant].append(_pair_column(pairs, 1, np.float64))
        acc.no_estimate_no_penetrating_frame += maps.n_no_estimate_no_penetrating_frame
        acc.no_estimate_nan_value += maps.n_no_estimate_nan_value
        if maps.n_no_estimate_no_penetrating_frame:
            acc.touches_with_no_penetrating_frame_vertices += 1
            logger.warning(
                "[Single-Touch RF] %s: touch %s -- %d contacted "
                "vertex/vertices excluded from the maps: listed on "
                "some frame but never pressed in (every listing was "
                "grazing), so n_pen = 0 and there is no estimate.",
                session_id,
                _touch_label(touch),
                maps.n_no_estimate_no_penetrating_frame,
            )
        acc.total_touches += 1


# Config key that says where a session's interpolated contact depth fields live. It
# is required: contact points take their vertex identity from those parquets, so there
# is no run without it and no default that could quietly pick the wrong stage. The
# parquet basename is derived from the CSV's own ``source_block_file`` column and
# nothing else.
_BLOCKS_STAGE_DIR_KEY = "blocks_stage_dir"


def _require_depth_field_config(contact_depth_field: Optional[dict]) -> str:
    """Validate the ``contact_depth_field`` config block and return its value.

    Raises ``ValueError`` when the block is absent or the key is missing. There is
    deliberately no default: guessing a blocks stage would silently decide which
    vertices every contact point is credited to.
    """
    return require_blocks_stage_dir(contact_depth_field, "run_single_touch_rf_mapping")


def _sentinel_estimator(sentinel: Path) -> Optional[str]:
    """The ``rf_estimator`` recorded in an existing summary JSON, or ``None``.

    ``None`` means the summary predates the key, i.e. it was written by the
    weight-sum estimator this pipeline no longer produces. The caller treats any
    value other than ``SINGLE_TOUCH_RF_ESTIMATOR`` as a stale output and
    recomputes it; nothing read here is ever used as a map.
    """
    with open(sentinel, 'r') as f:
        summary = json.load(f)
    if not isinstance(summary, dict):
        raise ValueError(
            f"[Single-Touch RF] {sentinel} does not hold a JSON object."
        )
    if 'rf_estimator' not in summary:
        return None
    return str(summary['rf_estimator'])


def _source_commit() -> dict:
    """The commit of the code writing the stores, and whether its tree was dirty.

    Raises when git cannot answer: a store must name the code that produced it.
    """
    repo = Path(__file__).resolve().parent
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout
    return {"commit": head, "dirty": bool(status.strip())}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_session_stores(
    acc: _SessionMaps,
    session_out: Path,
    session_id: str,
    neuron_mode: str,
    depth_weight_alpha: float,
    forearm_ply: Path,
    n_vertices: int,
) -> None:
    """Write the four ``single_touch_rf_<stat>_<weighting>.npz`` stores of a session."""
    counts = np.array([len(v) for v in acc.store_vertex_index], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def _cat(parts: List[np.ndarray], dtype) -> np.ndarray:
        return np.concatenate(parts).astype(dtype) if parts else np.empty(0, dtype)

    vertex_index = _cat(acc.store_vertex_index, np.int32)
    n_pen = _cat(acc.store_n_pen, np.int32)
    provenance = {
        "session_id": session_id,
        "neuron_mode": neuron_mode,
        "depth_weight_alpha": float(depth_weight_alpha),
        "rf_estimator": SINGLE_TOUCH_RF_ESTIMATOR,
        "rf_estimator_chosen": "2026-09-24",
        "source": _source_commit(),
        "mesh": {
            "ply_path": str(forearm_ply),
            "ply_sha256": _sha256(forearm_ply),
            "n_vertices": int(n_vertices),
            "vertex_numbering": "0-based row of the PLY vertex element, as read by "
                                "rf_data_loader.load_forearm_vertices",
        },
    }
    for statistic, weighting in _STORE_VARIANTS:
        values = acc.store_values[(statistic, weighting)]
        if [len(v) for v in values] != counts.tolist():
            raise ValueError(
                f"[Single-Touch RF] {session_id}: {statistic}_{weighting} is not "
                f"vertex-aligned with the kept vertices of every touch."
            )
        path = session_out / single_touch_rf_store_filename(statistic, weighting)
        write_touch_rf_store(
            path,
            statistic=statistic,
            weighting=weighting,
            touch_keys=np.array(acc.store_touch_keys, dtype=np.int64).reshape(-1, 3),
            touch_gesture_type=np.array(acc.store_gesture_type, dtype=str),
            touch_n_frames=np.array(acc.store_n_frames, dtype=np.int64),
            offsets=offsets,
            vertex_index=vertex_index,
            value=_cat(values, np.float64),
            n_penetrating_frames=n_pen,
            provenance=provenance,
        )
        print(f"[Single-Touch RF] {session_id}: saved -> {path.name}")


def run_single_touch_rf_mapping(
    input_items: List[Tuple[Path, Path]],
    output_dir: Path,
    depth_weight_alpha: float,
    force: bool = False,
    neuron_mode: str = "iff",
    preparation_dir: Optional[Path] = None,
    contact_depth_field: Optional[dict] = None,
) -> List[Path]:
    """Compute per-touch RF maps for all sessions and save as ``.npz`` files.

    For each session in ``input_items``:
    1. Resolves the prepared CSV from ``preparation_dir``.
    2. Streams the session one block at a time via ``open_playback_stream()``
       (vertex ids + depths only), releasing each block before the next is read,
       so peak memory follows the largest block rather than the session.
    3. Accumulates per-vertex neuron values for every ``TouchEvent``
       (both mean and max in a single pass).
    4. Saves ``single_touch_rf_maps_mean.npz``, ``single_touch_rf_maps_max.npz``
       and ``single_touch_rf_summary.json`` (sentinel for idempotency)
       under ``output_dir / <session_id> /``. A sentinel that is newer than its
       input but names a different ``rf_estimator`` (or none) is stale and the
       session is recomputed.

    Parameters
    ----------
    input_items:
        List of ``(aggregated_csv_path, database_path)`` tuples from the DAG runner.
    output_dir:
        Root output directory.  Session results go under
        ``output_dir / <session_id> /``.
    depth_weight_alpha:
        Depth-weighting exponent handed to ``vertex_weights``.  **Required and
        positional** — no level of this call chain supplies a default, so an
        un-passed alpha is a ``TypeError`` rather than a silently-assumed value.
        ``0.0`` reproduces the unweighted maps exactly.
    force:
        If ``True``, reprocess even if outputs are up-to-date.
    neuron_mode:
        ``"iff"`` (default) or ``"spike"`` — determines which signal is
        accumulated per vertex.
    preparation_dir:
        Directory containing ``<session>_prepared.csv`` files produced by
        ``touch_prepare_sessions``.  If ``None``, raises ``ValueError`` immediately
        since prepared CSVs are a hard dependency.
    contact_depth_field:
        Options block naming the blocks stage subdirectory holding the interpolated
        contact depth fields (``blocks_contact_interpolated``). Required — contact
        points take their vertex identity from those parquets.

    Returns
    -------
    List of paths to produced ``.npz`` files.
    """
    if neuron_mode not in _VALID_NEURON_MODES:
        raise ValueError(
            f"run_single_touch_rf_mapping: invalid neuron_mode {neuron_mode!r}. "
            f"Expected one of {_VALID_NEURON_MODES}."
        )

    if preparation_dir is None:
        raise ValueError(
            "run_single_touch_rf_mapping: 'preparation_dir' is required — "
            "this task depends on touch_prepare_sessions output."
        )

    blocks_stage_dir = _require_depth_field_config(contact_depth_field)

    preparation_dir = Path(preparation_dir)
    if not preparation_dir.exists():
        raise ValueError(
            f"run_single_touch_rf_mapping: preparation_dir does not exist: {preparation_dir}"
        )

    produced: List[Path] = []

    for csv_path, _ in input_items:
        session_id = session_id_from_path(csv_path)
        session_out = output_dir / session_id
        sentinel = session_out / 'single_touch_rf_summary.json'

        mean_npz_path = session_out / single_touch_npz_filename('mean')
        # Every map is an output: a session missing any store is redone.
        map_npz_paths = [
            session_out / single_touch_npz_filename(m) for m in ('mean', 'max')
        ] + [
            session_out / single_touch_rf_store_filename(*variant)
            for variant in _STORE_VARIANTS
        ]
        if not should_process_task(
            input_paths=[csv_path],
            output_paths=[sentinel, *map_npz_paths],
            force=force,
        ):
            # Timestamps say up to date; the estimator must also match. Maps
            # written by another estimator are stale however new they are.
            written_by = _sentinel_estimator(sentinel)
            if written_by == SINGLE_TOUCH_RF_ESTIMATOR:
                print(f"[Single-Touch RF] {session_id}: up-to-date, skipping.")
                produced.append(mean_npz_path)
                continue
            print(
                f"[Single-Touch RF] {session_id}: outputs were written by estimator "
                f"{written_by!r}, not {SINGLE_TOUCH_RF_ESTIMATOR!r} — recomputing."
            )

        print(f"[Single-Touch RF] {session_id}: processing (neuron_mode={neuron_mode!r})...")

        # --- Resolve prepared CSV ---
        prepared_csv = preparation_dir / f'{session_id}_prepared.csv'
        if not prepared_csv.exists():
            raise ValueError(
                f"[Single-Touch RF] {session_id}: prepared CSV not found at "
                f"{prepared_csv}. Run touch_prepare_sessions first."
            )

        # --- Resolve forearm PLY ---
        forearm_ply = resolve_forearm_ply(csv_path.parent, session_id)
        if forearm_ply is None:
            raise ValueError(
                f"[Single-Touch RF] {session_id}: forearm PLY not found in "
                f"{csv_path.parent}. Expected '{session_id}_forearm.ply'."
            )

        # --- Resolve the depth-field blocks directory ---
        # ``csv_path.parent`` is the session's merged output root — the directory the
        # DAG resolved the aggregated session CSV from, and the same one
        # ``resolve_forearm_ply`` is given above. The stage subdirectory under it comes
        # from config; nothing here is composed from repo knowledge of the layout.
        session_blocks_stage_dir = blocks_stage_dir_for_session(session_id, blocks_stage_dir)
        depth_blocks_dir = csv_path.parent / session_blocks_stage_dir
        if not depth_blocks_dir.is_dir():
            raise ValueError(
                f"[Single-Touch RF] {session_id}: contact-depth-field blocks directory "
                f"not found: {depth_blocks_dir} (session merged root "
                f"{csv_path.parent}, {_BLOCKS_STAGE_DIR_KEY}={session_blocks_stage_dir!r})."
            )

        # --- Open the session as a block stream (CSV + forearm; no depth field yet) ---
        # One block's contacts are in memory at a time; no session-wide
        # ``PlaybackData`` and no playback cache (that is the GUI's loader).
        stream = open_playback_stream(
            prepared_csv, forearm_ply, depth_blocks_dir=depth_blocks_dir,
        )
        n_vertices = len(stream.forearm_vertices)

        acc = _SessionMaps()
        depth_field_provenance = []
        for block in stream.iter_blocks(with_geometry=False):
            depth_field_provenance.append(block.provenance)
            _accumulate_block(
                acc, block, n_vertices, neuron_mode, depth_weight_alpha, session_id
            )
            # Release the block's contact arrays before the next block is read.
            del block
        del stream
        depth_field_provenance.sort(key=lambda pv: pv.source_block_file)
        touch_id_map = acc.touch_id_map
        rf_data_mean = acc.rf_data_mean
        rf_data_max = acc.rf_data_max
        rf_weight_sum = acc.rf_weight_sum
        rf_n_eff = acc.rf_n_eff
        rf_n_penetrating_frames = acc.rf_n_penetrating_frames
        total_touches = acc.total_touches
        no_estimate_no_penetrating_frame = acc.no_estimate_no_penetrating_frame
        no_estimate_nan_value = acc.no_estimate_nan_value
        touches_with_no_penetrating_frame_vertices = (
            acc.touches_with_no_penetrating_frame_vertices
        )

        print(
            f"[Single-Touch RF] {session_id}: {total_touches} touches processed, "
            f"{n_vertices} vertices in mesh."
        )
        print(
            f"[Single-Touch RF] {session_id}: estimator "
            f"{SINGLE_TOUCH_RF_ESTIMATOR!r}, depth_weight_alpha="
            f"{depth_weight_alpha!r}; no estimate at "
            f"{no_estimate_no_penetrating_frame + no_estimate_nan_value} contacted "
            f"vertex-touches "
            f"({no_estimate_no_penetrating_frame} never pressed in, across "
            f"{touches_with_no_penetrating_frame_vertices} touches; "
            f"{no_estimate_nan_value} with no neural value). Excluded from the "
            f"maps, never backfilled."
        )

        # --- Save the historical .npz outputs (one per IFF metric) ---
        session_out.mkdir(parents=True, exist_ok=True)
        for iff_metric, rf_data in (('mean', rf_data_mean), ('max', rf_data_max)):
            npz_path = session_out / single_touch_npz_filename(iff_metric)
            # ``rf_weight_sum`` / ``rf_n_eff`` / ``rf_n_penetrating_frames`` are
            # the confidence channel: they describe the evidence behind each
            # estimate and never modify it. They are vertex-aligned with this
            # file's own ``rf_data``, so a viewer can dim thin-evidence vertices
            # on whichever map it draws. ``rf_n_penetrating_frames`` is the mean
            # map's divisor ``n_pen``, so ``mean * n_pen`` recovers ``sum(w*IFF)``.
            # ``rf_estimator`` names the estimator; readers refuse a file without
            # it (``require_single_touch_rf_estimator``). ``depth_weight_alpha``
            # travels with them because a weight is uninterpretable without the
            # exponent that produced it.
            np.savez(
                npz_path,
                touch_id_map=touch_id_map,
                rf_data=rf_data,
                neuron_mode=neuron_mode,
                rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR,
                rf_weight_sum=rf_weight_sum,
                rf_n_eff=rf_n_eff,
                rf_n_penetrating_frames=rf_n_penetrating_frames,
                depth_weight_alpha=depth_weight_alpha,
            )
            print(f"[Single-Touch RF] {session_id}: saved -> {npz_path.name}")

        # --- Save the four touch-keyed stores (statistic x weighting) ---
        _write_session_stores(
            acc, session_out, session_id, neuron_mode, depth_weight_alpha,
            forearm_ply, n_vertices,
        )
        produced.append(mean_npz_path)

        # --- Save sentinel ---
        with open(sentinel, 'w') as f:
            json.dump(
                {
                    'session_id': session_id,
                    'neuron_mode': neuron_mode,
                    'n_touches': total_touches,
                    'n_vertices': n_vertices,
                    # The per-vertex estimator behind both maps. A summary whose
                    # estimator differs from the current one marks its maps as
                    # stale: the pipeline recomputes them rather than skipping.
                    'rf_estimator': SINGLE_TOUCH_RF_ESTIMATOR,
                    # The exponent that produced the weighted means in this run.
                    # Recorded here so two runs at different alphas are
                    # distinguishable on disk, and so a config change makes the
                    # sentinel disagree with the config that would produce it.
                    'depth_weight_alpha': float(depth_weight_alpha),
                    # The four touch-keyed stores of this run, and what the two
                    # historical files are in the same design.
                    'rf_stores': {
                        f"{st}_{wt}": single_touch_rf_store_filename(st, wt)
                        for st, wt in _STORE_VARIANTS
                    },
                    'historical_maps': {
                        single_touch_npz_filename('mean'): 'mean_depthw',
                        single_touch_npz_filename('max'): 'max_basic',
                    },
                    # Contacted vertex-touches that reached **no estimate** and
                    # were therefore left out of the maps, summed over every
                    # touch in the session. ``no_penetrating_frame``: the vertex
                    # was listed on some frame of the touch but never pressed in
                    # (n_pen = 0), at any alpha. ``nan_neuron_value``: pressed
                    # in, but every contributing frame's neuron value was NaN.
                    # Counted rather than raised — "no estimate" is the answer,
                    # not "stop" — and never backfilled.
                    'no_estimate_vertices': {
                        'no_penetrating_frame': int(no_estimate_no_penetrating_frame),
                        'nan_neuron_value': int(no_estimate_nan_value),
                        'total': int(
                            no_estimate_no_penetrating_frame + no_estimate_nan_value
                        ),
                        'touches_with_no_penetrating_frame': int(
                            touches_with_no_penetrating_frame_vertices
                        ),
                    },
                    # Which playback loader contract the vertex identities and
                    # depths behind these maps were read under. The stage streams
                    # the depth field directly and writes no cache, but reads it
                    # under the layout this version names, so a summary naming a
                    # superseded version identifies maps that predate a loader
                    # change.
                    'playback_cache_schema_version': int(
                        PLAYBACK_CACHE_SCHEMA_VERSION
                    ),
                    # Which interpolated depth field supplied each block's contacts
                    # ('sidecar_path'), and the coordinate space each one *declared*
                    # in its parquet metadata (never inferred from the directory
                    # name). A passthrough session — 'pca_calibrated' in the terminal
                    # blocks directory — is legal and shows up here rather than being
                    # absorbed.
                    'contact_depth_field': {
                        'blocks_dir': str(depth_blocks_dir),
                        'blocks': [
                            {
                                'source_block_file': pv.source_block_file,
                                'sidecar_path': pv.sidecar_path,
                                'coordinate_space': pv.coordinate_space,
                            }
                            for pv in depth_field_provenance
                        ],
                    },
                },
                f,
                indent=2,
            )

    return produced
