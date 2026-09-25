"""One frame of one touch -> that frame's contact weights.

This is the adapter between a :class:`TouchEvent` (which stores the sidecar
column *as stored* — ``signed_depth_mm``, negative = penetrating) and
:func:`analysis.receptive_field_mapping.data.vertex_weights.vertex_weights`
(which consumes *penetration*, positive = pressed in).

Why it exists at all
--------------------
Two consumers must produce **the same weights for the same frame**:

* ``rf_single_touch_pipeline._compute_touch_rf`` — writes the saved
  ``single_touch_rf_maps_mean.npz``;
* ``gui.touch_playback_explorer`` — draws the heatmap a human looks at.

The whole reason the nine duplicated accumulator blocks were merged into one
shared reduction was that a viewer drawing a different map from the one on disk
is the failure mode that actively misleads. Re-spelling the depth -> weight
conversion in the viewer would reintroduce exactly that risk one layer up: the
reduction would be shared while the *weights* fed into it drifted. So the
conversion is written once, here, and both call it — through
:func:`touch_frame_penetrating_contacts`, which also reduces the frame to one
entry per penetrating vertex (duplicates collapsed to the deepest, grazing
entries dropped), the input the single-touch estimator is defined on.
:func:`touch_frame_weights` returns the raw per-point weights, every listed
point included, and is kept for diagnostics.

What it deliberately does not do
--------------------------------
It does not accumulate, it does not know about IFF, and it does not choose
``alpha`` — the caller supplies it, required, with no default at any level.
:mod:`analysis.receptive_field_mapping.data.vertex_weights` stays ignorant of
``TouchEvent``, frames and sidecars; this module is the only place that knows
both sides.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from analysis.receptive_field_mapping.data.contact_depth_field_io import (
    penetration_from_signed_mm,
)
from analysis.receptive_field_mapping.data.vertex_weights import vertex_weights

if TYPE_CHECKING:  # pragma: no cover - typing only
    from analysis.receptive_field_mapping.data.touch_playback_data import TouchEvent

__all__ = [
    "PenetratingContacts",
    "touch_label",
    "touch_frame_weights",
    "touch_frame_penetrating_contacts",
]


class PenetratingContacts(NamedTuple):
    """One frame's contacts as the single-touch estimator consumes them.

    ``vertex_idx`` is **duplicate-free** and holds only vertices pressed *in*
    (penetration ``p > 0``) on that frame; ``weights`` is aligned with it.
    """

    vertex_idx: np.ndarray
    weights: np.ndarray


def touch_label(touch: "TouchEvent") -> str:
    """Identify a touch in an error message: block / trial / single-touch id."""
    return (
        f"block={touch.block_order_id!r} trial={touch.trial_id!r} "
        f"single_touch={touch.single_touch_id!r}"
    )


def touch_frame_weights(
    touch: "TouchEvent", frame_idx: int, depth_weight_alpha: float
) -> np.ndarray:
    """Return the ``(K_i,)`` contact weights of frame *frame_idx* of *touch*.

    Parameters
    ----------
    touch:
        A ``TouchEvent`` from ``load_playback_data()``.  ``frame_depths[i]`` holds
        the sidecar's ``signed_depth_mm`` for the same contact points, in the same
        order, as ``frame_vertex_indices[i]`` — both are read off the same sidecar
        rows in the same loop.
    frame_idx:
        Index into the touch's per-frame lists.
    depth_weight_alpha:
        Weighting exponent, **required**.  ``0.0`` returns all ones — including for
        grazing contacts clamped to zero penetration, because ``0.0 ** 0.0`` is
        exactly ``1.0`` — so the unweighted behaviour is reproduced by the same
        arithmetic rather than by a branch.

    Raises
    ------
    ValueError
        The frame's depth array does not align with its vertex array, or
        ``vertex_weights`` rejects the frame (non-finite depth, or every contact
        point grazing so the frame's maximum penetration is 0).  The touch and
        frame are named in the message; a bare complaint about an array would not
        say which touch to go and look at.
    """
    verts = touch.frame_vertex_indices[frame_idx]
    signed_depths = touch.frame_depths[frame_idx]
    if len(signed_depths) != len(verts):
        raise ValueError(
            f"touch_frame_weights: touch {touch_label(touch)} frame {frame_idx} has "
            f"{len(verts)} contact points but {len(signed_depths)} depths. "
            f"Both are read off the same sidecar rows in the same loop, so a "
            f"mismatch means the two channels have desynchronised upstream."
        )
    try:
        return vertex_weights(
            penetration_from_signed_mm(signed_depths), depth_weight_alpha
        )
    except ValueError as exc:
        raise ValueError(
            f"touch_frame_weights: touch {touch_label(touch)} frame {frame_idx} "
            f"(vertices {np.asarray(verts).tolist()}): {exc}"
        ) from exc


def touch_frame_penetrating_contacts(
    touch: "TouchEvent", frame_idx: int, depth_weight_alpha: float
) -> PenetratingContacts:
    """Frame *frame_idx*'s contacts, one per vertex, penetrating vertices only.

    This is the input the single-touch estimator
    (``vertex_estimate.weighted_sum_over_penetrating_frames_or_nan``) is defined
    on: each vertex that was pressed **in** on this frame contributes exactly one
    weight, and a vertex that was listed but not pressed in contributes nothing.
    Accumulated over a touch, the per-vertex ``point_count`` of those
    contributions is therefore ``n_pen`` — the number of frames in which the
    vertex had penetration ``p > 0`` — which is the estimator's divisor.

    Three steps, in this order:

    1. **Collapse duplicates to the deepest entry.** A measured Kinect row may
       list the same ``vertex_id`` more than once (XY dedup runs before
       ``vertex_id`` is assigned upstream, so it guarantees distinct positions,
       not distinct vertices). Each ``(frame, vertex)`` must count once in
       ``n_pen``, so the entries are reduced to one per vertex, keeping the
       **deepest** penetration — the same "deepest wins" rule the producer uses
       for dedup survivors and for colliding morph paths. The frame's maximum
       depth is unchanged by this, because the deepest entry always survives.
    2. **Weight** the collapsed frame with ``vertex_weights`` — the same
       divide-by-frame-maximum, ``** depth_weight_alpha`` weights as
       :func:`touch_frame_weights`. A frame in which *nothing* pressed in still
       raises there (``d_max == 0``).
    3. **Drop non-penetrating vertices** (``p <= 0``: grazing, on or above the
       skin). They add to neither the numerator nor the count. At
       ``depth_weight_alpha > 0`` their weight is already ``0``; at ``0`` it is
       ``1`` (``0.0 ** 0.0``), so the drop is what keeps them out at every alpha
       rather than an optimisation.

    Returns
    -------
    ``PenetratingContacts`` — sorted, duplicate-free ``int64`` vertex ids with
    ``p > 0`` and their weights in ``(0, 1]``. Empty arrays for an empty frame.

    Raises
    ------
    ValueError
        Depth and vertex arrays misaligned, a non-finite depth, or every contact
        of the frame grazing — named with the touch and frame, as in
        :func:`touch_frame_weights`.
    """
    verts = np.asarray(touch.frame_vertex_indices[frame_idx])
    signed_depths = np.asarray(touch.frame_depths[frame_idx])
    if len(signed_depths) != len(verts):
        raise ValueError(
            f"touch_frame_penetrating_contacts: touch {touch_label(touch)} frame "
            f"{frame_idx} has {len(verts)} contact points but {len(signed_depths)} "
            f"depths. Both are read off the same sidecar rows in the same loop, so "
            f"a mismatch means the two channels have desynchronised upstream."
        )
    if len(verts) == 0:
        return PenetratingContacts(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        )
    if verts.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"touch_frame_penetrating_contacts: touch {touch_label(touch)} frame "
            f"{frame_idx} vertex ids have dtype {verts.dtype}, expected integers."
        )

    penetration = penetration_from_signed_mm(signed_depths)
    unique_verts, inverse = np.unique(verts.astype(np.int64), return_inverse=True)
    deepest = np.full(unique_verts.shape[0], -np.inf, dtype=np.float64)
    # NaN propagates through ``maximum`` and is rejected by ``vertex_weights``.
    np.maximum.at(deepest, inverse, penetration)

    try:
        weights = vertex_weights(deepest, depth_weight_alpha)
    except ValueError as exc:
        raise ValueError(
            f"touch_frame_penetrating_contacts: touch {touch_label(touch)} frame "
            f"{frame_idx} (vertices {verts.tolist()}): {exc}"
        ) from exc

    pressed_in = deepest > 0.0
    return PenetratingContacts(unique_verts[pressed_in], weights[pressed_in])
