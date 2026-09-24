"""Accumulator sums -> the estimate, and the single definition of "no estimate".

``vertex_accumulator`` produces ``value_sum`` and ``point_count``; this module is
the one place that turns that pair into the per-vertex single-touch value, and
the one place that decides where **no value exists**.  It completes the trio that
keeps the saved maps and the on-screen heatmap the same numbers:

* :mod:`analysis.receptive_field_mapping.data.touch_frame_weights` — one frame
  -> penetrating contacts and their weights,
* :mod:`analysis.receptive_field_mapping.data.vertex_accumulator` — one
  reduction,
* this module — one estimator, and one answer to "which vertices have no
  estimate at all".

The estimator
-------------
For one touch and one vertex ``v``::

    value[v] = sum_{frames f with p_f(v) > 0} w_f(v) * x_f  /  n_pen[v]
    n_pen[v] = #{frames f : p_f(v) > 0}

``p_f(v)`` is the vertex's penetration on frame ``f`` (``-signed_depth_mm``),
``w_f(v) = (p_f(v) / max_u p_f(u)) ** depth_weight_alpha`` its depth weight and
``x_f`` the frame's neuron value (IFF or spike).  Duplicate entries of a vertex
on one frame are first collapsed to the deepest, so each ``(frame, vertex)``
contributes one term and one count.  Frames on which the vertex was listed but
not pressed in (``p <= 0``, grazing) contribute to **neither** sum.  This is the
estimator named ``SINGLE_TOUCH_RF_ESTIMATOR`` =
``"weighted_sum_over_penetrating_frames"`` in
:mod:`analysis.pipeline.shared_constants`.

The divisor is a **frame count**, not the weight sum, so the value is the
frame-averaged *depth-attenuated* rate: a vertex pressed in on four frames at
weights ``1, 1, 0.25, 0.25`` while the IFF was ``40, 40, 10, 10`` Hz gets
``(40 + 40 + 2.5 + 2.5) / 4 = 21.25``, whereas the weight-sum estimator this
replaced gave ``85 / 2.5 = 34`` Hz.  A vertex that was only ever shallowly
pressed is therefore pulled towards zero rather than reported at the full rate
of the frames that touched it.  At ``depth_weight_alpha = 0`` every penetrating
weight is ``1`` and the value is exactly the plain mean of ``x`` over the frames
in which the vertex was pressed in.

What "no estimate" means
------------------------
``NaN`` in the returned array means **no estimate**.  It never means "zero
response", and it must never be read as one.  Two distinct facts land on it:

``n_pen == 0``
    Either the vertex was never contacted, or it was contacted and every frame
    that listed it was **grazing** — it sat on or above the skin surface while
    the press landed elsewhere.  It was never part of the contact in the sense
    this estimator uses ("depth > 0"), so there is nothing to divide by.  This
    holds at **every** ``depth_weight_alpha``, including ``0``.

    The two sub-cases are distinguished by the *caller*, which knows the
    contacted set: ``n_pen == 0`` alone cannot separate "never touched" from
    "touched, never pressed in".  See :func:`count_no_estimate`.

``value_sum`` is NaN
    Every frame contributing to that vertex carried a NaN neuron value — e.g.
    the unit was not held during the touch window.  There is a press but no
    neural measurement.

Contract
--------
This module knows about **per-vertex sums and counts** and nothing else.  It
must never learn about penetration depth, ``alpha``, millimetres, ``TouchEvent``,
Qt or files.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "NoEstimateCounts",
    "weighted_sum_over_penetrating_frames_or_nan",
    "has_estimate",
    "count_no_estimate",
]


@dataclass(frozen=True)
class NoEstimateCounts:
    """How many entries have no estimate, split by cause.

    The two causes are kept apart because they are different statements about
    the data: ``no_penetrating_frame`` says the vertex was listed in the contact
    but never pressed in, ``nan_value`` says there was no neural measurement
    while it was.  Both are excluded from the emitted map; collapsing them into
    one number would make "the electrode dropped out" indistinguishable from
    "the finger only grazed".
    """

    no_penetrating_frame: int
    nan_value: int

    @property
    def total(self) -> int:
        """Entries excluded from the map for either reason."""
        return self.no_penetrating_frame + self.nan_value


def _as_pair(value_sum, n_penetrating):
    """Validate and return ``(value_sum float64, n_penetrating float64)``."""
    values = np.asarray(value_sum, dtype=np.float64)
    counts_raw = np.asarray(n_penetrating)
    if values.ndim != 1 or counts_raw.ndim != 1:
        raise ValueError(
            f"vertex_estimate: value_sum and n_penetrating must be 1-D, one entry "
            f"per vertex; got shapes {values.shape} and {counts_raw.shape}."
        )
    if values.shape != counts_raw.shape:
        raise ValueError(
            f"vertex_estimate: value_sum and n_penetrating must cover the same "
            f"vertices in the same order; got {values.shape} and "
            f"{counts_raw.shape}. A mismatch means the numerator and the "
            f"denominator have been sliced differently, which would divide one "
            f"vertex's total by another vertex's count."
        )
    if counts_raw.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"vertex_estimate: n_penetrating must be an integer count of frames, "
            f"got dtype {counts_raw.dtype}. A float here usually means a weight "
            f"sum was passed where the frame count belongs."
        )
    if counts_raw.size and int(counts_raw.min()) < 0:
        raise ValueError(
            f"vertex_estimate: n_penetrating holds a negative count "
            f"({int(counts_raw.min())}); a frame count cannot be negative."
        )
    return values, counts_raw.astype(np.float64)


def weighted_sum_over_penetrating_frames_or_nan(value_sum, n_penetrating) -> np.ndarray:
    """Return ``value_sum / n_penetrating``, or ``NaN`` where there is no estimate.

    Parameters
    ----------
    value_sum:
        Per-vertex ``sum(w * x)`` over the frames in which the vertex was pressed
        in, one term per ``(frame, vertex)``.
    n_penetrating:
        Per-vertex **integer** count of those frames (``n_pen``).  A float array
        is refused: the divisor of this estimator is a count, and a float here is
        almost certainly the weight sum of the estimator it replaced.

    ``NaN`` in the result means *no estimate* — see the module docstring.  It is
    never a measured zero.

    Notes
    -----
    Where ``n_penetrating > 0`` the returned value is exactly
    ``value_sum / n_penetrating`` — the same IEEE division on the same operands.
    The guard only substitutes the divisor where the quotient would be ``0/0``.
    """
    values, counts = _as_pair(value_sum, n_penetrating)
    pressed = counts > 0.0
    return np.where(pressed, values / np.where(pressed, counts, 1.0), np.nan)


def has_estimate(value_sum, n_penetrating) -> np.ndarray:
    """Boolean mask: ``True`` where an estimate exists for that entry.

    This is *the* predicate.  The pipeline uses it to decide which vertices
    reach the saved ``.npz``; the playback viewer's ``NaN`` mask is its
    complement, so the vertices painted grey on screen and the vertices absent
    from the file are the same set by construction rather than by agreement.
    """
    return ~np.isnan(weighted_sum_over_penetrating_frames_or_nan(value_sum, n_penetrating))


def count_no_estimate(value_sum, n_penetrating) -> NoEstimateCounts:
    """Count entries with no estimate, split by cause.

    Parameters
    ----------
    value_sum, n_penetrating:
        The accumulator totals **already restricted to the contacted entries**
        (every vertex listed on at least one frame, grazing or not).
        Restriction is the caller's job because only the caller holds the
        contacted set: an untouched vertex and a grazing-only vertex both leave
        ``n_penetrating == 0``, and counting the first as an exclusion would
        report the whole un-pressed mesh as missing data.
    """
    values, counts = _as_pair(value_sum, n_penetrating)
    never_pressed = counts <= 0.0
    no_estimate = np.isnan(weighted_sum_over_penetrating_frames_or_nan(value_sum, n_penetrating))
    return NoEstimateCounts(
        no_penetrating_frame=int(np.count_nonzero(never_pressed)),
        nan_value=int(np.count_nonzero(no_estimate & ~never_pressed)),
    )
