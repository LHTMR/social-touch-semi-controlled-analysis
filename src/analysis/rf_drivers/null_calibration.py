"""Measured behaviour of the two nulls on synthetic sessions, and what it allows one to say.

The rows of ``CALIBRATION_ROWS`` are GENERATED from the calibration runs (200
synthetic sessions per condition, 99 surrogates, fingertip stroke / tap / all
cells, rank p <= 0.05); do not edit a number by hand. Each row counts the
sessions in which the descriptor of the neural map was flagged. For a neuron
*without* spatial tuning that count is a false-positive count if the null is
read as a test of spatial tuning; for a tuned neuron it is power.

**The level to compare a flagged share with is not 0.05.** With ``n``
surrogates the two-sided rank p takes the values ``2 k / (n + 1)``; the rule
p <= 0.05 fires when the observed value is among the ``m = floor(0.025 (n + 1))``
lowest or the ``m`` highest of the ``n + 1`` values, which under a true null
happens with probability ``2 m / (n + 1)``: 0.04 with 99 surrogates, 0.05 with
999 (:func:`attainable_level`).

``depth_following_validation`` turns the rows of the conditions in which the
firing follows the depth of the press into one status per (null, gesture
subset), written beside every result of the stage. A null is
``not_validated_under_depth_following`` for a subset when, in at least one such
condition and for the peak or the area at half contrast, the flagged share
minus two Monte-Carlo standard errors exceeds the attainable level of that
calibration row (0.04 with its 99 surrogates). Otherwise the status is
``no_excess_measured_under_depth_following``: with 200 sessions the standard
error is 0.015 to 0.027, so this excludes a large excess, not a small one, and
only for the simulated conditions.
"""

from __future__ import annotations

import math
from enum import Enum

import pandas as pd

#: (condition, has spatial tuning, null, subset, descriptor, sessions with a rank p, sessions with p <= 0.05,
#: surrogates). The quantity is the neural value of the descriptor.
CALIBRATION_ROWS: tuple[tuple, ...] = (
    ('contact_locked', False, 'trace_exchange', 'all', 'area_0.5', 200, 7, 99),
    ('contact_locked', False, 'trace_exchange', 'all', 'peak_hz', 200, 13, 99),
    ('contact_locked', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 8, 99),
    ('contact_locked', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 15, 99),
    ('contact_locked', False, 'trace_exchange', 'tap', 'area_0.5', 200, 12, 99),
    ('contact_locked', False, 'trace_exchange', 'tap', 'peak_hz', 200, 10, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 14, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 7, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 10, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 12, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 0, 99),
    ('contact_locked', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 7, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'all', 'area_0.5', 200, 11, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'all', 'peak_hz', 200, 18, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 13, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 11, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'tap', 'area_0.5', 200, 6, 99),
    ('depth_following_same_depth', False, 'trace_exchange', 'tap', 'peak_hz', 200, 10, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 21, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 8, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 15, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 6, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 2, 99),
    ('depth_following_same_depth', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 165, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'all', 'area_0.5', 200, 12, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'all', 'peak_hz', 200, 26, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 11, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 24, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'tap', 'area_0.5', 200, 4, 99),
    ('depth_following_varying_depth', False, 'trace_exchange', 'tap', 'peak_hz', 200, 17, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 17, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 8, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 13, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 12, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 3, 99),
    ('depth_following_varying_depth', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 174, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'all', 'area_0.5', 200, 13, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'all', 'peak_hz', 200, 11, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 9, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 9, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'tap', 'area_0.5', 200, 10, 99),
    ('fixed_radius_varying_depth', False, 'trace_exchange', 'tap', 'peak_hz', 200, 13, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 17, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 8, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 17, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 11, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 0, 99),
    ('fixed_radius_varying_depth', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 6, 99),
    ('homogeneous', False, 'trace_exchange', 'all', 'area_0.5', 200, 11, 99),
    ('homogeneous', False, 'trace_exchange', 'all', 'peak_hz', 200, 20, 99),
    ('homogeneous', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 10, 99),
    ('homogeneous', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 17, 99),
    ('homogeneous', False, 'trace_exchange', 'tap', 'area_0.5', 200, 8, 99),
    ('homogeneous', False, 'trace_exchange', 'tap', 'peak_hz', 200, 9, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 11, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 14, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 9, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 12, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 0, 99),
    ('homogeneous', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 1, 99),
    ('onset_burst', False, 'trace_exchange', 'all', 'area_0.5', 200, 14, 99),
    ('onset_burst', False, 'trace_exchange', 'all', 'peak_hz', 200, 14, 99),
    ('onset_burst', False, 'trace_exchange', 'stroke', 'area_0.5', 200, 21, 99),
    ('onset_burst', False, 'trace_exchange', 'stroke', 'peak_hz', 200, 11, 99),
    ('onset_burst', False, 'trace_exchange', 'tap', 'area_0.5', 200, 12, 99),
    ('onset_burst', False, 'trace_exchange', 'tap', 'peak_hz', 200, 13, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'all', 'area_0.5', 200, 8, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'all', 'peak_hz', 200, 15, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 15, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 14, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 0, 99),
    ('onset_burst', False, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 9, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'all', 'area_0.5', 200, 12, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'all', 'peak_hz', 200, 200, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'stroke', 'area_0.5', 200, 12, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'stroke', 'peak_hz', 200, 200, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'tap', 'area_0.5', 199, 13, 99),
    ('tuned_1.5mm', True, 'trace_exchange', 'tap', 'peak_hz', 200, 49, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'all', 'area_0.5', 200, 0, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'all', 'peak_hz', 200, 174, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 1, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 159, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'tap', 'area_0.5', 199, 0, 99),
    ('tuned_1.5mm', True, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 31, 99),
    ('tuned_3mm', True, 'trace_exchange', 'all', 'area_0.5', 200, 88, 99),
    ('tuned_3mm', True, 'trace_exchange', 'all', 'peak_hz', 200, 200, 99),
    ('tuned_3mm', True, 'trace_exchange', 'stroke', 'area_0.5', 200, 106, 99),
    ('tuned_3mm', True, 'trace_exchange', 'stroke', 'peak_hz', 200, 200, 99),
    ('tuned_3mm', True, 'trace_exchange', 'tap', 'area_0.5', 200, 9, 99),
    ('tuned_3mm', True, 'trace_exchange', 'tap', 'peak_hz', 200, 155, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'all', 'area_0.5', 200, 8, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'all', 'peak_hz', 200, 200, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'stroke', 'area_0.5', 200, 10, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'stroke', 'peak_hz', 200, 200, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'tap', 'area_0.5', 200, 0, 99),
    ('tuned_3mm', True, 'within_touch_stationarity', 'tap', 'peak_hz', 200, 4, 99),
)

CONDITION_WORDS: dict[str, str] = {
    'homogeneous': 'homogeneous Poisson firing, fixed-radius footprint',
    'contact_locked': 'rate proportional to depth (strokes: on/off with contact), fixed-radius footprint, touches of a trial equally deep',
    'onset_burst': 'contact-locked with a burst at contact onset that adapts, fixed-radius footprint',
    'tuned_1.5mm': 'spatial field of SD 1.5 mm, 60 Hz',
    'tuned_3mm': 'spatial field of SD 3 mm, 150 Hz',
    'depth_following_same_depth': 'rate proportional to depth, footprint growing with depth, touches of a trial equally deep',
    'depth_following_varying_depth': 'rate proportional to depth, footprint growing with depth, depth differing between touches (SD of ln depth 0.3)',
    'fixed_radius_varying_depth': 'rate proportional to depth, fixed-radius footprint, depth differing between touches (SD of ln depth 0.3)',
}

#: Untuned conditions in which the rate follows the depth of the press.
DEPTH_FOLLOWING_CONDITIONS: tuple[str, ...] = (
    "contact_locked", "depth_following_same_depth", "depth_following_varying_depth", "fixed_radius_varying_depth")
#: The decision rule of the nulls: flagged when the two-sided rank p is at most this.
RANK_P_CRITERION = 0.05


def attainable_level(n_surrogates: int, criterion: float = RANK_P_CRITERION) -> float:
    """Probability, under a true null, that the rank p of ``n_surrogates`` surrogates is at most ``criterion``.

    The observed value is flagged when it is among the ``m`` lowest or the ``m``
    highest of the ``n_surrogates + 1`` values, ``m = floor(criterion (n + 1) / 2)``;
    its rank being uniform under the null, that has probability ``2 m / (n + 1)``.
    """
    if n_surrogates < 1 or not 0.0 < criterion < 1.0:
        raise ValueError(f"Need n_surrogates >= 1 and 0 < criterion < 1, got {n_surrogates}, {criterion}.")
    each_tail = math.floor(criterion * (n_surrogates + 1) / 2.0 + 1e-9)
    return 2.0 * each_tail / (n_surrogates + 1)


class DepthFollowingValidation(str, Enum):
    """Whether a null keeps its level on untuned neurons whose firing follows the depth of the press."""

    NO_EXCESS = "no_excess_measured_under_depth_following"
    NOT_VALIDATED = "not_validated_under_depth_following"
    NOT_CALIBRATED = "not_calibrated_for_this_null_or_subset"


def calibration_table() -> pd.DataFrame:
    """One row per calibration cell with its flagged share and Monte-Carlo standard error."""
    table = pd.DataFrame(CALIBRATION_ROWS, columns=[
        "condition", "has_spatial_tuning", "null", "subset", "descriptor", "sessions_with_p", "n_p_le_05",
        "n_surrogates"])
    if table.duplicated(["condition", "null", "subset", "descriptor"]).any():
        raise AssertionError("The calibration rows repeat a cell.")
    table.insert(1, "condition_in_words", table["condition"].map(CONDITION_WORDS))
    if table["condition_in_words"].isna().any():
        raise AssertionError("A calibration condition has no description.")
    table["quantity"] = "neural_value"
    table["share_p_le_05"] = table["n_p_le_05"] / table["sessions_with_p"]
    table["monte_carlo_se"] = (table["share_p_le_05"] * (1.0 - table["share_p_le_05"])
                               / table["sessions_with_p"]).map(math.sqrt)
    table["attainable_level"] = table["n_surrogates"].map(attainable_level)
    table["reading"] = table["has_spatial_tuning"].map({True: "power", False: "false_positive_rate_as_a_test_of_spatial_tuning"})
    return table


def depth_following_validation(null: str, subset: str) -> DepthFollowingValidation:
    """Status of ``null`` (``within_touch_stationarity`` or ``trace_exchange``) for a gesture subset."""
    table = calibration_table()
    mine = table[(table["null"] == null) & (table["subset"] == subset)
                 & table["condition"].isin(DEPTH_FOLLOWING_CONDITIONS)]
    if mine.empty:
        return DepthFollowingValidation.NOT_CALIBRATED
    if set(mine["condition"]) != set(DEPTH_FOLLOWING_CONDITIONS):
        raise AssertionError(f"The calibration of {null!r} / {subset!r} lacks a depth-following condition.")
    exceeds = mine["share_p_le_05"] - 2.0 * mine["monte_carlo_se"] > mine["attainable_level"]
    return DepthFollowingValidation.NOT_VALIDATED if exceeds.any() else DepthFollowingValidation.NO_EXCESS
