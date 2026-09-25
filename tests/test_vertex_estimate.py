"""The shared estimator: where a value exists, and where it does not.

``vertex_estimate`` is the third and last of the shared steps between the saved
maps and the on-screen heatmap (after ``touch_frame_penetrating_contacts`` and
``vertex_accumulator``).  The estimator is
``sum(w * value) / n_pen`` with ``n_pen`` the integer count of frames in which
the vertex was pressed in.

These tests pin the policy itself.  The end-to-end agreement between the two
callers, and the hand-computed per-touch examples, are pinned in
``tests/test_rf_depth_weighting_parity.py``.
"""

import numpy as np
import pytest

from analysis.receptive_field_mapping.data.vertex_estimate import (
    NoEstimateCounts,
    count_no_estimate,
    has_estimate,
    weighted_sum_over_penetrating_frames_or_nan,
)


class TestWeightedSumOverPenetratingFramesOrNan:
    def test_the_quotient_is_the_plain_division_by_the_frame_count(self):
        """Where ``n_pen > 0`` the value is exactly ``value_sum / n_pen``."""
        values = np.array([85.0, 7.0, 3.0])
        counts = np.array([4, 3, 1], dtype=np.int64)
        got = weighted_sum_over_penetrating_frames_or_nan(values, counts)
        np.testing.assert_array_equal(got, values / counts.astype(np.float64))

    def test_the_hand_computed_example(self):
        """Weights 1, 1, 0.25, 0.25 at IFF 40, 40, 10, 10 -> 85 / 4 = 21.25."""
        value_sum = 1.0 * 40 + 1.0 * 40 + 0.25 * 10 + 0.25 * 10
        got = weighted_sum_over_penetrating_frames_or_nan(
            np.array([value_sum]), np.array([4], dtype=np.int64)
        )
        assert got[0] == 21.25

    def test_zero_frames_is_nan_not_zero(self):
        got = weighted_sum_over_penetrating_frames_or_nan(
            np.array([0.0, 5.0]), np.array([0, 2], dtype=np.int64)
        )
        assert np.isnan(got[0])
        assert got[1] == 2.5

    def test_a_nan_numerator_is_nan(self):
        got = weighted_sum_over_penetrating_frames_or_nan(
            np.array([np.nan, 5.0]), np.array([2, 2], dtype=np.int64)
        )
        assert np.isnan(got[0])
        assert got[1] == 2.5

    def test_a_float_divisor_is_refused(self):
        """A float divisor is almost certainly the old estimator's weight sum."""
        with pytest.raises(TypeError, match="integer count"):
            weighted_sum_over_penetrating_frames_or_nan(
                np.array([1.0]), np.array([2.5])
            )

    def test_a_negative_count_raises(self):
        with pytest.raises(ValueError, match="negative"):
            weighted_sum_over_penetrating_frames_or_nan(
                np.array([1.0]), np.array([-1], dtype=np.int64)
            )

    def test_a_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same"):
            weighted_sum_over_penetrating_frames_or_nan(
                np.zeros(3), np.zeros(4, dtype=np.int64)
            )

    def test_a_two_dimensional_input_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            weighted_sum_over_penetrating_frames_or_nan(
                np.zeros((2, 2)), np.zeros((2, 2), dtype=np.int64)
            )


class TestHasEstimate:
    def test_it_is_the_complement_of_the_nan_mask(self):
        values = np.array([1.0, np.nan, 0.0, 3.0])
        counts = np.array([1, 1, 0, 2], dtype=np.int64)
        expected = ~np.isnan(
            weighted_sum_over_penetrating_frames_or_nan(values, counts)
        )
        np.testing.assert_array_equal(has_estimate(values, counts), expected)
        np.testing.assert_array_equal(expected, [True, False, False, True])


class TestCountNoEstimate:
    def test_the_two_causes_are_counted_apart(self):
        values = np.array([0.0, 0.0, np.nan, np.nan, 4.0])
        counts = np.array([0, 0, 1, 3, 2], dtype=np.int64)
        got = count_no_estimate(values, counts)
        assert got == NoEstimateCounts(no_penetrating_frame=2, nan_value=2)
        assert got.total == 4

    def test_a_never_pressed_entry_is_counted_once_not_twice(self):
        """``n_pen == 0`` with a NaN numerator is one exclusion, not two."""
        got = count_no_estimate(np.array([np.nan]), np.array([0], dtype=np.int64))
        assert got == NoEstimateCounts(no_penetrating_frame=1, nan_value=0)

    def test_an_empty_selection_counts_nothing(self):
        got = count_no_estimate(np.empty(0), np.empty(0, dtype=np.int64))
        assert got == NoEstimateCounts(no_penetrating_frame=0, nan_value=0)
