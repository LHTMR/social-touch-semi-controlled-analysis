"""Bin totals and label order of the instructed-labels figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.touch_response_curves.figures.touch_labels_vs_measured import (
    NO_LABEL,
    bin_edges,
    categories_of,
    check_ramp,
    dot_positions,
    lightness,
    medians_rise,
    p10_p90_overlap,
    read_config,
    stack_counts,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "legacy" / "touch_labels_vs_measured_contact_speed.yaml"


def test_edges_are_every_second_box_and_the_maximum_is_inside() -> None:
    edges = bin_edges(anchor=0.5, half_width=25.0, max_value=100.5)
    # Centres 0.5, 50.5, 100.5: boxes -24.5..25.5, 25.5..75.5, 75.5..125.5.
    assert edges.tolist() == [-24.5, 25.5, 75.5, 125.5]


def test_maximum_exactly_on_an_edge_gets_its_own_bin() -> None:
    edges = bin_edges(anchor=0.0, half_width=1.0, max_value=3.0)
    assert edges.tolist() == [-1.0, 1.0, 3.0, 5.0]
    counts = stack_counts(np.array([3.0]), np.array(["a"], dtype=object), edges, ["a"])
    assert counts["a"].tolist() == [0, 0, 1]


def test_stack_counts_each_touch_once_at_a_shared_edge() -> None:
    edges = np.array([0.0, 1.0, 2.0])
    values = np.array([0.0, 1.0, 1.0, 1.5])
    labels = np.array(["low", "low", "high", "high"], dtype=object)
    counts = stack_counts(values, labels, edges, ["low", "high", NO_LABEL])
    assert counts.to_numpy().sum() == 4
    assert counts["low"].tolist() == [1, 1]
    assert counts["high"].tolist() == [0, 2]
    assert counts[NO_LABEL].tolist() == [0, 0]


def test_stack_counts_raises_on_a_value_outside_the_bins() -> None:
    with pytest.raises(ValueError, match="outside the bins"):
        stack_counts(np.array([2.0]), np.array(["a"], dtype=object), np.array([0.0, 1.0, 2.0]), ["a"])


def test_stack_counts_raises_on_an_unknown_label() -> None:
    with pytest.raises(ValueError, match="outside the category list"):
        stack_counts(np.array([0.5]), np.array(["b"], dtype=object), np.array([0.0, 1.0]), ["a"])


def test_config_keeps_natural_label_order_with_no_label_last() -> None:
    config = read_config(CONFIG)
    by_key = {dimension["key"]: dimension for dimension in config["dimensions"]}
    assert categories_of(by_key["velocity"]) == ["1.0", "3.0", "9.0", "18.0", "24.0", NO_LABEL]
    assert categories_of(by_key["depth"]) == ["light", "moderate", "strong", NO_LABEL]
    assert categories_of(by_key["area"]) == ["one finger tip", "two finger pads", "whole hand", NO_LABEL]
    nominals = [label["nominal"] for label in by_key["velocity"]["labels"]]
    assert nominals == [10.0, 30.0, 90.0, 180.0, 240.0]


def test_ramps_darken_from_lowest_to_highest_label() -> None:
    config = read_config(CONFIG)
    step = config["colours"]["min_lightness_step"]
    for dimension in config["dimensions"]:
        values = [lightness(label["colour"]) for label in dimension["labels"]]
        assert (np.diff(values) <= -step).all(), dimension["key"]


def test_a_ramp_out_of_order_raises() -> None:
    dimension = {"key": "x", "labels": [{"colour": "#000000"}, {"colour": "#ffffff"}]}
    with pytest.raises(ValueError, match="does not fall"):
        check_ramp(dimension, 12.0)


def test_medians_rise_is_strict() -> None:
    assert medians_rise([1.0, 2.0, 3.0]) == "yes"
    assert medians_rise([1.0, 1.0, 3.0]) == "no"
    assert medians_rise([2.0, 1.0]) == "no"
    assert medians_rise([1.0]) == "one label only"


def test_overlap_share() -> None:
    assert p10_p90_overlap((0.0, 2.0), (1.0, 3.0)) == pytest.approx(1 / 3)
    assert p10_p90_overlap((0.0, 1.0), (2.0, 3.0)) == 0.0
    assert p10_p90_overlap((0.0, 1.0), (0.0, 1.0)) == 1.0
    assert np.isnan(p10_p90_overlap((1.0, 1.0), (1.0, 1.0)))


def test_dot_positions_keep_label_order_and_hand_sides() -> None:
    offsets = {"finger": 0.24, "hand": -0.24}
    x = dot_positions(np.array(["low", "high", "high"], dtype=object), np.array(["hand", "finger", "hand"], dtype=object),
                      ["low", "high"], offsets, 0.11, np.random.default_rng(1))
    assert -0.35 <= x[0] <= -0.13
    assert 1.13 <= x[1] <= 1.35
    assert 0.65 <= x[2] <= 0.87


def test_dot_positions_raise_rather_than_drop_a_touch() -> None:
    with pytest.raises(ValueError, match="do not list"):
        dot_positions(np.array([NO_LABEL], dtype=object), np.array(["finger"], dtype=object), ["low"], {"finger": 0.0}, 0.1,
                      np.random.default_rng(1))
