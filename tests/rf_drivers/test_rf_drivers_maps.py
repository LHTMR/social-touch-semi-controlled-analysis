"""Descriptive maps and the peak-region descriptors against cases with a known answer."""
import dataclasses

import numpy as np
import pytest

from analysis.pipeline.shared_constants import SINGLE_TOUCH_RF_ESTIMATOR
from analysis.rf_drivers.curvature import Surface, boundary_distance_mm
from analysis.rf_drivers.descriptors import (
    CensorKind, Descriptor, DescriptorSettings, Reason, component_holding, count_parts, describe_map,
    describe_peak_region,
)
from analysis.rf_drivers.io.touch_maps import SingleTouchMaps
from analysis.rf_drivers.maps import (
    CENTROID_SEPARATION, DifferenceKind, MapSettings, MapStatus, MeshGeometry, contact_exposure_values,
    describe_descriptive_map, descriptive_map, difference_kind, pair_rows, smooth_on_support, stroke_axis,
)
from analysis.rf_drivers.synthetic_surfaces import make_patch

SETTINGS = DescriptorSettings(
    level_fractions=(0.25, 0.5, 0.75), floor_fraction=0.5, peak_quantile=1.0, peak_edge_margin_mm=0.0, background_rule="fixed", background_value_hz=0.0,
    background_quantile=None, censor_edge_share=0.10, scan_edge_contact_mm=0.0, scan_edge_band_mm=5.0,
    scan_truncated_area_fraction=0.20, max_floor_area_fraction=1.0, orientation_min_elongation=1.1,
    hotspot_persistence_fraction=0.2, hotspot_min_basin_area_mm2=20.0,
)
#: Smoothing so narrow that a map is left as it is (neighbours are more than 20 SDs away).
NO_SMOOTHING = MapSettings(support_min_touches=2, support_min_touch_fraction=0.0, smoothing_sigma_mm=0.02, smoothing_truncate=3.0,
                           max_clean_to_raw_mm=1.5)


# ------------------------------------------------------------------------------ helpers
def plane_geometry(half_width=30.0, pitch=1.3, seed=0, *, far=()):
    """A flat patch whose raw scan is the cleaned mesh itself; ``far`` vertices sit 2 mm off the scan."""
    patch = make_patch("plane", np.random.default_rng(seed), half_width=half_width, pitch=pitch)
    surface = Surface(patch.points, patch.faces)
    n = len(patch.points)
    distance = np.zeros(n)
    distance[list(far)] = 2.0
    return MeshGeometry(
        session_id="2030-03-01_ST96-01", points_mm=patch.points, chart_mm=patch.chart_ab,
        vertex_area_mm2=surface.vertex_area, edges=surface.edges,
        scan_edge_distance_mm=boundary_distance_mm(surface, patch.points), clean_to_raw=np.arange(n),
        clean_to_raw_distance_mm=distance, n_raw_vertices=n)


def touch_maps(n_vertices, touches):
    """``touches``: per touch a list of ``(vertex, value, n_pressed_in_frames, weight_sum)``."""
    sizes = [len(t) for t in touches]
    flat = [entry for touch in touches for entry in touch]
    column = (lambda k, dtype: np.array([entry[k] for entry in flat], dtype=dtype))
    return SingleTouchMaps(
        session_id="2030-03-01_ST96-01", iff_metric="mean", neuron_mode="iff", rf_estimator=SINGLE_TOUCH_RF_ESTIMATOR,
        depth_weight_alpha=1.0, n_vertices=n_vertices,
        touch_keys=np.array([[1, 1, k + 1] for k in range(len(touches))], dtype=np.int64),
        indptr=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64), vertex_ids=column(0, np.int64),
        values=column(1, np.float64), n_penetrating_frames=column(2, np.int64), weight_sum=column(3, np.float64),
        n_eff=column(3, np.float64), no_estimate_vertex_touches=0)


def gaussian(chart, sd, centre, height=50.0):
    return height * np.exp(-0.5 * np.sum((chart - np.asarray(centre)) ** 2, axis=1) / sd ** 2)


def describe_both(geometry, values, settings=SETTINGS, observed=None):
    observed = np.ones(geometry.n_vertices, dtype=bool) if observed is None else observed
    arguments = (values, observed, geometry.vertex_area_mm2, geometry.chart_mm, geometry.edges,
                 geometry.scan_edge_distance_mm, None, settings)
    return describe_map(*arguments), describe_peak_region(*arguments)


# ------------------------------------------------------------------------------ maps
def test_mean_exposure_and_support_known_answers():
    geometry = plane_geometry()
    a, b, c = 10, 11, 12
    maps = touch_maps(geometry.n_vertices, [
        [(a, 2.0, 10, 5.0), (b, 9.0, 4, 4.0)],
        [(a, 4.0, 10, 2.5), (c, 1.0, 2, 1.0)],
        [(a, 6.0, 20, 20.0), (c, 3.0, 2, 0.5)],
        [],
    ])
    result = descriptive_map(maps, maps.values, np.arange(4), geometry, NO_SMOOTHING)
    assert result.status is MapStatus.OK
    assert (result.n_touches, result.n_touches_with_footprint) == (4, 3)
    assert result.exposure[[a, b, c]].tolist() == [3, 1, 2]
    assert int(result.exposure.sum()) == 6
    assert np.flatnonzero(result.support).tolist() == [a, c]            # b has one touch, the floor is two
    np.testing.assert_allclose(result.raw[[a, b, c]], [4.0, 9.0, 2.0])
    assert np.isnan(result.raw[np.setdiff1d(np.arange(geometry.n_vertices), [a, b, c])]).all()
    np.testing.assert_allclose(result.smoothed[[a, c]], [4.0, 2.0], rtol=1e-12)
    assert np.isnan(result.smoothed[~result.support]).all()

    # The contact-exposure value is the mean depth weight over the pressed-in frames.
    contact = contact_exposure_values(maps)
    np.testing.assert_allclose(contact, [0.5, 1.0, 0.25, 0.5, 1.0, 0.25])
    contact_map = descriptive_map(maps, contact, np.arange(4), geometry, NO_SMOOTHING)
    np.testing.assert_allclose(contact_map.raw[[a, c]], [(0.5 + 0.25 + 1.0) / 3, (0.5 + 0.25) / 2])
    assert np.array_equal(contact_map.support, result.support)

    # A touch drawn twice counts twice, in the mean and in the exposure.
    twice = descriptive_map(maps, maps.values, np.array([0, 0, 1]), geometry, NO_SMOOTHING)
    assert twice.exposure[a] == 3 and twice.raw[a] == pytest.approx((2.0 + 2.0 + 4.0) / 3)
    assert (twice.n_touches, twice.n_touches_with_footprint) == (3, 3)


def test_vertices_far_from_the_scan_and_an_unreached_floor():
    a, c = 10, 12
    geometry = plane_geometry(far=(a,))
    maps = touch_maps(geometry.n_vertices, [[(a, 2.0, 5, 5.0), (c, 1.0, 5, 5.0)], [(a, 4.0, 5, 5.0), (c, 3.0, 5, 5.0)]])
    result = descriptive_map(maps, maps.values, np.arange(2), geometry, NO_SMOOTHING)
    assert np.flatnonzero(result.support).tolist() == [c] and result.n_far_vertices_left_out == 1
    assert result.raw[a] == pytest.approx(3.0)                         # the value exists; it is only not used

    empty = descriptive_map(maps, maps.values, np.arange(2), geometry,
                            dataclasses.replace(NO_SMOOTHING, support_min_touches=3))
    assert empty.status is MapStatus.EMPTY_SUPPORT and not empty.support.any() and np.isnan(empty.smoothed).all()
    with pytest.raises(ValueError, match="no support"):
        describe_descriptive_map(empty, geometry, None, SETTINGS)


def test_smoothing_is_normalised_by_exposure_times_area_on_the_support():
    geometry = plane_geometry()
    # Two neighbouring vertices and one far away; the far one must not see the others.
    i, j = geometry.edges[np.argmin(np.abs(geometry.chart_mm[geometry.edges[:, 0]]).sum(axis=1))]
    far = int(np.argmax(np.linalg.norm(geometry.chart_mm - geometry.chart_mm[i], axis=1)))
    maps = touch_maps(geometry.n_vertices, [
        [(i, 10.0, 3, 3.0), (j, 40.0, 3, 3.0), (far, 7.0, 3, 3.0)],
        [(i, 10.0, 3, 3.0), (j, 40.0, 3, 3.0), (far, 7.0, 3, 3.0)],
        [(i, 10.0, 3, 3.0)],
    ])
    settings = MapSettings(support_min_touches=2, support_min_touch_fraction=0.0, smoothing_sigma_mm=2.0, smoothing_truncate=3.0,
                           max_clean_to_raw_mm=1.5)
    result = descriptive_map(maps, maps.values, np.arange(3), geometry, settings)
    kernel = np.exp(-0.5 * (np.linalg.norm(geometry.points_mm[i] - geometry.points_mm[j]) / 2.0) ** 2)
    wi, wj = 3 * geometry.vertex_area_mm2[i], 2 * geometry.vertex_area_mm2[j]
    assert result.smoothed[i] == pytest.approx((wi * 10.0 + kernel * wj * 40.0) / (wi + kernel * wj), rel=1e-12)
    assert result.smoothed[j] == pytest.approx((kernel * wi * 10.0 + wj * 40.0) / (kernel * wi + wj), rel=1e-12)
    assert result.smoothed[far] == pytest.approx(7.0, rel=1e-12)

    # A constant stays that constant, whatever the exposure.
    constant = descriptive_map(maps, np.full(len(maps.values), 3.5), np.arange(3), geometry, settings)
    np.testing.assert_allclose(constant.smoothed[constant.support], 3.5, rtol=1e-12)


def test_smoothing_in_three_dimensions_uses_the_three_dimensional_distance():
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 100.0]])
    values = np.array([0.0, 10.0, 99.0])
    smoothed = smooth_on_support(values, np.ones(3, dtype=bool), np.ones(3), positions, sigma_mm=1.0, truncate=3.0)
    k = np.exp(-0.5)
    np.testing.assert_allclose(smoothed, [10.0 * k / (1 + k), 10.0 / (1 + k), 99.0], rtol=1e-12)
    with pytest.raises(ValueError, match=r"\(3, 2\) or \(3, 3\)"):
        smooth_on_support(values, np.ones(3, dtype=bool), np.ones(3), positions[:, :1], sigma_mm=1.0, truncate=3.0)


def test_descriptive_map_refuses_invalid_input():
    geometry = plane_geometry()
    maps = touch_maps(geometry.n_vertices, [[(1, 2.0, 5, 5.0)], [(1, np.nan, 5, 5.0)]])
    with pytest.raises(ValueError, match="entry_values has shape"):
        descriptive_map(maps, maps.values[:1], np.arange(2), geometry, NO_SMOOTHING)
    with pytest.raises(ValueError, match="non-empty 1-D integer"):
        descriptive_map(maps, maps.values, np.array([], dtype=np.int64), geometry, NO_SMOOTHING)
    with pytest.raises(ValueError, match="outside"):
        descriptive_map(maps, maps.values, np.array([2]), geometry, NO_SMOOTHING)
    with pytest.raises(ValueError, match="non-finite"):
        descriptive_map(maps, maps.values, np.arange(2), geometry, NO_SMOOTHING)
    # The non-finite entry belongs to a touch that is not selected: it is never read.
    assert descriptive_map(maps, maps.values, np.array([0]), geometry,
                           dataclasses.replace(NO_SMOOTHING, support_min_touches=1)).status is MapStatus.OK
    other = touch_maps(geometry.n_vertices + 1, [[(1, 2.0, 5, 5.0)]])
    with pytest.raises(ValueError, match="raw vertices"):
        descriptive_map(other, other.values, np.array([0]), geometry, NO_SMOOTHING)


@pytest.mark.parametrize("changes, message", [
    (dict(support_min_touches=0), "support_min_touches must be >= 1"),
    (dict(support_min_touches=2.5), "must be an integer"),
    (dict(smoothing_sigma_mm=0.0), "smoothing_sigma_mm"),
    (dict(smoothing_truncate=np.inf), "smoothing_truncate"),
    (dict(max_clean_to_raw_mm=-1.0), "max_clean_to_raw_mm"),
])
def test_map_settings_refuse_invalid_values(changes, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(NO_SMOOTHING, **changes)


# ------------------------------------------------------------------------------ peak region
def test_peak_region_keeps_the_part_holding_the_peak_and_reports_the_rest_apart():
    geometry = plane_geometry(half_width=45.0)
    chart = geometry.chart_mm
    main, second = gaussian(chart, 5.0, (-15.0, 0.0)), gaussian(chart, 5.0, (15.0, 0.0), height=40.0)
    alone_all, alone_peak = describe_both(geometry, main)
    # One part: the two functions agree on every descriptor they share.
    for record in alone_all.records:
        assert alone_peak.get(record.name) == record
    assert alone_peak.value("n_satellites") == 0 and alone_peak.value("satellite_area_mm2") == 0.0
    assert alone_all.satellite_mask is None and alone_all.centroid_vertex is None
    assert alone_peak.above_floor_mask[alone_peak.centroid_vertex]

    both_all, both_peak = describe_both(geometry, main + second)
    # The peak's part is the first bump; the second, above the floor (40 > 25), is a satellite.
    for name in ("area_0.5", "area_0.75", "area_eff", "sigma_major", "sigma_minor"):
        assert both_peak.value(name) == pytest.approx(alone_peak.value(name), rel=0.02), name
    assert both_peak.value("centroid_x_mm") == pytest.approx(-15.0, abs=0.3)
    assert both_all.value("centroid_x_mm") > -8.0                    # between the bumps: on neither
    assert both_peak.value("n_satellites") == 1
    expected = 2 * np.pi * 25.0 * np.log(40.0 / 25.0)                # second bump above 25 Hz
    assert both_peak.value("satellite_area_mm2") == pytest.approx(expected, rel=0.06)
    assert both_all.value("area_0.5") == pytest.approx(
        both_peak.value("area_0.5") + both_peak.value("satellite_area_mm2"), rel=1e-12)
    assert both_peak.value("n_hotspots") == 1 and both_all.value("n_hotspots") == 2
    assert not (both_peak.above_floor_mask & both_peak.satellite_mask).any()
    assert both_peak.value("centroid_snap_mm") < 1.3
    # At a quarter of the contrast the two bumps are still apart (30 mm between centres, SD 5).
    assert both_peak.value("area_0.25") < 0.6 * both_all.value("area_0.25")


def test_peak_region_of_a_map_without_contrast_is_undefined_not_empty():
    geometry = plane_geometry()
    flat = np.full(geometry.n_vertices, 3.0)
    settings = dataclasses.replace(SETTINGS, background_value_hz=3.0)
    _, description = describe_both(geometry, flat, settings)
    for name in ("area_0.5", "n_satellites", "satellite_area_mm2", "centroid_snap_mm"):
        record = description.get(name)
        assert record.censor_kind is CensorKind.UNDEFINED and record.reason is Reason.NO_CONTRAST
    assert description.above_floor_mask is None and description.satellite_mask is None
    assert description.centroid_vertex is None
    # A flat map and a map with a field list the same descriptors in the same order, so that a surrogate
    # map without contrast can still be paired with the contact map of its cell.
    _, with_field = describe_both(geometry, gaussian(geometry.chart_mm, 5.0, (0.0, 0.0)))
    assert description.names == with_field.names
    rows = pair_rows(description, with_field)
    assert {row["descriptor"]: row["difference_kind"] for row in rows}["area_0.5"] == "undefined"


def test_components_on_the_mesh_graph():
    edges = np.array([[0, 1], [1, 2], [3, 4]])
    mask = np.array([True, True, False, True, True, True])
    assert component_holding(mask, 0, edges).tolist() == [True, True, False, False, False, False]
    assert component_holding(mask, 4, edges).tolist() == [False, False, False, True, True, False]
    assert component_holding(mask, 5, edges).tolist() == [False] * 5 + [True]
    assert count_parts(mask, edges) == 3 and count_parts(np.zeros(6, dtype=bool), edges) == 0
    with pytest.raises(ValueError, match="not in the mask"):
        component_holding(mask, 2, edges)


# ------------------------------------------------------------------------------ comparison
def _record(kind, value=1.0):
    reasons = {CensorKind.NONE: Reason.VALID, CensorKind.RIGHT: Reason.REGION_ON_SUPPORT_EDGE,
               CensorKind.INDETERMINATE: Reason.SCAN_TRUNCATED, CensorKind.UNDEFINED: Reason.NO_CONTRAST}
    if kind is CensorKind.UNDEFINED:
        return Descriptor("area_0.5", None, "mm2", kind, reasons[kind], None, None)
    return Descriptor("area_0.5", value, "mm2", kind, reasons[kind], 0.5, 0.0)


@pytest.mark.parametrize("neural, contact, expected", [
    (CensorKind.NONE, CensorKind.NONE, DifferenceKind.NONE),
    (CensorKind.RIGHT, CensorKind.NONE, DifferenceKind.LOWER_BOUND),
    (CensorKind.NONE, CensorKind.RIGHT, DifferenceKind.UPPER_BOUND),
    (CensorKind.RIGHT, CensorKind.RIGHT, DifferenceKind.INDETERMINATE),
    (CensorKind.INDETERMINATE, CensorKind.NONE, DifferenceKind.INDETERMINATE),
    (CensorKind.NONE, CensorKind.INDETERMINATE, DifferenceKind.INDETERMINATE),
    (CensorKind.UNDEFINED, CensorKind.NONE, DifferenceKind.UNDEFINED),
    (CensorKind.RIGHT, CensorKind.UNDEFINED, DifferenceKind.UNDEFINED),
])
def test_difference_kind(neural, contact, expected):
    assert difference_kind(_record(neural), _record(contact)) is expected


def test_pair_rows_known_answers():
    geometry = plane_geometry(half_width=45.0)
    chart = geometry.chart_mm

    def ellipse(angle_deg, centre, height):
        delta = chart - np.asarray(centre)
        c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
        along, across = c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]
        return height * np.exp(-0.5 * ((along / 8.0) ** 2 + (across / 4.0) ** 2))

    _, neural = describe_both(geometry, ellipse(175.0, (3.0, 4.0), 50.0))
    _, contact = describe_both(geometry, ellipse(5.0, (0.0, 0.0), 1.0))
    rows = {row["descriptor"]: row for row in pair_rows(neural, contact)}
    assert set(rows) == set(neural.names) | {CENTROID_SEPARATION}
    # Same shape, another place, orientation and height: sizes agree, the rest says where and how.
    # Level-set areas converge like the mesh pitch, the moment descriptors like its square.
    for name, tolerance in (("area_0.5", 0.12), ("area_eff", 0.03), ("sigma_major", 0.03), ("sigma_minor", 0.03),
                            ("elongation", 0.03)):
        assert rows[name]["log_ratio"] == pytest.approx(0.0, abs=tolerance), name
        assert rows[name]["difference_kind"] == "none"
    assert rows["orientation_deg"]["difference"] == pytest.approx(-10.0, abs=1.0)   # 175 - 5, as axes
    assert rows["orientation_deg"]["log_ratio"] is None
    assert rows[CENTROID_SEPARATION]["difference"] == pytest.approx(5.0, abs=0.2)
    assert rows[CENTROID_SEPARATION]["difference_kind"] == "none"
    # A rate and a depth weight share no unit: no difference, no ratio.
    for name in ("peak_hz", "background_hz", "integrated_hz_mm2"):
        assert rows[name]["difference"] is None and rows[name]["log_ratio"] is None
    assert rows["peak_hz"]["neural_value"] == pytest.approx(50.0, rel=0.02)
    assert rows["peak_hz"]["contact_value"] == pytest.approx(1.0, rel=0.02)
    assert rows["n_hotspots"]["difference"] == 0.0

    all_islands, _ = describe_both(geometry, ellipse(5.0, (0.0, 0.0), 1.0))
    with pytest.raises(ValueError, match="same descriptors"):
        pair_rows(neural, all_islands)


# ------------------------------------------------------------------------------ stroke axis
def _stroke(geometry, centre, angle_deg, length=24.0, radius=4.0):
    """Footprint entries of a straight stroke: frames pressed in grow towards the path's middle line."""
    direction = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    delta = geometry.chart_mm - np.asarray(centre)
    along, across = delta @ direction, delta @ np.array([-direction[1], direction[0]])
    inside = np.flatnonzero((np.abs(along) <= length / 2) & (np.abs(across) < radius))
    frames = np.maximum(1, np.round(20 * np.sqrt(1 - (across[inside] / radius) ** 2))).astype(int)
    return [(int(v), 5.0, int(n), float(n)) for v, n in zip(inside, frames)]


def test_stroke_axis_recovers_the_common_direction_of_the_strokes():
    geometry = plane_geometry(half_width=40.0)
    rng = np.random.default_rng(3)
    strokes = [_stroke(geometry, rng.normal(0, 4, 2), 30.0 + rng.normal(0, 4)) for _ in range(30)]
    maps = touch_maps(geometry.n_vertices, strokes + [[]])
    axis = stroke_axis(maps, geometry, np.arange(30))
    angle = np.degrees(np.arctan2(axis.axis_chart[1], axis.axis_chart[0])) % 180.0
    assert angle == pytest.approx(30.0, abs=2.0)
    assert axis.coherence > 0.95 and axis.n_strokes == 30
    assert np.linalg.norm(axis.axis_chart) == pytest.approx(1.0)

    # Strokes in every direction: an axis still comes out, and the coherence says it means nothing.
    scattered = touch_maps(geometry.n_vertices, [_stroke(geometry, (0.0, 0.0), a) for a in range(0, 180, 6)])
    assert stroke_axis(scattered, geometry, np.arange(30)).coherence < 0.1

    with pytest.raises(ValueError, match="non-empty"):
        stroke_axis(maps, geometry, np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="twice"):
        stroke_axis(maps, geometry, np.array([0, 0]))
    with pytest.raises(ValueError, match="no stroke leaves 3 or more"):
        stroke_axis(maps, geometry, np.array([30]))


# ------------------------------------------------------------------------------ peak on the support edge
def test_peak_on_the_support_edge_makes_contrast_relative_descriptors_indeterminate_not_lower_bounds():
    """A narrow field whose top lies just outside the coverage: the half level is drawn too low.

    True field: SD 1.5 mm, 50 Hz, centred 3 mm beyond the edge of the observed half plane; its area above half of
    its peak is 9.8 mm2. Inside the coverage the map peaks on the edge at 6.8 Hz, and the region above half of that
    is several times the true area: the reported area is an over-estimate, so it cannot be called a lower bound.
    """
    geometry = plane_geometry(half_width=40.0)
    chart = geometry.chart_mm
    observed = chart[:, 0] < 0.0
    values = gaussian(chart, 1.5, (3.0, 0.0))
    true_area = 2 * np.pi * 1.5 ** 2 * np.log(2.0)
    for description in describe_both(geometry, values, observed=observed):
        assert description.get("peak_hz").censor_kind is CensorKind.RIGHT          # the peak is a lower bound
        assert description.get("peak_hz").reason is Reason.PEAK_ON_SUPPORT_EDGE
        for name in ("area_0.25", "area_0.5", "area_0.75", "area_eff", "integrated_hz_mm2", "sigma_major",
                     "centroid_x_mm"):
            record = description.get(name)
            assert record.censor_kind is CensorKind.INDETERMINATE, name
            assert record.reason is Reason.PEAK_ON_SUPPORT_EDGE, name
    # On a pedestal the too-low half level also takes in skin that the true half level excludes.
    on_pedestal = values + gaussian(chart, 12.0, (-20.0, 0.0), height=5.0)
    everything, _ = describe_both(geometry, on_pedestal, observed=observed)
    assert everything.get("area_0.5").censor_kind is CensorKind.INDETERMINATE
    assert everything.value("area_0.5") > 3.0 * true_area
    # The same field wholly inside the coverage is a plain value.
    inside = gaussian(chart, 1.5, (-15.0, 0.0))
    _, description = describe_both(geometry, inside, observed=observed)
    assert description.get("area_0.5").censor_kind is CensorKind.NONE
    row = pair_rows(describe_both(geometry, values, observed=observed)[1], description)[4]
    assert row["descriptor"] == "area_0.5" and row["difference_kind"] == "indeterminate"
