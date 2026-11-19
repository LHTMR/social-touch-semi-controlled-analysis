"""Map descriptors against cases with a known answer.

Closed forms for a Gaussian of SDs ``sx, sy`` and height ``p`` on a fully
observed plane with background 0 (``U = ln(1 / f0)``):

* area above a fraction ``f`` of the peak: ``2 pi sx sy ln(1 / f)``
* integral of the excess above ``f0 p``: ``2 pi sx sy p [(1 - f0) - f0 U]``
* participation-ratio area: ``2 pi sx sy [(1 - f0) - f0 U]^2 /
  [(1 - f0^2) / 2 - 2 f0 (1 - f0) + f0^2 U]`` (``4 pi sx sy`` at ``f0 = 0``)
* second-moment width along an axis of SD ``s``:
  ``s sqrt([1 - f0 (1 + U) - f0 U^2 / 2] / [(1 - f0) - f0 U])`` (``s`` at ``f0 = 0``)

Discretisation error (measured, largest over 5 meshes, jittered grid of pitch h;
script ``stage10/explore_disc.py`` of the implementation report):

==========================  ==============  ==============  ==============
h / smaller SD              0.11 (0.65/6)   0.22 (1.3/6)    0.43 (1.3/3)
==========================  ==============  ==============  ==============
second-moment widths f0=0   0.01 %          0.04 %          0.4 %
area_eff f0=0               0.00 %          0.05 %          0.3 %
widths, area_eff f0=0.25    0.2 %           0.6 %           2.9 %
peak                        0.3 %           0.9 %           3.4 %
area_0.25                   0.6 %           2.6 %           7 %
area_0.5                    1.1 %           2.6 %           17 %
area_0.75                   2.9 %           5.4 %           25 %
==========================  ==============  ==============  ==============

The level-set areas converge like h (a vertex is in or out, and the sampled
peak sits below the true one); the moment descriptors converge like h^2.
"""
import dataclasses

import numpy as np
import pytest
from scipy.spatial import Delaunay

from analysis.rf_drivers.curvature import Surface, boundary_distance_mm
from analysis.rf_drivers.descriptors import (
    CensorKind, Descriptor, DescriptorSettings, Reason, area_weighted_quantile, count_hotspots, describe_map,
    describe_peak_region,
)
from analysis.rf_drivers.simulate import simulate_session
from analysis.rf_drivers.synthetic_surfaces import make_patch
from rf_drivers_fixtures import SYNTHETIC_SESSIONS, make_spec

# Background 0 and no floor: the settings under which the plain closed forms hold.
ZERO_FLOOR = DescriptorSettings(
    level_fractions=(0.25, 0.5, 0.75), floor_fraction=0.0, peak_quantile=1.0, peak_edge_margin_mm=0.0, background_rule="fixed", background_value_hz=0.0,
    background_quantile=None, censor_edge_share=0.10, scan_edge_contact_mm=0.0, scan_edge_band_mm=5.0,
    scan_truncated_area_fraction=0.20, max_floor_area_fraction=1.0, orientation_min_elongation=1.1,
    hotspot_persistence_fraction=0.2, hotspot_min_basin_area_mm2=20.0,
)
QUARTER_FLOOR = dataclasses.replace(ZERO_FLOOR, floor_fraction=0.25)
PEAK_HZ = 50.0
SIZE_NAMES = ("area_0.25", "area_0.5", "area_0.75", "area_eff", "integrated_hz_mm2")
WIDTH_NAMES = ("sigma_major", "sigma_minor", "sigma_along", "sigma_across")
SHAPE_NAMES = ("centroid_x_mm", "centroid_y_mm", "elongation", "n_hotspots", "centroid_hotspot_mm",
               "centroid_hotspot_rel")


# ------------------------------------------------------------------------------ helpers
class Mesh:
    """A flat triangulated patch: chart positions, areas, edges, distance to its edge."""

    def __init__(self, chart_ab, faces):
        self.chart = np.asarray(chart_ab, dtype=np.float64)
        points = np.column_stack([self.chart, np.zeros(len(self.chart))])
        self.surface = Surface(points, faces)
        self.area = self.surface.vertex_area
        self.edges = self.surface.edges
        self.edge_distance = boundary_distance_mm(self.surface, points)
        self.all_observed = np.ones(len(self.chart), dtype=bool)

    def describe(self, values, settings, *, observed=None, axis=None, chart=None, area=None):
        return describe_map(
            values, self.all_observed if observed is None else observed, self.area if area is None else area,
            self.chart if chart is None else chart, self.edges, self.edge_distance, axis, settings)


def plane(pitch=1.3, half_width=45.0, seed=0, **kwargs) -> Mesh:
    patch = make_patch("plane", np.random.default_rng(seed), half_width=half_width, pitch=pitch, **kwargs)
    used = np.zeros(len(patch.points), dtype=bool)
    used[patch.faces.ravel()] = True
    assert used.all()
    return Mesh(patch.chart_ab, patch.faces)


def gaussian(chart, sx, sy, angle_deg=0.0, centre=(0.0, 0.0), height=PEAK_HZ):
    delta = chart - np.asarray(centre)
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    along, across = c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]
    return height * np.exp(-0.5 * ((along / sx) ** 2 + (across / sy) ** 2))


def closed_forms(sx, sy, f0, height=PEAK_HZ):
    log_term = np.log(1.0 / f0) if f0 > 0 else 0.0
    first = (1 - f0) - f0 * log_term
    second = (1 - f0 ** 2) / 2 - 2 * f0 * (1 - f0) + f0 ** 2 * log_term
    width = np.sqrt((1 - f0 * (1 + log_term) - f0 * log_term ** 2 / 2) / first)
    return {
        "area_0.25": 2 * np.pi * sx * sy * np.log(4.0),
        "area_0.5": 2 * np.pi * sx * sy * np.log(2.0),
        "area_0.75": 2 * np.pi * sx * sy * np.log(4.0 / 3.0),
        "area_eff": 2 * np.pi * sx * sy * first ** 2 / second,
        "integrated_hz_mm2": 2 * np.pi * sx * sy * height * first,
        "sigma_major": sx * width, "sigma_minor": sy * width,
        "sigma_along": sx * width, "sigma_across": sy * width,
    }


# Relative tolerances at pitch 1.3 mm for a smaller SD of at least 4 mm (table in the module docstring).
TOLERANCE = {
    "area_0.25": 0.04, "area_0.5": 0.06, "area_0.75": 0.10, "area_eff": 0.02, "integrated_hz_mm2": 0.02,
    "sigma_major": 0.012, "sigma_minor": 0.012, "sigma_along": 0.012, "sigma_across": 0.012,
}


def assert_matches(description, expected, tolerance=TOLERANCE, scale=1.0):
    for name, target in expected.items():
        assert description.value(name) == pytest.approx(target, rel=scale * tolerance[name]), name


# -------------------------------------------------------------------- Gaussians on a plane
def test_closed_form_constants_of_the_design():
    """The numbers the design quotes for f0 = 0.25 and 0.5 follow from the formulas above."""
    quarter, half = closed_forms(1.0, 1.0, 0.25), closed_forms(1.0, 1.0, 0.5)
    assert quarter["area_eff"] == pytest.approx(5.669, abs=2e-3)
    assert quarter["sigma_major"] == pytest.approx(0.636, abs=1e-3)
    assert half["area_eff"] == pytest.approx(3.063, abs=2e-3)
    assert half["sigma_major"] == pytest.approx(0.466, abs=1e-3)
    assert closed_forms(1.0, 1.0, 0.0)["area_eff"] == pytest.approx(4 * np.pi)
    assert closed_forms(10.0, 10.0, 0.25)["area_0.5"] == pytest.approx(435.5, abs=0.1)


@pytest.mark.parametrize("sigma", [5.0, 6.0, 9.0])
@pytest.mark.parametrize("settings", [ZERO_FLOOR, QUARTER_FLOOR], ids=["f0=0", "f0=0.25"])
def test_isotropic_gaussian(sigma, settings):
    mesh = plane()
    d = mesh.describe(gaussian(mesh.chart, sigma, sigma), settings, axis=np.array([1.0, 0.0]))
    assert_matches(d, closed_forms(sigma, sigma, settings.floor_fraction))
    assert d.value("peak_hz") == pytest.approx(PEAK_HZ, rel=0.02)
    assert d.value("background_hz") == 0.0
    assert d.value("elongation") == pytest.approx(1.0, abs=0.02)
    # A round field has no orientation: an explicit undefined record, never 0 degrees.
    orientation = d.get("orientation_deg")
    assert orientation.value is None and orientation.censor_kind is CensorKind.UNDEFINED
    assert orientation.reason is Reason.ELONGATION_BELOW_ORIENTATION_MINIMUM
    assert d.value("n_hotspots") == 1
    assert d.value("centroid_hotspot_mm") < 1.3          # the peak vertex is within a mesh pitch of the centre
    assert np.hypot(d.value("centroid_x_mm"), d.value("centroid_y_mm")) < 0.05


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 135.0])
@pytest.mark.parametrize("settings", [ZERO_FLOOR, QUARTER_FLOOR], ids=["f0=0", "f0=0.25"])
def test_anisotropic_gaussian(angle, settings):
    sx, sy = 8.0, 4.0
    mesh = plane()
    axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    d = mesh.describe(gaussian(mesh.chart, sx, sy, angle_deg=angle), settings, axis=axis)
    assert_matches(d, closed_forms(sx, sy, settings.floor_fraction))
    assert d.value("elongation") == pytest.approx(sx / sy, rel=0.01)
    difference = (d.value("orientation_deg") - angle + 90.0) % 180.0 - 90.0
    assert abs(difference) < 0.5
    # The widths along and across the field's own axis are the principal ones ...
    assert d.value("sigma_along") == pytest.approx(d.value("sigma_major"), rel=1e-3)
    # ... and along the perpendicular they swap.
    swapped = mesh.describe(gaussian(mesh.chart, sx, sy, angle_deg=angle), settings, axis=np.array([-axis[1], axis[0]]))
    assert swapped.value("sigma_along") == pytest.approx(d.value("sigma_across"), rel=1e-12)
    assert swapped.value("sigma_across") == pytest.approx(d.value("sigma_along"), rel=1e-12)


def test_contained_field_is_uncensored_with_a_floor_and_censored_without():
    """With f0 = 0 the weights never vanish inside a finite support, so every
    intensity-weighted descriptor reports that its region is the whole support."""
    mesh = plane()
    values = gaussian(mesh.chart, 6.0, 6.0)
    floored = mesh.describe(values, QUARTER_FLOOR, axis=np.array([1.0, 0.0]))
    for record in floored.records:
        assert record.censor_kind in (CensorKind.NONE, CensorKind.UNDEFINED), record.name
        if record.is_defined:
            assert record.reason is Reason.VALID
            assert record.edge_share in (None, 0.0), record.name
    assert floored.scan_truncated is False
    unfloored = mesh.describe(values, ZERO_FLOOR, axis=np.array([1.0, 0.0]))
    assert unfloored.scan_truncated is True
    assert unfloored.get("area_eff").censor_kind is CensorKind.RIGHT
    assert unfloored.get("area_eff").edge_share == 1.0 and unfloored.get("area_eff").edge_share_scan == 1.0
    assert unfloored.get("sigma_major").censor_kind is CensorKind.INDETERMINATE
    assert unfloored.get("sigma_major").reason is Reason.SCAN_TRUNCATED
    # The level-set areas have their own regions, which stay clear of the edge.
    assert unfloored.get("area_0.5").edge_share == 0.0


def test_discretisation_error_shrinks_with_the_mesh_pitch():
    sigma = 6.0
    target = closed_forms(sigma, sigma, 0.25)
    errors = {}
    for pitch in (2.6, 0.65):
        worst = dict.fromkeys(target, 0.0)
        for seed in range(3):
            mesh = plane(pitch=pitch, seed=seed)
            d = mesh.describe(gaussian(mesh.chart, sigma, sigma), QUARTER_FLOOR, axis=np.array([1.0, 0.0]))
            for name in target:
                worst[name] = max(worst[name], abs(d.value(name) / target[name] - 1.0))
        errors[pitch] = worst
    for name in target:
        assert errors[0.65][name] < errors[2.6][name], name
    assert errors[0.65]["area_0.5"] < 0.02 and errors[0.65]["area_0.75"] < 0.04
    assert errors[0.65]["area_eff"] < 0.003 and errors[0.65]["sigma_major"] < 0.002
    assert errors[2.6]["area_0.75"] < 0.35 and errors[2.6]["sigma_major"] < 0.03


def test_field_narrower_than_the_basin_minimum_is_not_a_hotspot():
    """The basin above (peak - 0.2 contrast) of a Gaussian covers 2 pi s^2 ln(1 / 0.8)
    = 1.40 s^2: 12.6 mm^2 at s = 3 mm, below the 20 mm^2 minimum, 35 mm^2 at s = 5 mm."""
    mesh = plane()
    assert mesh.describe(gaussian(mesh.chart, 3.0, 3.0), QUARTER_FLOOR).value("n_hotspots") == 0
    assert mesh.describe(gaussian(mesh.chart, 5.0, 5.0), QUARTER_FLOOR).value("n_hotspots") == 1
    no_minimum = dataclasses.replace(QUARTER_FLOOR, hotspot_min_basin_area_mm2=0.0)
    assert mesh.describe(gaussian(mesh.chart, 3.0, 3.0), no_minimum).value("n_hotspots") == 1


# ---------------------------------------------------------------------- 10 mm cylinder
def test_gaussian_on_the_synthetic_cylinder():
    """Field of SDs 6 mm (along the digit) and 4 mm (around it) on the generator's
    10 mm cylinder strip, on a background of 4 Hz."""
    session = simulate_session(make_spec(
        SYNTHETIC_SESSIONS[1], "cylinder", surface_strip_half_width_mm=11.0, surface_pitch_mm=1.0, seed=12))
    spec = session.spec
    surface = Surface(session.vertices, session.faces)
    edge_distance = boundary_distance_mm(surface, session.vertices)
    settings = dataclasses.replace(QUARTER_FLOOR, background_value_hz=spec.rf.background_hz)
    observed = np.ones(len(session.vertices), dtype=bool)

    def describe(positions):
        return describe_map(session.true_rate_hz, observed, surface.vertex_area, positions, surface.edges,
                            edge_distance, np.array([0.0, 1.0]), settings)

    d = describe(session.chart_ab)
    expected = closed_forms(spec.rf.sd_major_mm, spec.rf.sd_minor_mm, 0.25, height=spec.rf.peak_hz)
    assert_matches(d, expected)
    assert d.value("peak_hz") == pytest.approx(spec.rf.background_hz + spec.rf.peak_hz, rel=0.02)
    assert d.value("elongation") == pytest.approx(1.5, rel=0.01)
    assert d.value("orientation_deg") == pytest.approx(90.0, abs=0.5)
    assert d.value("sigma_along") == pytest.approx(expected["sigma_major"], rel=0.012)
    assert d.value("n_hotspots") == 1
    assert d.get("area_eff").censor_kind is CensorKind.NONE

    # Why the chart and not a projection: seen from above, the 4 mm SD around the
    # digit shrinks (x = 10 sin(a / 10)), and the field looks more elongated than it is.
    projected = describe(session.vertices[:, :2])
    assert projected.value("sigma_minor") < 0.985 * d.value("sigma_minor")
    assert projected.value("elongation") > 1.015 * d.value("elongation")
    # Areas are sums of 3-D vertex areas and do not depend on the positions at all.
    assert projected.value("area_0.5") == d.value("area_0.5")
    assert projected.value("area_eff") == d.value("area_eff")


# ------------------------------------------------------------------------- two hotspots
def two_bumps(chart, separation, second_height=PEAK_HZ, sigma=5.0, second_sigma=None):
    second_sigma = sigma if second_sigma is None else second_sigma
    return (gaussian(chart, sigma, sigma, centre=(-separation / 2, 0.0))
            + gaussian(chart, second_sigma, second_sigma, centre=(separation / 2, 0.0), height=second_height))


def test_two_separated_fields_are_two_hotspots():
    mesh = plane()
    d = mesh.describe(two_bumps(mesh.chart, 30.0), QUARTER_FLOOR, axis=np.array([1.0, 0.0]))
    assert d.value("n_hotspots") == 2
    # Two equal bumps 30 mm apart: areas double, the centroid sits midway, 15 mm from either peak.
    single = closed_forms(5.0, 5.0, 0.25)
    assert d.value("area_0.5") == pytest.approx(2 * single["area_0.5"], rel=0.06)
    assert d.value("area_eff") == pytest.approx(2 * single["area_eff"], rel=0.02)
    assert d.value("centroid_hotspot_mm") == pytest.approx(15.0, abs=1.5)
    assert d.value("sigma_along") == pytest.approx(np.sqrt(15.0 ** 2 + single["sigma_major"] ** 2), rel=0.01)
    assert d.value("sigma_across") == pytest.approx(single["sigma_major"], rel=0.01)
    assert d.value("orientation_deg") == pytest.approx(0.0, abs=0.5) or d.value("orientation_deg") > 179.5


def test_merged_weak_and_narrow_bumps_are_not_extra_hotspots():
    mesh = plane()
    # 1 SD apart: the sum has a single maximum.
    assert mesh.describe(two_bumps(mesh.chart, 5.0), QUARTER_FLOOR).value("n_hotspots") == 1
    # Second bump at 15 % of the first: its persistence is below 20 % of the contrast.
    assert mesh.describe(two_bumps(mesh.chart, 30.0, second_height=0.15 * PEAK_HZ), QUARTER_FLOOR
                         ).value("n_hotspots") == 1
    # Second bump at 60 %: persistent.
    assert mesh.describe(two_bumps(mesh.chart, 30.0, second_height=0.6 * PEAK_HZ), QUARTER_FLOOR
                         ).value("n_hotspots") == 2
    # Second bump as high but 2 mm wide: its basin (1.40 x 4 = 5.6 mm^2) is too small.
    assert mesh.describe(two_bumps(mesh.chart, 30.0, second_sigma=2.0), QUARTER_FLOOR).value("n_hotspots") == 1


def test_count_hotspots_on_a_path_graph():
    """Values along a path: maxima 9, 7 and 5; saddles 4 (between 9 and 7) and 4.5 (7 and 5).

    Sweep: 5 dies at 4.5 (persistence 0.5), 7 dies at 4 (persistence 3), 9 never dies
    (persistence 9 - background 1 = 8).
    """
    values = np.array([2.0, 9.0, 4.0, 7.0, 4.5, 5.0, 1.0])
    observed = np.ones(7, dtype=bool)
    area = np.ones(7)
    edges = np.column_stack([np.arange(6), np.arange(1, 7)])

    def count(persistence, basin=0.0):
        return count_hotspots(values, observed, area, edges, background_hz=1.0, min_persistence_hz=persistence,
                              min_basin_area_mm2=basin)

    assert count(0.4)[0] == 3 and count(0.4)[1].tolist() == [1, 3, 5]
    assert count(1.0)[0] == 2 and count(1.0)[1].tolist() == [1, 3]
    assert count(3.5)[0] == 1 and count(3.5)[1].tolist() == [1]
    assert count(8.5)[0] == 0
    # Basin of the maximum 7 above 7 - 1 = 6: one vertex (area 1); of the maximum 9 above 8: one vertex.
    assert count(1.0, basin=2.0)[0] == 0
    # Above 9 - 3 = 6 and 7 - 3 = 4: the two basins join only below 4; {7, 4.5, 5} has area 3, {9} area 1.
    assert count(3.0, basin=3.0)[1].tolist() == [3]
    # An unobserved saddle splits the path: 7 becomes the top of its own part (persistence 7 - 1).
    observed_split = observed.copy()
    observed_split[2] = False
    assert count_hotspots(values, observed_split, area, edges, background_hz=1.0, min_persistence_hz=3.5,
                          min_basin_area_mm2=0.0)[1].tolist() == [1, 3]


# -------------------------------------------------------------------------- truncation
def test_field_cut_by_the_support_edge_is_censored_and_biased_low():
    """Coverage stops 3 mm (half an SD) beyond the field centre: skin exists but was not touched."""
    sigma = 6.0
    mesh = plane()
    values = gaussian(mesh.chart, sigma, sigma)
    observed = mesh.chart[:, 0] <= 3.0
    axis = np.array([1.0, 0.0])                      # across the cut
    full = mesh.describe(values, QUARTER_FLOOR, axis=axis)
    cut = mesh.describe(values, QUARTER_FLOOR, axis=axis, observed=observed)

    assert cut.scan_truncated is False
    for name in SIZE_NAMES + WIDTH_NAMES:
        record = cut.get(name)
        assert record.censor_kind is CensorKind.RIGHT, name
        assert record.reason is Reason.REGION_ON_SUPPORT_EDGE, name
        assert record.edge_share >= 0.10 and record.edge_share_scan == 0.0, name
    for name in SHAPE_NAMES:
        record = cut.get(name)
        assert record.censor_kind is CensorKind.INDETERMINATE, name
        assert record.reason is Reason.REGION_ON_SUPPORT_EDGE, name
    # Direction of the bias: every size is a lower bound.
    for name in SIZE_NAMES:
        assert cut.value(name) < full.value(name), name
    # Kept share of a Gaussian cut at +0.5 SD: Phi(0.5) = 0.69 of the mass; the level-set area
    # keeps the part of the disc left of the chord, between one half and the whole.
    assert 0.55 < cut.value("area_0.5") / full.value("area_0.5") < 0.80
    assert cut.value("sigma_along") < 0.85 * full.value("sigma_along")      # width across the cut shrinks
    assert cut.value("sigma_across") == pytest.approx(full.value("sigma_across"), rel=0.03)
    assert cut.value("centroid_x_mm") < full.value("centroid_x_mm") - 1.0   # centroid moves away from the edge
    assert cut.value("elongation") > 1.2 and cut.value("orientation_deg") == pytest.approx(90.0, abs=3.0)
    # The peak itself is inside the covered skin here.
    assert cut.get("peak_hz").censor_kind is CensorKind.NONE
    assert full.get("area_0.5").censor_kind is CensorKind.NONE


def test_peak_on_the_support_edge_is_a_lower_bound():
    mesh = plane()
    values = gaussian(mesh.chart, 6.0, 6.0)
    observed = mesh.chart[:, 0] <= -3.0               # coverage stops before the field centre
    cut = mesh.describe(values, QUARTER_FLOOR, observed=observed)
    peak = cut.get("peak_hz")
    assert peak.censor_kind is CensorKind.RIGHT and peak.reason is Reason.PEAK_ON_SUPPORT_EDGE
    assert peak.edge_share == 1.0 and peak.edge_share_scan == 0.0
    assert peak.value < PEAK_HZ * np.exp(-0.5 * (3.0 / 6.0) ** 2) * 1.001


def test_field_cut_by_the_scan_edge_is_scan_truncated():
    """The mesh itself ends 3 mm beyond the field centre: the scan stops there."""
    sigma = 6.0
    whole = plane()
    mesh = plane(cut_offset=3.0)
    assert len(mesh.chart) < len(whole.chart)
    axis = np.array([1.0, 0.0])
    full = whole.describe(gaussian(whole.chart, sigma, sigma), QUARTER_FLOOR, axis=axis)
    cut = mesh.describe(gaussian(mesh.chart, sigma, sigma), QUARTER_FLOOR, axis=axis)
    assert cut.scan_truncated is True
    assert cut.value("frac_area_in_scan_edge_band") > 0.20
    for name in SIZE_NAMES:
        record = cut.get(name)
        assert record.censor_kind is CensorKind.RIGHT and record.reason is Reason.SCAN_TRUNCATED, name
        assert cut.value(name) < full.value(name), name
    assert cut.get("area_eff").edge_share_scan >= 0.10
    # Under scan truncation the widths are shape outcomes: the cut runs along one direction.
    for name in WIDTH_NAMES + SHAPE_NAMES:
        record = cut.get(name)
        assert record.censor_kind is CensorKind.INDETERMINATE and record.reason is Reason.SCAN_TRUNCATED, name
    # The same cut as a coverage edge gives the same vertices with another label, and a
    # somewhat larger area: a vertex on the mesh edge carries half a cell, one on a coverage
    # edge a whole one (a strip of half a pitch along the 19 mm chord, at the highest values).
    covered = whole.describe(gaussian(whole.chart, sigma, sigma), QUARTER_FLOOR, axis=axis,
                             observed=whole.chart[:, 0] <= 3.0)
    assert cut.value("area_eff") < covered.value("area_eff") < 1.15 * cut.value("area_eff")
    assert covered.get("area_eff").reason is Reason.REGION_ON_SUPPORT_EDGE


def test_support_without_background_is_flagged():
    """Coverage confined to the centre of the field: more than half of it is above the floor."""
    mesh = plane()
    values = gaussian(mesh.chart, 6.0, 6.0)
    observed = np.hypot(mesh.chart[:, 0], mesh.chart[:, 1]) <= 9.0       # floor contour at 1.665 SD = 10 mm
    settings = dataclasses.replace(QUARTER_FLOOR, max_floor_area_fraction=0.5)
    d = mesh.describe(values, settings, observed=observed)
    assert d.value("floor_area_fraction") > 0.9
    for name in ("area_0.5", "area_eff", "sigma_major", "elongation"):
        assert d.get(name).censor_kind is CensorKind.INDETERMINATE
        assert d.get(name).reason is Reason.NO_BACKGROUND_IN_SUPPORT
    assert mesh.describe(values, settings).get("area_eff").censor_kind is CensorKind.NONE


# ---------------------------------------------------------------- sampling invariances
def two_density_mesh(seed=0, half_width=40.0) -> Mesh:
    """Pitch 0.8 mm where a < 0 and 1.6 mm where a >= 0: four times the vertex density on one side."""
    rng = np.random.default_rng(seed)
    parts = []
    for pitch, side in ((0.8, -1.0), (1.6, 1.0)):
        grid = np.arange(-half_width, half_width + pitch, pitch)
        a, b = np.meshgrid(grid, grid)
        ab = np.stack([a.ravel(), b.ravel()], axis=1) + rng.uniform(-0.35 * pitch, 0.35 * pitch, size=(a.size, 2))
        parts.append(ab[(side * ab[:, 0] > 0) & (np.hypot(ab[:, 0], ab[:, 1]) <= half_width)])
    chart = np.vstack(parts)
    return Mesh(chart, Delaunay(chart).simplices.astype(np.int64))


def test_vertex_area_weighting_makes_the_descriptors_density_invariant():
    """Stated tolerance: with a 4-fold density step through the field centre, the
    area-weighted descriptors stay within the uniform-mesh tolerances and the
    centroid within 0.1 mm; unweighted sums move the centroid by more than 1 mm."""
    sx, sy = 8.0, 5.0
    mesh = two_density_mesh()
    n_dense, n_sparse = int((mesh.chart[:, 0] < 0).sum()), int((mesh.chart[:, 0] >= 0).sum())
    assert 3.5 < n_dense / n_sparse < 4.5
    values = gaussian(mesh.chart, sx, sy)
    axis = np.array([1.0, 0.0])
    weighted = mesh.describe(values, QUARTER_FLOOR, axis=axis)
    assert_matches(weighted, closed_forms(sx, sy, 0.25))
    assert abs(weighted.value("centroid_x_mm")) < 0.1 and abs(weighted.value("centroid_y_mm")) < 0.1
    assert weighted.value("elongation") == pytest.approx(sx / sy, rel=0.01)

    uniform = np.full(len(mesh.chart), mesh.area.sum() / len(mesh.chart))
    unweighted = mesh.describe(values, QUARTER_FLOOR, axis=axis, area=uniform)
    assert unweighted.value("centroid_x_mm") < -1.0                       # pulled to the dense side
    assert unweighted.value("sigma_along") < 0.97 * weighted.value("sigma_along")


def test_rigid_motion_of_the_chart_and_vertex_order_change_nothing():
    mesh = plane()
    values = gaussian(mesh.chart, 8.0, 4.0, angle_deg=20.0, centre=(3.0, -2.0))
    axis = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
    reference = mesh.describe(values, QUARTER_FLOOR, axis=axis)

    turn = np.radians(57.0)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    shift = np.array([120.0, -45.0])
    moved = mesh.describe(values, QUARTER_FLOOR, axis=rotation @ axis, chart=mesh.chart @ rotation.T + shift)
    invariant = [n for n in reference.names if n not in ("centroid_x_mm", "centroid_y_mm", "orientation_deg")]
    for name in invariant:
        assert moved.value(name) == pytest.approx(reference.value(name), rel=1e-9, abs=1e-9), name
        assert moved.get(name).censor_kind is reference.get(name).censor_kind
    assert moved.value("orientation_deg") == pytest.approx((reference.value("orientation_deg") + 57.0) % 180.0, abs=1e-6)
    centroid = np.array([reference.value("centroid_x_mm"), reference.value("centroid_y_mm")])
    assert np.allclose([moved.value("centroid_x_mm"), moved.value("centroid_y_mm")], rotation @ centroid + shift, atol=1e-9)
    # A mirror image keeps sizes and widths and mirrors the angle.
    mirrored = mesh.describe(values, QUARTER_FLOOR, axis=axis * [1.0, -1.0], chart=mesh.chart * [1.0, -1.0])
    assert mirrored.value("area_eff") == pytest.approx(reference.value("area_eff"), rel=1e-12)
    assert mirrored.value("orientation_deg") == pytest.approx(180.0 - reference.value("orientation_deg"), abs=1e-6)

    # Relabelling the vertices.
    order = np.random.default_rng(3).permutation(len(values))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    relabelled = describe_map(values[order], mesh.all_observed, mesh.area[order], mesh.chart[order],
                              rank[mesh.edges], mesh.edge_distance[order], axis, QUARTER_FLOOR)
    for name in reference.names:
        assert relabelled.value(name) == pytest.approx(reference.value(name), rel=1e-9, abs=1e-9), name
    # Rescaling the map: areas, widths and shapes are unchanged, intensities scale.
    doubled = mesh.describe(2.0 * values, QUARTER_FLOOR, axis=axis)
    assert doubled.value("area_eff") == pytest.approx(reference.value("area_eff"), rel=1e-12)
    assert doubled.value("integrated_hz_mm2") == pytest.approx(2 * reference.value("integrated_hz_mm2"), rel=1e-12)


def test_unobserved_vertices_never_enter():
    """Whatever is stored at an unobserved vertex (NaN, a huge number) changes nothing,
    and the result equals the one computed on the observed sub-mesh alone."""
    mesh = plane()
    values = gaussian(mesh.chart, 6.0, 6.0) + 4.0
    observed = np.hypot(mesh.chart[:, 0] - 5.0, mesh.chart[:, 1]) <= 25.0
    settings = dataclasses.replace(QUARTER_FLOOR, background_rule="area_weighted_quantile",
                                   background_value_hz=None, background_quantile=0.10)
    axis = np.array([1.0, 0.0])
    reference = mesh.describe(values, settings, axis=axis, observed=observed)
    for filler in (np.nan, np.inf, -np.inf, 1e9, -1e9, 0.0):
        d = mesh.describe(np.where(observed, values, filler), settings, axis=axis, observed=observed)
        for name in reference.names:
            assert d.get(name) == reference.get(name), (filler, name)
    assert reference.value("background_hz") == pytest.approx(4.0, abs=0.5)
    assert reference.value("support_area_mm2") == pytest.approx(np.pi * 25.0 ** 2, rel=0.03)
    # No coverage-edge vertex is above the floor: the field is clean although the support is small.
    assert reference.get("area_eff").censor_kind is CensorKind.NONE


# ------------------------------------------------------------------ undefined and invalid
def test_flat_map_has_no_contrast():
    mesh = plane(half_width=15.0)
    d = mesh.describe(np.full(len(mesh.chart), 7.0), dataclasses.replace(ZERO_FLOOR, background_value_hz=7.0))
    assert d.value("peak_hz") == 7.0 and d.value("background_hz") == 7.0
    assert d.level_masks == {} and d.above_floor_mask is None and d.scan_truncated is None
    for record in d.records:
        if record.name in ("peak_hz", "background_hz", "support_area_mm2"):
            continue
        assert record.value is None and record.censor_kind is CensorKind.UNDEFINED
        assert record.reason is Reason.NO_CONTRAST and record.edge_share is None
    with pytest.raises(ValueError, match="undefined"):
        d.value("area_eff")
    # A background above the peak is the same situation.
    above = mesh.describe(np.full(len(mesh.chart), 7.0), dataclasses.replace(ZERO_FLOOR, background_value_hz=9.0))
    assert above.get("area_0.5").reason is Reason.NO_CONTRAST


def test_missing_axis_and_single_vertex_field_are_undefined_not_numbers():
    mesh = plane(half_width=15.0)
    values = gaussian(mesh.chart, 4.0, 4.0)
    d = mesh.describe(values, QUARTER_FLOOR)
    for name in ("sigma_along", "sigma_across"):
        assert d.get(name).value is None and d.get(name).reason is Reason.AXIS_NOT_SUPPLIED
    spike = np.zeros(len(mesh.chart))
    spike[int(np.argmin(np.hypot(mesh.chart[:, 0], mesh.chart[:, 1])))] = 30.0
    d = mesh.describe(spike, QUARTER_FLOOR, axis=np.array([1.0, 0.0]))
    assert d.value("sigma_major") == 0.0 and d.value("sigma_minor") == 0.0
    assert d.get("elongation").reason is Reason.ZERO_WIDTH and d.get("elongation").value is None
    assert d.get("orientation_deg").reason is Reason.ZERO_WIDTH
    assert d.value("n_hotspots") == 0                 # one vertex of 1.7 mm^2 is below the basin minimum


def corrupt(mesh, good_values, **changes):
    arguments = dict(values=good_values, observed=mesh.all_observed, vertex_area_mm2=mesh.area, positions_mm=mesh.chart,
                     edges=mesh.edges, scan_edge_distance_mm=mesh.edge_distance, axis_direction=None,
                     settings=QUARTER_FLOOR)
    arguments.update(changes)
    return describe_map(**arguments)


def test_invalid_input_raises():
    mesh = plane(half_width=15.0)
    values = gaussian(mesh.chart, 4.0, 4.0)
    n = len(values)

    def with_value(array, index, value):
        out = np.array(array, dtype=np.float64)
        out[index] = value
        return out

    cases = {
        "non-empty 1-D": dict(values=values[:, None]),
        "observed must be bool": dict(observed=np.ones(n, dtype=np.int64)),
        r"observed must be bool \(": dict(observed=np.ones(n - 1, dtype=bool)),
        "empty support": dict(observed=np.zeros(n, dtype=bool)),
        "non-finite value": dict(values=with_value(values, 5, np.nan)),
        "hold a non-finite value": dict(values=with_value(values, 5, np.inf)),
        "vertex_area_mm2 must be finite": dict(vertex_area_mm2=mesh.area[:-1]),
        "negative": dict(vertex_area_mm2=with_value(mesh.area, 3, -1.0)),
        "must be finite": dict(vertex_area_mm2=with_value(mesh.area, 3, np.nan)),
        "zero total area": dict(vertex_area_mm2=np.zeros(n)),
        "positions_mm must be finite": dict(positions_mm=np.column_stack([mesh.chart, np.zeros(n)])),
        r"positions_mm must be finite \(": dict(positions_mm=with_value(mesh.chart, (2, 0), np.nan)),
        "edges must be integer": dict(edges=mesh.edges.astype(np.float64)),
        "edges index outside": dict(edges=np.vstack([mesh.edges, [[0, n]]])),
        "self-loop": dict(edges=np.vstack([mesh.edges, [[4, 4]]])),
        "scan_edge_distance_mm must be finite": dict(scan_edge_distance_mm=with_value(mesh.edge_distance, 0, -1.0)),
        "axis_direction must be 2 finite": dict(axis_direction=np.array([1.0, 0.0, 0.0])),
        "zero length": dict(axis_direction=np.array([0.0, 0.0])),
    }
    for message, changes in cases.items():
        with pytest.raises(ValueError, match=message):
            corrupt(mesh, values, **changes)


def test_descriptor_record_refuses_incoherent_states():
    ok = Descriptor("x", 1.0, "mm", CensorKind.NONE, Reason.VALID, 0.0, 0.0)
    assert ok.is_defined and not ok.is_censored
    assert Descriptor("x", 1.0, "mm", CensorKind.RIGHT, Reason.SCAN_TRUNCATED, 0.5, 0.2).is_censored
    with pytest.raises(ValueError, match="finite value"):
        Descriptor("x", float("nan"), "mm", CensorKind.NONE, Reason.VALID, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite value"):
        Descriptor("x", None, "mm", CensorKind.NONE, Reason.VALID, 0.0, 0.0)
    with pytest.raises(ValueError, match="no value"):
        Descriptor("x", 1.0, "mm", CensorKind.UNDEFINED, Reason.NO_CONTRAST, None, None)
    with pytest.raises(ValueError, match="not valid for kind"):
        Descriptor("x", 1.0, "mm", CensorKind.NONE, Reason.SCAN_TRUNCATED, 0.0, 0.0)
    with pytest.raises(ValueError, match="not valid for kind"):
        Descriptor("x", 1.0, "mm", CensorKind.RIGHT, Reason.VALID, 0.0, 0.0)
    with pytest.raises(ValueError, match="enum members"):
        Descriptor("x", 1.0, "mm", "none", Reason.VALID, 0.0, 0.0)
    with pytest.raises(ValueError, match="edge_share_scan <= edge_share"):
        Descriptor("x", 1.0, "mm", CensorKind.NONE, Reason.VALID, 0.1, 0.2)
    with pytest.raises(ValueError, match="together"):
        Descriptor("x", 1.0, "mm", CensorKind.NONE, Reason.VALID, 0.1, None)
    assert {r.value for r in Reason} == {
        "valid", "region_on_support_edge", "peak_on_support_edge", "scan_truncated", "no_background_in_support",
        "no_contrast", "axis_not_supplied", "elongation_below_orientation_minimum", "zero_width"}
    assert {k.value for k in CensorKind} == {"none", "right", "indeterminate", "undefined"}


@pytest.mark.parametrize("changes, message", [
    (dict(level_fractions=()), "level_fractions"),
    (dict(level_fractions=(0.5, 0.5)), "level_fractions"),
    (dict(level_fractions=(0.5, 1.0)), "level_fractions"),
    (dict(floor_fraction=1.0), "floor_fraction"),
    (dict(background_rule="median"), "background_rule"),
    (dict(background_value_hz=None), "background_value_hz"),
    (dict(background_quantile=0.1), "background_value_hz"),
    (dict(background_rule="area_weighted_quantile"), "background_quantile"),
    (dict(censor_edge_share=0.0), "censor_edge_share"),
    (dict(scan_edge_contact_mm=-1.0), "scan_edge_contact_mm"),
    (dict(scan_edge_band_mm=0.0), "scan_edge_band_mm"),
    (dict(scan_truncated_area_fraction=0.0), "scan_truncated_area_fraction"),
    (dict(max_floor_area_fraction=1.5), "max_floor_area_fraction"),
    (dict(orientation_min_elongation=0.9), "orientation_min_elongation"),
    (dict(hotspot_persistence_fraction=0.0), "hotspot_persistence_fraction"),
    (dict(hotspot_min_basin_area_mm2=-1.0), "hotspot_min_basin_area_mm2"),
])
def test_settings_refuse_invalid_values(changes, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(ZERO_FLOOR, **changes)


def test_area_weighted_quantile():
    values, weights = np.array([3.0, 1.0, 2.0, 4.0]), np.array([1.0, 1.0, 6.0, 2.0])
    # Sorted values 1, 2, 3, 4 carry cumulative shares 0.1, 0.7, 0.8, 1.0.
    assert area_weighted_quantile(values, weights, 0.05) == 1.0
    assert area_weighted_quantile(values, weights, 0.10) == 1.0
    assert area_weighted_quantile(values, weights, 0.5) == 2.0
    assert area_weighted_quantile(values, weights, 0.75) == 3.0
    assert area_weighted_quantile(values, weights, 1.0) == 4.0
    with pytest.raises(ValueError, match="positive sum"):
        area_weighted_quantile(values, np.zeros(4), 0.5)
    with pytest.raises(ValueError, match="finite"):
        area_weighted_quantile(np.array([1.0, np.nan]), np.ones(2), 0.5)


# ---------------------------------------------------- region and peak rule of the descriptive layer
# The four demonstrations of the fix verification (a square grid, 0.5 mm pitch, 60 mm wide), under
# the settings of the descriptive layer: floor at half contrast, background = 10 % quantile, the
# 0.98 quantile written beside the peak, a peak within 2 mm (one smoothing SD) of the support edge
# counted as on it.
DESCRIPTIVE_LAYER = DescriptorSettings(
    level_fractions=(0.25, 0.5, 0.75), floor_fraction=0.5, peak_quantile=0.98, peak_edge_margin_mm=2.0,
    background_rule="area_weighted_quantile", background_value_hz=None, background_quantile=0.10,
    censor_edge_share=0.10, scan_edge_contact_mm=0.0, scan_edge_band_mm=5.0, scan_truncated_area_fraction=0.20,
    max_floor_area_fraction=0.5, orientation_min_elongation=1.1, hotspot_persistence_fraction=0.2,
    hotspot_min_basin_area_mm2=20.0,
)
CONTRAST_RELATIVE = ("area_0.25", "area_0.5", "area_0.75", "area_eff", "integrated_hz_mm2", "sigma_major",
                     "sigma_minor", "centroid_x_mm", "centroid_y_mm", "elongation")


def square_grid(half=30.0, pitch=0.5):
    """(positions, edges, vertex areas, distance to the scan edge) of a square grid far from any scan edge."""
    x, y = np.meshgrid(np.arange(-half, half + 0.01, pitch), np.arange(-half, half + 0.01, pitch))
    positions = np.column_stack([x.ravel(), y.ravel()])
    index = np.arange(len(positions)).reshape(x.shape)
    edges = np.vstack([np.column_stack([index[:, :-1].ravel(), index[:, 1:].ravel()]),
                       np.column_stack([index[:-1, :].ravel(), index[1:, :].ravel()])])
    return positions, edges, np.full(len(positions), pitch * pitch), np.full(len(positions), 100.0)


def describe_on_grid(values, grid, observed=None, settings=DESCRIPTIVE_LAYER):
    positions, edges, area, far = grid
    observed = np.ones(len(positions), dtype=bool) if observed is None else observed
    return describe_peak_region(values, observed, area, positions, edges, far, None, settings)


@pytest.mark.parametrize("sd_mm", [1.0, 2.0, 4.0])
def test_field_smaller_than_two_percent_of_the_support_keeps_its_peak_and_area(sd_mm):
    """A quantile peak would clip a field that covers less than 1 - quantile of the support."""
    grid = square_grid()
    positions, _, area, _ = grid
    values = 5.0 + 100.0 * np.exp(-(positions ** 2).sum(axis=1) / (2.0 * sd_mm ** 2))
    true_area = np.pi * (sd_mm * np.sqrt(2.0 * np.log(2.0))) ** 2
    assert true_area < 0.02 * area.sum()
    description = describe_on_grid(values, grid)
    assert description.peak_hz == pytest.approx(105.0)
    assert description.get("peak_hz").censor_kind is CensorKind.NONE
    # 0.5 mm pitch: the level set of a 1 mm field holds some twenty vertices.
    assert description.value("area_0.5") == pytest.approx(true_area, rel=0.25 if sd_mm == 1.0 else 0.05)
    assert description.get("area_0.5").censor_kind is CensorKind.NONE
    assert description.value("peak_quantile_hz") < 105.0        # the quantile is a side value, not the peak


@pytest.mark.parametrize("plateau_hz, plateau_half_mm", [(20.0, 8.0), (30.0, 10.0), (40.0, 6.0), (10.0, 12.0)])
def test_sharp_field_beside_a_broad_low_plateau_is_the_region(plateau_hz, plateau_half_mm):
    """The region is the part holding the maximum, not the part carrying the most mass."""
    grid = square_grid()
    positions = grid[0]
    field_sd = 2.0
    field = 100.0 * np.exp(-((positions[:, 0] + 15.0) ** 2 + positions[:, 1] ** 2) / (2.0 * field_sd ** 2))
    outside = np.maximum(np.maximum(np.abs(positions[:, 0] - 12.0) - plateau_half_mm,
                                    np.abs(positions[:, 1]) - plateau_half_mm), 0.0)
    values = field + plateau_hz * np.exp(-0.5 * (outside / 1.5) ** 2)
    description = describe_on_grid(values, grid)
    field_centre = int(np.argmin((positions[:, 0] + 15.0) ** 2 + positions[:, 1] ** 2))
    assert description.peak_vertex == field_centre
    assert description.peak_hz == pytest.approx(values.max())
    assert description.above_floor_mask[field_centre]
    assert not description.above_floor_mask[positions[:, 0] > 0].any()       # nothing of the plateau
    assert description.value("centroid_x_mm") == pytest.approx(-15.0, abs=0.3)
    # Background (10 % quantile) is close to 0: the half-contrast area is that of the field alone.
    assert description.value("area_0.5") == pytest.approx(np.pi * (field_sd * 1.1774) ** 2, rel=0.10)


@pytest.mark.parametrize("seed", range(8))
def test_level_areas_are_nested(seed):
    """area_0.75 <= area_0.5 <= area_0.25, as sets, on rough maps with several islands."""
    grid = square_grid(half=20.0)
    positions = grid[0]
    rng = np.random.default_rng(seed)
    values = np.zeros(len(positions))
    for _ in range(6):
        centre, sd, height = rng.uniform(-14.0, 14.0, size=2), rng.uniform(1.5, 5.0), rng.uniform(20.0, 100.0)
        values += height * np.exp(-((positions - centre) ** 2).sum(axis=1) / (2.0 * sd ** 2))
    values += rng.normal(0.0, 2.0, size=len(values))
    description = describe_on_grid(values, grid)
    low, mid, high = (description.level_masks[f] for f in (0.25, 0.5, 0.75))
    assert high.any() and mid[high].all() and low[mid].all()
    assert description.value("area_0.75") <= description.value("area_0.5") <= description.value("area_0.25")
    assert high[description.peak_vertex]


@pytest.mark.parametrize("inside_mm", [0.5, 1.0, 2.0])
def test_peak_just_inside_the_support_edge_makes_contrast_relative_descriptors_indeterminate(inside_mm):
    """A 100 Hz field hidden 3 mm beyond the coverage; noise puts the visible maximum just inside the edge.

    Read as a lower bound, the half-contrast area would be some 88 mm2 against a true 5 mm2: it is
    not a bound of anything, and must be labelled indeterminate.
    """
    grid = square_grid()
    positions = grid[0]
    r2 = (positions ** 2).sum(axis=1)
    values = 100.0 * np.exp(-r2 / 2.0) + 20.0 * np.exp(-r2 / (2.0 * 64.0))
    observed = positions[:, 0] >= 3.0
    on_edge = int(np.argmin(np.linalg.norm(positions - np.array([3.0, 0.0]), axis=1)))
    target = int(np.argmin(np.linalg.norm(positions - np.array([3.0 + inside_mm, 0.0]), axis=1)))
    values[target] = values[on_edge] + 0.3
    description = describe_on_grid(values, grid, observed)
    assert description.peak_vertex == target
    true_area = describe_on_grid(100.0 * np.exp(-r2 / 2.0) + 20.0 * np.exp(-r2 / (2.0 * 64.0)), grid).value("area_0.5")
    assert description.value("area_0.5") > 5.0 * true_area
    for name in CONTRAST_RELATIVE:
        record = description.get(name)
        assert record.censor_kind is CensorKind.INDETERMINATE, name
        assert record.reason is Reason.PEAK_ON_SUPPORT_EDGE, name
    # Without the margin the same map is read as a lower bound: the defect the margin removes.
    unguarded = describe_on_grid(values, grid, observed, dataclasses.replace(DESCRIPTIVE_LAYER, peak_edge_margin_mm=0.0))
    assert unguarded.get("area_0.5").censor_kind is CensorKind.RIGHT
