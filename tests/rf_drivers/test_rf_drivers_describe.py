"""The descriptive layer on synthetic sessions whose neural / contact relation is known.

Sessions (``rf_drivers_fixtures.descriptive_specs``): a neuron without spatial
tuning (noise-free and with Poisson spikes), a field much smaller than the
contactor, a field cut by the scan edge, a field cut by the coverage edge, and
a session with too few touches.
"""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, DescriptiveMapConfig, load_config
from analysis.rf_drivers.describe import (
    INTERVAL_BOOTSTRAP, INTERVAL_LEAVE_ONE_OUT, INTERVAL_NONE, INTERVAL_NOT_REQUESTED, PRIMARY_VARIANT, CellStatus,
    block_interval, build_cells, cell_status, describe_session, mesh_geometry, session_stroke_axis,
    touch_rows_of_table, variants,
)
from analysis.rf_drivers.flows import (
    DESCRIPTIVE_CELLS_TABLE, DESCRIPTIVE_DIRNAME, DESCRIPTIVE_TABLE, MANIFEST_FILENAME, descriptive_settings,
    load_touch_inputs, run_descriptive_maps,
)
from analysis.rf_drivers.maps import contact_exposure_values
from analysis.rf_drivers.simulate import write_synthetic_dataset
from rf_drivers_fixtures import (
    COVERAGE_CUT, FEW_TOUCHES, FLAT_RATE, FLAT_SPIKES, SCAN_CUT, SMALL_FIELD, descriptive_specs,
)

FINGERTIP, WHOLE_HAND = "one finger tip", "whole hand"
SIZES = ("area_0.25", "area_0.5", "area_0.75", "area_eff")
WIDTHS = ("sigma_major", "sigma_minor", "sigma_along", "sigma_across")


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("rf_drivers_descriptive")
    config = load_config(write_synthetic_dataset(root, descriptive_specs(), load_config(DEFAULT_CONFIG_PATH)))
    # Fewer families than the shipped config: the direction x speed cells add nothing to these tests.
    layer = dataclasses.replace(config.descriptive_maps, cell_families=("gesture", "direction", "speed"))
    return dataclasses.replace(config, descriptive_maps=layer)


@pytest.fixture(scope="module")
def inputs(dataset):
    cache = {}

    def get(session_id):
        if session_id not in cache:
            maps, mesh, table = load_touch_inputs(dataset, session_id)
            cache[session_id] = (maps, mesh_geometry(mesh), table)
        return cache[session_id]
    return get


@pytest.fixture(scope="module")
def described(dataset, inputs):
    cache = {}

    def get(session_id):
        if session_id not in cache:
            maps, geometry, table = inputs(session_id)
            cells, rows, arrays = describe_session(
                session_id, maps, table, geometry, dataset.descriptive_maps, descriptive_settings(dataset),
                statistics={"W": maps.values}, with_intervals=False)
            cache[session_id] = (pd.DataFrame(cells), pd.DataFrame(rows), arrays)
        return cache[session_id]
    return get


def primary(rows, contactor, subset):
    selected = rows[(rows["variant"] == PRIMARY_VARIANT) & (rows["contactor"] == contactor)
                    & (rows["subset"] == subset)]
    assert len(selected) and selected["descriptor"].is_unique
    return selected.set_index("descriptor")


# ------------------------------------------------------------------------------ neural against contact
def test_untuned_noise_free_neuron_gives_the_contact_exposure_map(described):
    """A constant firing rate: the neural map is that rate times the contact-exposure map."""
    cells, rows, arrays = described(FLAT_RATE)
    for contactor in (FINGERTIP, WHOLE_HAND):
        table = primary(rows, contactor, "stroke")
        ratio = table["neural_value"]["peak_hz"] / table["contact_value"]["peak_hz"]
        assert ratio == pytest.approx(35.0, rel=1e-6)                 # background 5 Hz + 30 Hz, fully pressed
        log_ratio = table["log_ratio"].dropna()
        assert set(SIZES + WIDTHS + ("elongation",)) <= set(log_ratio.index)
        assert np.abs(log_ratio).max() < 1e-6
        difference = table["difference"].dropna()
        assert np.abs(difference).max() < 1e-4
        assert (table["neural_censor_kind"].dropna() == table["contact_censor_kind"].dropna()).all()
        prefix = f"{contactor}|stroke|"
        np.testing.assert_array_equal(arrays[prefix + "neural_region"], arrays[prefix + "contact_region"])
        support = arrays[prefix + "support"]
        # 1e-6: the "untuned" field of the generator is a Gaussian 1e5 mm wide, flat to that order.
        np.testing.assert_allclose(arrays[prefix + "neural"][support], 35.0 * arrays[prefix + "contact"][support],
                                   rtol=1e-6)
    # What an untuned neuron "has" on the skin is the contact pattern: hundreds of mm2 of it.
    assert primary(rows, FINGERTIP, "stroke")["neural_value"]["area_0.5"] > 300.0


def test_untuned_neuron_with_poisson_spikes_stays_near_the_contact_map_without_matching_it(described):
    """With Poisson spikes the neural map of an untuned neuron is the contact-exposure map plus noise.

    Its region is then close to the contact region but not equal to it (here within a factor of two), and
    nothing in the comparison alone says whether a departure is noise: that is what the surrogate null
    (``analysis.rf_drivers.stationarity_null``) is for.
    """
    _, rows, _ = described(FLAT_SPIKES)
    table = primary(rows, FINGERTIP, "stroke")
    assert table["contact_value"]["area_0.5"] > 100.0
    assert 0.0 < abs(table["log_ratio"]["area_0.5"]) < np.log(2.0)
    assert 0.0 < abs(table["log_ratio"]["area_eff"]) < np.log(2.0)


def test_field_smaller_than_the_contactor_is_mapped_at_the_size_of_the_contactor(described):
    """Planted field SD 1.5 mm, contactor radius 5 mm: the map shows the footprint, not the field."""
    _, rows, _ = described(SMALL_FIELD)
    table = primary(rows, FINGERTIP, "all")
    planted_area = 2 * np.pi * 1.5 ** 2 * np.log(2.0)                # 9.8 mm2 above half of the peak
    footprint_area = np.pi * 5.0 ** 2
    assert table["neural_value"]["area_0.5"] > 5.0 * planted_area
    assert 0.6 * footprint_area < table["neural_value"]["area_0.5"] < 1.4 * footprint_area
    planted_width = 0.466 * 1.5                                       # second-moment width above the half level
    assert table["neural_value"]["sigma_across"] > 2.0 * planted_width
    # It is still far smaller than what contact alone draws, and centred on it.
    assert table["log_ratio"]["area_0.5"] < -1.0
    assert table["difference"]["centroid_neural_to_contact_mm"] < 4.0
    # A larger contactor draws a larger map of the same field.
    hand = primary(rows, WHOLE_HAND, "all")
    assert hand["neural_value"]["area_0.5"] > 1.5 * table["neural_value"]["area_0.5"]


def test_field_cut_by_the_scan_edge_is_a_lower_bound(described):
    _, rows, _ = described(SCAN_CUT)
    for subset in ("all", "stroke", "tap"):
        table = primary(rows, FINGERTIP, subset)
        for name in SIZES:
            # A lower bound when the scan cuts the region; indeterminate when its top lies on the cut itself.
            kind, reason = table["neural_censor_kind"][name], table["neural_reason"][name]
            assert (kind, reason) in (("right", "scan_truncated"), ("indeterminate", "peak_on_support_edge")), (
                subset, name, kind, reason)
        for name in WIDTHS + ("elongation",):
            assert table["neural_censor_kind"][name] == "indeterminate", (subset, name)
        assert table["neural_value"]["frac_area_in_scan_edge_band"] > 0.2
        assert table["difference_kind"]["area_0.5"] == "indeterminate"   # the contact map is cut as well


def test_field_cut_by_the_coverage_edge_is_a_lower_bound(described):
    _, rows, _ = described(COVERAGE_CUT)
    table = primary(rows, FINGERTIP, "stroke")
    for name in ("area_0.5", "area_eff") + WIDTHS:
        assert table["neural_censor_kind"][name] == "right", name
        assert table["neural_reason"][name] == "region_on_support_edge"
        assert table["neural_edge_share"][name] >= 0.10 and table["neural_edge_share_scan"][name] == 0.0
    assert table["neural_censor_kind"]["elongation"] == "indeterminate"
    # The contact-exposure region lies inside the coverage: the comparison is then a bound, and says so.
    assert table["difference_kind"]["area_0.5"] in ("lower_bound", "indeterminate")


# ------------------------------------------------------------------------------ cells
def test_cells_never_pool_contactors_and_follow_the_touch_labels(dataset, inputs):
    maps, _, table = inputs(SMALL_FIELD)
    cells = {(c.contactor, c.subset): c for c in build_cells(table, maps, dataset.descriptive_maps.cell_families)}
    rows = touch_rows_of_table(table, maps)
    for contactor in (FINGERTIP, WHOLE_HAND):
        mine = set(rows[(table["contactor_instructed"] == contactor).to_numpy()].tolist())
        assert set(cells[(contactor, "all")].touch_rows.tolist()) == mine
        for (name, subset), cell in cells.items():
            if name == contactor:
                assert set(cell.touch_rows.tolist()) <= mine
    fingertip = {subset: cell for (name, subset), cell in cells.items() if name == FINGERTIP}
    assert sorted(fingertip) == sorted(["all", "tap", "stroke", "stroke_proximal", "stroke_distal",
                                        "stroke_speed_3", "stroke_speed_18"])
    assert (fingertip["all"].n_touches, fingertip["tap"].n_touches, fingertip["stroke"].n_touches) == (120, 24, 96)
    assert fingertip["stroke_proximal"].n_touches + fingertip["stroke_distal"].n_touches == 96
    assert fingertip["stroke_speed_3"].n_touches == 48 and fingertip["stroke_speed_3"].n_trials == 4
    assert fingertip["stroke"].n_trials == 8 and len(fingertip["stroke"].blocks) == 4
    assert fingertip["all"].family == "gesture" and fingertip["stroke_speed_18"].family == "speed"
    assert (WHOLE_HAND, "tap") not in cells                             # no such touch: no cell
    only_gesture = build_cells(table, maps, ("gesture",))
    assert {c.subset for c in only_gesture} == {"all", "tap", "stroke"}

    with pytest.raises(ValueError, match="do not hold the same touches"):
        build_cells(table.iloc[1:], maps, ("gesture",))
    with pytest.raises(ValueError, match="lists a touch twice"):
        build_cells(pd.concat([table, table.iloc[:1]]), maps, ("gesture",))


def test_cells_with_too_few_touches_or_trials_are_listed_and_not_described(dataset, described, inputs):
    cells, rows, arrays = described(FEW_TOUCHES)
    assert len(cells) > 0 and (cells["cell_status"] == CellStatus.TOO_FEW_TOUCHES.value).all()
    assert len(rows) == 0 and len(arrays) == 0
    assert cells["support_area_mm2"].isna().all() and (cells["n_touches"] < 20).all()

    maps, _, table = inputs(SMALL_FIELD)
    whole_hand_stroke = next(c for c in build_cells(table, maps, ("gesture",))
                             if (c.contactor, c.subset) == (WHOLE_HAND, "stroke"))
    layer = dataset.descriptive_maps
    assert cell_status(whole_hand_stroke, layer) is CellStatus.OK
    assert cell_status(whole_hand_stroke, dataclasses.replace(layer, cell_min_trials=3)) is CellStatus.TOO_FEW_TRIALS
    assert cell_status(whole_hand_stroke, dataclasses.replace(layer, cell_min_touches=25)) is CellStatus.TOO_FEW_TOUCHES


def test_sensitivity_variants_are_run_for_the_gesture_family_only(dataset, described):
    names = [v.name for v in variants(dataset.descriptive_maps)]
    assert names == ["primary", "smoothing_1mm", "smoothing_3mm", "floor_fixed_5", "floor_10pct"]
    _, rows, _ = described(SMALL_FIELD)
    by_family = rows.groupby("family")["variant"].unique().map(set)
    assert by_family["gesture"] == set(names)
    assert by_family["direction"] == {"primary"} and by_family["speed"] == {"primary"}
    table = rows[(rows["contactor"] == FINGERTIP) & (rows["subset"] == "all")].set_index(["variant", "descriptor"])
    # A lower touch floor can only enlarge the support, a higher one only shrink it.
    area = table["neural_value"].xs("support_area_mm2", level="descriptor")
    assert area["floor_fixed_5"] >= area["floor_10pct"] >= area["primary"]        # floors 5, 12 and 30 of 120
    floors = table["floor_touches"].xs("support_area_mm2", level="descriptor")
    assert (floors["floor_fixed_5"], floors["floor_10pct"], floors["primary"]) == (5, 12, 30)
    assert area["smoothing_1mm"] == area["primary"] == area["smoothing_3mm"]
    # More smoothing lowers the peak of a field narrower than the kernel.
    peak = table["neural_value"].xs("peak_hz", level="descriptor")
    assert peak["smoothing_1mm"] > peak["primary"] > peak["smoothing_3mm"]
    assert (rows["interval_kind"] == INTERVAL_NOT_REQUESTED).all()


def test_stroke_axis_of_a_session_is_the_direction_of_its_strokes(inputs):
    maps, geometry, table = inputs(SMALL_FIELD)
    axis = session_stroke_axis(table, maps, geometry)
    assert abs(axis.axis_chart[1]) > 0.999 and axis.coherence > 0.95      # the generator strokes along b
    assert axis.n_strokes == int((table["gesture"] == "stroke").sum())
    with pytest.raises(ValueError, match="no stroke with a footprint"):
        session_stroke_axis(table.assign(gesture="tap"), maps, geometry)


# ------------------------------------------------------------------------------ intervals
def test_block_resampling_follows_the_number_of_blocks(dataset, inputs):
    maps, geometry, table = inputs(SMALL_FIELD)
    cells = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}
    layer = dataset.descriptive_maps
    axis = session_stroke_axis(table, maps, geometry).axis_chart
    map_settings = variants(layer)[0].settings
    arguments = (maps, maps.values, contact_exposure_values(maps))
    tail = (geometry, axis, map_settings, descriptive_settings(dataset))

    def run(cell, config, seed=1):
        return block_interval(*arguments, cell, *tail, config, np.random.default_rng(seed))

    # Four stroke blocks: a leave-one-block-out range, one replicate per block.
    kind, n, columns = run(cells[(FINGERTIP, "stroke")], layer)
    assert (kind, n) == (INTERVAL_LEAVE_ONE_OUT, 4)
    area = columns["support_area_mm2"]
    assert area["neural_value_n_defined"] == 5 and area["neural_value_low"] <= area["neural_value_high"]
    assert columns["peak_hz"]["difference_n_defined"] == 0 and columns["peak_hz"]["difference_low"] is None
    assert columns["support_area_mm2"]["neural_value_high"] < 1.0001 * float(
        geometry.vertex_area_mm2.sum())

    # The same cell with the bootstrap allowed from four blocks: a percentile interval, reproducible.
    bootstrap = dataclasses.replace(layer, bootstrap_min_blocks=4, n_bootstrap=20, interval_min_defined_replicates=2)
    kind, n, first = run(cells[(FINGERTIP, "stroke")], bootstrap)
    assert (kind, n) == (INTERVAL_BOOTSTRAP, 20)
    assert first == run(cells[(FINGERTIP, "stroke")], bootstrap)[2]
    assert first != run(cells[(FINGERTIP, "stroke")], bootstrap, seed=2)[2]
    assert first["support_area_mm2"]["neural_value_low"] <= first["support_area_mm2"]["neural_value_high"]
    assert first["support_area_mm2"]["neural_value_interval_status"] == "ok_conditional_on_uncensored_replicates"
    # The shipped minimum (100 uncensored replicates) cannot be met by 20 replicates: a status, no interval.
    starved = run(cells[(FINGERTIP, "stroke")], dataclasses.replace(layer, bootstrap_min_blocks=4, n_bootstrap=20))[2]
    assert starved["support_area_mm2"]["neural_value_low"] is None
    assert starved["support_area_mm2"]["neural_value_interval_status"] == "too_few_uncensored_replicates"
    assert starved["support_area_mm2"]["neural_value_n_defined"] == 20

    # One block: nothing, and it says so.
    assert run(cells[(WHOLE_HAND, "stroke")], layer) == (INTERVAL_NONE, 0, {})
    assert run(cells[(FINGERTIP, "tap")], layer) == (INTERVAL_NONE, 0, {})


def test_describe_session_refuses_inputs_that_do_not_belong_together(dataset, inputs):
    maps, geometry, table = inputs(SMALL_FIELD)
    layer, settings = dataset.descriptive_maps, descriptive_settings(dataset)
    with pytest.raises(ValueError, match="belong to"):
        describe_session(SCAN_CUT, maps, table, geometry, layer, settings, statistics={"W": maps.values},
                         with_intervals=False)
    with pytest.raises(ValueError, match="At least one statistic"):
        describe_session(SMALL_FIELD, maps, table, geometry, layer, settings, statistics={}, with_intervals=False)
    with pytest.raises(ValueError, match="not aligned"):
        describe_session(SMALL_FIELD, maps, table, geometry, layer, settings,
                         statistics={"W": maps.values[:-1]}, with_intervals=False)


# ------------------------------------------------------------------------------ config and run
@pytest.mark.parametrize("changes, message", [
    (dict(support_min_touches=0), "support_min_touches must be >= 1"),
    (dict(support_min_touch_fraction_sensitivity=[0.25, 0.1]), "repeated in its sensitivity list"),
    (dict(support_min_touch_fraction=1.0), "must be in \\[0, 1\\)"),
    (dict(near_floor_margin_touches=-1), "near_floor_margin_touches"),
    (dict(peak_quantile=0.0), "peak_quantile"),
    (dict(smoothing_sigma_sensitivity_mm=[2.0]), "not repeat smoothing_sigma_mm"),
    (dict(cell_families=["gesture", "shape"]), "unknown or repeated family"),
    (dict(cell_families=["gesture"], sensitivity_families=["direction"]), "not in cell_families"),
    (dict(cell_families=["gesture"], interval_families=["speed"]), "not in cell_families"),
    (dict(cell_families="gesture"), "must be a list of family names"),
    (dict(leave_one_out_min_blocks=2), "3 <= leave_one_out_min_blocks"),
    (dict(bootstrap_min_blocks=2), "3 <= leave_one_out_min_blocks"),
    (dict(n_bootstrap=5, interval_min_defined_replicates=2), "n_bootstrap must be >= 20"),
    (dict(interval_min_defined_replicates=500), "interval_min_defined_replicates must be between"),
    (dict(interval_level=1.5), "interval_level"),
    (dict(floor_fraction=0.0), "floor_fraction"),
])
def test_descriptive_map_config_refuses_invalid_values(dataset, changes, message):
    layer = dataset.descriptive_maps
    mapping = {name: (list(value) if isinstance(value, tuple) else value)
               for name, value in ((n, getattr(layer, n)) for n in DescriptiveMapConfig._KEYS)}
    mapping["cell_families"] = ["gesture", "direction", "speed", "direction_speed"]
    DescriptiveMapConfig.from_mapping(dict(mapping), "descriptive_maps")       # the unchanged mapping is valid
    mapping.update(changes)
    with pytest.raises(ValueError, match=message):
        DescriptiveMapConfig.from_mapping(mapping, "descriptive_maps")
    with pytest.raises(ValueError, match="missing"):
        DescriptiveMapConfig.from_mapping({k: v for k, v in mapping.items() if k != "seed"}, "descriptive_maps")


def test_run_writes_its_tables_under_the_output_folder_only(dataset):
    layer = dataclasses.replace(dataset.descriptive_maps, cell_families=("gesture",),
                                support_min_touch_fraction_sensitivity=(0.0,), smoothing_sigma_sensitivity_mm=(3.0,))
    config = dataclasses.replace(dataset, descriptive_maps=layer,
                                 session_touch_counts={sid: dataset.session_touch_counts[sid]
                                                       for sid in (SMALL_FIELD, FEW_TOUCHES)})
    before = {p for p in config.data_root.rglob("*") if p.is_file()}
    cells_path, table_path, maps_dir = run_descriptive_maps(config, overwrite=False, with_intervals=True,
                                                            n_workers=1)
    folder = config.output_dir(DESCRIPTIVE_DIRNAME)
    assert (cells_path, table_path) == (folder / DESCRIPTIVE_CELLS_TABLE, folder / DESCRIPTIVE_TABLE)
    written = {p for p in config.data_root.rglob("*") if p.is_file()} - before
    assert written and all(folder in p.parents for p in written)

    cells, rows = pd.read_csv(cells_path), pd.read_csv(table_path)
    assert set(cells["session_id"]) == {SMALL_FIELD, FEW_TOUCHES} and set(rows["session_id"]) == {SMALL_FIELD}
    assert set(rows["statistic"]) == {"W"}
    ok = cells[cells["cell_status"] == "ok"]
    assert len(ok) == 5 and set(ok["interval_kind"]) == {INTERVAL_LEAVE_ONE_OUT, INTERVAL_NONE}
    stroke = rows[(rows["contactor"] == FINGERTIP) & (rows["subset"] == "stroke") & (rows["variant"] == "primary")
                  & (rows["descriptor"] == "area_0.5")].iloc[0]
    assert stroke["interval_kind"] == INTERVAL_LEAVE_ONE_OUT and stroke["interval_n_replicates"] == 4
    assert stroke["neural_value_low"] <= stroke["neural_value"] * 1.5
    with np.load(maps_dir / f"{SMALL_FIELD}_descriptive_maps.npz") as arrays:
        keys = set(arrays.keys())
        assert f"{FINGERTIP}|all|neural" in keys and f"{WHOLE_HAND}|stroke|contact_region" in keys
        support = arrays[f"{FINGERTIP}|all|support"]
        assert np.isfinite(arrays[f"{FINGERTIP}|all|neural"][support]).all()
        assert np.isnan(arrays[f"{FINGERTIP}|all|neural"][~support]).all()
        assert arrays[f"{FINGERTIP}|all|neural_region"][int(arrays[f"{FINGERTIP}|all|neural_centroid_vertex"])]
    with np.load(maps_dir / f"{FEW_TOUCHES}_descriptive_maps.npz") as arrays:
        assert len(arrays.keys()) == 0
    with open(folder / MANIFEST_FILENAME, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert len(manifest["code"]["commit"]) == 40 and set(manifest["inputs"]) == {SMALL_FIELD, FEW_TOUCHES}
    assert all("size_bytes" in entry for entries in manifest["inputs"].values() for entry in entries)

    with pytest.raises(FileExistsError):
        run_descriptive_maps(config, overwrite=False, with_intervals=False, n_workers=1)
    with pytest.raises(ValueError, match="n_workers"):
        run_descriptive_maps(config, overwrite=True, with_intervals=False, n_workers=0)
    run_descriptive_maps(config, overwrite=True, with_intervals=False, n_workers=1)
    assert set(pd.read_csv(table_path)["interval_kind"]) == {INTERVAL_NOT_REQUESTED}


# ------------------------------------------------------------------------------ real data (opt-in)
@pytest.mark.rf_drivers_real_data
def test_real_session_maps_share_their_support_and_reproduce_the_stored_mean(real_data_config):
    """ST16-03 (88 touches): the unsmoothed 'all' map over every touch is the stored map's rebuild."""
    from analysis.rf_drivers.maps import MapSettings, descriptive_map
    from analysis.rf_drivers.parity import mean_over_touches, to_clean_mesh

    session_id = "2022-06-17_ST16-03"
    maps, mesh, table = load_touch_inputs(real_data_config, session_id)
    geometry = mesh_geometry(mesh)
    layer = real_data_config.descriptive_maps
    settings = MapSettings(support_min_touches=layer.support_min_touches,
                           support_min_touch_fraction=layer.support_min_touch_fraction,
                           smoothing_sigma_mm=layer.smoothing_sigma_mm,
                           smoothing_truncate=layer.smoothing_truncate, max_clean_to_raw_mm=layer.max_clean_to_raw_mm)
    everything = np.arange(maps.n_touches)
    neural = descriptive_map(maps, maps.values, everything, geometry, settings)
    rebuilt = to_clean_mesh(mean_over_touches(maps, everything), mesh)
    np.testing.assert_array_equal(neural.exposure, rebuilt.exposure)
    np.testing.assert_allclose(neural.raw[rebuilt.defined], rebuilt.values[rebuilt.defined], rtol=1e-12, atol=1e-12)
    contact = descriptive_map(maps, contact_exposure_values(maps), everything, geometry, settings)
    np.testing.assert_array_equal(neural.support, contact.support)
    assert 0.0 < np.nanmin(contact.smoothed) and np.nanmax(contact.smoothed) <= 1.0
    cells = build_cells(table, maps, layer.cell_families)
    assert sum(c.n_touches for c in cells if c.subset == "all") == maps.n_touches


# ------------------------------------------------------------------------------ floor, peak, sampling flag
def test_floor_is_the_larger_of_the_fixed_number_and_the_fraction_of_distinct_touches(dataset, inputs):
    from analysis.rf_drivers.maps import MapSettings, descriptive_map

    maps, geometry, table = inputs(SMALL_FIELD)
    cell = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}[(FINGERTIP, "stroke")]

    def build(fraction, rows=cell.touch_rows, minimum=5):
        return descriptive_map(maps, maps.values, rows, geometry, MapSettings(
            support_min_touches=minimum, support_min_touch_fraction=fraction, smoothing_sigma_mm=2.0,
            smoothing_truncate=3.0, max_clean_to_raw_mm=1.5))

    assert build(0.25).floor_touches == 24 and build(0.0).floor_touches == 5          # 96 strokes
    assert build(0.01).floor_touches == 5 and build(0.25, minimum=40).floor_touches == 40
    quarter, fixed = build(0.25), build(0.0)
    assert quarter.support.sum() < fixed.support.sum()
    assert quarter.distinct_exposure[quarter.support].min() >= 24
    np.testing.assert_array_equal(quarter.exposure, quarter.distinct_exposure)        # no touch repeated

    # Every touch drawn three times: three times the exposure, the same distinct touches, the same support.
    tripled = build(0.25, rows=np.tile(cell.touch_rows, 3))
    assert tripled.floor_touches == 24
    np.testing.assert_array_equal(tripled.exposure, 3 * quarter.exposure)
    np.testing.assert_array_equal(tripled.distinct_exposure, quarter.distinct_exposure)
    np.testing.assert_array_equal(tripled.support, quarter.support)
    np.testing.assert_allclose(tripled.smoothed[quarter.support], quarter.smoothed[quarter.support], rtol=1e-12)


def _plane_case(half_width=40.0):
    from analysis.rf_drivers.curvature import Surface, boundary_distance_mm
    from analysis.rf_drivers.synthetic_surfaces import make_patch

    patch = make_patch("plane", np.random.default_rng(0), half_width=half_width, pitch=1.0)
    surface = Surface(patch.points, patch.faces)
    return patch.chart_ab, surface, boundary_distance_mm(surface, patch.points)


def _peak_region(values, chart, surface, edge_distance, observed=None, **overrides):
    from analysis.rf_drivers.descriptors import describe_peak_region

    settings = dataclasses.replace(
        load_config(DEFAULT_CONFIG_PATH).descriptors.settings(floor_fraction=0.5, peak_quantile=0.98),
        background_rule="fixed", background_value_hz=0.0, background_quantile=None, max_floor_area_fraction=1.0,
        **overrides)
    observed = np.ones(len(values), dtype=bool) if observed is None else observed
    return describe_peak_region(values, observed, surface.vertex_area, chart, surface.edges, edge_distance, None,
                                settings)


@pytest.mark.parametrize("sd_mm", [1.5, 4.0])
def test_a_field_far_smaller_than_the_support_keeps_its_peak_and_its_area(sd_mm):
    """A field covering under 2 % of the support: a quantile peak would clip it (verifier: 5 Hz for 105 Hz)."""
    chart, surface, edge_distance = _plane_case()
    values = 100.0 * np.exp(-0.5 * (np.linalg.norm(chart, axis=1) / sd_mm) ** 2)
    description = _peak_region(values, chart, surface, edge_distance)
    true_area = 2 * np.pi * sd_mm ** 2 * np.log(2.0)
    assert true_area < 0.02 * surface.vertex_area.sum()
    assert description.peak_hz == pytest.approx(100.0, rel=0.1)
    assert description.value("area_0.5") == pytest.approx(true_area, rel=0.25)
    assert description.value("peak_quantile_hz") < 0.6 * description.peak_hz      # what the quantile would give
    assert description.value("larger_mass_component_elsewhere") == 0.0


def test_a_sharp_field_beside_a_broad_plateau_is_the_region_and_the_plateau_is_flagged():
    chart, surface, edge_distance = _plane_case()
    sharp = 100.0 * np.exp(-0.5 * (np.linalg.norm(chart - np.array([-20.0, 0.0]), axis=1) / 2.0) ** 2)
    plateau = 60.0 * (np.linalg.norm(chart - np.array([15.0, 0.0]), axis=1) < 14.0)
    description = _peak_region(sharp + plateau, chart, surface, edge_distance)
    assert description.peak_hz == pytest.approx(100.0, rel=0.05)
    assert chart[description.peak_vertex, 0] < -18.0
    assert description.value("area_0.5") == pytest.approx(2 * np.pi * 4.0 * np.log(2.0), rel=0.3)
    assert description.value("centroid_x_mm") == pytest.approx(-20.0, abs=0.5)
    assert description.value("n_satellites") == 1 and description.value("satellite_area_mm2") > 400.0
    assert description.value("larger_mass_component_elsewhere") == 1.0             # said, not acted on
    assert not (description.above_floor_mask & description.satellite_mask).any()


def test_level_regions_are_nested_whatever_the_map():
    chart, surface, edge_distance = _plane_case(half_width=30.0)
    rng = np.random.default_rng(3)
    for _ in range(8):
        values = np.zeros(len(chart))
        for _ in range(6):
            centre, sd, height = rng.uniform(-22, 22, 2), rng.uniform(1.5, 8.0), rng.uniform(10, 100)
            values += height * np.exp(-0.5 * (np.linalg.norm(chart - centre, axis=1) / sd) ** 2)
        description = _peak_region(values, chart, surface, edge_distance)
        assert description.value("area_0.75") <= description.value("area_0.5") <= description.value("area_0.25")
        masks = description.level_masks
        assert not (masks[0.75] & ~masks[0.5]).any() and not (masks[0.5] & ~masks[0.25]).any()
        assert masks[0.75][description.peak_vertex]
        np.testing.assert_array_equal(description.above_floor_mask, masks[0.5] & (values > 0.5 * description.peak_hz))


@pytest.mark.parametrize("inside_mm", [0.0, 0.5, 1.5])
def test_a_peak_within_the_margin_of_the_support_edge_makes_sizes_indeterminate(inside_mm):
    """The verifier's case: the maximum 0.5 to 2 mm inside the edge was a "lower bound" again (87.8 for 5.25)."""
    chart, surface, edge_distance = _plane_case()
    observed = chart[:, 0] < 0.0
    values = 50.0 * np.exp(-0.5 * (np.linalg.norm(chart - np.array([-inside_mm, 0.0]), axis=1) / 3.0) ** 2) + 2.0
    with_margin = _peak_region(values, chart, surface, edge_distance, observed=observed, peak_edge_margin_mm=2.0)
    for name in ("area_0.25", "area_0.5", "area_eff", "sigma_major"):
        record = with_margin.get(name)
        assert (record.censor_kind.value, record.reason.value) == ("indeterminate", "peak_on_support_edge"), name
    # Without the margin only a maximum on an edge vertex is caught; and a peak well inside is a value.
    far = 50.0 * np.exp(-0.5 * (np.linalg.norm(chart - np.array([-15.0, 0.0]), axis=1) / 3.0) ** 2) + 2.0
    assert _peak_region(far, chart, surface, edge_distance, observed=observed,
                        peak_edge_margin_mm=2.0).get("area_0.5").censor_kind.value == "none"
    inside = 50.0 * np.exp(-0.5 * (np.linalg.norm(chart - np.array([-3.0, 0.0]), axis=1) / 0.8) ** 2) + 2.0
    kinds = {margin: _peak_region(inside, chart, surface, edge_distance, observed=observed,
                                  peak_edge_margin_mm=margin).get("area_0.5").reason.value for margin in (0.0, 4.0)}
    assert kinds[4.0] == "peak_on_support_edge" and kinds[0.0] != "peak_on_support_edge"


def test_regions_on_the_least_sampled_skin_are_flagged(dataset, described):
    _, rows, _ = described(SMALL_FIELD)
    table = rows[(rows["contactor"] == FINGERTIP) & (rows["subset"] == "all") & (rows["descriptor"] == "area_0.5")]
    table = table.set_index("variant")
    for column in ("floor_touches", "neural_region_median_touches", "contact_region_median_touches",
                   "neural_region_near_floor", "contact_region_near_floor"):
        assert column in table.columns
    primary = table.loc["primary"]
    assert primary["floor_touches"] == 30                                 # a quarter of 120 touches
    assert primary["neural_region_median_touches"] >= primary["floor_touches"]
    margin = dataset.descriptive_maps.near_floor_margin_touches
    for side in ("neural", "contact"):
        assert bool(primary[f"{side}_region_near_floor"]) == bool(
            primary[f"{side}_region_median_touches"] <= primary["floor_touches"] + margin)
    # The field sits where the touches are aimed: its region is the best sampled skin, far above the floor.
    assert not primary["neural_region_near_floor"]


# ------------------------------------------------------------------------------ intervals and censoring
def test_interval_excludes_censored_replicates_counts_them_and_holds_the_estimate(dataset, inputs):
    maps, geometry, table = inputs(SMALL_FIELD)
    layer = dataset.descriptive_maps
    cells = {(c.contactor, c.subset): c for c in build_cells(table, maps, ("gesture",))}
    axis = session_stroke_axis(table, maps, geometry).axis_chart
    contact = contact_exposure_values(maps)
    settings, map_settings = descriptive_settings(dataset), variants(layer)[0].settings
    cell = cells[(FINGERTIP, "stroke")]

    def run(descriptor_settings, config=layer):
        return block_interval(maps, maps.values, contact, cell, geometry, axis, map_settings, descriptor_settings,
                              config, np.random.default_rng(1))

    kind, n, columns = run(settings)
    assert (kind, n) == (INTERVAL_LEAVE_ONE_OUT, 4)
    from analysis.rf_drivers.describe import cell_maps
    from analysis.rf_drivers.maps import pair_rows
    full = cell_maps(maps, maps.values, contact, cell.touch_rows, geometry, axis, map_settings, settings)
    point = {row["descriptor"]: row for row in pair_rows(full.neural_description, full.contact_description)}
    for name in ("area_0.5", "sigma_major", "support_area_mm2"):
        assert {"interval_n_undefined", "interval_share_censored"} <= set(columns[name])
        assert columns[name]["interval_n_undefined"] == 0
        if point[name]["neural_censor_kind"] == "none" and columns[name]["neural_value_low"] is not None:
            # The range is around the estimate: it holds it.
            assert columns[name]["neural_value_low"] <= point[name]["neural_value"] <= columns[name][
                "neural_value_high"]
    assert columns["support_area_mm2"]["neural_value_n_defined"] == 5          # four replicates and the estimate

    # Every region declared censored (any share of its rim on the support edge counts): no replicate is a
    # plain value, so there is no interval, and the share says why.
    strict = dataclasses.replace(settings, censor_edge_share=1e-9, max_floor_area_fraction=1e-9)
    _, _, censored = run(strict)
    assert censored["area_0.5"]["interval_share_censored"] == 1.0
    assert censored["area_0.5"]["neural_value_n_defined"] == 0
    assert censored["area_0.5"]["neural_value_low"] is None and censored["area_0.5"]["log_ratio_low"] is None
    assert censored["support_area_mm2"]["neural_value_low"] is not None        # never censored: still has a range

    # Bootstrap: a block drawn several times does not lower the floor of distinct touches.
    bootstrap = dataclasses.replace(layer, bootstrap_min_blocks=4, n_bootstrap=20, interval_min_defined_replicates=2)
    kind, n, drawn = run(settings, bootstrap)
    assert (kind, n) == (INTERVAL_BOOTSTRAP, 20)
    assert drawn["area_0.5"]["interval_n_undefined"] + drawn["area_0.5"]["neural_value_n_defined"] <= 20
