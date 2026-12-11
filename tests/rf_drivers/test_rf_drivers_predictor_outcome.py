"""Predictor x outcome layer on hand-built tables: every verdict, every difference kind, one summary line per row."""
import dataclasses
import json
import math

import matplotlib
import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from analysis.rf_drivers import predictor_outcome as po
from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.figures import FIGURE_FORMATS
from analysis.rf_drivers.flows import (
    DESCRIPTIVE_CELLS_TABLE, DESCRIPTIVE_DIRNAME, DESCRIPTIVE_TABLE, MANIFEST_FILENAME, NEURON_DIRNAME, NEURON_TABLE,
    SURROGATE_CELLS_TABLE, SURROGATE_DIRNAME, SURROGATE_TABLE,
)
from analysis.rf_drivers.predictor_outcome import Verdict
from analysis.rf_drivers.predictor_outcome_figures import SITE_MARKERS, confounding_figure, outcome_figure, site_markers
from analysis.rf_drivers.predictor_outcome_flow import (
    CONFOUNDING_PAIRS_TABLE, PREDICTOR_OUTCOME_DIRNAME, PREDICTOR_OUTCOME_FIGURES_DIRNAME, PREDICTOR_OUTCOME_SUMMARY,
    PREDICTOR_OUTCOME_TABLE, WITHIN_NEURON_TABLE, run_predictor_outcome,
)

FINGER, HAND = "one finger tip", "whole hand"
SESSIONS = tuple(f"2031-01-0{i}_ST9{i}-01" for i in range(1, 7))
N1, N2, N3, N4, N5, N6 = SESSIONS
OUTCOMES = {"peak_hz": "peak firing", "area_0.5": "area above half the peak", "area_eff": "effective area",
            "sigma_across": "width across the stroke", "sigma_major": "width along the long axis",
            "elongation": "elongation"}
UNITS = {"peak_hz": "Hz", "area_0.5": "mm2", "area_eff": "mm2", "sigma_across": "mm", "sigma_major": "mm",
         "elongation": "-"}
P, R, I, U = "none", "right", "indeterminate", "undefined"


@pytest.fixture(scope="module")
def settings():
    shipped = po.load_settings(po.DEFAULT_SETTINGS_PATH)
    return dataclasses.replace(
        shipped, outcomes=OUTCOMES, main_outcomes=("peak_hz", "area_0.5"), across_neuron_contactors=(FINGER,),
        across_neuron_subsets=("all",), contrast_speed_levels_cm_s=(3.0, 18.0), contrast_contactors=(FINGER, HAND),
        contrast_contactor_subsets=("all",))


def neuron_table():
    """Six neurons; type varies inside the thumb and inside each participant; N6 has no curvature at 8 mm."""
    frame = pd.DataFrame({
        "session_id": SESSIONS, "unit_name": [s.split("_")[1] for s in SESSIONS],
        "unit_type": ["SAI", "SAI", "CT", "CT", "SAII", "SAII"],
        "site": ["thumb", "thumb", "purlicue", "purlicue", "thumb", "purlicue"],
        "participant": ["P1", "P2", "P1", "P2", "P1", "P2"]})
    for tag, scale in (("r8", 1.0), ("r6", 1.1), ("r12", 0.9)):
        ok = np.array([True] * 5 + [tag != "r8"])
        k1 = scale * np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
        frame[f"rf_interior_status_{tag}"] = np.where(ok, "ok", "fewer_than_3_region_vertices_beyond_the_radius")
        frame[f"rf_k1_median_{tag}"] = np.where(ok, k1, np.nan)
        frame[f"rf_k2_median_{tag}"] = np.where(ok, -0.5 * k1, np.nan)
        frame[f"rf_curvedness_median_{tag}"] = np.where(ok, 0.8 * k1, np.nan)
    return frame


def _family(subset):
    return ("gesture" if subset in ("all", "tap", "stroke") else "speed" if "speed" in subset else "direction")


#: outcome -> session -> (value, kind) in the cell (FINGER, all).
ALL_CELL = {
    # ascends with curvature, no bound: tau = 1 on the five neurons with a curvature value
    "peak_hz": {N1: (10, P), N2: (20, P), N3: (30, P), N4: (40, P), N5: (50, P), N6: (60, P)},
    # one lower bound: tau between 0.4 and 1.0
    "area_0.5": {N1: (100, P), N2: (150, R), N3: (200, P), N4: (250, P), N5: (300, P), N6: (0, I)},
    # the CT level holds a bound and lies above SAI
    "area_eff": {N1: (1, P), N2: (2, P), N3: (5, R), N4: (6, P), N5: (7, P), N6: (8, P)},
    # two plain values and three bounds
    "sigma_across": {N1: (5, P), N2: (1, R), N3: (4, P), N4: (1, R), N5: (1, R), N6: (np.nan, U)},
    # usable in two thumb SAI and two purlicue CT only: type and site cannot be told apart
    "sigma_major": {N1: (1, P), N2: (2, P), N3: (3, P), N4: (4, P), N5: (0, I), N6: (0, I)},
    # three usable values in all
    "elongation": {N1: (1.5, P), N2: (1.2, P), N3: (2.0, P), N4: (1, I), N5: (1, I), N6: (1, I)},
}
#: peak_hz of the gesture cells: every kind of paired difference (stroke minus tap).
TAP = {N1: (10, P), N2: (10, P), N3: (30, R), N4: (5, R), N5: (7, I)}
STROKE = {N1: (15, P), N2: (12, R), N3: (20, P), N4: (9, R), N5: (8, P)}


def cell_tables():
    """(cell table, descriptor table) of the scenario; unnamed outcomes of a cell are plain 1.0."""
    cells, rows = [], []

    def add(session, contactor, subset, named, status="ok"):
        cells.append(dict(session_id=session, contactor=contactor, subset=subset, family=_family(subset),
                          cell_status=status))
        if status != "ok":
            return
        for outcome in OUTCOMES:
            value, kind = named.get(outcome, (1.0, P))
            for variant in ("primary", "smoothing_1mm"):
                rows.append(dict(session_id=session, contactor=contactor, subset=subset, family=_family(subset),
                                 variant=variant, statistic="W", descriptor=outcome, unit=UNITS[outcome],
                                 neural_value=float(value) + (variant != "primary"), neural_censor_kind=kind,
                                 neural_reason="valid" if kind == P else "region_on_support_edge"))

    for session in SESSIONS:
        add(session, FINGER, "all", {outcome: ALL_CELL[outcome][session] for outcome in OUTCOMES})
    for session in (N1, N2, N3, N4, N5):
        add(session, FINGER, "tap", {"peak_hz": TAP[session]})
        add(session, FINGER, "stroke", {"peak_hz": STROKE[session]})
    add(N6, FINGER, "tap", {}, status="too_few_touches")
    add(N6, FINGER, "stroke", {"peak_hz": (3, P)})
    for session in (N1, N2, N3):
        add(session, HAND, "all", {"peak_hz": (5, P)})
    for session in (N1, N2):
        add(session, FINGER, "stroke_speed_3", {"peak_hz": (4, P)})
        add(session, FINGER, "stroke_speed_18", {"peak_hz": (4, P)})
        add(session, FINGER, "stroke_proximal", {"peak_hz": (4, P), "elongation": (np.nan, U)})
        add(session, FINGER, "stroke_distal", {"peak_hz": (6, P)})
    return pd.DataFrame(cells), pd.DataFrame(rows)


def surrogate_tables():
    """Primary-domain surrogate rows for peak_hz and area_0.5 of the fingertip gesture cells of N1 .. N5."""
    cells, rows = [], []
    for index, session in enumerate((N1, N2, N3, N4, N5)):
        for subset in ("all", "tap", "stroke"):
            for primary in (True, False):
                cells.append(dict(session_id=session, contactor=FINGER, subset=subset, is_primary_domain=primary,
                                  surrogate_status="ok" if primary else "a_block_of_the_cell_is_too_short_for_the_minimum_shift"))
            for descriptor in ("peak_hz", "area_0.5"):
                for quantity in ("neural_value", "log_ratio"):
                    rows.append(dict(session_id=session, contactor=FINGER, subset=subset, descriptor=descriptor,
                                     quantity=quantity, is_primary_domain=True,
                                     null_validity="within_touch_stationarity",
                                     rank_p_above_05=bool(index % 2) if quantity == "neural_value" else True,
                                     p_rank=0.01 + (0.1 if index % 2 else 0.005) * index))
    cells.append(dict(session_id=N6, contactor=FINGER, subset="tap", is_primary_domain=True,
                      surrogate_status="cell_not_described"))
    cells.append(dict(session_id=N6, contactor=FINGER, subset="stroke", is_primary_domain=True,
                      surrogate_status="neural_trace_has_frames_without_a_frequency"))
    return pd.DataFrame(rows), pd.DataFrame(cells)


@pytest.fixture(scope="module")
def built(settings):
    neurons = neuron_table()
    cells, descriptors = cell_tables()
    predictors = po.build_predictors(neurons, settings, primary_radius_mm=8.0, sensitivity_radii_mm=(6.0, 12.0))
    cell_values = po.load_cell_values(cells, descriptors, list(OUTCOMES))
    surrogate = po.load_surrogate_table(*surrogate_tables())
    across, levels, values = po.across_neuron_rows(neurons, cell_values, predictors, settings)
    contrasts = po.within_neuron_contrasts(neurons, cell_values, surrogate, settings)
    table = po.predictor_outcome_table(across, po.within_neuron_rows(contrasts, settings))
    return dict(neurons=neurons, predictors=predictors, cell_values=cell_values, surrogate=surrogate, table=table,
                levels=pd.DataFrame(levels), values=pd.DataFrame(values), contrasts=contrasts)


def _row(table, outcome, predictor, **where):
    rows = table[(table["outcome"] == outcome) & (table["predictor"] == predictor)]
    for column, value in where.items():
        rows = rows[rows[column] == value]
    assert len(rows) == 1, f"{len(rows)} rows for {outcome} x {predictor} {where}"
    return rows.iloc[0]


# ------------------------------------------------------------------ settings
def test_shipped_settings_load_and_name_the_five_main_outcomes():
    shipped = po.load_settings(po.DEFAULT_SETTINGS_PATH)
    assert shipped.main_outcomes == ("area_0.5", "area_eff", "sigma_across", "elongation", "peak_hz")
    assert set(shipped.curvature_quantities) == set(po.CURVATURE_QUANTITIES)
    assert shipped.contrast_gesture == ("tap", "stroke") and shipped.min_plain_values == 4
    with pytest.raises(FileNotFoundError, match="settings not found"):
        po.load_settings(po.DEFAULT_SETTINGS_PATH.with_name("absent.yaml"))


def _raw_settings():
    return YAML(typ="safe").load(po.DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("change, message", [
    (lambda raw: raw.pop("outcomes"), "missing key"),
    (lambda raw: raw.update(extra=1), "unknown key"),
    (lambda raw: raw.update(outcomes=[1]), "must be a mapping"),
    (lambda raw: raw.update(outcomes={}), "is empty"),
    (lambda raw: raw.update(outcomes={"area_0.5": ""}), "non-empty string"),
    (lambda raw: raw.update(main_outcomes=["volume"]), "absent from outcomes"),
    (lambda raw: raw.update(main_outcomes="area_0.5"), "non-empty list of strings"),
    (lambda raw: raw.update(main_outcomes=["area_0.5", "area_0.5"]), "repeats an entry"),
    (lambda raw: raw["curvature_quantities"].update(torsion="x"), "unknown"),
    (lambda raw: raw.update(figure_curvature_quantity="torsion"), "not in curvature_quantities"),
    (lambda raw: raw["contrasts"].update(gesture=["tap"]), "must name two subsets"),
    (lambda raw: raw["contrasts"].update(extra=1), "unknown key"),
    (lambda raw: raw["contrasts"].update(speed_levels_cm_s=[3]), "at least two speeds"),
    (lambda raw: raw["contrasts"].update(speed_levels_cm_s=[3, "fast"]), "expected positive numbers"),
    (lambda raw: raw["contrasts"].update(speed_levels_cm_s=[9, 3]), "must ascend"),
    (lambda raw: raw["subset_words"].pop("stroke_speed_24"), "missing key"),
    (lambda raw: raw.update(min_plain_values=1), "at least 2"),
    (lambda raw: raw.update(min_signed_contrasts=True), "must be an integer"),
])
def test_settings_refuse_what_they_do_not_understand(change, message):
    raw = _raw_settings()
    change(raw)
    with pytest.raises(ValueError, match=message):
        po.PredictorOutcomeSettings.from_mapping(raw, "settings")


# ------------------------------------------------------------------ inputs
def test_predictors_from_the_neuron_table(settings):
    neurons = neuron_table()
    predictors = {p.name: p for p in po.build_predictors(neurons, settings, primary_radius_mm=8.0,
                                                         sensitivity_radii_mm=(6.0, 12.0))}
    assert len(predictors) == 3 + 3 * 5
    k1, mean, gauss = (predictors[f"rf_{name}_r8"] for name in ("k1_median", "mean_curv_of_medians",
                                                                 "gauss_curv_of_medians"))
    assert k1.is_primary and not predictors["rf_k1_median_r6"].is_primary and k1.unit == "1/mm"
    assert k1.values[N2] == pytest.approx(0.02) and math.isnan(k1.values[N6])          # status not ok: no value
    assert not math.isnan(predictors["rf_k1_median_r6"].values[N6])
    assert mean.values[N2] == pytest.approx((0.02 - 0.01) / 2) and gauss.values[N2] == pytest.approx(0.02 * -0.01)
    assert gauss.unit == "1/mm2" and "8 mm fit" in k1.label
    assert predictors["unit_type"].kind is po.PredictorKind.CATEGORICAL and predictors["site"].values[N3] == "purlicue"

    with pytest.raises(ValueError, match=r"no column\(s\) \['rf_k2_median_r12'\]"):
        po.build_predictors(neurons.drop(columns="rf_k2_median_r12"), settings, primary_radius_mm=8.0,
                            sensitivity_radii_mm=(6.0, 12.0))
    with pytest.raises(ValueError, match="repeats a session"):
        po.build_predictors(pd.concat([neurons, neurons.iloc[:1]]), settings, primary_radius_mm=8.0,
                            sensitivity_radii_mm=())
    broken = neurons.copy()
    broken.loc[0, "site"] = np.nan
    with pytest.raises(ValueError, match="without a value in 'site'"):
        po.build_predictors(broken, settings, primary_radius_mm=8.0, sensitivity_radii_mm=())
    broken = neurons.copy()
    broken.loc[0, "rf_k1_median_r8"] = np.nan
    with pytest.raises(ValueError, match="'ok' at 8 mm without a curvature value"):
        po.build_predictors(broken, settings, primary_radius_mm=8.0, sensitivity_radii_mm=())


def test_cell_values_are_the_primary_rows_and_incomplete_tables_raise():
    cells, descriptors = cell_tables()
    values = po.load_cell_values(cells, descriptors, list(OUTCOMES))
    assert values.get(N2, FINGER, "all", "area_0.5") == (150.0, "right", "region_on_support_edge")   # not the 1 mm variant
    assert values.get(N6, FINGER, "tap", "peak_hz") is None and not values.described(N6, FINGER, "tap")
    assert values.get(N6, HAND, "all", "peak_hz") is None                                            # no such cell
    assert values.units["area_0.5"] == "mm2" and values.family[(FINGER, "stroke_speed_3")] == "speed"

    def fails(message, cells=cells, descriptors=descriptors, outcomes=tuple(OUTCOMES)):
        with pytest.raises(ValueError, match=message):
            po.load_cell_values(cells, descriptors, list(outcomes))

    fails(r"cell table has no column\(s\) \['family'\]", cells=cells.drop(columns="family"))
    fails(r"descriptor table has no column\(s\) \['neural_censor_kind'\]",
          descriptors=descriptors.drop(columns="neural_censor_kind"))
    fails("cell table repeats", cells=pd.concat([cells, cells.iloc[:1]]))
    fails("unknown cell status", cells=cells.assign(cell_status=cells["cell_status"].replace("ok", "fine")))
    two_families = cells.copy()
    two_families.loc[0, "family"] = "speed"
    fails("belongs to two families", cells=two_families)
    fails("no primary row of outcome", outcomes=(*OUTCOMES, "volume"))
    fails("repeats a .* of the primary variant", descriptors=pd.concat([descriptors, descriptors.iloc[:1]]))
    no_kind = descriptors.copy()
    no_kind.loc[no_kind["descriptor"] == "elongation", "neural_censor_kind"] = np.nan
    fails(r"\['elongation'\] carry no censoring kind", descriptors=no_kind)
    fails("unknown censoring kind", descriptors=descriptors.assign(
        neural_censor_kind=descriptors["neural_censor_kind"].replace("right", "left")))
    not_finite = descriptors.copy()
    not_finite.loc[(not_finite["descriptor"] == "peak_hz") & (not_finite["variant"] == "primary"), "neural_value"] = np.nan
    fails("not a finite number", descriptors=not_finite)
    two_units = descriptors.copy()
    two_units.loc[two_units.index[0], "unit"] = "kHz"
    fails("expected one", descriptors=two_units)
    primary = descriptors["variant"] == "primary"
    first = (descriptors["session_id"] == N1) & (descriptors["subset"] == "tap")
    fails("has no primary row of outcome", descriptors=descriptors[~(first & (descriptors["descriptor"] == "peak_hz"))])
    fails("does not mark 'ok'", cells=cells[~((cells["session_id"] == N1) & (cells["subset"] == "tap"))])
    assert primary.sum() * 2 == len(descriptors)


def test_format_value():
    assert [po.format_value(516.4, "none"), po.format_value(459.2, "right"), po.format_value(1.0, "indeterminate"),
            po.format_value(np.nan, "undefined")] == ["516", ">=459", "indeterminate", "undefined"]
    with pytest.raises(ValueError, match="Unknown censoring kind"):
        po.format_value(1.0, "left")


# ------------------------------------------------------------------ confounding
def test_confounding_tables_say_what_can_be_separated():
    neurons = pd.DataFrame({
        "unit_name": list("abcde"),
        "unit_type": ["SAI", "SAI", "CT", "CT", "Field"],
        "site": ["thumb", "thumb", "thumb", "hand", "foot"],
        "participant": ["P1", "P1", "P2", "P2", "P3"]})
    crosstab, pairs = po.confounding_tables(neurons, ["unit_type", "site", "participant"])
    assert crosstab["n_neurons"].sum() == 5 and len(crosstab) == 4
    assert crosstab.loc[crosstab["n_neurons"] == 2, "units"].item() == "a, b"
    pairs = pairs.set_index(["predictor", "other"])
    type_site = pairs.loc[("unit_type", "site")]
    assert type_site["n_levels_at_a_single_level_of_other"] == 2                 # SAI and Field; CT is at two sites
    assert type_site["levels_at_a_single_level_of_other"] == "Field only at foot; SAI only at thumb"
    assert type_site["levels_of_other_where_predictor_varies"] == "thumb" and bool(type_site["separable"])
    # each participant has one type: type cannot be compared with the participant held fixed
    type_participant = pairs.loc[("unit_type", "participant")]
    assert not bool(type_participant["separable"]) and type_participant["levels_of_other_where_predictor_varies"] == "none"
    assert type_participant["n_levels_at_a_single_level_of_other"] == 3
    assert bool(pairs.loc[("site", "participant"), "separable"])                 # P2 was recorded at two sites
    assert len(pairs) == 6
    with pytest.raises(ValueError, match="at least two categorical predictors"):
        po.confounding_tables(neurons, ["unit_type"])
    with pytest.raises(ValueError, match=r"no column\(s\) \['nerve'\]"):
        po.confounding_tables(neurons, ["unit_type", "nerve"])


# ------------------------------------------------------------------ across neurons
def test_continuous_rows_give_the_interval_the_plain_tau_and_every_verdict(built):
    table = built["table"]
    k1 = "rf_k1_median_r8"
    peak = _row(table, "peak_hz", k1)
    assert (peak["n_neurons"], peak["n_plain"], peak["n_lower_bound"], peak["n_predictor_missing"]) == (6, 6, 0, 1)
    assert peak["tau_min"] == peak["tau_max"] == pytest.approx(1.0) and peak["n_tau_interval"] == 5
    assert peak["tau_plain"] == pytest.approx(1.0)
    assert peak["smallest_attainable_p"] == pytest.approx(2 / 120)
    assert peak["verdict"] == Verdict.DESCRIBE_ONLY.value                    # no lower bound: a plain description
    assert _row(table, "peak_hz", "rf_k1_median_r6")["n_predictor_missing"] == 0

    area = _row(table, "area_0.5", k1)
    assert (area["n_plain"], area["n_lower_bound"], area["n_indeterminate"], area["n_predictor_missing"]) == (4, 1, 1, 0)
    assert (area["tau_min"], area["tau_max"]) == (pytest.approx(0.4), pytest.approx(1.0))
    assert area["n_tau_plain"] == 4 and area["tau_plain"] == pytest.approx(1.0)
    assert area["tau_interval_kind"] == po.TAU_INTERVAL_KIND and area["statistic_kind"] == "kendall_tau_interval"
    assert area["verdict"] == Verdict.BOUNDED_ASSOCIATION.value
    # the same outcome against a curvature that orders the neurons the other way round
    assert _row(table, "area_0.5", "rf_k2_median_r8")["tau_max"] == pytest.approx(-0.4)

    width = _row(table, "sigma_across", k1)                                  # two plain values, three bounds
    assert (width["n_plain"], width["n_lower_bound"], width["n_undefined"]) == (2, 3, 1)
    assert width["tau_min"] < 0 < width["tau_max"] and width["n_tau_plain"] == 2
    assert width["verdict"] == Verdict.TOO_FEW_PLAIN.value

    shape = _row(table, "elongation", k1)                                    # three usable values in all
    assert shape["n_tau_interval"] == 3 and shape["tau_interval_status"] == "ok"
    assert shape["verdict"] == Verdict.TOO_FEW_PLAIN.value

    continuous = table[table["predictor_kind"] == "continuous"]
    assert set(continuous["level_listing"]) == {po.NOT_APPLICABLE} and continuous["sign_tail_two_sided"].isna().all()
    # a NaN tau always has a status that says why
    assert (continuous["tau_min"].isna() == (continuous["tau_interval_status"] != "ok")).all()
    assert (continuous["tau_plain"].isna() == (continuous["tau_plain_status"] != "ok")).all()
    assert (continuous["smallest_attainable_p"].isna()
            == (continuous["smallest_attainable_p_kind"] == po.SmallestPKind.NO_PLAIN_TAU.value)).all()


def test_categorical_rows_list_levels_relate_ranges_and_reach_every_verdict(built):
    table, levels = built["table"], built["levels"]
    peak = _row(table, "peak_hz", "unit_type")
    assert peak["level_listing"] == "CT: 30, 40 | SAI: 10, 20 | SAII: 50, 60"
    assert (peak["n_level_pairs"], peak["n_pairs_separated"], peak["n_pairs_overlap"]) == (3, 3, 0)
    assert peak["separated_pairs"] == "SAI < CT; CT < SAII; SAI < SAII" and peak["inseparable_from"] == "none"
    assert peak["smallest_attainable_p"] == pytest.approx(2 / math.comb(6, 2))
    assert peak["verdict"] == Verdict.DESCRIBE_ONLY.value                    # separated, but no bound involved
    assert math.isnan(peak["tau_min"]) and peak["tau_interval_status"] == po.NOT_APPLICABLE

    area = _row(table, "area_0.5", "unit_type")                              # SAI: 100, >=150
    assert area["level_listing"] == "CT: 200, 250 | SAI: 100, >=150 | SAII: 300, indeterminate"
    assert (area["n_pairs_separated"], area["n_pairs_undetermined"]) == (1, 2) and area["separated_pairs"] == "CT < SAII"
    assert area["verdict"] == Verdict.DESCRIBE_ONLY.value                    # SAII holds one usable value only

    bounded = _row(table, "area_eff", "unit_type")                           # CT: >=5, 6 above SAI: 1, 2
    assert "SAI < CT" in bounded["separated_pairs"] and bounded["verdict"] == Verdict.BOUNDED_ASSOCIATION.value

    confounded = _row(table, "sigma_major", "unit_type")                     # usable: thumb SAI x 2, purlicue CT x 2
    assert confounded["inseparable_from"] == "site" and confounded["verdict"] == Verdict.CONFOUNDED.value
    assert _row(table, "sigma_major", "site")["inseparable_from"] == "unit_type"
    assert _row(table, "sigma_major", "participant")["inseparable_from"] == "none"

    few = _row(table, "elongation", "unit_type")
    assert few["n_plain"] == 3 and few["verdict"] == Verdict.TOO_FEW_PLAIN.value
    assert few["n_levels"] == 3 and few["n_levels_with_values"] == 2 and few["n_level_pairs"] == 1

    sai = levels[(levels["outcome"] == "area_0.5") & (levels["predictor"] == "unit_type") & (levels["level"] == "SAI")].iloc[0]
    assert (sai["n_plain"], sai["n_lower_bound"], sai["values"]) == (1, 1, "100, >=150")
    assert sai["smallest_true_value_at_least"] == 100 and sai["largest_true_value_at_least"] == 150
    assert sai["largest_true_value_at_most"] == math.inf and sai["range_status"] == "ok"
    empty = levels[(levels["outcome"] == "elongation") & (levels["level"] == "SAII") & (levels["predictor"] == "unit_type")].iloc[0]
    assert empty["range_status"] == "a_group_has_no_usable_value" and math.isnan(empty["smallest_true_value_at_least"])


def test_a_level_holding_every_plain_value_leaves_no_split(settings):
    neurons = neuron_table().assign(unit_type="SAI")
    cells, descriptors = cell_tables()
    predictors = po.build_predictors(neurons, settings, primary_radius_mm=8.0, sensitivity_radii_mm=())
    table, _, values = po.across_neuron_rows(neurons, po.load_cell_values(cells, descriptors, list(OUTCOMES)),
                                             predictors, settings)
    row = _row(pd.DataFrame(table), "peak_hz", "unit_type")
    assert math.isnan(row["smallest_attainable_p"]) and row["smallest_attainable_p_kind"] == po.SmallestPKind.NO_SPLIT.value
    assert row["n_level_pairs"] == 0 and row["separated_pairs"] == "none"
    assert row["inseparable_from"] == "site; participant" and row["verdict"] == Verdict.CONFOUNDED.value
    assert len(values) == 6 * len(OUTCOMES) and {"rf_k1_median_r8", "unit_type"} <= set(pd.DataFrame(values).columns)
    with pytest.raises(ValueError, match="the settings name it"):
        po.across_neuron_rows(neurons, po.load_cell_values(cells, descriptors, list(OUTCOMES)), predictors,
                              dataclasses.replace(settings, across_neuron_contactors=("two finger pads",)))


# ------------------------------------------------------------------ within neurons
def test_surrogate_table_statuses_and_refusals(built):
    surrogate = built["surrogate"]
    assert surrogate.side(N1, FINGER, "tap", "peak_hz", True) == (po.SurrogateSide.OUTSIDE, pytest.approx(0.01))
    assert surrogate.side(N2, FINGER, "tap", "peak_hz", True)[0] is po.SurrogateSide.INSIDE
    status, p = surrogate.side(N1, FINGER, "tap", "area_eff", True)
    assert status is po.SurrogateSide.NO_DESCRIPTOR and math.isnan(p)
    assert surrogate.side(N1, FINGER, "stroke_speed_3", "peak_hz", True)[0] is po.SurrogateSide.NO_CELL
    assert surrogate.side(N6, FINGER, "stroke", "peak_hz", True)[0] is po.SurrogateSide.NOT_RUN
    assert surrogate.side(N6, FINGER, "tap", "peak_hz", False)[0] is po.SurrogateSide.SIDE_NOT_DESCRIBED
    null, cells = surrogate_tables()
    with pytest.raises(ValueError, match="holds no neural row of 'peak_hz'"):
        po.load_surrogate_table(null[~((null["session_id"] == N1) & (null["subset"] == "tap"))], cells).side(
            N1, FINGER, "tap", "peak_hz", True)
    for frame, message in ((null.drop(columns="p_rank"), r"no column\(s\) \['p_rank'\]"),
                           (null.assign(is_primary_domain="yes"), "surrogate table is not boolean"),
                           (null.assign(rank_p_above_05=1.0), "rank_p_above_05 of the surrogate table is not boolean"),
                           (null[null["quantity"] != "neural_value"], "holds no primary-domain row"),
                           (pd.concat([null, null.iloc[:1]]), "repeats a primary-domain neural row"),
                           (null.assign(p_rank=np.nan), "without a rank p"),
                           (null.assign(p_rank=0.5), "disagrees with its rank p"),
                           (null.assign(null_validity=np.where(null["subset"] == "tap", "trace_exchange", "other")),
                            "name 2 nulls")):
        with pytest.raises(ValueError, match=message):
            po.load_surrogate_table(frame, cells)
    with pytest.raises(ValueError, match="surrogate cell table is not boolean"):
        po.load_surrogate_table(null, cells.assign(is_primary_domain="yes"))
    with pytest.raises(ValueError, match="repeats a primary-domain cell"):
        po.load_surrogate_table(null, pd.concat([cells, cells[cells["is_primary_domain"]].iloc[:1]]))
    with pytest.raises(ValueError, match=r"no column\(s\) \['surrogate_status'\]"):
        po.load_surrogate_table(null, cells.drop(columns="surrogate_status"))


def test_contrast_definitions_cover_gesture_direction_speed_and_contactor(settings):
    contrasts = po.contrast_definitions(settings)
    assert [c.family for c in contrasts] == ["gesture", "direction", "speed"] * 2 + ["contactor"]
    gesture, speed, contactor = contrasts[0], contrasts[2], contrasts[-1]
    assert (gesture.cell_a, gesture.cell_b, gesture.level_a, gesture.level_b) == (
        (FINGER, "tap"), (FINGER, "stroke"), "taps", "strokes")
    assert (speed.cell_a[1], speed.cell_b[1]) == ("stroke_speed_3", "stroke_speed_18")
    assert (contactor.cell_a, contactor.cell_b, contactor.held_fixed) == ((FINGER, "all"), (HAND, "all"), "all touches")
    shipped = po.contrast_definitions(po.load_settings(po.DEFAULT_SETTINGS_PATH))
    assert len(shipped) == 3 * (1 + 1 + 10) + 3 * 3


def test_within_neuron_differences_follow_the_censoring_logic(built):
    contrasts = built["contrasts"]
    gesture = contrasts[(contrasts["contrast_family"] == "gesture") & (contrasts["contactor_a"] == FINGER)
                        & (contrasts["outcome"] == "peak_hz")].set_index("session_id")
    kinds = gesture["difference_kind"].to_dict()
    assert kinds == {N1: "plain", N2: "lower_bound", N3: "upper_bound",
                     N4: "indeterminate_difference_of_two_lower_bounds", N5: "indeterminate_a_side_is_indeterminate",
                     N6: "a_side_has_no_described_cell"}
    assert gesture["difference_b_minus_a"].to_dict() == pytest.approx(
        {N1: 5.0, N2: 2.0, N3: -10.0, N4: np.nan, N5: np.nan, N6: np.nan}, nan_ok=True)
    assert gesture["sign"].to_dict() == {N1: "positive", N2: "positive", N3: "negative", N4: "unknown",
                                         N5: "unknown", N6: "unknown"}
    assert gesture.loc[N6, "cell_status_a"] == "too_few_touches" and gesture.loc[N6, "censor_a"] == "cell_not_described"
    assert math.isnan(gesture.loc[N6, "value_a"]) and gesture.loc[N6, "value_b"] == 3.0
    assert (gesture.loc[N1, "null_side_a"], gesture.loc[N2, "null_side_b"]) == ("rank_p_le_05",
                                                                                "rank_p_above_05")
    assert gesture.loc[N6, "null_side_a"] == "side_has_no_described_cell"
    assert gesture.loc[N6, "null_side_b"] == "null_not_run_for_this_cell"
    hand = contrasts[(contrasts["contrast_family"] == "gesture") & (contrasts["contactor_a"] == HAND)]
    assert set(hand["difference_kind"]) == {"a_side_has_no_described_cell"}
    assert set(hand["cell_status_a"]) == {"no_touch_of_this_cell"}
    undefined = contrasts[(contrasts["contrast_family"] == "direction") & (contrasts["outcome"] == "elongation")
                          & (contrasts["session_id"] == N1) & (contrasts["contactor_a"] == FINGER)].iloc[0]
    assert undefined["difference_kind"] == "undefined_a_side_is_undefined"
    assert undefined["null_side_a"] == "cell_not_in_the_null_stage"
    assert len(contrasts) == 7 * 6 * len(OUTCOMES)


def test_within_neuron_rows_count_signs_and_state_the_tail_as_description(built):
    table = built["table"]
    gesture = _row(table, "peak_hz", "gesture", contactor=FINGER)
    assert gesture["predictor_label"] == "strokes minus taps" and gesture["held_fixed"] == f"contactor {FINGER}"
    assert (gesture["n_pairs_described"], gesture["n_side_not_described"], gesture["n_cell_not_described"]) == (5, 1, 1)
    assert (gesture["n_difference_plain"], gesture["n_difference_lower_bound"], gesture["n_difference_upper_bound"],
            gesture["n_difference_two_lower_bounds"]) == (1, 1, 1, 1)
    assert (gesture["n_plain"], gesture["n_lower_bound"], gesture["n_indeterminate"], gesture["n_undefined"]) == (1, 2, 2, 0)
    assert (gesture["n_positive"], gesture["n_negative"], gesture["n_zero"], gesture["n_sign_unknown"]) == (2, 1, 0, 2)
    assert gesture["sign_tail_two_sided"] == pytest.approx(1.0) and gesture["smallest_attainable_p"] == pytest.approx(0.25)
    assert (gesture["n_sides_with_null_p"], gesture["n_sides_rank_p_le_05"]) == (10, 6)
    assert gesture["verdict"] == Verdict.WITHIN_NEURON.value and gesture["subset"] == "tap vs stroke"

    direction = _row(table, "peak_hz", "direction", contactor=FINGER)       # two neurons, both positive
    assert (direction["n_positive"], direction["sign_tail_two_sided"]) == (2, pytest.approx(0.5))
    assert direction["verdict"] == Verdict.TOO_FEW_PLAIN.value
    speed = _row(table, "peak_hz", "speed", contactor=FINGER)               # 4 Hz at both speeds: zero differences
    assert (speed["n_zero"], speed["n_positive"], speed["n_negative"]) == (2, 0, 0)
    assert math.isnan(speed["sign_tail_two_sided"])
    assert speed["smallest_attainable_p_kind"] == po.SmallestPKind.NO_SIGNED_DIFFERENCE.value
    contactor = _row(table, "peak_hz", "contactor")
    assert contactor["contactor"] == f"{FINGER} vs {HAND}" and contactor["subset"] == "all"
    assert (contactor["n_pairs_described"], contactor["n_negative"]) == (3, 3)      # 5 Hz against 10, 20, 30
    assert contactor["sign_tail_two_sided"] == pytest.approx(0.25)
    assert contactor["verdict"] == Verdict.WITHIN_NEURON.value
    undefined = _row(table, "elongation", "direction", contactor=FINGER)
    assert undefined["n_undefined"] == 2 and undefined["n_sides_with_null_p"] == 0
    with pytest.raises(ValueError, match=r"no column\(s\) \['sign'\]"):
        po.within_neuron_rows(built["contrasts"].drop(columns="sign"), po.load_settings(po.DEFAULT_SETTINGS_PATH))


def test_the_table_holds_only_verdicts_of_the_closed_set_and_no_repeated_row(built):
    table = built["table"]
    assert set(table["verdict"]) == {verdict.value for verdict in Verdict}          # the scenario reaches all five
    assert len(table) == len(OUTCOMES) * (3 + 15) + len(OUTCOMES) * 7
    rows = table.to_dict("records")
    with pytest.raises(AssertionError, match="outside the closed set"):
        po.predictor_outcome_table([{**rows[0], "verdict": "significant"}], [])
    with pytest.raises(AssertionError, match="repeats a row"):
        po.predictor_outcome_table([rows[0], rows[0]], [])


# ------------------------------------------------------------------ summary
def test_summary_has_one_line_per_row_written_from_the_row(built):
    table = built["table"]
    text = po.summary_markdown(table, title_cell=(FINGER, "all"))
    body = text.split("## All rows: skin curvature under the RF", 1)[1]
    lines = [line for line in body.splitlines() if line.startswith("- ")]
    assert len(lines) == len(table)
    expected = {f"- {po.summary_line(row)}" for row in table.to_dict("records")}
    assert set(lines) == expected and len(expected) == len(table)                   # every row, each line distinct
    assert all(line.rstrip().endswith(".") and len(line) > 60 for line in lines)

    area = po.summary_line(_row(table, "area_0.5", "rf_k1_median_r8"))
    assert area == (
        "area above half the peak vs largest principal skin curvature under the RF (8 mm fit) (one finger tip, all): "
        "4 plain values, 1 lower bound, 1 indeterminate, 0 undefined; rank association (Kendall tau) between +0.40 "
        "and +1.00 on 5 values, depending on the unknown true values behind the lower bounds; on the 4 plain values "
        "alone tau = +1.00; smallest two-sided permutation p attainable with them 0.0833 "
        "(exact_2_over_n_factorial_no_ties); bounded association (the sign in this sample is the same whatever the "
        "true values behind the lower bounds; not a test).")
    peak = po.summary_line(_row(table, "peak_hz", "rf_k1_median_r8"))
    assert "1 neuron with a usable value but no predictor value left out" in peak
    assert "(Kendall tau) +1.00 on 5 values, none of them a lower bound" in peak and peak.endswith("describe only.")
    by_type = po.summary_line(_row(table, "sigma_major", "unit_type"))
    assert "by level: CT: 3, 4 | SAI: 1, 2 | SAII: indeterminate, indeterminate" in by_type
    assert "cannot be separated from: site" in by_type and by_type.endswith("not estimable, confounded.")
    assert "no test; the smallest two-sided p one level against the rest could reach" in by_type
    gesture = po.summary_line(_row(table, "peak_hz", "gesture", contactor=FINGER))
    assert gesture.startswith("peak firing, strokes minus taps (contactor one finger tip; cells: one finger tip, "
                              "tap vs stroke): both cells in 5 neurons of 6;")
    assert "indeterminate in 2 (of which 1 are two lower bounds)" in gesture
    assert "sign certain in 3: 2 positive, 1 negative (0 zero, 2 unknown)" in gesture
    assert "two-sided binomial tail of that count 1 (descriptive; smallest attainable with this many signs 0.25)" in gesture
    assert "6 of 10 sides with a rank p under the within touch stationarity null have p <= 0.05" in gesture
    assert "no sign count" in po.summary_line(_row(table, "peak_hz", "speed", contactor=FINGER))
    assert "no cell" not in text and "## Headline: main outcomes, contactor one finger tip, subset all" in text
    headline = text.split("## Headline", 1)[1].split("## All rows", 1)[0]
    assert headline.count("\n- ") == 2 * (3 + 5) + 2                               # two main outcomes; + tap vs stroke
    for words in ("describe only: ", "not estimable, confounded: ", "within-neuron contrast available: "):
        assert f"- {words}" in text

    # rows without numbers still get their line
    no_values = dict(_row(table, "elongation", "rf_k1_median_r8"))
    no_values.update(tau_interval_status="fewer_than_2_values", tau_plain_status="fewer_than_2_values",
                     n_cell_not_described=2)
    line = po.summary_line(no_values)
    assert "no rank association over the usable values (fewer_than_2_values)" in line
    assert "no tau on the plain values alone (fewer_than_2_values)" in line and "2 neurons without this cell" in line
    no_split = dict(_row(table, "peak_hz", "unit_type"))
    no_split["smallest_attainable_p_kind"] = po.SmallestPKind.NO_SPLIT.value
    assert "no test; no level splits the plain values" in po.summary_line(no_split)
    with pytest.raises(ValueError, match="Unknown predictor kind"):
        po.summary_line({**no_split, "predictor_kind": "ordinal"})
    with pytest.raises(ValueError, match="Unknown verdict"):
        po.summary_line({**no_split, "verdict": "significant"})
    with pytest.raises(ValueError, match=r"no column\(s\) \['verdict'\]"):
        po.summary_markdown(table.drop(columns="verdict"), title_cell=(FINGER, "all"))


# ------------------------------------------------------------------ figures
def _figure_inputs(built, outcome):
    values, contrasts = built["values"], built["contrasts"]
    mine = values[(values["outcome"] == outcome) & (values["contactor"] == FINGER) & (values["subset"] == "all")]
    gesture = contrasts[(contrasts["outcome"] == outcome) & (contrasts["contrast_family"] == "gesture")
                        & (contrasts["contactor_a"] == FINGER)]
    return mine, gesture


_FIGURE_WORDS = dict(outcome_label="area above half the peak", unit="mm2", curvature_column="rf_k1_median_r8",
                     curvature_label="largest principal skin curvature under the RF (8 mm fit)",
                     cell_words="all touches, contactor one finger tip", gesture_words=("taps", "strokes"),
                     contrast_cell_words="contactor one finger tip")


def test_outcome_figure_draws_every_mark_off_screen(built):
    assert matplotlib.get_backend().lower() == "agg"
    mine, _ = _figure_inputs(built, "area_0.5")
    _, gesture = _figure_inputs(built, "peak_hz")
    figure = outcome_figure(mine, gesture, **_FIGURE_WORDS)
    curvature, by_type, paired = figure.axes
    assert "5 of 6 neurons have a curvature value" in curvature.get_title() and "ST96-01" in curvature.get_title()
    assert curvature.get_ylabel() == "area above half the peak (mm2)" and "per metre" in curvature.get_xlabel()
    assert [tick.get_text() for tick in by_type.get_xticklabels()] == ["CT", "SAI", "SAII"]
    assert [tick.get_text() for tick in paired.get_xticklabels()] == ["taps", "strokes"]
    # joined: N1 plain-plain (solid), N2, N3, N4 with a bound (dashed); N5 has an indeterminate side, N6 no tap map
    assert "5 neurons have both maps,\n4 joined" in paired.get_title()
    styles = sorted(line.get_linestyle() for line in paired.get_lines() if len(line.get_xdata()) == 2
                    and line.get_xdata()[1] > 0.5 and line.get_linestyle() != ":")
    assert styles == ["-", "--", "--", "--"]
    arrows = [child for child in by_type.get_children() if getattr(child, "arrow_patch", None) is not None]
    assert len(arrows) == 1                                                  # one lower bound among the six
    hollow = [line for line in by_type.get_lines() if line.get_markerfacecolor() == "none"]
    assert len(hollow) == 1                                                  # one indeterminate value on the rug
    legend = [text.get_text() for text in figure.legends[0].get_texts()]
    assert {"thumb", "purlicue", "plain value"} <= set(legend) and any("lower bound" in text for text in legend)
    assert "description only (no test)" in figure._suptitle.get_text()
    matplotlib.pyplot.close(figure)
    no_unit = outcome_figure(*_figure_inputs(built, "elongation"), **{**_FIGURE_WORDS, "unit": "-",
                                                                     "outcome_label": "elongation"})
    assert no_unit.axes[0].get_ylabel() == "elongation (no unit)"
    matplotlib.pyplot.close(no_unit)


def test_outcome_figure_refuses_bad_tables(built):
    mine, gesture = _figure_inputs(built, "area_0.5")
    for values, contrasts, message in (
            (mine.drop(columns="site"), gesture, r"no column\(s\) \['site'\]"),
            (mine, gesture.drop(columns="censor_a"), r"no column\(s\) \['censor_a'\]"),
            (mine.iloc[:0], gesture, "No neuron has a described cell"),
            (pd.concat([mine, mine.iloc[:1]]), gesture, "appears twice"),
            (mine.assign(unit_type="RA"), gesture, "No colour for unit type"),
            (mine.assign(censor_kind="left"), gesture, "Unknown censoring kind"),
            (mine.assign(value=np.nan), gesture, "is not a finite number"),
            (mine.assign(site=[f"site {i}" for i in range(len(mine))]),
             gesture.assign(site=[f"place {i}" for i in range(len(gesture))]), "marker shapes")):
        with pytest.raises(ValueError, match=message):
            outcome_figure(values, contrasts, **_FIGURE_WORDS)
        matplotlib.pyplot.close("all")
    assert site_markers(["thumb", "hand", "thumb"]) == {"hand": SITE_MARKERS[0], "thumb": SITE_MARKERS[1]}


def test_confounding_figure_counts_the_empty_combinations(built):
    figure = confounding_figure(built["neurons"], {"unit_type": "neuron type", "site": "recording site",
                                                   "participant": "participant"})
    assert len(figure.axes) == 3
    assert figure.axes[0].get_title() == "neuron type by recording site: 2 of 6 combinations were not recorded"
    cells = [text.get_text() for text in figure.axes[0].texts]
    assert "2\nST91-01\nST92-01" in cells and len(cells) == 4
    assert "6 neurons" in figure._suptitle.get_text()
    matplotlib.pyplot.close(figure)
    with pytest.raises(ValueError, match="at least two categorical predictors"):
        confounding_figure(built["neurons"], {"unit_type": "neuron type"})
    with pytest.raises(ValueError, match=r"no column\(s\) \['nerve'\]"):
        confounding_figure(built["neurons"], {"unit_type": "neuron type", "nerve": "nerve"})


# ------------------------------------------------------------------ the stage end to end
@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    """Config and settings file of a run over the scenario's tables, written where the stages would write them."""
    root = tmp_path_factory.mktemp("rf_drivers_predictor_outcome")
    config = dataclasses.replace(load_config(DEFAULT_CONFIG_PATH), data_root=root,
                                 output_analysed_dir=root / "4_analysed - rf_drivers",
                                 session_touch_counts={session: 10 for session in SESSIONS})
    raw = YAML(typ="rt").load(po.DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    raw["outcomes"] = dict(OUTCOMES)
    raw["main_outcomes"] = ["peak_hz", "area_0.5", "elongation"]
    raw["across_neuron_contactors"] = [FINGER]
    settings_path = root / "predictor_outcome.yaml"
    with open(settings_path, "w", encoding="utf-8") as handle:
        YAML(typ="rt").dump(raw, handle)
    return config, settings_path


def _write_inputs(config, *, skip=()):
    cells, descriptors = cell_tables()
    null, surrogate_cells = surrogate_tables()
    for dirname, name, frame in ((DESCRIPTIVE_DIRNAME, DESCRIPTIVE_CELLS_TABLE, cells),
                                 (DESCRIPTIVE_DIRNAME, DESCRIPTIVE_TABLE, descriptors),
                                 (NEURON_DIRNAME, NEURON_TABLE, neuron_table()),
                                 (SURROGATE_DIRNAME, SURROGATE_TABLE, null),
                                 (SURROGATE_DIRNAME, SURROGATE_CELLS_TABLE, surrogate_cells)):
        if name in skip:
            continue
        config.output_dir(dirname).mkdir(parents=True, exist_ok=True)
        frame.to_csv(config.output_dir(dirname) / name, index=False)


def test_stage_writes_tables_summary_figures_and_manifest_in_its_own_folder(stage):
    config, settings_path = stage
    _write_inputs(config, skip=(SURROGATE_TABLE,))
    with pytest.raises(FileNotFoundError, match="run the stage 'stationarity' first"):
        run_predictor_outcome(config, settings_path, overwrite=False)
    _write_inputs(config)
    before = {path for path in config.data_root.rglob("*") if path.is_file()}
    written = run_predictor_outcome(config, settings_path, overwrite=False)
    new_files = {path for path in config.data_root.rglob("*") if path.is_file()} - before
    folder = config.output_dir(PREDICTOR_OUTCOME_DIRNAME)
    assert set(written) == new_files and len(written) == len(set(written))
    assert all(folder in path.parents for path in written)                        # nothing outside 90_predictor_outcome
    names = {path.name for path in written}
    assert {PREDICTOR_OUTCOME_TABLE, WITHIN_NEURON_TABLE, CONFOUNDING_PAIRS_TABLE, PREDICTOR_OUTCOME_SUMMARY,
            MANIFEST_FILENAME, "predictor_outcome_levels.csv", "neuron_outcome_values.csv",
            "confounding_crosstab.csv"} <= names
    figures = {path.name for path in written if path.parent.name == PREDICTOR_OUTCOME_FIGURES_DIRNAME}
    assert figures == {f"{stem}.{extension}" for extension in FIGURE_FORMATS
                       for stem in ("outcome_peak_hz", "outcome_area_0p5", "outcome_elongation",
                                    "confounding_type_site_participant")}
    assert all(path.stat().st_size > 5000 for path in written if path.suffix in (".png", ".pdf"))
    assert matplotlib.get_backend().lower() == "agg"

    table = pd.read_csv(folder / PREDICTOR_OUTCOME_TABLE)
    assert set(table["verdict"]) <= {verdict.value for verdict in Verdict}
    summary = (folder / PREDICTOR_OUTCOME_SUMMARY).read_text(encoding="utf-8")
    body = summary.split("## All rows: skin curvature under the RF", 1)[1]
    assert sum(line.startswith("- ") for line in body.splitlines()) == len(table)
    # the summary can be rebuilt from the table file alone
    assert po.summary_markdown(table, title_cell=(FINGER, "all")) == summary
    contrasts = pd.read_csv(folder / WITHIN_NEURON_TABLE)
    assert len(contrasts) == 6 * len(OUTCOMES) * len(po.contrast_definitions(po.load_settings(settings_path)))

    manifest = json.loads((folder / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["stage"] == PREDICTOR_OUTCOME_DIRNAME and len(manifest["code"]["commit"]) == 40
    assert len(manifest["inputs"]["tables"]) == 5 and all(len(e["sha256"]) == 64 for e in manifest["inputs"]["tables"])
    assert manifest["inputs"]["settings"][0]["path"] == str(settings_path)
    assert manifest["n_table_rows"] == len(table) and sum(manifest["verdict_counts"].values()) == len(table)
    assert "min_plain_values=4" in manifest["settings"]

    with pytest.raises(FileExistsError, match="overwrite is False"):
        run_predictor_outcome(config, settings_path, overwrite=False)
    again = run_predictor_outcome(config, settings_path, overwrite=True)
    assert set(again) == set(written)
    pd.testing.assert_frame_equal(pd.read_csv(folder / PREDICTOR_OUTCOME_TABLE), table)


def test_stage_refuses_a_neuron_table_that_does_not_match_the_config(stage, tmp_path):
    config, settings_path = stage
    _write_inputs(config)
    other = dataclasses.replace(config, session_touch_counts={session: 10 for session in SESSIONS[:5]})
    with pytest.raises(ValueError, match="The neuron table holds sessions"):
        run_predictor_outcome(other, settings_path, overwrite=True)
    neuron_path = config.output_dir(NEURON_DIRNAME) / NEURON_TABLE
    neuron_table().drop(columns="session_id").to_csv(neuron_path, index=False)
    with pytest.raises(ValueError, match=r"no column \['session_id'\]"):
        run_predictor_outcome(config, settings_path, overwrite=True)
    neuron_table().drop(columns="rf_interior_status_r8").to_csv(neuron_path, index=False)
    with pytest.raises(ValueError, match=r"no column\(s\) \['rf_interior_status_r8'\]"):
        run_predictor_outcome(config, settings_path, overwrite=True)
    neuron_table().to_csv(neuron_path, index=False)
    with pytest.raises(FileNotFoundError, match="data_root does not exist"):
        run_predictor_outcome(dataclasses.replace(config, data_root=tmp_path / "absent"), settings_path, overwrite=True)
    with pytest.raises(FileNotFoundError, match="settings not found"):
        run_predictor_outcome(config, tmp_path / "absent.yaml", overwrite=True)
