"""Synthetic sessions and helpers shared by the encoding-model tests.

A session is a plane patch with three stroke blocks (fingertip, whole hand,
fingertip), each running three instructed speed levels in ascending order, as
the real protocol does. The trajectories come from the package's generator;
the spikes of most tests are then drawn from the encoding model itself, so that
the planted parameters are known exactly.
"""
from dataclasses import dataclass, replace

import numpy as np
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, load_encoding_config
from analysis.rf_drivers.encoding_model import SmearMode, build_encoding_data, build_layout
from analysis.rf_drivers.encoding_synthetic import write_series_with_contact_location
from analysis.rf_drivers.io.stroke_frames import build_stroke_frames, read_stroke_series
from analysis.rf_drivers.io.touch_table import load_touch_table
from analysis.rf_drivers.simulate import GroundTruthRF, SessionSpec, TrialSpec, simulate_session

ENCODING_SESSION = "2030-02-01_ST93-01"
TEST_LAG_GRID_MS = (0, 10, 20, 30, 40)
GENERATOR_LAG_MS = 30.0
GENERATOR_SD_ALONG_MM = 8.0
GENERATOR_SD_ACROSS_MM = 5.0
#: (instructed level cm/s, contactor speed mm/s, strokes per trial)
LEVELS = ((3.0, 30.0, 6), (9.0, 90.0, 10), (18.0, 180.0, 14))
FORCES = ("light", "moderate", "strong")


def encoding_trials(n_blocks=3, levels=LEVELS, stroke_length_mm=50.0):
    """Blocks of stroke trials, speeds ascending inside each block; block 2 is whole hand."""
    trials = []
    for block in range(1, n_blocks + 1):
        hand = block == 2
        for position, (instructed, speed, n_touches) in enumerate(levels):
            trials.append(TrialSpec(
                block_order_id=block, gesture="stroke", n_touches=n_touches, speed_mm_s=speed,
                contactor_radius_mm=7.0 if hand else 4.0, max_depth_mm=6.0 if hand else 5.0,
                stroke_length_mm=stroke_length_mm, tap_duration_s=None, speed_instructed_cm_s=instructed,
                contactor_instructed="whole hand" if hand else "one finger tip",
                force_instructed=FORCES[(position + block) % 3], n_no_contact_touches=0))
    # One tap trial, so that the series holds a gesture the frame table must leave out.
    trials.append(TrialSpec(
        block_order_id=1, gesture="tap", n_touches=3, speed_mm_s=150.0, contactor_radius_mm=4.0,
        max_depth_mm=5.0, stroke_length_mm=None, tap_duration_s=0.3, speed_instructed_cm_s=9.0,
        contactor_instructed="one finger tip", force_instructed="light", n_no_contact_touches=0))
    return tuple(trials)


def encoding_spec(**overrides):
    fields = dict(
        session_id=ENCODING_SESSION, unit_type="SAI", site="thumb", site_afferents_sheet="Digit I",
        surface_kind="plane", surface_radius_mm=10.0, saddle_second_radius_mm=40.0,
        surface_half_width_mm=52.0, surface_strip_half_width_mm=None, surface_pitch_mm=2.5,
        scan_noise_sd_mm=0.0,
        rf=GroundTruthRF(background_hz=0.5, peak_hz=250.0, centre_ab=(0.0, 0.0),
                         sd_major_mm=GENERATOR_SD_ALONG_MM, sd_minor_mm=GENERATOR_SD_ACROSS_MM, angle_deg=90.0),
        trials=encoding_trials(), touch_position_sd_mm=4.0, response_lag_ms=GENERATOR_LAG_MS,
        depth_weight_alpha=1.0, iff_mode="spikes", rate_dynamics="contact_locked", footprint="fixed_radius",
        touch_depth_log_sd=0.0, depth_dropout_fraction=0.0, seed=21,
    )
    fields.update(overrides)
    return SessionSpec(**fields)


def light_settings(**fit_overrides):
    """The repository's encoding config with a shorter lag grid (faster fits)."""
    settings = load_encoding_config(DEFAULT_ENCODING_CONFIG_PATH)
    settings = replace(settings, model=replace(settings.model, lag_grid_ms=TEST_LAG_GRID_MS))
    if fit_overrides:
        settings = replace(settings, fit=replace(settings.fit, **fit_overrides))
    return settings


def frames_from_spec(spec, folder, settings):
    """Generate *spec*, write its series with contact locations, read it back through the loaders."""
    session = simulate_session(spec)
    csv_path = write_series_with_contact_location(session, folder / f"{spec.session_id}_series_augmented.csv")
    ranges = load_config(DEFAULT_CONFIG_PATH).plausible_ranges
    touch_table = load_touch_table(
        csv_path, session_id=spec.session_id, expected_n_touches=len(session.touches),
        contact_depth_range_mm=ranges.contact_depth_mm, contact_area_range_mm2=ranges.contact_area_mm2,
        hand_speed_range_mm_s=ranges.hand_speed_mm_s, iff_range_hz=ranges.iff_hz,
        touch_duration_range_s=ranges.touch_duration_s)
    series = read_stroke_series(csv_path)
    frames = build_stroke_frames(series, session_id=spec.session_id, settings=settings.frames,
                                 touch_table=touch_table)
    return session, csv_path, touch_table, series, frames


def planted_vector(layout, data, **values):
    """Generating parameters: field at the centre of the strokes, 8 x 5 mm, 250 Hz peak, 1 Hz baseline.

    Keyword arguments replace entries by name (optimiser units). The penalised
    terms default to zero, where the penalty has its minimum.
    """
    box = data.position_box
    x = np.zeros(layout.size)
    ix = layout.index
    x[ix["mu_u"]] = 0.5 * (box[0] + box[1]) + 1.5
    x[ix["mu_v"]] = 0.5 * (box[2] + box[3]) - 1.0
    x[ix["ln_su0"]], x[ix["ln_sv0"]] = np.log(8.0), np.log(5.0)
    x[ix["ln_b"]] = np.log(1.0)
    x[layout.span("g", layout.n_cells)] = np.log(250.0)
    if layout.smear is SmearMode.FREE:
        x[ix["ln_T"]] = np.log(0.002)
    for name, value in values.items():
        x[ix[name]] = value
    return x


def encoding_data(frames, settings):
    return build_encoding_data(frames, settings.model.lag_grid_ms)


def layout_of(data, settings, smear):
    return build_layout(data.covariates, settings.model, data.position_box, smear)


@dataclass(frozen=True)
class EncodingCase:
    """One generated session read back through the loaders."""

    spec: object
    session: object
    csv_path: object
    touch_table: object
    series: object
    frames: object
    settings: object
    data: object


_CASES: dict = {}


def build_case(name, folder, spec, settings):
    """Generate (once per test session) the case *name*."""
    if name not in _CASES:
        session, csv_path, touch_table, series, frames = frames_from_spec(spec, folder, settings)
        _CASES[name] = EncodingCase(spec=spec, session=session, csv_path=csv_path, touch_table=touch_table,
                                    series=series, frames=frames, settings=settings,
                                    data=encoding_data(frames, settings))
    return _CASES[name]


@pytest.fixture(scope="session")
def encoding_case(tmp_path_factory):
    """Three blocks, three speed levels, two contactors; spikes from the package generator."""
    return build_case("main", tmp_path_factory.mktemp("rf_drivers_encoding"), encoding_spec(), light_settings())
