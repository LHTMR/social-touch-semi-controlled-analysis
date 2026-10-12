"""Synthetic session specifications shared by the ``analysis.rf_drivers`` tests.

Small on purpose: about 1 000 vertices and 19 touches per session, so that a
session is generated in well under a second.
"""
from analysis.rf_drivers.simulate import GroundTruthRF, SessionSpec, TrialSpec

SYNTHETIC_SESSIONS = ("2030-01-01_ST91-01", "2030-01-01_ST91-02", "2030-01-02_ST92-01")


def make_trials():
    """Four trials: slow and fast fingertip strokes, a whole-hand stroke trial, a tap trial."""
    def stroke(block, n, speed, radius, depth, instructed, contactor, force, n_no_contact=0):
        return TrialSpec(
            block_order_id=block, gesture="stroke", n_touches=n, speed_mm_s=speed, contactor_radius_mm=radius,
            max_depth_mm=depth, stroke_length_mm=20.0, tap_duration_s=None, speed_instructed_cm_s=instructed,
            contactor_instructed=contactor, force_instructed=force, n_no_contact_touches=n_no_contact)

    return (
        stroke(1, 4, 40.0, 4.0, 5.0, 3.0, "one finger tip", "light"),
        stroke(1, 4, 160.0, 4.0, 5.0, 18.0, "one finger tip", "moderate"),
        stroke(2, 4, 80.0, 7.0, 6.0, 9.0, "whole hand", "strong", n_no_contact=1),
        TrialSpec(
            block_order_id=2, gesture="tap", n_touches=5, speed_mm_s=150.0, contactor_radius_mm=4.0,
            max_depth_mm=5.0, stroke_length_mm=None, tap_duration_s=0.3, speed_instructed_cm_s=9.0,
            contactor_instructed="one finger tip", force_instructed="light", n_no_contact_touches=1),
    )


def make_spec(session_id, surface_kind, **overrides):
    """A small synthetic session; keyword arguments replace fields of the spec."""
    fields = dict(
        session_id=session_id, unit_type="SAI", site="thumb", site_afferents_sheet="Digit I",
        surface_kind=surface_kind, surface_radius_mm=10.0, saddle_second_radius_mm=40.0,
        surface_half_width_mm=24.0, surface_strip_half_width_mm=None, surface_pitch_mm=1.4,
        scan_noise_sd_mm=0.0,
        rf=GroundTruthRF(background_hz=4.0, peak_hz=40.0, centre_ab=(0.0, 0.0), sd_major_mm=6.0,
                         sd_minor_mm=4.0, angle_deg=90.0),
        trials=make_trials(), touch_position_sd_mm=2.0, response_lag_ms=0.0, depth_weight_alpha=1.0,
        iff_mode="rate", depth_dropout_fraction=0.05, seed=7,
    )
    fields.update(overrides)
    return SessionSpec(**fields)


def synthetic_specs():
    """Plane, 10 mm cylinder strip (a digit) and saddle; three unit types and sites."""
    return (
        make_spec(SYNTHETIC_SESSIONS[0], "plane", seed=11),
        make_spec(SYNTHETIC_SESSIONS[1], "cylinder", unit_type="CT", site="middle finger",
                  site_afferents_sheet="Digit III", surface_strip_half_width_mm=11.0, seed=12),
        make_spec(SYNTHETIC_SESSIONS[2], "saddle", unit_type="SAII", site="purlicue",
                  site_afferents_sheet="Hand", surface_radius_mm=25.0, iff_mode="spikes", seed=13),
    )
