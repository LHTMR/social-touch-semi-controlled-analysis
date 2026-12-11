"""Synthetic session specifications shared by the ``analysis.rf_drivers`` tests.

Small on purpose: about 1 000 vertices and 19 touches per session, so that a
session is generated in well under a second.
"""
from analysis.rf_drivers.simulate import GroundTruthRF, SessionSpec, TrialSpec

SYNTHETIC_SESSIONS = ("2030-01-01_ST91-01", "2030-01-01_ST91-02", "2030-01-02_ST92-01")

#: Sessions of the descriptive-layer tests (``descriptive_specs``).
FLAT_RATE, FLAT_SPIKES, SMALL_FIELD, SCAN_CUT, COVERAGE_CUT, FEW_TOUCHES = (
    "2030-02-01_ST94-01", "2030-02-01_ST94-02", "2030-02-01_ST94-03",
    "2030-02-02_ST95-01", "2030-02-02_ST95-02", "2030-02-02_ST95-03",
)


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
        iff_mode="rate", rate_dynamics="contact_locked", footprint="fixed_radius", touch_depth_log_sd=0.0,
        depth_dropout_fraction=0.05, seed=7,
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


# ----------------------------------------------------------------- descriptive layer
def descriptive_trials(n_per_trial=12, *, radius_mm=5.0, stroke_length_mm=24.0, with_taps=True, n_blocks=4):
    """Fingertip strokes at two instructed speeds in every block, a whole-hand block, and taps.

    Blocks 1 .. ``n_blocks`` hold fingertip strokes (3 then 18 cm/s, as the
    protocol orders speeds within a block); block ``n_blocks + 1`` holds
    whole-hand strokes and block ``n_blocks + 2`` fingertip taps.
    """
    def stroke(block, n, speed, instructed, contactor, radius):
        return TrialSpec(
            block_order_id=block, gesture="stroke", n_touches=n, speed_mm_s=speed, contactor_radius_mm=radius,
            max_depth_mm=5.0, stroke_length_mm=stroke_length_mm, tap_duration_s=None,
            speed_instructed_cm_s=instructed, contactor_instructed=contactor, force_instructed="light",
            n_no_contact_touches=0)

    trials = []
    for block in range(1, n_blocks + 1):
        trials.append(stroke(block, n_per_trial, 60.0, 3.0, "one finger tip", radius_mm))
        trials.append(stroke(block, n_per_trial, 180.0, 18.0, "one finger tip", radius_mm))
    trials.append(stroke(n_blocks + 1, n_per_trial, 90.0, 9.0, "whole hand", 1.6 * radius_mm))
    trials.append(stroke(n_blocks + 1, n_per_trial, 90.0, 9.0, "whole hand", 1.6 * radius_mm))
    if with_taps:
        for _ in range(2):
            trials.append(TrialSpec(
                block_order_id=n_blocks + 2, gesture="tap", n_touches=n_per_trial, speed_mm_s=150.0,
                contactor_radius_mm=radius_mm, max_depth_mm=5.0, stroke_length_mm=None, tap_duration_s=0.2,
                speed_instructed_cm_s=9.0, contactor_instructed="one finger tip", force_instructed="light",
                n_no_contact_touches=0))
    return tuple(trials)


def descriptive_specs():
    """Six plane sessions with a known relation between the neural and the contact-exposure map.

    * ``FLAT_RATE``: no spatial tuning (a field 1e5 mm wide), noise-free, strokes
      only: the firing rate is one constant, so the neural map is that constant
      times the contact-exposure map.
    * ``FLAT_SPIKES``: the same neuron with Poisson spikes.
    * ``SMALL_FIELD``: a field of SD 1.5 mm under a contactor of radius 5 mm.
    * ``SCAN_CUT``: a strip 9 mm to either side, the field centred 6 mm off its
      middle line: the scan edge cuts the field.
    * ``COVERAGE_CUT``: a field 10 mm wide across strokes that scatter by 1 mm:
      the coverage ends inside the field.
    * ``FEW_TOUCHES``: three touches per trial.
    """
    flat = GroundTruthRF(background_hz=5.0, peak_hz=30.0, centre_ab=(0.0, 0.0), sd_major_mm=1e5,
                         sd_minor_mm=1e5, angle_deg=0.0)
    common = dict(surface_half_width_mm=40.0, depth_dropout_fraction=0.0, touch_position_sd_mm=5.0,
                  site="back of the hand", site_afferents_sheet="Hand")
    return (
        make_spec(FLAT_RATE, "plane", rf=flat, trials=descriptive_trials(with_taps=False), seed=21, **common),
        make_spec(FLAT_SPIKES, "plane", rf=flat, trials=descriptive_trials(with_taps=False), iff_mode="spikes",
                  seed=22, **common),
        make_spec(SMALL_FIELD, "plane", trials=descriptive_trials(), seed=23,
                  rf=GroundTruthRF(background_hz=2.0, peak_hz=60.0, centre_ab=(0.0, 0.0), sd_major_mm=1.5,
                                   sd_minor_mm=1.5, angle_deg=0.0), **common),
        make_spec(SCAN_CUT, "plane", trials=descriptive_trials(), seed=24, surface_strip_half_width_mm=9.0,
                  rf=GroundTruthRF(background_hz=2.0, peak_hz=40.0, centre_ab=(6.0, 0.0), sd_major_mm=5.0,
                                   sd_minor_mm=5.0, angle_deg=0.0),
                  **{**common, "touch_position_sd_mm": 2.0}),
        make_spec(COVERAGE_CUT, "plane", trials=descriptive_trials(radius_mm=4.0, stroke_length_mm=30.0), seed=25,
                  rf=GroundTruthRF(background_hz=2.0, peak_hz=40.0, centre_ab=(0.0, 0.0), sd_major_mm=10.0,
                                   sd_minor_mm=3.0, angle_deg=0.0),
                  **{**common, "touch_position_sd_mm": 1.0}),
        make_spec(FEW_TOUCHES, "plane", trials=descriptive_trials(n_per_trial=3, n_blocks=1), seed=26, **common),
    )
