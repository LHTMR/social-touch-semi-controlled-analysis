"""Configuration of the touch-level encoding model.

One YAML file (``configs/rf_driver_encoding.yaml``) read with ruamel.yaml into
frozen dataclasses, by the rules of :mod:`analysis.rf_drivers.config`: every key
is required, every unknown key raises, nothing absent from the file is replaced
by a default in code. Data access (data root, folders, unit ranges) stays in
``configs/rf_driver_analysis.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML

from analysis.rf_drivers.config import (
    _require_exact_keys,
    _require_fraction,
    _require_int,
    _require_mapping,
    _require_non_negative,
    _require_number,
    _require_positive,
    _require_range,
    _require_str,
)

#: Canonical location of the config file (``src/analysis/rf_drivers/`` -> root).
DEFAULT_ENCODING_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[3] / "configs" / "rf_driver_encoding.yaml"
)


def _require_positive_int(value: object, where: str) -> int:
    number = _require_int(value, where)
    if number <= 0:
        raise ValueError(f"{where} must be > 0, got {number}.")
    return number


def _read(cls, mapping: object, where: str, readers: dict):
    """Build *cls* from *mapping*: exactly the keys of *readers*, each read by its reader."""
    mapping = _require_mapping(mapping, where)
    _require_exact_keys(mapping, tuple(readers), where)
    return cls(**{key: reader(mapping[key], f"{where}.{key}") for key, reader in readers.items()})


UNBRIDGEABLE_DROPOUT_RULES: tuple[str, ...] = ("exclude", "raise")


def _require_dropout_rule(value: object, where: str) -> str:
    rule = _require_str(value, where)
    if rule not in UNBRIDGEABLE_DROPOUT_RULES:
        raise ValueError(f"{where} must be one of {UNBRIDGEABLE_DROPOUT_RULES}, got {rule!r}.")
    return rule


@dataclass(frozen=True)
class FrameSettings:
    bin_width_ms: int
    min_contact_rows: int
    min_bins: int
    speed_reference_mm_s: float
    max_bridged_dropout_ms: int
    unbridgeable_dropout: str
    max_out_of_plane_rms_mm: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "FrameSettings":
        return _read(cls, mapping, where, {
            "bin_width_ms": _require_positive_int, "min_contact_rows": _require_positive_int,
            "min_bins": _require_positive_int, "speed_reference_mm_s": _require_positive,
            "max_bridged_dropout_ms": _require_positive_int,
            "unbridgeable_dropout": _require_dropout_rule,
            "max_out_of_plane_rms_mm": _require_positive,
        })


@dataclass(frozen=True)
class PenaltySD:
    """Standard deviations of the Gaussian priors (quadratic penalties)."""

    block_offset_mm: float
    block_log_gain: float
    width_slope: float
    gain_covariate: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "PenaltySD":
        return _read(cls, mapping, where, {
            "block_offset_mm": _require_positive, "block_log_gain": _require_positive,
            "width_slope": _require_positive, "gain_covariate": _require_positive,
        })


def _require_lag_grid(value: object, where: str) -> tuple[int, ...]:
    if isinstance(value, (str, dict)) or not hasattr(value, "__len__") or len(value) < 3:
        raise ValueError(f"{where} must be a list of at least 3 lags in ms, got {value!r}.")
    grid = tuple(_require_int(v, f"{where}[{i}]") for i, v in enumerate(value))
    if grid[0] < 0 or any(b <= a for a, b in zip(grid[:-1], grid[1:])):
        raise ValueError(f"{where} must be non-negative and strictly increasing, got {grid}.")
    return grid


@dataclass(frozen=True)
class ModelSettings:
    lag_grid_ms: tuple[int, ...]
    width_bounds_mm: tuple[float, float]
    smear_bounds_ms: tuple[float, float]
    baseline_bounds_hz: tuple[float, float]
    theta_bound_deg: float
    centre_margin_mm: float
    displacement_bound_mm: float
    log_gain_bound: float
    penalty_sd: PenaltySD

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "ModelSettings":
        settings = _read(cls, mapping, where, {
            "lag_grid_ms": _require_lag_grid, "width_bounds_mm": _require_range,
            "smear_bounds_ms": _require_range, "baseline_bounds_hz": _require_range,
            "theta_bound_deg": _require_positive, "centre_margin_mm": _require_non_negative,
            "displacement_bound_mm": _require_positive, "log_gain_bound": _require_positive,
            "penalty_sd": PenaltySD.from_mapping,
        })
        for name in ("width_bounds_mm", "smear_bounds_ms", "baseline_bounds_hz"):
            if getattr(settings, name)[0] <= 0:
                raise ValueError(f"{where}.{name} must be strictly positive (it is used on a log scale).")
        if settings.theta_bound_deg > 45.0:
            raise ValueError(f"{where}.theta_bound_deg above 45 would swap the along and across axes.")
        return settings


@dataclass(frozen=True)
class FitSettings:
    n_starts: int
    start_centre_jitter_mm: float
    start_log_jitter: float
    max_iterations: int
    function_tolerance: float
    profile_function_tolerance: float
    scaling_step: float
    gradient_tolerance: float
    max_loglik_gap_between_starts: float
    max_width_relative_gap: float
    bound_tolerance: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "FitSettings":
        settings = _read(cls, mapping, where, {
            "n_starts": _require_positive_int, "start_centre_jitter_mm": _require_positive,
            "start_log_jitter": _require_positive, "max_iterations": _require_positive_int,
            "function_tolerance": _require_positive, "profile_function_tolerance": _require_positive,
            "scaling_step": _require_positive, "gradient_tolerance": _require_positive,
            "max_loglik_gap_between_starts": _require_positive,
            "max_width_relative_gap": _require_positive, "bound_tolerance": _require_positive,
        })
        if settings.n_starts < 2:
            raise ValueError(f"{where}.n_starts must be >= 2: the convergence rule compares two starts.")
        if settings.profile_function_tolerance < settings.function_tolerance:
            raise ValueError(f"{where}.profile_function_tolerance must be >= function_tolerance.")
        return settings


@dataclass(frozen=True)
class IdentifiabilitySettings:
    hessian_step: float
    max_se_log_width: float
    max_se_width_slope: float
    max_se_lag_loglik_drop: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "IdentifiabilitySettings":
        return _read(cls, mapping, where, {
            "hessian_step": _require_positive, "max_se_log_width": _require_positive,
            "max_se_width_slope": _require_positive, "max_se_lag_loglik_drop": _require_positive,
        })


@dataclass(frozen=True)
class InferenceSettings:
    block_bootstrap_min_blocks: int
    leave_one_block_out_min_blocks: int
    n_bootstrap: int
    min_usable_refit_share: float
    n_reference: int
    reference_central_mass: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "InferenceSettings":
        settings = _read(cls, mapping, where, {
            "block_bootstrap_min_blocks": _require_positive_int,
            "leave_one_block_out_min_blocks": _require_positive_int,
            "n_bootstrap": _require_positive_int, "min_usable_refit_share": _require_fraction,
            "n_reference": _require_positive_int,
            "reference_central_mass": _require_fraction,
        })
        if not 2 <= settings.leave_one_block_out_min_blocks < settings.block_bootstrap_min_blocks:
            raise ValueError(
                f"{where}: need 2 <= leave_one_block_out_min_blocks < block_bootstrap_min_blocks.")
        return settings


@dataclass(frozen=True)
class DiagnosticSettings:
    residual_cell_mm: float
    residual_min_expected: float
    residual_z_threshold: float
    inadequate_patch_mm2: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "DiagnosticSettings":
        return _read(cls, mapping, where, {
            "residual_cell_mm": _require_positive, "residual_min_expected": _require_positive,
            "residual_z_threshold": _require_positive, "inadequate_patch_mm2": _require_positive,
        })


@dataclass(frozen=True)
class LagSettings:
    """Lag analyses (model-free position map, model profile, hill adequacy)."""

    grid_ms: tuple[int, ...]
    map_cell_mm: float
    map_prior_spikes: float
    map_iterations: int
    n_folds: int
    min_spikes: int
    min_strokes: int
    min_criterion_drop: float
    max_within_drop_width_ms: float
    n_bootstrap: int
    n_model_bootstrap: int

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "LagSettings":
        settings = _read(cls, mapping, where, {
            "grid_ms": _require_lag_grid, "map_cell_mm": _require_positive,
            "map_prior_spikes": _require_positive, "map_iterations": _require_positive_int,
            "n_folds": _require_positive_int, "min_spikes": _require_positive_int,
            "min_strokes": _require_positive_int, "min_criterion_drop": _require_positive,
            "max_within_drop_width_ms": _require_positive,
            "n_bootstrap": _require_positive_int, "n_model_bootstrap": _require_positive_int,
        })
        steps = {b - a for a, b in zip(settings.grid_ms[:-1], settings.grid_ms[1:])}
        if len(steps) != 1:
            raise ValueError(f"{where}.grid_ms must be evenly spaced, got {settings.grid_ms}.")
        if settings.n_folds < 2:
            raise ValueError(f"{where}.n_folds must be >= 2.")
        return settings


@dataclass(frozen=True)
class GateTruth:
    width_along_mm: float
    width_across_mm: float
    theta_deg: float
    lag_ms: int
    baseline_hz: float
    trial_log_gain_sd: float
    block_log_gain_sd: float
    block_offset_sd_mm: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "GateTruth":
        return _read(cls, mapping, where, {
            "width_along_mm": _require_positive, "width_across_mm": _require_positive,
            "theta_deg": _require_number, "lag_ms": _require_int, "baseline_hz": _require_positive,
            "trial_log_gain_sd": _require_non_negative, "block_log_gain_sd": _require_non_negative,
            "block_offset_sd_mm": _require_non_negative,
        })


@dataclass(frozen=True)
class GatePlanted:
    recovery_slope: float
    smear_ms: float
    block_gain_drop: float
    block_shift_mm: float
    direction_offset_mm: float
    direction_lag_ms: int
    hotspot_separation_mm: float
    hotspot_second_amplitude: float
    across_slope: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "GatePlanted":
        return _read(cls, mapping, where, {
            "recovery_slope": _require_number, "smear_ms": _require_positive,
            "block_gain_drop": _require_fraction, "block_shift_mm": _require_positive,
            "direction_offset_mm": _require_number, "direction_lag_ms": _require_int,
            "hotspot_separation_mm": _require_positive, "hotspot_second_amplitude": _require_positive,
            "across_slope": _require_number,
        })


@dataclass(frozen=True)
class GateCriteria:
    null_max_rejection_per_neuron: float
    null_max_rejection_pooled: float
    recovery_median_range: tuple[float, float]
    smear_max_abs_median_slope: float
    direction_lag_tolerance_ms: float
    direction_offset_tolerance_mm: float
    shape_min_flag_rate: float
    detectable_spread_factor: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "GateCriteria":
        return _read(cls, mapping, where, {
            "null_max_rejection_per_neuron": _require_fraction,
            "null_max_rejection_pooled": _require_fraction,
            "recovery_median_range": _require_range, "smear_max_abs_median_slope": _require_positive,
            "direction_lag_tolerance_ms": _require_positive,
            "direction_offset_tolerance_mm": _require_positive,
            "shape_min_flag_rate": _require_fraction, "detectable_spread_factor": _require_positive,
        })


def _require_session_list(value: object, where: str) -> tuple[str, ...]:
    if isinstance(value, (str, dict)) or not hasattr(value, "__len__"):
        raise ValueError(f"{where} must be a list of session ids, got {value!r}.")
    sessions = tuple(_require_str(v, f"{where}[{i}]") for i, v in enumerate(value))
    if len(set(sessions)) != len(sessions):
        raise ValueError(f"{where} holds duplicates: {sessions}.")
    return sessions


@dataclass(frozen=True)
class GateSettings:
    truth: GateTruth
    planted: GatePlanted
    criteria: GateCriteria
    excluded_sessions: tuple[str, ...]
    wall_time_cap_hours: float
    min_spikes_for_centre: int

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "GateSettings":
        return _read(cls, mapping, where, {
            "truth": GateTruth.from_mapping, "planted": GatePlanted.from_mapping,
            "criteria": GateCriteria.from_mapping, "excluded_sessions": _require_session_list,
            "wall_time_cap_hours": _require_positive, "min_spikes_for_centre": _require_positive_int,
        })


def _require_scenario_names(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"{where} must be a non-empty list of scenario names.")
    names = tuple(_require_str(item, f"{where}[{index}]") for index, item in enumerate(value))
    if len(set(names)) != len(names):
        raise ValueError(f"{where} repeats a scenario: {names}.")
    return names


@dataclass(frozen=True)
class LagSupportSettings:
    """Thresholds of the ``supported`` column of the effective-latency table."""

    min_ok_share: float
    max_sd_supported_ms: float
    max_sd_weak_ms: float
    no_shift_scenarios: tuple[str, ...]
    min_range_share: float
    min_range_coverage: float

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "LagSupportSettings":
        settings = _read(cls, mapping, where, {
            "min_ok_share": _require_number, "max_sd_supported_ms": _require_positive,
            "max_sd_weak_ms": _require_positive, "no_shift_scenarios": _require_scenario_names,
            "min_range_share": _require_number, "min_range_coverage": _require_number,
        })
        if not settings.max_sd_supported_ms < settings.max_sd_weak_ms:
            raise ValueError(f"{where}: need max_sd_supported_ms < max_sd_weak_ms.")
        for name in ("min_ok_share", "min_range_share", "min_range_coverage"):
            if not 0.0 < getattr(settings, name) <= 1.0:
                raise ValueError(f"{where}.{name} must be in (0, 1], got {getattr(settings, name)}.")
        return settings


@dataclass(frozen=True)
class EncodingConfig:
    """Everything the encoding model, its inference and its gate read from the file."""

    frames: FrameSettings
    model: ModelSettings
    fit: FitSettings
    identifiability: IdentifiabilitySettings
    inference: InferenceSettings
    diagnostics: DiagnosticSettings
    lag: LagSettings
    lag_support: LagSupportSettings
    gate: GateSettings
    seed: int

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "EncodingConfig":
        config = _read(cls, mapping, where, {
            "frames": FrameSettings.from_mapping, "model": ModelSettings.from_mapping,
            "fit": FitSettings.from_mapping, "identifiability": IdentifiabilitySettings.from_mapping,
            "inference": InferenceSettings.from_mapping, "diagnostics": DiagnosticSettings.from_mapping,
            "lag": LagSettings.from_mapping, "lag_support": LagSupportSettings.from_mapping,
            "gate": GateSettings.from_mapping, "seed": _require_int,
        })
        if config.seed < 0:
            raise ValueError(f"{where}.seed must be >= 0, got {config.seed}.")
        step = config.frames.bin_width_ms
        for lag in (config.gate.truth.lag_ms, config.gate.planted.direction_lag_ms):
            if lag not in config.model.lag_grid_ms:
                raise ValueError(
                    f"{where}: gate lag {lag} ms is not on model.lag_grid_ms {config.model.lag_grid_ms}.")
        if step < 1:
            raise ValueError(f"{where}.frames.bin_width_ms must be >= 1.")
        return config


def load_encoding_config(config_path: Path) -> EncodingConfig:
    """Read *config_path* (YAML, ruamel round-trip) into an :class:`EncodingConfig`."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Encoding-model config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = YAML(typ="rt").load(handle)
    return EncodingConfig.from_mapping(raw, str(config_path))
