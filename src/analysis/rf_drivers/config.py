"""Configuration of the RF driver analysis foundation layer.

One YAML file (``configs/rf_driver_analysis.yaml``) read with ruamel.yaml into
frozen dataclasses. Every key is required and every unknown key raises: a value
that is absent from the file is never replaced by a default in code.

The data root lives in that file and nowhere in ``src``. Paths that the file
gives as relative are relative to ``data_root`` (the convention of
``neuron_summary_xlsx`` in the DAG config).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from analysis.pipeline.data_root_paths import resolve_data_root_setting, resolve_under_data_root
from typing import Mapping, Sequence

from ruamel.yaml import YAML

from analysis.pipeline.output_dirs import (
    SPATIAL_BUILD_RESPONSE_FIELDS,
    SPATIAL_MAP_SINGLE_TOUCH,
    SPATIAL_PRECOMPUTE_SLIM_UV,
    TOUCH_COMPUTE_SERIES,
    TOUCH_PREPARE_SESSIONS,
)
from analysis.pipeline.shared_constants import (
    IFF_METRICS,
    NEURON_MODES,
    single_touch_npz_filename,
)
from analysis.rf_drivers.io.response_fields import SUPPORT_RULES

#: Canonical location of the config file (``src/analysis/rf_drivers/`` -> root).
DEFAULT_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[3] / "configs" / "rf_driver_analysis.yaml"
)

SINGLE_TOUCH_SUMMARY_FILENAME = "single_touch_rf_summary.json"


# ---------------------------------------------------------------------------
# Strict readers
# ---------------------------------------------------------------------------

def _require_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}.")
    return value


def _require_exact_keys(mapping: Mapping, expected: tuple[str, ...], where: str) -> None:
    keys = set(mapping)
    missing = sorted(set(expected) - keys)
    if missing:
        raise ValueError(f"{where} is missing key(s) {missing}.")
    unknown = sorted(keys - set(expected))
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}.")


def _require_str(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string, got {value!r}.")
    return str(value)


def _require_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number, got {value!r}.")
    return float(value)


def _require_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer, got {value!r}.")
    return int(value)


def _require_positive(value: object, where: str) -> float:
    number = _require_number(value, where)
    if not number > 0:
        raise ValueError(f"{where} must be > 0, got {number}.")
    return number


def _require_non_negative(value: object, where: str) -> float:
    number = _require_number(value, where)
    if not number >= 0:
        raise ValueError(f"{where} must be >= 0, got {number}.")
    return number


def _require_fraction(value: object, where: str) -> float:
    number = _require_number(value, where)
    if not 0 < number < 1:
        raise ValueError(f"{where} must lie strictly between 0 and 1, got {number}.")
    return number


def _require_peak_quantile(value: object, where: str) -> float:
    number = _require_number(value, where)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"{where} (peak_quantile) must be in (0, 1], got {number}.")
    return number


def _require_range(value: object, where: str) -> tuple[float, float]:
    if isinstance(value, (str, Mapping)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(f"{where} must be a [low, high] pair, got {value!r}.")
    low = _require_number(value[0], f"{where}[0]")
    high = _require_number(value[1], f"{where}[1]")
    if not low < high:
        raise ValueError(f"{where} must satisfy low < high, got [{low}, {high}].")
    return low, high


def _require_number_list(value: object, where: str) -> tuple[float, ...]:
    if isinstance(value, (str, Mapping)) or not hasattr(value, "__len__") or len(value) == 0:
        raise ValueError(f"{where} must be a non-empty list of numbers, got {value!r}.")
    numbers = tuple(_require_positive(v, f"{where}[{i}]") for i, v in enumerate(value))
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{where} holds duplicates: {numbers}.")
    return numbers


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlausibleRanges:
    """Inclusive ``(low, high)`` bounds a loader refuses to read past.

    They are unit checks, not outlier filters: a value outside its range means
    the column is not in the unit the code assumes, and the loader raises.
    """

    mesh_extent_mm: tuple[float, float]
    mesh_edge_median_mm: tuple[float, float]
    iff_hz: tuple[float, float]
    contact_depth_mm: tuple[float, float]
    contact_area_mm2: tuple[float, float]
    hand_speed_mm_s: tuple[float, float]
    touch_duration_s: tuple[float, float]

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "PlausibleRanges":
        mapping = _require_mapping(mapping, where)
        names = tuple(cls.__dataclass_fields__)
        _require_exact_keys(mapping, names, where)
        return cls(**{n: _require_range(mapping[n], f"{where}.{n}") for n in names})


@dataclass(frozen=True)
class CurvatureSettings:
    """Settings of the skin-curvature estimator (report 06, section 4)."""

    method: str
    degree: int
    neighbourhood: str
    primary_radius_mm: float
    sensitivity_radii_mm: tuple[float, ...]
    scale_ratio_radii_mm: tuple[float, ...]
    min_points: int
    max_snap_mm: float
    min_hint_cosine: float
    edge_band_mm: float

    _KEYS = (
        "method", "degree", "neighbourhood", "primary_radius_mm",
        "sensitivity_radii_mm", "scale_ratio_radii_mm", "min_points",
        "max_snap_mm", "min_hint_cosine", "edge_band_mm",
    )

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "CurvatureSettings":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)
        settings = cls(
            method=_require_str(mapping["method"], f"{where}.method"),
            degree=_require_int(mapping["degree"], f"{where}.degree"),
            neighbourhood=_require_str(mapping["neighbourhood"], f"{where}.neighbourhood"),
            primary_radius_mm=_require_positive(
                mapping["primary_radius_mm"], f"{where}.primary_radius_mm"),
            sensitivity_radii_mm=_require_number_list(
                mapping["sensitivity_radii_mm"], f"{where}.sensitivity_radii_mm"),
            scale_ratio_radii_mm=_require_number_list(
                mapping["scale_ratio_radii_mm"], f"{where}.scale_ratio_radii_mm"),
            min_points=_require_int(mapping["min_points"], f"{where}.min_points"),
            max_snap_mm=_require_positive(mapping["max_snap_mm"], f"{where}.max_snap_mm"),
            min_hint_cosine=_require_positive(
                mapping["min_hint_cosine"], f"{where}.min_hint_cosine"),
            edge_band_mm=_require_positive(mapping["edge_band_mm"], f"{where}.edge_band_mm"),
        )
        if settings.primary_radius_mm in settings.sensitivity_radii_mm:
            raise ValueError(
                f"{where}: primary_radius_mm {settings.primary_radius_mm} is also "
                f"listed in sensitivity_radii_mm {settings.sensitivity_radii_mm}."
            )
        if settings.primary_radius_mm not in settings.scale_ratio_radii_mm:
            raise ValueError(
                f"{where}: scale_ratio_radii_mm {settings.scale_ratio_radii_mm} must "
                f"contain primary_radius_mm {settings.primary_radius_mm}."
            )
        return settings


@dataclass(frozen=True)
class DescriptorConfig:
    """Thresholds of the map descriptors (``descriptors.DescriptorSettings``) and
    the pipeline's minimum-overlap support rule used as a labelled variant."""

    level_fractions: tuple[float, ...]
    floor_fraction: float
    peak_quantile: float
    peak_edge_margin_mm: float
    background_quantile: float
    censor_edge_share: float
    scan_edge_contact_mm: float
    scan_edge_band_mm: float
    scan_truncated_area_fraction: float
    max_floor_area_fraction: float
    orientation_min_elongation: float
    hotspot_persistence_fraction: float
    hotspot_min_basin_area_mm2: float
    #: A vertex is in the ``min_overlap`` support when at least this percentage
    #: of the subset's touches contacted it (the pipeline's ``min_overlap_pct``).
    support_min_overlap_pct: float

    _KEYS = (
        "level_fractions", "floor_fraction", "peak_quantile", "peak_edge_margin_mm", "background_quantile",
        "censor_edge_share",
        "scan_edge_contact_mm", "scan_edge_band_mm", "scan_truncated_area_fraction",
        "max_floor_area_fraction", "orientation_min_elongation",
        "hotspot_persistence_fraction", "hotspot_min_basin_area_mm2", "support_min_overlap_pct",
    )

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "DescriptorConfig":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)
        config = cls(
            level_fractions=_require_number_list(mapping["level_fractions"], f"{where}.level_fractions"),
            floor_fraction=_require_non_negative(mapping["floor_fraction"], f"{where}.floor_fraction"),
            peak_quantile=_require_peak_quantile(mapping["peak_quantile"], f"{where}.peak_quantile"),
            peak_edge_margin_mm=_require_non_negative(
                mapping["peak_edge_margin_mm"], f"{where}.peak_edge_margin_mm"),
            background_quantile=_require_non_negative(
                mapping["background_quantile"], f"{where}.background_quantile"),
            censor_edge_share=_require_positive(mapping["censor_edge_share"], f"{where}.censor_edge_share"),
            scan_edge_contact_mm=_require_non_negative(
                mapping["scan_edge_contact_mm"], f"{where}.scan_edge_contact_mm"),
            scan_edge_band_mm=_require_positive(mapping["scan_edge_band_mm"], f"{where}.scan_edge_band_mm"),
            scan_truncated_area_fraction=_require_positive(
                mapping["scan_truncated_area_fraction"], f"{where}.scan_truncated_area_fraction"),
            max_floor_area_fraction=_require_positive(
                mapping["max_floor_area_fraction"], f"{where}.max_floor_area_fraction"),
            orientation_min_elongation=_require_positive(
                mapping["orientation_min_elongation"], f"{where}.orientation_min_elongation"),
            hotspot_persistence_fraction=_require_positive(
                mapping["hotspot_persistence_fraction"], f"{where}.hotspot_persistence_fraction"),
            hotspot_min_basin_area_mm2=_require_non_negative(
                mapping["hotspot_min_basin_area_mm2"], f"{where}.hotspot_min_basin_area_mm2"),
            support_min_overlap_pct=_require_positive(
                mapping["support_min_overlap_pct"], f"{where}.support_min_overlap_pct"),
        )
        if config.support_min_overlap_pct > 100:
            raise ValueError(
                f"{where}.support_min_overlap_pct is a percentage, got {config.support_min_overlap_pct}.")
        try:
            config.settings()                  # the range checks of DescriptorSettings
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from error
        return config

    def settings(self, *, floor_fraction: float | None = None, peak_quantile: float | None = None,
                 peak_edge_margin_mm: float | None = None):
        """The :class:`~analysis.rf_drivers.descriptors.DescriptorSettings` of this config.

        The background is the area-weighted ``background_quantile`` of the map over
        its support. ``floor_fraction`` replaces the configured one when given
        (the RF region of the location predictors is taken at several fractions).
        """
        from analysis.rf_drivers.descriptors import DescriptorSettings

        return DescriptorSettings(
            level_fractions=self.level_fractions,
            floor_fraction=self.floor_fraction if floor_fraction is None else floor_fraction,
            peak_quantile=self.peak_quantile if peak_quantile is None else peak_quantile,
            peak_edge_margin_mm=(
                self.peak_edge_margin_mm if peak_edge_margin_mm is None else peak_edge_margin_mm),
            background_rule="area_weighted_quantile",
            background_value_hz=None,
            background_quantile=self.background_quantile,
            censor_edge_share=self.censor_edge_share,
            scan_edge_contact_mm=self.scan_edge_contact_mm,
            scan_edge_band_mm=self.scan_edge_band_mm,
            scan_truncated_area_fraction=self.scan_truncated_area_fraction,
            max_floor_area_fraction=self.max_floor_area_fraction,
            orientation_min_elongation=self.orientation_min_elongation,
            hotspot_persistence_fraction=self.hotspot_persistence_fraction,
            hotspot_min_basin_area_mm2=self.hotspot_min_basin_area_mm2,
        )


@dataclass(frozen=True)
class LocationSettings:
    """Settings of the location / curvature predictor table."""

    #: The RF region is the set of supported vertices at or above this fraction
    #: of the map's contrast (background to peak); never a pipeline boundary.
    region_fraction: float
    region_sensitivity_fractions: tuple[float, ...]
    #: Support of the map the region is read from: ``stored`` (every vertex with
    #: a value) or ``min_overlap`` (the pipeline's minimum-overlap rule).
    region_support: str
    #: Largest residual tolerated between the pipeline-frame scan and the
    #: camera-frame scan after the best rigid motion (coordinates are rounded
    #: to 0.1 mm after each of up to two transforms: 2 x sqrt(3) x 0.05 = 0.173).
    scan_rigid_max_residual_mm: float
    #: Share of the cleaned mesh's faces that must face the recovered camera position.
    min_faces_facing_camera: float

    _KEYS = (
        "region_fraction", "region_sensitivity_fractions", "region_support",
        "scan_rigid_max_residual_mm", "min_faces_facing_camera",
    )

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "LocationSettings":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)
        settings = cls(
            region_fraction=_require_fraction(mapping["region_fraction"], f"{where}.region_fraction"),
            region_sensitivity_fractions=tuple(
                _require_fraction(v, f"{where}.region_sensitivity_fractions[{i}]")
                for i, v in enumerate(_require_number_list(
                    mapping["region_sensitivity_fractions"], f"{where}.region_sensitivity_fractions"))),
            region_support=_require_str(mapping["region_support"], f"{where}.region_support"),
            scan_rigid_max_residual_mm=_require_positive(
                mapping["scan_rigid_max_residual_mm"], f"{where}.scan_rigid_max_residual_mm"),
            min_faces_facing_camera=_require_fraction(
                mapping["min_faces_facing_camera"], f"{where}.min_faces_facing_camera"),
        )
        if settings.region_support not in SUPPORT_RULES:
            raise ValueError(
                f"{where}.region_support must be one of {SUPPORT_RULES}, got {settings.region_support!r}.")
        if settings.region_fraction in settings.region_sensitivity_fractions:
            raise ValueError(
                f"{where}: region_fraction {settings.region_fraction} is also listed in "
                f"region_sensitivity_fractions {settings.region_sensitivity_fractions}.")
        return settings

    @property
    def all_region_fractions(self) -> tuple[float, ...]:
        """Primary fraction first, then the sensitivity fractions."""
        return (self.region_fraction,) + self.region_sensitivity_fractions


@dataclass(frozen=True)
class DescriptiveMapConfig:
    """Settings of the descriptive layer: map construction, cells, intervals."""

    #: A vertex enters the support of a map when at least this many of the
    #: subset's touches have a value there.
    support_min_touches: int
    #: ... and at least this fraction of the cell's distinct touches: the floor is
    #: ``max(support_min_touches, ceil(fraction x touches))``. The sensitivity
    #: fractions give further variants (0 = the fixed number alone).
    support_min_touch_fraction: float
    support_min_touch_fraction_sensitivity: tuple[float, ...]
    #: A region whose median exposure is within this many touches of the floor is flagged.
    near_floor_margin_touches: int
    #: Area-weighted quantile of the smoothed map taken as its peak.
    peak_quantile: float
    #: SD of the Gaussian smoothing on the support (3-D distance), and the variants.
    smoothing_sigma_mm: float
    smoothing_sigma_sensitivity_mm: tuple[float, ...]
    smoothing_truncate: float
    #: Cleaned vertices further than this from their raw scan vertex are left out.
    max_clean_to_raw_mm: float
    #: The RF region is the part of the map above this fraction of its contrast that holds the peak.
    floor_fraction: float
    #: A cell (contactor x touch subset) is described only with this many touches from this many trials.
    cell_min_touches: int
    cell_min_trials: int
    #: Subset families that are built, described under the sensitivity variants, and given an interval.
    cell_families: tuple[str, ...]
    sensitivity_families: tuple[str, ...]
    interval_families: tuple[str, ...]
    #: Blocks needed for a block bootstrap, and for a leave-one-block-out range.
    bootstrap_min_blocks: int
    leave_one_out_min_blocks: int
    n_bootstrap: int
    #: A bootstrap interval is written only when at least this many replicates hold the plain value.
    interval_min_defined_replicates: int
    interval_level: float
    seed: int
    #: Contactor and gesture subset whose map gives a neuron its row of the across-neuron table.
    table_contactor: str
    table_subset: str

    _KEYS = (
        "support_min_touches", "support_min_touch_fraction", "support_min_touch_fraction_sensitivity",
        "near_floor_margin_touches", "peak_quantile", "smoothing_sigma_mm",
        "smoothing_sigma_sensitivity_mm", "smoothing_truncate", "max_clean_to_raw_mm", "floor_fraction",
        "cell_min_touches", "cell_min_trials", "cell_families", "sensitivity_families", "interval_families",
        "bootstrap_min_blocks", "leave_one_out_min_blocks", "n_bootstrap", "interval_min_defined_replicates",
        "interval_level", "seed",
        "table_contactor", "table_subset",
    )
    FAMILIES = ("gesture", "direction", "speed", "direction_speed")

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "DescriptiveMapConfig":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)

        def positive_int(key: str) -> int:
            value = _require_int(mapping[key], f"{where}.{key}")
            if value < 1:
                raise ValueError(f"{where}.{key} must be >= 1, got {value}.")
            return value

        def families(key: str) -> tuple[str, ...]:
            value = mapping[key]
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise ValueError(f"{where}.{key} must be a list of family names.")
            names = tuple(_require_str(v, f"{where}.{key}[{i}]") for i, v in enumerate(value))
            unknown = [n for n in names if n not in cls.FAMILIES]
            if unknown or len(set(names)) != len(names):
                raise ValueError(f"{where}.{key}: unknown or repeated family in {names}; known {cls.FAMILIES}.")
            return names

        def fraction_or_zero(value: object, key: str) -> float:
            number = _require_number(value, f"{where}.{key}")
            if not 0.0 <= number < 1.0:
                raise ValueError(f"{where}.{key} must be in [0, 1), got {number}.")
            return number

        def fraction_list(key: str) -> list:
            value = mapping[key]
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
                raise ValueError(f"{where}.{key} must be a non-empty list of fractions.")
            return list(value)

        config = cls(
            support_min_touches=positive_int("support_min_touches"),
            support_min_touch_fraction=fraction_or_zero(
                mapping["support_min_touch_fraction"], "support_min_touch_fraction"),
            support_min_touch_fraction_sensitivity=tuple(
                fraction_or_zero(v, f"support_min_touch_fraction_sensitivity[{i}]")
                for i, v in enumerate(fraction_list("support_min_touch_fraction_sensitivity"))),
            near_floor_margin_touches=_require_int(
                mapping["near_floor_margin_touches"], f"{where}.near_floor_margin_touches"),
            peak_quantile=_require_peak_quantile(mapping["peak_quantile"], f"{where}.peak_quantile"),
            smoothing_sigma_mm=_require_positive(mapping["smoothing_sigma_mm"], f"{where}.smoothing_sigma_mm"),
            smoothing_sigma_sensitivity_mm=_require_number_list(
                mapping["smoothing_sigma_sensitivity_mm"], f"{where}.smoothing_sigma_sensitivity_mm"),
            smoothing_truncate=_require_positive(mapping["smoothing_truncate"], f"{where}.smoothing_truncate"),
            max_clean_to_raw_mm=_require_non_negative(mapping["max_clean_to_raw_mm"], f"{where}.max_clean_to_raw_mm"),
            floor_fraction=_require_fraction(mapping["floor_fraction"], f"{where}.floor_fraction"),
            cell_min_touches=positive_int("cell_min_touches"),
            cell_min_trials=positive_int("cell_min_trials"),
            cell_families=families("cell_families"),
            sensitivity_families=families("sensitivity_families"),
            interval_families=families("interval_families"),
            bootstrap_min_blocks=positive_int("bootstrap_min_blocks"),
            leave_one_out_min_blocks=positive_int("leave_one_out_min_blocks"),
            n_bootstrap=positive_int("n_bootstrap"),
            interval_min_defined_replicates=positive_int("interval_min_defined_replicates"),
            interval_level=_require_fraction(mapping["interval_level"], f"{where}.interval_level"),
            seed=_require_int(mapping["seed"], f"{where}.seed"),
            table_contactor=_require_str(mapping["table_contactor"], f"{where}.table_contactor"),
            table_subset=_require_str(mapping["table_subset"], f"{where}.table_subset"),
        )
        if config.table_subset not in ("all", "tap", "stroke") or "gesture" not in config.cell_families:
            raise ValueError(
                f"{where}.table_subset must be 'all', 'tap' or 'stroke' with the family 'gesture' built, "
                f"got {config.table_subset!r}.")
        if (config.support_min_touch_fraction in config.support_min_touch_fraction_sensitivity
                or len(set(config.support_min_touch_fraction_sensitivity))
                != len(config.support_min_touch_fraction_sensitivity)):
            raise ValueError(f"{where}: support_min_touch_fraction is repeated in its sensitivity list.")
        if config.near_floor_margin_touches < 0:
            raise ValueError(f"{where}.near_floor_margin_touches must be >= 0.")
        if config.smoothing_sigma_mm in config.smoothing_sigma_sensitivity_mm or any(
                v <= 0 for v in config.smoothing_sigma_sensitivity_mm):
            raise ValueError(f"{where}: smoothing_sigma_sensitivity_mm must be > 0 and not repeat smoothing_sigma_mm.")
        for key in ("sensitivity_families", "interval_families"):
            extra = [n for n in getattr(config, key) if n not in config.cell_families]
            if extra:
                raise ValueError(f"{where}.{key} names families that are not in cell_families: {extra}.")
        if not config.leave_one_out_min_blocks >= 3 or config.bootstrap_min_blocks < config.leave_one_out_min_blocks:
            raise ValueError(
                f"{where}: need 3 <= leave_one_out_min_blocks <= bootstrap_min_blocks, got "
                f"{config.leave_one_out_min_blocks}, {config.bootstrap_min_blocks}.")
        if not 2 <= config.interval_min_defined_replicates <= config.n_bootstrap:
            raise ValueError(
                f"{where}.interval_min_defined_replicates must be between 2 and n_bootstrap, got "
                f"{config.interval_min_defined_replicates}.")
        if config.n_bootstrap < 20:
            raise ValueError(f"{where}.n_bootstrap must be >= 20, got {config.n_bootstrap}.")
        return config


@dataclass(frozen=True)
class IFFStatisticSettings:
    """Settings of the IFF-statistic axis (frame-level recomputation and its parity gate)."""

    #: Largest difference tolerated between a recomputed and a stored per-touch value (Hz; weight sums alike).
    parity_tolerance_hz: float
    #: Contact entries processed at once (memory bound; no result depends on it).
    max_entries_per_chunk: int
    #: Sessions whose frame table (playback cache) is not on disk: their frames
    #: are read from the interpolated contact depth field and the prepared
    #: series instead, and pass the same parity gate. A session missing its
    #: table without being listed here stops the run, and so does a listed
    #: session that has one.
    sessions_read_from_depth_field: tuple[str, ...]

    #: Folder of a session's merged root that holds the per-block depth fields.
    depth_blocks_dirname: str
    #: Gate of the spike-count rate: least share of frequency changes that follow a spike frame, and
    #: least share of spike intervals whose frequency is consistent with them.
    min_share_changes_after_spike: float
    min_share_intervals_consistent: float

    _KEYS = ("parity_tolerance_hz", "max_entries_per_chunk", "sessions_read_from_depth_field",
             "depth_blocks_dirname", "min_share_changes_after_spike", "min_share_intervals_consistent")

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "IFFStatisticSettings":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)
        listed = mapping["sessions_read_from_depth_field"]
        if isinstance(listed, (str, bytes)) or not isinstance(listed, Sequence):
            raise ValueError(f"{where}.sessions_read_from_depth_field must be a list of session ids.")
        sessions = tuple(_require_str(v, f"{where}.sessions_read_from_depth_field[{i}]") for i, v in enumerate(listed))
        if len(set(sessions)) != len(sessions):
            raise ValueError(f"{where}.sessions_read_from_depth_field repeats a session: {sessions}.")
        chunk = _require_int(mapping["max_entries_per_chunk"], f"{where}.max_entries_per_chunk")
        if chunk < 1:
            raise ValueError(f"{where}.max_entries_per_chunk must be >= 1, got {chunk}.")
        return cls(
            parity_tolerance_hz=_require_positive(mapping["parity_tolerance_hz"], f"{where}.parity_tolerance_hz"),
            max_entries_per_chunk=chunk, sessions_read_from_depth_field=sessions,
            depth_blocks_dirname=_require_str(mapping["depth_blocks_dirname"], f"{where}.depth_blocks_dirname"),
            min_share_changes_after_spike=_require_fraction(
                mapping["min_share_changes_after_spike"], f"{where}.min_share_changes_after_spike"),
            min_share_intervals_consistent=_require_fraction(
                mapping["min_share_intervals_consistent"], f"{where}.min_share_intervals_consistent"))


@dataclass(frozen=True)
class SensitivitySettings:
    """Settings of the synthetic noise- and touch-count-sensitivity tables of the descriptors."""

    noise_sd_hz: tuple[float, ...]          # SD of the noise added to a noise-free map
    n_noise_replicates: int
    noise_reference_touches: int            # touches of the noise-free reference session (even)
    n_touches: tuple[int, ...]              # touches behind a map (even: half strokes, half taps)
    n_touch_replicates: int
    n_reference_touches: int                # touches of the large-sample reference (even)
    seed: int

    _KEYS = ("noise_sd_hz", "n_noise_replicates", "noise_reference_touches", "n_touches", "n_touch_replicates",
             "n_reference_touches", "seed")

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "SensitivitySettings":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)

        def even(value: object, key: str) -> int:
            number = _require_int(value, f"{where}.{key}")
            if number < 2 or number % 2:
                raise ValueError(f"{where}.{key} must be an even number >= 2, got {number}.")
            return number

        def at_least_two(key: str) -> int:
            number = _require_int(mapping[key], f"{where}.{key}")
            if number < 2:
                raise ValueError(f"{where}.{key} must be >= 2, got {number}.")
            return number

        touches = _require_number_list(mapping["n_touches"], f"{where}.n_touches")
        if any(v != round(v) for v in touches):
            raise ValueError(f"{where}.n_touches must hold integers, got {touches}.")
        return cls(
            noise_sd_hz=_require_number_list(mapping["noise_sd_hz"], f"{where}.noise_sd_hz"),
            n_noise_replicates=at_least_two("n_noise_replicates"),
            noise_reference_touches=even(mapping["noise_reference_touches"], "noise_reference_touches"),
            n_touches=tuple(even(int(v), f"n_touches[{i}]") for i, v in enumerate(touches)),
            n_touch_replicates=at_least_two("n_touch_replicates"),
            n_reference_touches=even(mapping["n_reference_touches"], "n_reference_touches"),
            seed=_require_int(mapping["seed"], f"{where}.seed"),
        )


@dataclass(frozen=True)
class SurrogateSettings:
    """Settings of the surrogate nulls (``analysis.rf_drivers.stationarity_null``)."""

    n_surrogates: int
    #: Smallest rotation of the neural trace inside a block's shift domain, in ms (1 kHz frames).
    min_shift_ms: int
    shift_domain: str               # primary domain, one of DOMAINS
    #: Surrogates built and described at once (memory bound; no result depends on it).
    batch_size: int
    #: Trace exchange: touches of a stratum with fewer touches are left unexchanged ...
    exchange_min_stratum_touches: int
    #: ... and a cell with more than this share of such touches gets a status instead of a p.
    exchange_max_unchanged_share: float
    #: Further domains run beside the primary one and written to the same table.
    shift_domains_also: tuple[str, ...]
    families: tuple[str, ...]       # cell families given a surrogate reference
    band_level: float               # central share of the surrogate distribution reported as the band
    #: The frame weights applied to the unshifted trace must give the stored values within this (Hz).
    zero_shift_tolerance_hz: float
    seed: int

    _KEYS = ("n_surrogates", "batch_size", "min_shift_ms", "shift_domain", "shift_domains_also",
             "exchange_min_stratum_touches", "exchange_max_unchanged_share", "families", "band_level",
             "zero_shift_tolerance_hz", "seed")
    DOMAINS = ("touch_contact_frames", "trace_exchange", "contact_frames", "all_frames")

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "SurrogateSettings":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)
        n_surrogates = _require_int(mapping["n_surrogates"], f"{where}.n_surrogates")
        if n_surrogates < 20:
            raise ValueError(f"{where}.n_surrogates must be >= 20, got {n_surrogates}.")
        batch = _require_int(mapping["batch_size"], f"{where}.batch_size")
        stratum = _require_int(mapping["exchange_min_stratum_touches"], f"{where}.exchange_min_stratum_touches")
        if batch < 1 or stratum < 2:
            raise ValueError(f"{where}: batch_size must be >= 1 and exchange_min_stratum_touches >= 2.")
        min_shift = _require_int(mapping["min_shift_ms"], f"{where}.min_shift_ms")
        if min_shift < 1:
            raise ValueError(f"{where}.min_shift_ms must be >= 1, got {min_shift}.")
        domain = _require_str(mapping["shift_domain"], f"{where}.shift_domain")
        if domain not in cls.DOMAINS:
            raise ValueError(f"{where}.shift_domain must be one of {cls.DOMAINS}, got {domain!r}.")
        also = mapping["shift_domains_also"]
        if isinstance(also, (str, bytes)) or not isinstance(also, Sequence):
            raise ValueError(f"{where}.shift_domains_also must be a list of shift domains.")
        also = tuple(_require_str(v, f"{where}.shift_domains_also[{i}]") for i, v in enumerate(also))
        if any(v not in cls.DOMAINS for v in also) or domain in also or len(set(also)) != len(also):
            raise ValueError(
                f"{where}.shift_domains_also must hold distinct domains of {cls.DOMAINS} other than the primary, "
                f"got {also}.")
        listed = mapping["families"]
        if isinstance(listed, (str, bytes)) or not isinstance(listed, Sequence) or len(listed) == 0:
            raise ValueError(f"{where}.families must be a non-empty list of family names.")
        families = tuple(_require_str(v, f"{where}.families[{i}]") for i, v in enumerate(listed))
        unknown = [n for n in families if n not in DescriptiveMapConfig.FAMILIES]
        if unknown or len(set(families)) != len(families):
            raise ValueError(f"{where}.families: unknown or repeated family in {families}.")
        return cls(
            n_surrogates=n_surrogates, min_shift_ms=min_shift, shift_domain=domain, shift_domains_also=also,
            batch_size=batch, exchange_min_stratum_touches=stratum,
            exchange_max_unchanged_share=_require_non_negative(
                mapping["exchange_max_unchanged_share"], f"{where}.exchange_max_unchanged_share"),
            families=families,
            band_level=_require_fraction(mapping["band_level"], f"{where}.band_level"),
            zero_shift_tolerance_hz=_require_positive(
                mapping["zero_shift_tolerance_hz"], f"{where}.zero_shift_tolerance_hz"),
            seed=_require_int(mapping["seed"], f"{where}.seed"))


@dataclass(frozen=True)
class RFDriverConfig:
    """Everything the package needs to find and validate its inputs."""

    data_root: Path
    input_analysed_dir: Path
    output_analysed_dir: Path
    merged_dir: Path
    unit_type_csv: Path
    neuron_summary_xlsx: Path
    afferents_xlsx: Path
    iff_metric: str
    expected_rf_estimator: str
    expected_depth_weight_alpha: float
    expected_neuron_mode: str
    clean_to_raw_max_distance_mm: float
    parity_max_abs_difference_hz: float
    parity_max_definition_mismatch_fraction: float
    plausible_ranges: PlausibleRanges
    curvature: CurvatureSettings
    descriptors: DescriptorConfig
    location: LocationSettings
    descriptive_maps: DescriptiveMapConfig
    iff_statistics: IFFStatisticSettings
    descriptor_sensitivity: SensitivitySettings
    stationarity_null: SurrogateSettings
    #: session id -> number of touches the session must hold.
    session_touch_counts: Mapping[str, int]

    _KEYS = (
        "data_root", "input_analysed_dir", "output_analysed_dir", "merged_dir",
        "unit_type_csv", "neuron_summary_xlsx", "afferents_xlsx", "iff_metric",
        "expected_rf_estimator", "expected_depth_weight_alpha",
        "expected_neuron_mode", "clean_to_raw_max_distance_mm",
        "parity_max_abs_difference_hz", "parity_max_definition_mismatch_fraction",
        "plausible_ranges", "curvature", "descriptors", "location", "descriptive_maps",
        "iff_statistics", "descriptor_sensitivity", "stationarity_null", "session_touch_counts",
    )

    # -- construction -------------------------------------------------------

    @classmethod
    def from_mapping(cls, mapping: object, where: str) -> "RFDriverConfig":
        mapping = _require_mapping(mapping, where)
        _require_exact_keys(mapping, cls._KEYS, where)

        data_root = resolve_data_root_setting(_require_str(mapping["data_root"], f"{where}.data_root"))
        if not data_root.is_absolute():
            raise ValueError(f"{where}.data_root must resolve to an absolute path, got {data_root}.")

        def under_root(key: str) -> Path:
            path = Path(_require_str(mapping[key], f"{where}.{key}"))
            return path if path.is_absolute() else data_root / path

        iff_metric = _require_str(mapping["iff_metric"], f"{where}.iff_metric")
        if iff_metric not in IFF_METRICS:
            raise ValueError(f"{where}.iff_metric must be one of {IFF_METRICS}, got {iff_metric!r}.")
        neuron_mode = _require_str(mapping["expected_neuron_mode"], f"{where}.expected_neuron_mode")
        if neuron_mode not in NEURON_MODES:
            raise ValueError(
                f"{where}.expected_neuron_mode must be one of {NEURON_MODES}, got {neuron_mode!r}."
            )
        alpha = _require_number(
            mapping["expected_depth_weight_alpha"], f"{where}.expected_depth_weight_alpha")
        if alpha < 0:
            raise ValueError(f"{where}.expected_depth_weight_alpha must be >= 0, got {alpha}.")
        mismatch = _require_number(
            mapping["parity_max_definition_mismatch_fraction"],
            f"{where}.parity_max_definition_mismatch_fraction",
        )
        if not 0 <= mismatch < 1:
            raise ValueError(
                f"{where}.parity_max_definition_mismatch_fraction must be in [0, 1), got {mismatch}."
            )

        counts_raw = _require_mapping(
            mapping["session_touch_counts"], f"{where}.session_touch_counts")
        if len(counts_raw) == 0:
            raise ValueError(f"{where}.session_touch_counts is empty.")
        counts: dict[str, int] = {}
        for session_id, n_touches in counts_raw.items():
            session_id = _require_str(session_id, f"{where}.session_touch_counts key")
            n = _require_int(n_touches, f"{where}.session_touch_counts[{session_id!r}]")
            if n <= 0:
                raise ValueError(
                    f"{where}.session_touch_counts[{session_id!r}] must be > 0, got {n}."
                )
            counts[session_id] = n

        config = cls(
            data_root=data_root,
            input_analysed_dir=under_root("input_analysed_dir"),
            output_analysed_dir=under_root("output_analysed_dir"),
            merged_dir=under_root("merged_dir"),
            unit_type_csv=under_root("unit_type_csv"),
            neuron_summary_xlsx=under_root("neuron_summary_xlsx"),
            afferents_xlsx=under_root("afferents_xlsx"),
            iff_metric=iff_metric,
            expected_rf_estimator=_require_str(
                mapping["expected_rf_estimator"], f"{where}.expected_rf_estimator"),
            expected_depth_weight_alpha=alpha,
            expected_neuron_mode=neuron_mode,
            clean_to_raw_max_distance_mm=_require_positive(
                mapping["clean_to_raw_max_distance_mm"], f"{where}.clean_to_raw_max_distance_mm"),
            parity_max_abs_difference_hz=_require_positive(
                mapping["parity_max_abs_difference_hz"], f"{where}.parity_max_abs_difference_hz"),
            parity_max_definition_mismatch_fraction=mismatch,
            plausible_ranges=PlausibleRanges.from_mapping(
                mapping["plausible_ranges"], f"{where}.plausible_ranges"),
            curvature=CurvatureSettings.from_mapping(mapping["curvature"], f"{where}.curvature"),
            descriptors=DescriptorConfig.from_mapping(mapping["descriptors"], f"{where}.descriptors"),
            location=LocationSettings.from_mapping(mapping["location"], f"{where}.location"),
            descriptive_maps=DescriptiveMapConfig.from_mapping(
                mapping["descriptive_maps"], f"{where}.descriptive_maps"),
            iff_statistics=IFFStatisticSettings.from_mapping(
                mapping["iff_statistics"], f"{where}.iff_statistics"),
            descriptor_sensitivity=SensitivitySettings.from_mapping(
                mapping["descriptor_sensitivity"], f"{where}.descriptor_sensitivity"),
            stationarity_null=SurrogateSettings.from_mapping(mapping["stationarity_null"], f"{where}.stationarity_null"),
            session_touch_counts=counts,
        )
        config._require_output_outside_inputs(where)
        absent = [n for n in config.stationarity_null.families if n not in config.descriptive_maps.cell_families]
        if absent:
            raise ValueError(f"{where}.stationarity_null.families names families that are not built: {absent}.")
        unknown = sorted(set(config.iff_statistics.sessions_read_from_depth_field) - set(counts))
        if unknown:
            raise ValueError(f"{where}.iff_statistics.sessions_read_from_depth_field names unknown session(s) {unknown}.")
        return config

    def _require_output_outside_inputs(self, where: str) -> None:
        """The output folder must not be, contain or sit inside an input folder."""
        output = self.output_analysed_dir.resolve()
        for name in ("input_analysed_dir", "merged_dir"):
            source = getattr(self, name).resolve()
            if output == source or source in output.parents or output in source.parents:
                raise ValueError(
                    f"{where}.output_analysed_dir ({output}) overlaps {name} ({source}): "
                    f"this package never writes into the experimental data folders."
                )

    # -- sessions -----------------------------------------------------------

    @property
    def session_ids(self) -> tuple[str, ...]:
        return tuple(self.session_touch_counts)

    def expected_n_touches(self, session_id: str) -> int:
        if session_id not in self.session_touch_counts:
            raise ValueError(
                f"Session {session_id!r} is not in session_touch_counts "
                f"({sorted(self.session_touch_counts)})."
            )
        return self.session_touch_counts[session_id]

    # -- input paths (read-only) ---------------------------------------------

    def single_touch_maps_npz(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / SPATIAL_MAP_SINGLE_TOUCH / session_id
                / single_touch_npz_filename(self.iff_metric))

    def single_touch_summary_json(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / SPATIAL_MAP_SINGLE_TOUCH / session_id
                / SINGLE_TOUCH_SUMMARY_FILENAME)

    def slim_uv_npz(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / SPATIAL_PRECOMPUTE_SLIM_UV / session_id
                / f"{session_id}_slim_uv.npz")

    def response_fields_npz(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / SPATIAL_BUILD_RESPONSE_FIELDS / session_id
                / f"{session_id}_response_fields.npz")

    def series_csv(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / TOUCH_COMPUTE_SERIES
                / f"{session_id}_series_augmented.csv")

    def single_touch_maps_npz_of(self, session_id: str, iff_metric: str) -> Path:
        """The per-touch file of one metric (``mean`` or ``max``)."""
        self.expected_n_touches(session_id)
        if iff_metric not in IFF_METRICS:
            raise ValueError(f"iff_metric must be one of {IFF_METRICS}, got {iff_metric!r}.")
        return (self.input_analysed_dir / SPATIAL_MAP_SINGLE_TOUCH / session_id
                / single_touch_npz_filename(iff_metric))

    def frame_table_npz(self, session_id: str) -> Path:
        """The frame-level contact table the pipeline built for the session (read-only)."""
        self.expected_n_touches(session_id)
        return (self.input_analysed_dir / TOUCH_PREPARE_SESSIONS
                / f"{session_id}_prepared_playback_cache.npz")

    def prepared_csv(self, session_id: str) -> Path:
        """The prepared 1 kHz series of the session (block row, touch ids, spikes, frequency)."""
        self.expected_n_touches(session_id)
        return self.input_analysed_dir / TOUCH_PREPARE_SESSIONS / f"{session_id}_prepared.csv"

    def depth_blocks_dir(self, session_id: str) -> Path:
        """The session's per-block interpolated contact depth fields."""
        self.expected_n_touches(session_id)
        return self.merged_dir / session_id / self.iff_statistics.depth_blocks_dirname

    def raw_vertices_npy(self, session_id: str) -> Path:
        self.expected_n_touches(session_id)
        return self.merged_dir / session_id / f"{session_id}_forearm_vertices.npy"

    def scan_ply(self, session_id: str) -> Path:
        """The scan cloud in the pipeline frame (the PLY the mesh was built from)."""
        self.expected_n_touches(session_id)
        return self.merged_dir / session_id / f"{session_id}_forearm.ply"

    def scan_camera_frame_ply(self, session_id: str) -> Path:
        """The same scan cloud before any transform (``forearm_deduped``, camera frame)."""
        self.expected_n_touches(session_id)
        return self.merged_dir / session_id / "forearm_deduped" / f"{session_id}_forearm.ply"

    # -- output paths (the only place this package writes) --------------------

    def output_dir(self, name: str) -> Path:
        """Sub-folder *name* of the output folder. Not created here."""
        return self.output_analysed_dir / _require_str(name, "output folder name")


def load_config(config_path: Path) -> RFDriverConfig:
    """Read *config_path* (YAML, ruamel round-trip) into an :class:`RFDriverConfig`."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"RF driver analysis config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = YAML(typ="rt").load(handle)
    return RFDriverConfig.from_mapping(raw, str(config_path))
