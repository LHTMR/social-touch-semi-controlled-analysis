# non_feature_columns.py
"""
The one definition of the frame columns that must never become touch features.

Every path that aggregates "all numeric columns" of a prepared or series frame
excludes :data:`FRAME_NON_FEATURE_COLUMNS`, so a non-feature column never produces
``<col>_<agg>``. Readers of touch summaries see aggregated names instead, so they
call :func:`raise_on_non_feature_summary_columns`: a summary holding such a column
was written by older code and must be rebuilt, not filtered.
"""

from typing import Iterable

from analysis.pipeline.shared_constants import NERVE_SPIKE_COL
from analysis.touch_analytics.preparation.interpolation import CONTACT_1KHZ_COLUMNS


FRAME_NON_FEATURE_COLUMNS = frozenset({
    # Orchestrator / touch-ID columns
    'block_order_id', 'trial_id', 'single_touch_id',
    'type_metadata', 'gesture_type',
    'mean_contact_x', 'mean_contact_y', 'mean_contact_z',
    'spike_elicited', 'session_id',
    # Frame indexing
    'frame', 'frame_id', 'Unnamed: 0',
    # Join keys to the contact depth fields: the Kinect frame key and the
    # per-block positional CSV row (``block_row``, the interpolated parquet's
    # ``row``). Row numbers, not measurements.
    'frame_index', 'block_row',
    # Provenance flag of the contact interpolation stage (bool, which counts as
    # numeric in pandas): says whether a row's contact was filled, not what it was.
    'contact_points_is_interpolated',
    # Provenance flag of the edge projection (bool): says whether a row's contact point was projected onto the scan edge, not what it was.
    # The rows count as contact like any other (decision 2026-12-08); the flag is no per-touch feature.
    'contact_points_is_edge_projected',
    # Per-frame contact-point list (text, set on Kinect rows only). If a file's
    # cells were all empty it would read as float; never a feature.
    'contact_points',
    # Geometry flag of the depth-along-normal producer and its counts: they describe
    # how a value was obtained, not the touch. The reasons column is text, but a
    # session with no flagged frame reads it as all-empty float, as for contact_points.
    'implausible_geometry', 'implausible_geometry_reasons',
    'contact_depth_along_normal_no_value_count',
    'contact_depth_along_normal_incomplete_count',
    # Source metadata
    'source_block_file', 'contact_area_metadata',
    # 1 kHz contact twins (``<col>_1khz``). With preparation.contact_from_1khz
    # true they are copied into the 30 Hz columns and dropped; with it false they
    # would duplicate the 30 Hz contact features, so they never become features.
    *CONTACT_1KHZ_COLUMNS,
    # Nerve event marker (binary, not a continuous signal)
    NERVE_SPIKE_COL,
    # Raw sticker positions (consumed by hand_position transform)
    'sticker_blue_position_x', 'sticker_blue_position_y', 'sticker_blue_position_z',
    'sticker_green_position_x', 'sticker_green_position_y', 'sticker_green_position_z',
    'sticker_yellow_position_x', 'sticker_yellow_position_y', 'sticker_yellow_position_z',
})

# Suffixes of the feature families that aggregate every numeric frame column.
# ``spike_count`` is left out: it emits only ``Nerve_spike_count``, a real feature
# that reads ``NERVE_SPIKE_COL`` on purpose. A literal, because the extractors import
# this module; tests/test_non_feature_columns.py pins it to the extractor registry.
_SUMMARY_AGGREGATION_SUFFIXES = (
    'max', 'min', 'mean', 'median', 'std', 'range', 'skewness',
    'mean_during_iff', 'mean_before_iff',
)

_NON_FEATURE_SUMMARY_COLUMNS = frozenset(
    f'{column}_{suffix}'
    for column in FRAME_NON_FEATURE_COLUMNS
    for suffix in _SUMMARY_AGGREGATION_SUFFIXES
)


def raise_on_non_feature_summary_columns(columns: Iterable[str], where: str) -> None:
    """Raise ``ValueError`` if *columns* holds an aggregation of a non-feature column.

    *columns* are the column names of a touch summary and *where* names it in the
    message. Bare key columns such as ``trial_id`` belong in a summary and pass.
    """
    found = sorted(set(columns) & _NON_FEATURE_SUMMARY_COLUMNS)
    if found:
        raise ValueError(
            f"{where}: touch summary holds aggregations of non-feature columns {found}. "
            f"It was written by older code; re-run stimulus_extract_features."
        )
