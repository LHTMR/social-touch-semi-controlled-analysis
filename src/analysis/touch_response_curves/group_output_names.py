"""File names of the map-outcome stage's outputs, shared by the steps that write and read them."""

from analysis.touch_response_curves.curve_output_names import (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    RUN_META_FILENAME,
    SENTENCES_FILENAME,
    TALLY_FILENAME,
)

EXCLUDED_GROUPS_FILENAME = "excluded_groups.csv"
GROUP_SIZE_RELATION_FILENAME = "group_size_relation.csv"
# One row per curve set × shape × hidden group: the naming step needs nothing else from the fits.
HELD_OUT_PER_GROUP_FILENAME = "held_out_per_group.parquet"
FIT_STAGE_CURVE_SETS_FILENAME = "fit_stage_curve_sets.parquet"
FIT_STAGE_SHAPES_FILENAME = "fit_stage_shapes.parquet"

ALL_OUTPUT_FILENAMES = (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    EXCLUDED_GROUPS_FILENAME,
    GROUP_SIZE_RELATION_FILENAME,
    HELD_OUT_PER_GROUP_FILENAME,
    FIT_STAGE_CURVE_SETS_FILENAME,
    FIT_STAGE_SHAPES_FILENAME,
    TALLY_FILENAME,
    SENTENCES_FILENAME,
    RUN_META_FILENAME,
)
