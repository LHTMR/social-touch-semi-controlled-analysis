"""File names of the stage's outputs, shared by the steps that write and read them."""

CURVE_FITS_FILENAME = "curve_fits.parquet"
CURVE_SUMMARY_FILENAME = "curve_summary.csv"
EXCLUDED_TOUCHES_FILENAME = "excluded_touches.csv"
TALLY_FILENAME = "tally.csv"
SENTENCES_FILENAME = "sentences.md"
RUN_META_FILENAME = "run_meta.json"

ALL_OUTPUT_FILENAMES = (
    CURVE_FITS_FILENAME,
    CURVE_SUMMARY_FILENAME,
    EXCLUDED_TOUCHES_FILENAME,
    TALLY_FILENAME,
    SENTENCES_FILENAME,
    RUN_META_FILENAME,
)
