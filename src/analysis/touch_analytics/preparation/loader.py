# preparation/loader.py
"""
Session CSV loader for semi-controlled touch data.

Extracted from extraction_pipeline._extract_session (line 175).

Centralises CSV loading so dtype checks and NaN policy are applied
consistently regardless of which pipeline stage reads a session file.
"""

import logging
from pathlib import Path

import pandas as pd

# Read as text everywhere: a zero-padded label, never a number.
BLOCK_ORDER_ID_COL = 'block_order_id'

# Category labels set only on Kinect frame rows (~1 row in 33). Left to
# inference, a chunk with no label is typed float and the column comes out
# chunk-layout dependent (DtypeWarning on ST16-02); declared text, it is not.
METADATA_TEXT_COLS = ('type_metadata', 'contact_area_metadata', 'force_metadata')

# Per-frame contact-point list, measured-only (set on Kinect rows, empty between):
# the same chunk-dependent inference risk, so it is declared text too.
CONTACT_POINTS_TEXT_COL = 'contact_points'


def load_session_csv(path: Path) -> pd.DataFrame:
    """
    Load a session touch CSV and return a DataFrame.

    The file is read with pandas defaults (dtype inference, keep NaN), except
    ``block_order_id``, which is read as a **string**. It is a zero-padded label
    (``"04"``) and half of the join key to the interpolated contact depth field;
    inferred as a number it becomes ``4`` and every later ``str()`` spells it
    ``"4"``. The sparse label columns in ``METADATA_TEXT_COLS`` are also read
    as text, as is the measured-only ``contact_points`` list (empty cells stay
    NaN). Raises on file-not-found or parse errors rather than silently
    returning an empty DataFrame; callers that need to tolerate missing sessions
    should catch the exceptions explicitly.

    Parameters
    ----------
    path : Path
        Absolute path to the session CSV.

    Returns
    -------
    pd.DataFrame
        Session touch DataFrame as stored on disk; no column filtering, and no
        dtype coercion beyond reading ``block_order_id``, ``contact_points`` and
        the ``METADATA_TEXT_COLS`` as text.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    Exception
        Any pandas CSV parse error is propagated unchanged.
    """
    logging.debug(f"load_session_csv: reading {path}")
    dtype = {
        BLOCK_ORDER_ID_COL: str,
        CONTACT_POINTS_TEXT_COL: str,
        **{col: str for col in METADATA_TEXT_COLS},
    }
    return pd.read_csv(path, dtype=dtype)
