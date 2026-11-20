# preparation/interpolation.py
"""
Per-touch-group NaN-gap interpolation for session touch columns.

The aggregated CSVs are already at 1 kHz, but touch columns contain real values
only at every ~33rd row (30 Hz Kinect samples) with NaN between them. This module
fills those gaps with linear interpolation per touch group, producing continuous
signals suitable for downstream kinematics and feature extraction.

All Kinect-sampled columns use linear interpolation. Cubic splines were removed
because they overshoot near zero-crossings (contact_depth, contact_area) and
introduce unnecessary oscillation for position columns; the post-interpolation
clamp guards against any residual linear undershoot.

Contact columns from the 1 kHz source (``preparation.contact_from_1khz``)
-------------------------------------------------------------------------
Upstream postprocessing writes a ``<col>_1khz`` twin of each of the six contact
columns in :data:`CONTACT_1KHZ_BASE_COLUMNS`: equal to the 30 Hz value on Kinect
rows, linearly interpolated inside interpolated contact gaps, NaN elsewhere.
When the option is on, :func:`replace_contact_with_1khz` overwrites each 30 Hz
column with its ``_1khz`` twin and drops the twin, and those six columns are
then excluded from the per-touch interpolation. :func:`prepare_touch_columns`
is the single entry point used by every stage that prepares a session.

Depth with flagged rows emptied
-------------------------------
:func:`prepare_touch_columns` also writes
:data:`CONTACT_DEPTH_ALONG_NORMAL_UNFLAGGED_COL`: new depth, empty on the rows of
:func:`~.flagged_frames.rows_excluded_with_flagged_frames`. A consumer selects it
by naming it in its config; ``contact_depth_along_normal`` keeps every value.
"""

from typing import Iterable

import pandas as pd

from .flagged_frames import rows_excluded_with_flagged_frames
from .grouping import group_touches
from analysis.pipeline.shared_constants import (
    NERVE_SPIKE_COL,
    CONTACT_POINTS_COL,
    NERVE_FREQ_COL,
)


# Overlap between rigid models along one direction per scan, not how far the skin
# was pressed. Carried beside ``contact_depth``, whose meaning does not change.
CONTACT_DEPTH_ALONG_NORMAL_COL = 'contact_depth_along_normal'
CONTACT_DEPTH_ALONG_NORMAL_UNFLAGGED_COL = 'contact_depth_along_normal_unflagged'

# All Kinect-sampled columns that receive linear NaN-gap interpolation.
# 15 columns: 3 scalar (old depth, new depth, area) + 9 sticker positions + 3 contact location.
INTERPOLATED_COLUMNS = [
    'contact_depth',
    CONTACT_DEPTH_ALONG_NORMAL_COL,
    'contact_area',
    'sticker_blue_position_x',
    'sticker_blue_position_y',
    'sticker_blue_position_z',
    'sticker_green_position_x',
    'sticker_green_position_y',
    'sticker_green_position_z',
    'sticker_yellow_position_x',
    'sticker_yellow_position_y',
    'sticker_yellow_position_z',
    'contact_location_x',
    'contact_location_y',
    'contact_location_z',
]

ALREADY_1KHZ = [NERVE_SPIKE_COL, NERVE_FREQ_COL, 'Nerve_TTL', 'time']

# 30 Hz contact columns that have a 1 kHz twin named ``<col>_1khz`` upstream.
CONTACT_1KHZ_BASE_COLUMNS = (
    'contact_area',
    'contact_depth',
    'contact_location_x',
    'contact_location_y',
    'contact_location_z',
    CONTACT_DEPTH_ALONG_NORMAL_COL,
)
CONTACT_1KHZ_SUFFIX = '_1khz'
CONTACT_1KHZ_COLUMNS = tuple(f'{c}{CONTACT_1KHZ_SUFFIX}' for c in CONTACT_1KHZ_BASE_COLUMNS)

# Key under the ``preparation`` options of ``touch_prepare_sessions``.
CONTACT_FROM_1KHZ_KEY = 'contact_from_1khz'

BINARY_FFILL = ['led_on', 'contact_detected']

# Measured-only Kinect column: never filled (docs/data-contracts/contact-depth-field.md).
# Non-empty only on Kinect frames (~3% of 1 kHz rows); forward-filling the per-frame
# contact-point list onto every 1 kHz row made it ~90-98% of the prepared CSV bytes.
MEASURED_ONLY_COLUMNS = [CONTACT_POINTS_COL]

# Kinect-derived columns that are present only at ~30 Hz sample rows.
# Forward-filled to 1 kHz before grouping so that every intermediate row
# is assigned to the correct touch group.
GROUP_FFILL_COLUMNS = [
    'trial_id',
    'single_touch_id',
    'type_metadata',
    'speed_metadata',
    'contact_area_metadata',
    'force_metadata',
]


def _interpolate_group(
    group: pd.DataFrame,
    interp_cols: list,
    ffill_cols: list,
) -> pd.DataFrame:
    """
    Fill NaN gaps in *group* for interpolated and ffill column sets.

    All interpolated columns (depth, area, sticker positions, contact location)
    use linear interpolation:
    - ≥ 2 non-NaN: linear interpolation (inside only)
    - 1 non-NaN: forward-fill then back-fill (constant; pandas linear needs ≥2 endpoints)
    - 0 non-NaN: leave as NaN

    Only columns explicitly listed are processed; all others are left untouched.
    """
    group = group.copy()

    for col in interp_cols:
        n_valid = group[col].notna().sum()
        if n_valid == 0:
            continue
        elif n_valid == 1:
            group[col] = group[col].ffill().bfill()
        else:
            group[col] = group[col].interpolate(method='linear', limit_direction='both', limit_area='inside')

    for col in ffill_cols:
        group[col] = group[col].ffill()

    return group


def interpolate_touch_columns(
    df: pd.DataFrame,
    skip_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """
    Fill NaN gaps in touch columns for every touch group in *df*.

    Before grouping, forward-fills :data:`GROUP_FFILL_COLUMNS` (``trial_id``,
    ``single_touch_id``, and the four ``*_metadata`` columns) so that every
    intermediate 1 kHz row inherits the label of its surrounding 30 Hz Kinect
    sample.  This makes ``group_touches`` include all 1 kHz rows within each
    touch span, not just the ~30 Hz Kinect sample rows.

    Groups the DataFrame by ``['block_order_id', 'trial_id', 'single_touch_id']``
    via :func:`group_touches` and applies :func:`_interpolate_group` to each
    group. Groups with ``single_touch_id == 0`` are skipped (non-touch
    inter-trial frames).

    All Kinect-sampled columns in :data:`INTERPOLATED_COLUMNS` are filled with
    linear interpolation. After interpolation, ``contact_depth`` and
    ``contact_area`` are clamped to ≥ 0 to guard against linear undershoot, and
    :data:`CONTACT_DEPTH_ALONG_NORMAL_COL` is set to 0 on the same rows. A negative
    value in that column raises ``ValueError``.

    Parameters
    ----------
    df : pd.DataFrame
        Session touch DataFrame at 1 kHz with NaN gaps in touch columns.
    skip_columns : iterable of str
        Members of :data:`INTERPOLATED_COLUMNS` to leave untouched (NaN gaps
        stay NaN). Every name must belong to :data:`INTERPOLATED_COLUMNS`,
        otherwise ``ValueError``. The ffill columns and the clamp are unaffected.

    Returns
    -------
    pd.DataFrame
        New DataFrame with the same structure and index, NaN gaps filled.
    """
    skip = set(skip_columns)
    unknown = sorted(skip - set(INTERPOLATED_COLUMNS))
    if unknown:
        raise ValueError(
            f"interpolate_touch_columns: skip_columns {unknown} are not interpolated "
            f"columns; valid names: {INTERPOLATED_COLUMNS}."
        )

    df = df.copy()

    for col in GROUP_FFILL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].ffill()

    interp_cols = [c for c in INTERPOLATED_COLUMNS if c in df.columns and c not in skip]
    ffill_cols = [c for c in BINARY_FFILL if c in df.columns]

    groups = group_touches(df)

    for (_, _, touch_id), group in groups:
        if group.empty or touch_id == 0:
            continue
        interpolated = _interpolate_group(group, interp_cols, ffill_cols)
        df.loc[interpolated.index] = interpolated


    has_new_depth = CONTACT_DEPTH_ALONG_NORMAL_COL in df.columns
    if has_new_depth:
        # A maximum of distances: negative means a broken input, not undershoot.
        n_negative = int((df[CONTACT_DEPTH_ALONG_NORMAL_COL] < 0).sum())
        if n_negative:
            raise ValueError(
                f"{CONTACT_DEPTH_ALONG_NORMAL_COL}: {n_negative} row(s) hold a negative "
                f"value; it is a maximum of distances, so the input is broken."
            )

    cols = ['contact_depth', 'contact_area']
    existing = [c for c in cols if c in df.columns]

    if existing:
        # Interpolation between two consecutive zero-contact regions can introduce
        # small numerical noise: one variable may go slightly negative while the other
        # stays positive. Set both to 0 whenever either is negative to keep them
        # physically consistent.
        mask = (df[existing] < 0).any(axis=1)
        df.loc[mask, existing] = 0
        # New depth follows the old pair's mask so zeroed rows match and the two means
        # stay comparable. It stays out of the mask: a value of its own must never
        # zero old depth or area, or old depth would stop reproducing.
        if has_new_depth:
            df.loc[mask, CONTACT_DEPTH_ALONG_NORMAL_COL] = 0

    return df


def resolve_contact_from_1khz(preparation_cfg: dict) -> bool:
    """Return ``preparation_cfg['contact_from_1khz']``; ``True`` when the key is absent.

    Raises ``ValueError`` when *preparation_cfg* is not a dict, carries any key
    other than ``contact_from_1khz`` (an unread key, e.g. a stale
    ``interpolation.method``, must not sit in the config looking meaningful), or
    the value is not a bool (e.g. the string ``"false"`` must not silently count
    as truthy).
    """
    if not isinstance(preparation_cfg, dict):
        raise ValueError(
            f"preparation config must be a dict, got {type(preparation_cfg).__name__}: "
            f"{preparation_cfg!r}."
        )
    unknown = sorted(set(preparation_cfg) - {CONTACT_FROM_1KHZ_KEY})
    if unknown:
        raise ValueError(
            f"touch_prepare_sessions.preparation: unknown key(s) {unknown}; "
            f"allowed: ['{CONTACT_FROM_1KHZ_KEY}']."
        )
    value = preparation_cfg.get(CONTACT_FROM_1KHZ_KEY, True)
    if not isinstance(value, bool):
        raise ValueError(
            f"preparation.{CONTACT_FROM_1KHZ_KEY} must be a bool (true/false), got "
            f"{type(value).__name__}: {value!r}."
        )
    return value


def replace_contact_with_1khz(df: pd.DataFrame) -> pd.DataFrame:
    """Overwrite each 30 Hz contact column with its ``_1khz`` twin, then drop the twin.

    The whole column is replaced, so rows where the ``_1khz`` value is NaN become
    NaN. Raises ``ValueError`` naming every missing ``_1khz`` column; there is no
    fallback to the 30 Hz values.
    """
    missing = [c for c in CONTACT_1KHZ_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"preparation.{CONTACT_FROM_1KHZ_KEY} is true but the session is missing "
            f"1 kHz contact column(s) {missing}. Re-run upstream postprocessing that "
            f"writes them, or set preparation.{CONTACT_FROM_1KHZ_KEY}: false."
        )
    df = df.copy()
    for base, src in zip(CONTACT_1KHZ_BASE_COLUMNS, CONTACT_1KHZ_COLUMNS):
        df[base] = df[src]
    return df.drop(columns=list(CONTACT_1KHZ_COLUMNS))


def prepare_touch_columns(df: pd.DataFrame, contact_from_1khz: bool) -> pd.DataFrame:
    """Fill touch columns for one session (Stage 1, ``touch_prepare_sessions``).

    ``contact_from_1khz=True``: :func:`replace_contact_with_1khz`, then
    :func:`interpolate_touch_columns` skipping :data:`CONTACT_1KHZ_BASE_COLUMNS`.
    ``contact_from_1khz=False``: :func:`interpolate_touch_columns` unchanged.
    Either way a session without :data:`CONTACT_DEPTH_ALONG_NORMAL_COL` raises
    ``ValueError``: on, through its missing twin; off, here.

    Either way :data:`CONTACT_DEPTH_ALONG_NORMAL_UNFLAGGED_COL` is added last, from
    the final new depth, so it follows the clamp and both paths share one rule.
    """
    if not isinstance(contact_from_1khz, bool):
        raise ValueError(
            f"contact_from_1khz must be a bool, got {type(contact_from_1khz).__name__}."
        )
    excluded = rows_excluded_with_flagged_frames(df)
    if contact_from_1khz:
        df = replace_contact_with_1khz(df)
        prepared = interpolate_touch_columns(df, skip_columns=CONTACT_1KHZ_BASE_COLUMNS)
    else:
        if CONTACT_DEPTH_ALONG_NORMAL_COL not in df.columns:
            raise ValueError(
                f"Session is missing column '{CONTACT_DEPTH_ALONG_NORMAL_COL}'. Re-run the "
                f"upstream postprocessing that writes it."
            )
        prepared = interpolate_touch_columns(df)
    prepared[CONTACT_DEPTH_ALONG_NORMAL_UNFLAGGED_COL] = (
        prepared[CONTACT_DEPTH_ALONG_NORMAL_COL].mask(excluded)
    )
    return prepared
