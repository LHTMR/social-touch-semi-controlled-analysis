"""Synthetic input of the encoding model, from the package's session generator.

:func:`analysis.rf_drivers.simulate.simulate_session` writes the 1 kHz series
without the contact location (the foundation loaders do not read it). The
encoding model needs it, so :func:`series_with_contact_location` adds the three
``contact_location_*`` columns from the generator's own geometry: the contactor
centre of every contact sample, in the chart of a **plane** session, embedded as
``(a, b, 0)``.

A stroke of the generator moves along the chart ``b`` axis at constant speed, so
the stroke axis ``u`` of the frame table is ``+b`` or ``-b`` and ``v`` is ``a``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.pipeline.shared_constants import TOUCH_ID_COLS
from analysis.rf_drivers.io.stroke_frames import LOCATION_COLUMNS
from analysis.rf_drivers.io.touch_table import SAMPLING_RATE_HZ
from analysis.rf_drivers.simulate import SyntheticSession


def series_with_contact_location(session: SyntheticSession) -> pd.DataFrame:
    """The session's 1 kHz series with ``contact_location_x/y/z`` on the contact rows."""
    if session.spec.surface_kind != "plane":
        raise ValueError(
            f"{session.spec.session_id}: contact locations are defined for plane sessions only, "
            f"got {session.spec.surface_kind!r}.")
    series = session.series.copy()
    location = np.full((len(series), 3), np.nan)
    keys = list(TOUCH_ID_COLS)
    key_values = series[keys].to_numpy(dtype=np.float64).astype(np.int64)
    change = np.any(key_values[1:] != key_values[:-1], axis=1)
    starts = np.concatenate([[0], np.flatnonzero(change) + 1])
    stops = np.concatenate([starts[1:], [len(series)]])
    touches = session.touches.set_index(["block_order_id", "trial_id", "single_touch_id"])
    if len(starts) != len(touches):
        raise ValueError(f"{session.spec.session_id}: {len(starts)} runs of rows for {len(touches)} touches.")
    contact = series["contact_detected"].to_numpy() == 1
    for start, stop in zip(starts, stops):
        touch = touches.loc[tuple(key_values[start])]
        rows = start + np.flatnonzero(contact[start:stop])
        if len(rows) != int(touch["n_contact_frames"]):
            raise ValueError(
                f"{session.spec.session_id}: touch {tuple(key_values[start])} has {len(rows)} contact rows, "
                f"the generator reports {int(touch['n_contact_frames'])}.")
        if len(rows) == 0:
            continue
        sample = np.arange(len(rows), dtype=np.float64)
        location[rows, 0] = touch["centre_a"]
        if touch["gesture"] == "stroke":
            length = session.spec.trials[int(touch["trial_index"])].stroke_length_mm
            start_b = touch["centre_b"] - touch["direction"] * 0.5 * length
            location[rows, 1] = start_b + touch["direction"] * touch["speed_mm_s"] / SAMPLING_RATE_HZ * sample
        else:
            location[rows, 1] = touch["centre_b"]
        location[rows, 2] = 0.0
    for j, column in enumerate(LOCATION_COLUMNS):
        series[column] = location[:, j]
    return series


def write_series_with_contact_location(session: SyntheticSession, csv_path: Path) -> Path:
    """Write :func:`series_with_contact_location` as a series CSV (parent folder must exist)."""
    csv_path = Path(csv_path)
    if not csv_path.parent.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {csv_path.parent}")
    series_with_contact_location(session).to_csv(csv_path, index=False)
    return csv_path
