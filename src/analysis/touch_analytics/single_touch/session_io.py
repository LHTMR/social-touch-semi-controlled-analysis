"""Locating and reading the files of one session: series, touch summary, Kinect blocks. Every lookup that does not find exactly one file raises."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.touch_analytics.single_touch.config import SingleTouchTableConfig

KEY = ["block_order_id", "trial_id", "single_touch_id"]


@dataclass(frozen=True)
class SessionFiles:
    neuron: str
    session: str          # e.g. 2022-06-14_ST13-01
    series: Path
    summary: Path
    kinect: Path


def resolve_data_root(cfg: SingleTouchTableConfig) -> Path:
    if cfg.data_root == "auto":
        from _vendor.path_tools import get_project_data_root
        root = get_project_data_root()
        if root is None:
            raise FileNotFoundError("get_project_data_root() returned no folder")
    else:
        root = Path(cfg.data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"data root {root} is not a folder")
    return Path(root)


def one_file(folder: Path, pattern: str) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"{folder / pattern}: {len(found)} matches, expected 1")
    return found[0]


def session_files(cfg: SingleTouchTableConfig, root: Path, neuron: str) -> SessionFiles:
    series = one_file(root / cfg.series_dir, f"*_{neuron}_series_augmented.csv")
    session = series.name[: -len("_series_augmented.csv")]
    summary = one_file(root / cfg.summary_dir, f"{session}_semicontrolled_touch_summary.csv")
    kinect = root / cfg.kinect_dir / session
    if not kinect.is_dir():
        raise FileNotFoundError(kinect)
    return SessionFiles(neuron, session, series, summary, kinect)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip", low_memory=False, **kwargs)


def touches_of_session(cfg: SingleTouchTableConfig, files: SessionFiles) -> pd.DataFrame:
    """The single touches of one session: summary rows whose gesture_type is a tap or stroke type. 'touch' = row number in the summary file."""
    s = read_csv(files.summary, usecols=[*KEY, "gesture_type"])
    s["touch"] = np.arange(len(s))
    if s[KEY].isna().any().any():
        raise ValueError(f"{files.summary}: a summary row has no block / trial / single-touch id")
    for c in KEY:
        s[c] = s[c].astype(np.int64)
    if s.duplicated(KEY).any():
        raise ValueError(f"{files.summary}: duplicate block / trial / single-touch ids")
    contact = pd.Series(np.nan, index=s.index, dtype=object)
    contact[s.gesture_type.isin(cfg.tap_gesture_types)] = "tap"
    contact[s.gesture_type.isin(cfg.stroke_gesture_types)] = "stroke"
    t = s[contact.notna()].copy()
    t["contact_type"] = contact[contact.notna()]
    t["neuron_id"] = files.neuron
    t["touch_id"] = files.neuron + "_" + t.contact_type + "_" + t.touch.astype(str)
    return t[["touch_id", "neuron_id", "contact_type", "touch", *KEY]].reset_index(drop=True)
