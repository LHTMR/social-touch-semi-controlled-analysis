"""Paths written in configs and scripts relative to the project data root.

The project data root is the ``semi-controlled`` folder resolved by ``_vendor.path_tools.get_project_data_root()``. A path in a config is either
absolute (used as it is) or relative; a relative path is joined to the data root and its ``..`` segments are collapsed (for example
``../../03_metadata/MNG-DataSummary.xlsx`` names the metadata folder that sits next to the ``02_data`` folder). Nothing is probed or guessed: when the data
root cannot be resolved, or a path is empty, the functions raise.
"""
from __future__ import annotations

import contextlib
import io
import os
from functools import lru_cache
from pathlib import Path

from _vendor.path_tools import get_project_data_root

AUTO = "auto"


@lru_cache(maxsize=1)
def project_data_root() -> Path:
    """The ``semi-controlled`` data root (resolved once per process)."""
    # get_project_data_root() prints progress lines (with emoji) that a captured stdout of another code page cannot encode.
    with contextlib.redirect_stdout(io.StringIO()):
        root = get_project_data_root()
    if root is None:
        raise FileNotFoundError("get_project_data_root() returned no folder")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"project data root {root} is not a folder")
    return root


def resolve_under_data_root(value: str | os.PathLike) -> Path:
    """Absolute path: as it is. Relative path: joined to the project data root, ``..`` segments collapsed."""
    text = os.fspath(value)
    if not text or not text.strip():
        raise ValueError("a path of a config must not be empty")
    path = Path(text)
    if path.is_absolute():
        return path
    if path.anchor:
        raise ValueError(f"path {text!r} is neither absolute nor relative to the project data root (it has a drive or root but not both)")
    return Path(os.path.normpath(project_data_root() / path))


def resolve_data_root_setting(value: str | os.PathLike) -> Path:
    """The ``data_root`` key of a config: ``auto`` is the project data root, anything else is a folder (absolute, or relative to the project data root)."""
    if os.fspath(value) == AUTO:
        return project_data_root()
    return resolve_under_data_root(value)
