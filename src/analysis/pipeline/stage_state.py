"""Completion record of a stage output folder, so a rerun never silently reuses stale outputs.

A finished stage folder holds `stage_info.json` with the stage's input key (a SHA-256 over its configs and the keys of the stages it reads). A rerun then
- skips the stage when the key is unchanged,
- raises when the key differs or the folder holds unfinished work of another key, unless `force` is set (the folder is then emptied first),
- resumes unfinished work only when the key recorded in `_in_progress.json` is the same.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

INFO_NAME = "stage_info.json"
PROGRESS_NAME = "_in_progress.json"


class Decision(str, Enum):
    RUN = "run"          # empty folder or forced: start from scratch
    RESUME = "resume"    # unfinished work of the same key
    SKIP = "skip"        # finished with the same key


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_info(folder: Path) -> dict:
    p = folder / INFO_NAME
    if not p.is_file():
        raise FileNotFoundError(f"{folder} holds no {INFO_NAME}: the stage that writes it has not finished")
    return json.loads(p.read_text(encoding="utf-8"))


def begin(folder: Path, key: str, force: bool, resumable: bool = False) -> Decision:
    """Decide what a stage does with its output folder; creates the folder and its in-progress record when work starts.

    resumable: the stage keeps one file per task and can continue after a crash. A stage that is not resumable raises on unfinished work of the same key."""
    folder = Path(folder)
    info, prog = folder / INFO_NAME, folder / PROGRESS_NAME
    present = folder.is_dir() and any(folder.iterdir())
    if force and present:
        for child in folder.iterdir():     # the folder itself stays (a synced or junctioned data folder may refuse to delete it)
            shutil.rmtree(child) if child.is_dir() else child.unlink()
        present = False
    if present:
        if info.is_file():
            old = json.loads(info.read_text(encoding="utf-8"))["input_key"]
            if old == key:
                return Decision.SKIP
            raise FileExistsError(f"{folder} holds a finished output of different inputs (key {old[:12]}, now {key[:12]}); rerun with force_processing to replace it")
        if not prog.is_file():
            raise FileExistsError(f"{folder} is not empty and holds no {PROGRESS_NAME}; refusing to guess what it is (force_processing replaces it)")
        old = json.loads(prog.read_text(encoding="utf-8"))["input_key"]
        if old != key:
            raise FileExistsError(f"{folder} holds unfinished work of different inputs (key {old[:12]}, now {key[:12]}); rerun with force_processing to replace it")
        if not resumable:
            raise FileExistsError(f"{folder} holds unfinished output of this stage, which cannot be resumed; rerun with force_processing to replace it")
        return Decision.RESUME
    folder.mkdir(parents=True, exist_ok=True)
    prog.write_text(json.dumps({"input_key": key}), encoding="utf-8")
    return Decision.RUN


def finish(folder: Path, key: str, info: Mapping[str, Any]) -> Path:
    """Write stage_info.json (input key + the stage's own facts) and drop the in-progress record."""
    folder = Path(folder)
    body = dict(info)
    if "input_key" in body:
        raise ValueError("stage info must not carry its own input_key")
    out = folder / INFO_NAME
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"input_key": key, **body}, indent=1, sort_keys=False, default=str), encoding="utf-8")
    tmp.replace(out)
    (folder / PROGRESS_NAME).unlink()
    return out
