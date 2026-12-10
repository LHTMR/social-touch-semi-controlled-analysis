"""Which input files a session reads: the unlabelled step-7 files or the manually aligned ones.

The parent repository delivers, for some sessions, a second set of final files whose names carry the token ``manually-aligned``
(``<session>_manually-aligned_semicontrolled_aggregated_session.csv``, ``<session>_manually-aligned_forearm.ply``, the folder ``blocks_manually_aligned``).
Which sessions read them is declared in ``configs/session_input_variants.yaml``. A declared session reads ONLY the manually aligned files; an undeclared session
that nevertheless has a manually aligned CSV raises (two candidate inputs, no silent choice). Nothing here guesses or falls back.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

from ruamel.yaml import YAML

__all__ = [
    "aggregated_session_csv_in",
    "blocks_stage_dir_for_session",
    "forearm_ply_name_for_session",
    "is_manually_aligned",
    "session_id_of_csv_name",
]

_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "session_input_variants.yaml"
_CSV_SUFFIX = "_semicontrolled_aggregated_session.csv"


@lru_cache(maxsize=1)
def _registry() -> Tuple[str, str, frozenset]:
    """``(token, blocks_stage_dir, sessions)`` of the config file; raises on any missing or unknown key."""
    if not _CONFIG_PATH.is_file():
        raise FileNotFoundError(f"session input variants config not found: {_CONFIG_PATH}")
    doc = YAML(typ="rt").load(_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"manually_aligned"}:
        raise ValueError(f"{_CONFIG_PATH}: expected exactly the top-level key 'manually_aligned', got {sorted(doc or {})}")
    block = doc["manually_aligned"]
    if set(block) != {"token", "blocks_stage_dir", "sessions"}:
        raise ValueError(f"{_CONFIG_PATH}: manually_aligned needs exactly token, blocks_stage_dir, sessions; got {sorted(block)}")
    token, stage, sessions = str(block["token"]), str(block["blocks_stage_dir"]), [str(s) for s in block["sessions"]]
    if not token or not stage or not sessions or len(set(sessions)) != len(sessions):
        raise ValueError(f"{_CONFIG_PATH}: token, blocks_stage_dir and a duplicate-free non-empty sessions list are required")
    return token, stage, frozenset(sessions)


def is_manually_aligned(session_id: str) -> bool:
    """True when *session_id* is declared to read the manually aligned files."""
    return session_id in _registry()[2]


def session_id_of_csv_name(name: str) -> str:
    """Session id of an aggregated session CSV file name, the manually-aligned token removed.

    ``<sid>_semicontrolled_...`` -> ``<sid>``; ``<sid>_manually-aligned_semicontrolled_...`` -> ``<sid>``, which must be a declared session.
    """
    prefix = name.split("_semicontrolled_")[0]
    token = _registry()[0]
    tail = f"_{token}"
    if prefix.endswith(tail):
        sid = prefix[: -len(tail)]
        if not is_manually_aligned(sid):
            raise ValueError(f"{name}: carries the '{token}' token but session {sid!r} is not declared in {_CONFIG_PATH.name}")
        return sid
    return prefix


def aggregated_session_csv_in(session_dir: Path) -> Path | None:
    """The aggregated session CSV a session reads, or ``None`` when the folder has none yet.

    The session id is the folder name. Declared session: exactly the manually aligned CSV (``None`` if absent). Undeclared: exactly the unlabelled CSV, and a
    manually aligned CSV next to it raises.
    """
    session_dir = Path(session_dir)
    sid = session_dir.name
    token = _registry()[0]
    plain = session_dir / f"{sid}{_CSV_SUFFIX}"
    aligned = session_dir / f"{sid}_{token}{_CSV_SUFFIX}"
    others = sorted(p.name for p in session_dir.glob(f"*{_CSV_SUFFIX}") if p not in (plain, aligned))
    if others:
        raise ValueError(f"{session_dir}: unexpected aggregated session CSV name(s) {others}; expected only {plain.name} / {aligned.name}")
    if is_manually_aligned(sid):
        return aligned if aligned.is_file() else None
    if aligned.is_file():
        raise ValueError(f"{session_dir}: {aligned.name} exists but session {sid!r} is not declared in {_CONFIG_PATH.name}; declare it or remove the file")
    return plain if plain.is_file() else None


def forearm_ply_name_for_session(session_id: str) -> str:
    """File name of the session's forearm PLY in the merged root."""
    if is_manually_aligned(session_id):
        return f"{session_id}_{_registry()[0]}_forearm.ply"
    return f"{session_id}_forearm.ply"


def blocks_stage_dir_for_session(session_id: str, configured_stage_dir: str) -> str:
    """The blocks stage folder a session reads its interpolated depth fields from."""
    if is_manually_aligned(session_id):
        return _registry()[1]
    return configured_stage_dir
