"""Guard against the retired velocity fields.

tap_approach_w100 (old tap approach speed) and stroke_tangential (old 3-D hand speed) were
retired on 2026-11-03: production velocity is tap_fall_speed for taps and stroke_contact_speed
for strokes. Any config that still names a retired field raises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

RETIRED_VELOCITY_FIELDS = frozenset({"tap_approach_w100", "stroke_tangential"})


def raise_if_retired_velocity(value: Any, context: str) -> None:
    """Raise ValueError if any string, key or nested value in `value` is a retired velocity field."""
    found = sorted(_retired_names_in(value))
    if found:
        raise ValueError(
            f"{context}: names retired velocity field(s) {found}. Use tap_fall_speed and "
            "stroke_contact_speed (see configs/*_contact_speed.yaml); the retired configs live in configs/legacy/."
        )


def _retired_names_in(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value} if value in RETIRED_VELOCITY_FIELDS else set()
    if isinstance(value, Mapping):
        found: set[str] = set()
        for key, item in value.items():
            found |= _retired_names_in(key)
            found |= _retired_names_in(item)
        return found
    if isinstance(value, Sequence):
        found = set()
        for item in value:
            found |= _retired_names_in(item)
        return found
    return set()
