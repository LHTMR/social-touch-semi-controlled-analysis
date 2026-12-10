"""Guard against the removed vertex-coverage rule.

Until the groups-of-5 port, map code blanked every vertex pressed by fewer than a configured share (25 percent) of the single touches of a
subset. The rule is gone: a vertex pressed by at least one single touch keeps its value, always. No parameter remains, so a configuration that
still names one (an old DAG file, a hand-edited YAML) must stop the run instead of being ignored.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

FORBIDDEN_COVERAGE_KEYS = frozenset({
    "min_overlap_pct",
    "vertex_threshold_ratio",
    "vertex_threshold",
    "minimum_share",
    "min_share",
    "legacy_share_pct",
    "share_pct",
})


def reject_coverage_keys(node: Any, where: str, extra_keys: Iterable[str] = ()) -> None:
    """Raise ValueError when any mapping inside *node* (searched at every depth, lists included) has a key of the removed coverage rule.

    *extra_keys* adds keys that are forbidden only in the configuration being checked (for example the whole ``coverage`` block of the
    group-map and global-RF files, a name other configurations use for something unrelated).
    """
    forbidden = FORBIDDEN_COVERAGE_KEYS | frozenset(extra_keys)
    found: list[str] = []

    def walk(item: Any, path: str) -> None:
        if isinstance(item, Mapping):
            for key, value in item.items():
                here = f"{path}.{key}" if path else str(key)
                if key in forbidden:
                    found.append(here)
                walk(value, here)
        elif isinstance(item, (list, tuple)):
            for i, value in enumerate(item):
                walk(value, f"{path}[{i}]")

    walk(node, "")
    if found:
        raise ValueError(
            f"{where}: the vertex-coverage rule was removed (a vertex pressed by at least one single touch keeps its value); "
            f"delete these keys: {sorted(found)}"
        )
