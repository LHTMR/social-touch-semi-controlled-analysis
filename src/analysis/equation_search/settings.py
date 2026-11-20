"""The active equation-search configuration (set once per process, read by every module of the package)."""
from __future__ import annotations

from analysis.equation_search.config import EquationSearchConfig

_ACTIVE: EquationSearchConfig | None = None


def activate(cfg: EquationSearchConfig) -> None:
    """Make cfg the configuration of this process. Worker processes call this in their initializer."""
    global _ACTIVE
    if not isinstance(cfg, EquationSearchConfig):
        raise TypeError("activate needs an EquationSearchConfig")
    _ACTIVE = cfg


def active() -> EquationSearchConfig:
    if _ACTIVE is None:
        raise RuntimeError("no equation-search configuration is active; call settings.activate(load_config(path))")
    return _ACTIVE
