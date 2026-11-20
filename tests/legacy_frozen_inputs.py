"""LEGACY single-touch inputs of the 2026-11-19 run for the phase-1 equivalence tests (test fixture only; never import from src/ or scripts/).

Production configs read the table of the repo's own table stage (groups_search.yaml inputs.table_source repo_built, plan phase 3); the equivalence tests that
compare with the stored 2026-11-19 results swap in the pinned config configs/legacy/groups_search_2026-11-19.yaml, which names the two frozen tables.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from analysis.receptive_field_mapping.global_rf.config import GlobalRfConfig
from analysis.receptive_field_mapping.groups.config import load_config as load_search_config
from analysis.receptive_field_mapping.groups.outcome_config import GroupOutcomesConfig

LEGACY_SEARCH_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "legacy" / "groups_search_2026-11-19.yaml"


def frozen_global(cfg: GlobalRfConfig) -> GlobalRfConfig:
    return replace(cfg, search=load_search_config(LEGACY_SEARCH_CONFIG))


def frozen_outcomes(cfg: GroupOutcomesConfig) -> GroupOutcomesConfig:
    return replace(cfg, global_rf=frozen_global(cfg.global_rf))
