"""No hard-coded sandbox path (plan phase 6b): the sandbox folder ../../../../../GitHub/touch_projects/figure_review_2026-10-05 and scratchpads must not be named
anywhere that the production chain can reach.

Scanned: every .py file under src/, every .yaml / .yml / .json file under configs/ except configs/legacy/ (pinned legacy configs and retired baseline configs may
name sandbox files; they are never read by an active DAG node), and the scripts of the DAG runner and the launchers (scripts/analysis_workflow_*.py,
scripts/launch_*.py). Docs and tests are not scanned (tests name the sandbox on purpose, as explicit fixtures).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"figure_review|touch_projects|scratchpad|F:[/\\]+GitHub", re.IGNORECASE)


def scanned_files() -> list[Path]:
    files = [p for p in (ROOT / "src").rglob("*.py")]
    files += [p for suffix in ("*.yaml", "*.yml", "*.json") for p in (ROOT / "configs").rglob(suffix) if "legacy" not in p.relative_to(ROOT / "configs").parts]
    files += sorted((ROOT / "scripts").glob("analysis_workflow_*.py")) + sorted((ROOT / "scripts").glob("launch_*.py"))
    return sorted(set(files))


def test_scan_covers_the_expected_places():
    names = {p.relative_to(ROOT).as_posix() for p in scanned_files()}
    assert "configs/feature_outcomes.yaml" in names and "scripts/analysis_workflow_processing.py" in names
    assert "src/analysis/feature_outcomes/config.py" in names
    assert not any(n.startswith("configs/legacy/") for n in names)


def test_no_scanned_file_names_a_sandbox_path():
    hits = []
    for path in scanned_files():
        for i, line in enumerate(path.read_text(encoding="utf-8", errors="strict").splitlines()):
            if FORBIDDEN.search(line):
                hits.append(f"{path.relative_to(ROOT).as_posix()}:{i + 1}: {line.strip()[:100]}")
    assert not hits, "sandbox paths found:\n" + "\n".join(hits[:20])


def test_the_scanner_finds_what_it_is_meant_to_find():
    assert FORBIDDEN.search("../../../../../GitHub/touch_projects/figure_review_2026-10-05/x.csv")
    assert FORBIDDEN.search(r"../../../../../GitHub/touch_projects")
    assert FORBIDDEN.search("<scratchpad>")
    assert not FORBIDDEN.search("4_analysed/2_spatial/10_map_single_touch")
