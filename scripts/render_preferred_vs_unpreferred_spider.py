"""Preferred versus not preferred spider figure (planned main figure of the groups-of-5 paper): table, figure and caption in one 4_analysed folder.

Settings: configs/preferred_vs_unpreferred_spider.yaml. Decisions: docs/figures/preferred_vs_unpreferred_spider.md.
Run (conda env social-touch-analysis, from the repo root):  python scripts/render_preferred_vs_unpreferred_spider.py
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    config_path = REPO / "configs" / "preferred_vs_unpreferred_spider.yaml"

    from analysis.feature_outcomes.preferred_spider import figure
    from analysis.feature_outcomes.preferred_spider.combination import build_table, load_group_tables
    from analysis.feature_outcomes.preferred_spider.config import load_config

    cfg = load_config(config_path)
    table = build_table(load_group_tables(cfg), cfg)
    cfg.output_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.output_folder / cfg.table_name, index=False)
    stats = figure.render(table, cfg, cfg.output_folder / cfg.figure_name)
    (cfg.output_folder / cfg.caption_name).write_text(figure.caption_text(cfg), encoding="utf-8")
    print(f"{cfg.figure_name}: {cfg.width_mm:.0f} x {stats['height_mm']:.0f} mm; fonts {stats['fonts']} pt; leaders {stats['leaders']}, "
          f"crossing the other triangle {stats['crossing']}; units with fewer than {cfg.few_groups_below} groups: {stats['few_units']}")
    print("done", cfg.output_folder)


if __name__ == "__main__":
    main()
