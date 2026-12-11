"""Run the stroke-direction hotspot analysis end to end: stroke tables of the 11 neurons, result tables, figure 1 and figure 3."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .config import Neurons, load_config
from .fig_start_grid import render_start_grid
from .fig_summary import render_summary
from .strokes import build_neuron
from .tables import analysed_strokes, direction_difference_table, groups_table


def _build(args):
    neuron, session, cfg, data_root = args
    return build_neuron(neuron, session, cfg, data_root)


def run(cfg: dict, data_root: Path, out_dir: Path, workers: int = 1) -> dict:
    """Write tables/ (counts.csv, strokes_analysed.csv, results_groups.csv, direction_difference.csv, fig1_pct_outside.csv, fig3_points_beyond_spine.csv) and figures/
    (fig1_shift_by_direction.png, fig3_hotspot_vs_start_grid.png) under out_dir. The output folder must not hold results yet."""
    neurons = Neurons.from_config(cfg)
    out_dir = Path(out_dir)
    tab, fig = out_dir / "tables", out_dir / "figures"
    if tab.exists() and any(tab.iterdir()):
        raise FileExistsError(f"{tab} already holds results; use a new output folder")
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    ids = sorted(neurons.ids)                                  # the random generators run through the neurons in this order
    jobs = [(n, neurons.session[n], cfg, data_root) for n in ids]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            built = list(ex.map(_build, jobs))
    else:
        built = [_build(j) for j in jobs]
    parts, counts = [], []
    for res in built:
        s, c = analysed_strokes(res, cfg)
        c.update(orient_agreement=res["orient_agreement"], orient_n=res["orient_n"], axis_n_strokes=res["axis_n_strokes"])
        parts.append(s)
        counts.append(c)
    strokes = pd.concat(parts, ignore_index=True)
    groups = groups_table(strokes, cfg)
    diff = direction_difference_table(strokes, cfg, ids)
    pd.DataFrame(counts).to_csv(tab / "counts.csv", index=False)
    strokes.to_csv(tab / "strokes_analysed.csv", index=False)
    groups.to_csv(tab / "results_groups.csv", index=False)
    diff.to_csv(tab / "direction_difference.csv", index=False)
    r1 = render_summary(groups, diff, strokes, neurons, cfg, fig / "fig1_shift_by_direction.png")
    r1["outside"].to_csv(tab / "fig1_pct_outside.csv", index=False)
    beyond = render_start_grid(strokes, neurons, cfg, fig / "fig3_hotspot_vs_start_grid.png")
    beyond.to_csv(tab / "fig3_points_beyond_spine.csv", index=False)
    return dict(strokes=strokes, groups=groups, diff=diff, counts=pd.DataFrame(counts), fig1=r1, fig3_beyond=beyond)
