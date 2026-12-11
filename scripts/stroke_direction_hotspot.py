"""Stroke-direction hotspot analysis: figure 1 (hotspot position of distal-going versus proximal-going strokes per neuron), figure 3 and the result tables.

Usage:
    python scripts/stroke_direction_hotspot.py --out <new output folder> [--data-root <project data root>] [--config configs/stroke_direction_hotspot.yaml] [--workers N]
The data root is resolved like the other pipeline scripts when --data-root is not given. Decision record: docs/decisions/2026-12-11_stroke_direction_hotspot.md."""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from _vendor.path_tools import get_project_data_root  # noqa: E402
from analysis.stroke_direction.config import DEFAULT_CONFIG, load_config  # noqa: E402
from analysis.stroke_direction.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="new output folder (tables/ and figures/ are written below it)")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--workers", type=int, default=1, help="processes for the per-neuron stroke tables")
    a = ap.parse_args()
    data_root = a.data_root if a.data_root is not None else get_project_data_root()
    if data_root is None or not Path(data_root).is_dir():
        raise SystemExit("project data root not found")
    res = run(load_config(a.config), Path(data_root), a.out, a.workers)
    print(res["diff"][["neuron", "n_proximal", "n_distal", "diff_mm", "ci_lo", "ci_hi", "p_perm", "p_perm_holm", "p_loc_holm"]].round(4).to_string(index=False))
    print(f"figure 1: layout check on {res['fig1']['artists_checked']} artists, label ink spread {res['fig1']['label_spread_pt']:.2f} pt")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
