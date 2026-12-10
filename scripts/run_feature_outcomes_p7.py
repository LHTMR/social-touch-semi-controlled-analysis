"""P7: the one production run of the groups-of-5 feature-outcome chain (plan groups-of-5-pipeline-port, phase 7), upstream reruns first.

    python scripts/run_feature_outcomes_p7.py --phase all --log-dir <folder for the logs>
    python scripts/run_feature_outcomes_p7.py --phase all --log-dir <folder> --dry-run      # checks the gates, prints the node order, runs nothing

Phases (the DAG runner scripts/analysis_workflow_processing.py is started once per phase, at Idle priority, with one BLAS thread per worker):
  upstream  configs/analyse_workflow_processing_p7_upstream.yaml: touch_prepare_sessions + touch_compute_series (providers, mtime-skipped), stimulus_extract_features (phase 3 code, forced), spatial_extract_boundary__radial (phase 2 code, done 2026-11-21, skipped as up to date).
  chain     configs/analyse_workflow_processing_p7_chain.yaml: the 11 chain nodes of configs/feature_outcomes.yaml on all 22 units (stage skipping resumes an interrupted run).
  all       upstream, then chain; stops at the first failing phase.

Gates (any failure raises before anything runs): Windows; python from the environment that imports this worktree's src (PYTHONPATH); git working tree clean; both DAG
files and configs/feature_outcomes.yaml load, the run is complete (22 units, no output suffix), node workers within the configured cap (16), the node lists are exactly the ones of
the plan. The log folder must exist and be outside the repository. A heartbeat line (elapsed time, files written in the last 5 minutes under the phase's output
folders) goes to the log every 5 minutes. Nothing here reads or writes the data root except through the DAG runner.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ruamel.yaml import YAML  # noqa: E402

HEARTBEAT_SECONDS = 300
IDLE_PRIORITY_CLASS = 0x40
UPSTREAM_DAG = REPO_ROOT / "configs" / "analyse_workflow_processing_p7_upstream.yaml"
CHAIN_DAG = REPO_ROOT / "configs" / "analyse_workflow_processing_p7_chain.yaml"
RUN_CONFIG = REPO_ROOT / "configs" / "feature_outcomes.yaml"
UPSTREAM_NODES = ("touch_prepare_sessions", "touch_compute_series", "stimulus_extract_features", "spatial_extract_boundary__radial")
UPSTREAM_FORCED = {"touch_prepare_sessions": False, "touch_compute_series": False, "stimulus_extract_features": True, "spatial_extract_boundary__radial": False}
CHAIN_NODES = ("touch_build_touch_table", "spatial_build_global_rf", "cross_feature_outcomes_inputs", "cross_search_groups", "cross_build_group_maps",
               "cross_build_group_outcomes", "cross_fit_equations", "cross_test_chance", "cross_collect_feature_outcomes", "cross_verify_feature_outcomes",
               "cross_report_feature_outcomes")
# Output folders (under 4_analysed) that each phase writes, watched by the heartbeat.
WATCHED = {
    "upstream": ("3_stimulus/10_extract_features", "2_spatial/50_extract_boundaries/iff_mean"),
    "chain": ("0_foundation/30_build_touch_table", "2_spatial/70_build_global_rf", "4_cross/40_feature_outcomes_inputs", "4_cross/50_search_groups",
              "4_cross/60_build_group_maps", "4_cross/70_build_group_outcomes", "4_cross/80_fit_equations", "4_cross/90_test_chance",
              "4_cross/95_collect_feature_outcomes", "4_cross/96_verify_feature_outcomes", "4_cross/97_report_feature_outcomes"),
}


def _tasks(dag: Path) -> dict:
    return YAML(typ="rt").load(dag.read_text(encoding="utf-8"))["tasks"]


def check_dag_files(max_workers: int) -> None:
    up, ch = _tasks(UPSTREAM_DAG), _tasks(CHAIN_DAG)
    if tuple(up) != UPSTREAM_NODES:
        raise ValueError(f"{UPSTREAM_DAG.name}: nodes {tuple(up)}, expected {UPSTREAM_NODES}")
    if tuple(ch) != CHAIN_NODES:
        raise ValueError(f"{CHAIN_DAG.name}: nodes {tuple(ch)}, expected {CHAIN_NODES}")
    for name, node in {**up, **ch}.items():
        if node["enabled"] is not True or node["bypass"] is not False:
            raise ValueError(f"node {name} must be enabled and not bypassed")
    for name, forced in UPSTREAM_FORCED.items():
        if up[name]["options"]["force_processing"] is not forced:
            raise ValueError(f"upstream node {name} must have force_processing {forced} (providers and the finished radial node skip by mtime caching)")
        if not set(up[name]["depends_on"]) <= set(UPSTREAM_NODES):
            raise ValueError(f"upstream node {name} may depend only on upstream nodes (the tuner GUI must not open)")
    if list(up["stimulus_extract_features"]["depends_on"]) != ["touch_compute_series"] or list(up["touch_compute_series"]["depends_on"]) != ["touch_prepare_sessions"]:
        raise ValueError("stimulus_extract_features needs touch_compute_series, which needs touch_prepare_sessions, so that its series and prepared input folders resolve")
    for name in CHAIN_NODES:
        o = ch[name]["options"]
        if o["config_path"] != "configs/feature_outcomes.yaml":
            raise ValueError(f"chain node {name} reads {o['config_path']}, expected configs/feature_outcomes.yaml")
        if not 1 <= int(o["workers"]) <= max_workers:
            raise ValueError(f"chain node {name}: workers {o['workers']} outside 1..{max_workers} (compute.max_workers of configs/feature_outcomes.yaml)")


def check_run_config() -> int:
    from analysis.feature_outcomes.config import load_config
    cfg = load_config(RUN_CONFIG)
    if not cfg.scope.is_complete or cfg.scope.output_suffix != "" or len(cfg.scope.units) != 22:
        raise ValueError("configs/feature_outcomes.yaml is not the complete production run (22 units, no output suffix)")
    if cfg.scope.chance_shuffles != 19 or cfg.compute.max_workers != 16 or not cfg.compute.idle_priority:
        raise ValueError("configs/feature_outcomes.yaml: 19 shuffles, a worker cap of 16 and Idle priority are required for the production run")
    return cfg.compute.max_workers


def check_environment() -> None:
    if sys.platform != "win32":
        raise OSError("the production run needs Windows (Idle priority is implemented for Windows only)")
    import analysis
    if REPO_ROOT / "src" not in Path(analysis.__file__).resolve().parents:
        raise RuntimeError(f"analysis is imported from {analysis.__file__}, not from {REPO_ROOT / 'src'}: set PYTHONPATH to this worktree's src")


def check_git_clean() -> str:
    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
        return r.stdout.strip()
    if git("status", "--porcelain"):
        raise RuntimeError("the git working tree is not clean: commit or remove the changes first (the inputs manifest records the commit)")
    return f"{git('rev-parse', '--abbrev-ref', 'HEAD')} {git('rev-parse', 'HEAD')}"


def check_log_dir(log_dir: Path) -> None:
    if not log_dir.is_dir():
        raise FileNotFoundError(f"log folder {log_dir} does not exist")
    if REPO_ROOT in log_dir.resolve().parents or log_dir.resolve() == REPO_ROOT:
        raise ValueError("the log folder must be outside the repository")


def child_environment() -> dict:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(REPO_ROOT / "src"))
    library_bin = Path(sys.prefix) / "Library" / "bin"
    env["PATH"] = f"{library_bin}{os.pathsep}{env['PATH']}"
    return env


def _recent_files(folders: list[Path], seconds: float) -> int:
    now, n = time.time(), 0
    for root in folders:
        if not root.is_dir():
            continue
        for dirpath, _, names in os.walk(root):
            for name in names:
                try:
                    if now - os.path.getmtime(os.path.join(dirpath, name)) < seconds:
                        n += 1
                except OSError:
                    pass
    return n


def run_phase(phase: str, dag: Path, log_path: Path) -> int:
    from _vendor.path_tools import get_project_data_root
    root = get_project_data_root()
    folders = [root / "4_analysed" / rel for rel in WATCHED[phase]]
    t0 = time.time()
    done = threading.Event()

    def heartbeat() -> None:
        while not done.wait(HEARTBEAT_SECONDS):
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} HEARTBEAT {phase} elapsed {time.time() - t0:.0f}s files written in the last {HEARTBEAT_SECONDS}s: "
                        f"{_recent_files(folders, HEARTBEAT_SECONDS)}\n")
    threading.Thread(target=heartbeat, daemon=True).start()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} PHASE START {phase} dag {dag.name}\n")
        log.flush()
        proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / "analysis_workflow_processing.py"), "--dag-config", str(dag)], cwd=REPO_ROOT,
                                env=child_environment(), stdout=log, stderr=subprocess.STDOUT, creationflags=IDLE_PRIORITY_CLASS)
        code = proc.wait()
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} PHASE END {phase} exit {code} runtime {time.time() - t0:.0f}s\n")
    done.set()
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("upstream", "chain", "all"), required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="check the gates and print the node order, run nothing")
    args = parser.parse_args(argv)
    check_environment()
    check_dag_files(check_run_config())
    check_log_dir(args.log_dir)
    head = check_git_clean()
    phases = ("upstream", "chain") if args.phase == "all" else (args.phase,)
    print(f"gates passed at {head}")
    for p in phases:
        print(f"{p}: {', '.join(UPSTREAM_NODES if p == 'upstream' else CHAIN_NODES)}")
    if args.dry_run:
        return 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in phases:
        code = run_phase(p, UPSTREAM_DAG if p == "upstream" else CHAIN_DAG, args.log_dir / f"p7_{p}_{stamp}.log")
        if code != 0:
            print(f"phase {p} failed with exit code {code}; see {args.log_dir}")
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
