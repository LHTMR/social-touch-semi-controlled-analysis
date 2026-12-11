"""Entry point of the 3-D groups-of-5 receptive-field viewer (0 % without and 25 % with the coverage rule).

Window (from the repository root)::

    python scripts/launch_group_rf_3d_viewer.py --cache-dir <folder> [--config configs/group_rf_3d_viewer.yaml]

Headless prebuild of the caches, no window (one line per finished unit)::

    python scripts/launch_group_rf_3d_viewer.py --cache-dir <folder> --prebuild all --workers 1
    python scripts/launch_group_rf_3d_viewer.py --cache-dir <folder> --prebuild "ST14-02 stroke" "ST13-02 tap" --workers 1

The process is limited to the cores and the Idle priority named in the config before anything heavy runs; --workers may not exceed compute.max_workers.
"""
import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import load_viewer_config  # noqa: E402
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.cpu import limit_process  # noqa: E402
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import ViewerStore  # noqa: E402


def _show_exceptions(QMessageBox) -> None:
    def hook(exc_type, exc_value, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(msg, file=sys.stderr, flush=True)
        QMessageBox.critical(None, "Group receptive field 3-D viewer: error", msg)

    sys.excepthook = hook


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "group_rf_3d_viewer.yaml")
    ap.add_argument("--cache-dir", type=Path, required=True, help="folder where the per-unit precomputation is kept (outside the repository); created if missing")
    ap.add_argument("--prebuild", nargs="+", metavar="UNIT", help="build the caches without a window: 'all' or one or more units such as 'ST14-02 stroke'")
    ap.add_argument("--workers", type=int, help="processes of the prebuild (required with --prebuild)")
    a = ap.parse_args()
    if (a.prebuild is None) != (a.workers is None):
        ap.error("--prebuild and --workers go together")
    if a.prebuild is not None:
        from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.prebuild import prebuild
        prebuild(a.config, a.cache_dir, a.prebuild, a.workers, lambda line: print(line, flush=True))
        return
    cfg = load_viewer_config(a.config, a.cache_dir)
    limit_process(cfg)
    store = ViewerStore(cfg)
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.window import GroupRf3DWindow
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    _show_exceptions(QMessageBox)
    window = GroupRf3DWindow(store)
    window.resize(1750, 950)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
