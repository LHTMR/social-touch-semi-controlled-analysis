"""Entry point of the 3-D groups-of-5 receptive-field viewer (0 % without and 25 % with the coverage rule).

Launch from the repository root::

    python scripts/launch_group_rf_3d_viewer.py --cache-dir <folder> [--config configs/group_rf_3d_viewer.yaml]

The process is limited to the cores and the Idle priority named in the config before anything heavy runs.
"""
import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import load_viewer_config  # noqa: E402
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.cpu import limit_process  # noqa: E402
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import ViewerStore  # noqa: E402
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.window import GroupRf3DWindow  # noqa: E402

QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


def _show_exceptions() -> None:
    def hook(exc_type, exc_value, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(msg, file=sys.stderr, flush=True)
        QMessageBox.critical(None, "Group receptive field 3-D viewer: error", msg)

    sys.excepthook = hook


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "group_rf_3d_viewer.yaml")
    ap.add_argument("--cache-dir", type=Path, required=True, help="folder where the per-unit precomputation is kept (outside the repository); created if missing")
    a = ap.parse_args()
    cfg = load_viewer_config(a.config, a.cache_dir)
    limit_process(cfg)
    store = ViewerStore(cfg)
    app = QApplication(sys.argv)
    _show_exceptions()
    window = GroupRf3DWindow(store)
    window.resize(1750, 950)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
