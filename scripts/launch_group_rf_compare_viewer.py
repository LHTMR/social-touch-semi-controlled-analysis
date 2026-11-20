"""Entry point of the side-by-side group receptive field viewer: two runs of the same touches, one window.

Launch from the repository root with::

    python scripts/launch_group_rf_compare_viewer.py --config <compare yaml>
"""

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from analysis.touch_response_curves.gui.group_compare import read_compare_config  # noqa: E402
from analysis.touch_response_curves.gui.group_compare_window import GroupCompareViewer  # noqa: E402
from analysis.touch_response_curves.gui.group_data import GroupStore  # noqa: E402

# Must be set before QApplication is constructed.
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


def _show_exceptions() -> None:
    """An error in a Qt callback is printed and shown; PyQt5 would otherwise end the program without a word."""

    def hook(exc_type, exc_value, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(msg, file=sys.stderr, flush=True)
        QMessageBox.critical(None, "Side-by-side group viewer: error", msg)

    sys.excepthook = hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs-root", type=Path, required=True, help="folder the input paths of the viewer configs are relative to")
    args = parser.parse_args()
    config = read_compare_config(args.config, args.inputs_root)
    app = QApplication(sys.argv)
    _show_exceptions()
    left = GroupStore(config.left.config)
    rights = {side.label: GroupStore(side.config) for side in config.right}
    window = GroupCompareViewer(config, left, rights)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
