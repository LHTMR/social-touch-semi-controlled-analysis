"""Entry point of the group receptive field viewer.

Launch from the repository root with::

    python scripts/launch_group_rf_viewer.py [--config <yaml>]
"""

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from analysis.touch_response_curves.gui.group_data import GroupStore, read_viewer_config  # noqa: E402
from analysis.touch_response_curves.gui.group_window import GroupRfViewer  # noqa: E402

# Must be set before QApplication is constructed.
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


def _show_exceptions() -> None:
    """An error in a Qt callback is printed and shown; PyQt5 would otherwise end the program without a word."""

    def hook(exc_type, exc_value, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(msg, file=sys.stderr, flush=True)
        QMessageBox.critical(None, "Group receptive field viewer: error", msg)

    sys.excepthook = hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "touch_response_curves_group_viewer.yaml")
    config = read_viewer_config(parser.parse_args().config)
    app = QApplication(sys.argv)
    _show_exceptions()
    window = GroupRfViewer(GroupStore(config))
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
