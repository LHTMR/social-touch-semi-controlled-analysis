"""Pytest configuration for the analysis test suite.

Stubs heavyweight optional dependencies that are not needed for unit tests
but may be imported transitively by analysis modules.
"""


# The figure modules read their settings at import and have no built-in default folder (plan phase 6b): point them at a fixture with neutral folders.
import os  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("TOUCH_RESPONSE_FIGURE_SETTINGS", str(Path(__file__).resolve().parent / "fixtures" / "touch_response_figure_settings.yaml"))
