"""Figure text for any figure showing depth along the normal (plan Decision 10)."""

from typing import Iterable

from matplotlib.figure import Figure

DEPTH_ALONG_NORMAL_CAVEAT = (
    "Depth along normal is overlap between rigid models, not how far the skin was pressed."
)

_NAME_FRAGMENT = "depth along normal"
_GAP_BELOW_FIGURE_INCHES = 0.05


def add_depth_along_normal_caveat(fig: Figure, shown_names: Iterable[str]) -> None:
    """Add the caveat under *fig* if a column name or label in *shown_names* is that depth.

    Call it last, just before saving: the text goes under everything already drawn.
    Any other figure is left exactly as it was.
    """
    shown = [name.replace("_", " ").lower() for name in shown_names]
    if not any(_NAME_FRAGMENT in name for name in shown):
        return
    bottom_inches = fig.get_tightbbox().y0
    fig.text(
        0.5, (bottom_inches - _GAP_BELOW_FIGURE_INCHES) / fig.get_figheight(),
        DEPTH_ALONG_NORMAL_CAVEAT,
        ha="center", va="top", color="white", fontsize=7,
    )
