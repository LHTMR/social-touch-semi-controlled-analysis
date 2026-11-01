"""House style, palette and the single figure writer of the touch response curve figures.

Every figure of this stage goes through here, scratch ones included: one font, one
palette, a fixed canvas and no transparency. ``save_figure`` raises instead of writing a
figure that breaks those rules.

The colours reuse the Okabe-Ito order of ``rendering/neuron_type_colors.py`` for colours
only. Nothing here labels a neuron type.

This module must not know about statistics, outcomes, neurons or file locations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.collections import Collection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.image import imread  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from analysis.receptive_field_mapping.rendering.neuron_type_colors import (  # noqa: E402
    NEURON_TYPE_COLORS,
    NEURON_TYPE_ORDER,
)

POINTS_PER_INCH = 72.0
RASTER_DPI = 300

_FONT_FAMILY = "Arial"
_BASE_FONT_SIZE_PT = 7.0
_LINE_WIDTH_PT = 0.6
_SUPPORTED_FORMATS = ("png", "svg", "eps")
# A text may pass the canvas edge by this much before it counts as clipped: rounding only.
_CANVAS_TOLERANCE_PT = 0.5

NEUTRAL_INK = "#222222"
NEUTRAL_MID = "#7F7F7F"
NEUTRAL_LIGHT = "#BDBDBD"
NEUTRAL_PALE = "#E6E6E6"
HIGHLIGHT_PALE = "#FBE9C6"

# Okabe-Ito colours in the repository's order. Positions, not meanings.
CATEGORICAL_COLORS: tuple[str, ...] = tuple(NEURON_TYPE_COLORS[name] for name in NEURON_TYPE_ORDER)

# Fills for ordered levels, lowest first, keeping their order in greyscale. The first is a
# neutral, so the lowest level never reads as one more step of the colour ramp.
ORDERED_LEVEL_FILLS: tuple[str, ...] = (NEUTRAL_LIGHT, CATEGORICAL_COLORS[1], CATEGORICAL_COLORS[2], "#0A2F4E")
# Text colour readable on each of those fills.
ORDERED_LEVEL_INKS: tuple[str, ...] = (NEUTRAL_INK, NEUTRAL_INK, "#FFFFFF", "#FFFFFF")


def apply_house_style() -> None:
    """Set the rcParams of the house style. A missing house font raises."""
    font_manager.findfont(_FONT_FAMILY, fallback_to_default=False)
    matplotlib.rcParams.update(
        {
            "font.family": _FONT_FAMILY,
            "font.size": _BASE_FONT_SIZE_PT,
            "axes.titlesize": _BASE_FONT_SIZE_PT,
            "axes.labelsize": _BASE_FONT_SIZE_PT,
            "xtick.labelsize": _BASE_FONT_SIZE_PT - 0.5,
            "ytick.labelsize": _BASE_FONT_SIZE_PT - 0.5,
            "legend.fontsize": _BASE_FONT_SIZE_PT - 0.5,
            "legend.frameon": False,
            "legend.framealpha": 1.0,
            "axes.linewidth": _LINE_WIDTH_PT,
            "axes.edgecolor": NEUTRAL_INK,
            "axes.labelcolor": NEUTRAL_INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": NEUTRAL_INK,
            "ytick.color": NEUTRAL_INK,
            "xtick.major.width": _LINE_WIDTH_PT,
            "ytick.major.width": _LINE_WIDTH_PT,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
            "lines.linewidth": 1.2,
            "hatch.linewidth": 0.5,
            "text.color": NEUTRAL_INK,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.transparent": False,
            "svg.fonttype": "none",
            "ps.fonttype": 42,
        }
    )


def new_canvas(width_pt: float, height_pt: float) -> Figure:
    """Return an empty figure of exactly this size, in the house style."""
    apply_house_style()
    figure = Figure(figsize=(width_pt / POINTS_PER_INCH, height_pt / POINTS_PER_INCH), dpi=RASTER_DPI)
    FigureCanvasAgg(figure)
    return figure


def axes_at_points(figure: Figure, left_pt: float, bottom_pt: float, width_pt: float, height_pt: float):
    """Add axes placed in points from the canvas's lower left, so panels keep an exact size."""
    canvas_width_pt, canvas_height_pt = figure.get_size_inches() * POINTS_PER_INCH
    return figure.add_axes(
        (
            left_pt / canvas_width_pt,
            bottom_pt / canvas_height_pt,
            width_pt / canvas_width_pt,
            height_pt / canvas_height_pt,
        )
    )


def text_at_points(figure: Figure, x_pt: float, y_pt: float, text: str, **kwargs) -> Text:
    """Add text placed in points from the canvas's lower left."""
    canvas_width_pt, canvas_height_pt = figure.get_size_inches() * POINTS_PER_INCH
    return figure.text(x_pt / canvas_width_pt, y_pt / canvas_height_pt, text, **kwargs)


def _raise_on_transparency(figure: Figure) -> None:
    for artist in figure.findobj():
        alpha = artist.get_alpha() if hasattr(artist, "get_alpha") else None
        if alpha is not None and alpha != 1:
            raise ValueError(f"Transparency is not allowed: {artist} has alpha {alpha}")
        if isinstance(artist, Collection):
            for colors in (artist.get_facecolor(), artist.get_edgecolor()):
                rgba = np.asarray(colors)
                if rgba.size and rgba.ndim == 2 and rgba.shape[1] == 4 and np.any((rgba[:, 3] > 0) & (rgba[:, 3] < 1)):
                    raise ValueError(f"Transparency is not allowed: {artist} has a colour with alpha below 1")


def _raise_on_text_past_canvas(figure: Figure) -> None:
    box = figure.get_tightbbox(figure.canvas.get_renderer())
    width_in, height_in = figure.get_size_inches()
    tolerance_in = _CANVAS_TOLERANCE_PT / POINTS_PER_INCH
    if (
        box.x0 < -tolerance_in
        or box.y0 < -tolerance_in
        or box.x1 > width_in + tolerance_in
        or box.y1 > height_in + tolerance_in
    ):
        raise ValueError(
            f"Figure content passes the canvas: content spans x {box.x0:.3f} to {box.x1:.3f} in and "
            f"y {box.y0:.3f} to {box.y1:.3f} in, canvas is {width_in:.3f} by {height_in:.3f} in"
        )


def _raise_on_internal_names(figure: Figure) -> None:
    for text in figure.findobj(Text):
        if text.get_visible() and "_" in text.get_text():
            raise ValueError(f"Display labels only, this looks like an internal name: {text.get_text()!r}")


def _raise_unless_png_has_canvas_size(path: Path, width_pt: float, height_pt: float) -> None:
    height_px, width_px = imread(path).shape[:2]
    expected_width = round(width_pt / POINTS_PER_INCH * RASTER_DPI)
    expected_height = round(height_pt / POINTS_PER_INCH * RASTER_DPI)
    if (width_px, height_px) != (expected_width, expected_height):
        raise ValueError(
            f"{path} is {width_px} by {height_px} px, expected {expected_width} by {expected_height} px"
        )


def save_figure(
    figure: Figure,
    stem_path: Path,
    width_pt: float,
    height_pt: float,
    formats: tuple[str, ...],
    allow_overwrite: bool,
) -> list[Path]:
    """Write the figure to ``stem_path`` plus each format, on its fixed canvas, or raise.

    Raises when the canvas differs from the stated size, when content passes the canvas,
    when anything is transparent, when a text looks like an internal name, or when a file
    exists and ``allow_overwrite`` is false. Nothing crops the canvas after drawing.
    """
    unknown = sorted(set(formats) - set(_SUPPORTED_FORMATS))
    if unknown or not formats:
        raise ValueError(f"Formats must come from {_SUPPORTED_FORMATS}, got {formats}")
    size_pt = figure.get_size_inches() * POINTS_PER_INCH
    if not np.allclose(size_pt, (width_pt, height_pt)):
        raise ValueError(f"Canvas is {size_pt} pt, expected {(width_pt, height_pt)} pt")

    _raise_on_transparency(figure)
    _raise_on_internal_names(figure)
    _raise_on_text_past_canvas(figure)

    stem_path = Path(stem_path)
    paths = [stem_path.parent / f"{stem_path.name}.{extension}" for extension in formats]
    existing = [path for path in paths if path.exists()]
    if existing and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite {existing}")
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        figure.savefig(path, dpi=RASTER_DPI, facecolor="#FFFFFF")
        if path.suffix == ".png":
            _raise_unless_png_has_canvas_size(path, width_pt, height_pt)
    return paths
