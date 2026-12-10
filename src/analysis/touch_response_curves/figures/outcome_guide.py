"""The guide of the selector page: one made-up receptive field with an arrow to each of the 16 outcomes.

Everything here is invented for illustration and comes from no table. Shapes are drawn from their
stated areas, and every printed number is computed from the stated values, so a mock that stops being
consistent raises when the page is written. Outcome names come from the caller, which reads them from
the runs' settings, so an arrow carries the words printed above a figure's panel.

Where each definition comes from:

- Firing outcomes: columns named in ``configs/touch_response_curves.yaml``, read per touch by
  ``read_regions`` in ``stats_design/analysis_v1/code/av1_maps.py`` and ``touch_raw_max`` in
  ``moving_window_k30_fullrange/similarity_boxes/code/sb_compute.py``, both of the 2026-11 sandbox investigation (not part of this repository).
- Map outcomes: ``gui/group_data.py``, ``derive_outcomes``, a copy of the run's ``characteristics``
  and ``cm_chars``.
- Perimeters: ``methods/area_curve.py``, in the run's folder beside the scripts above.

The look follows the RF viewer, ``gui/group_drawing.py``. Its colour map, start scale and perimeter
colours are read from ``configs/legacy/touch_response_curves_group_viewer.yaml``. Its line widths and peak
mark are written inline there, so they are copied below, and a test draws with the viewer's own
functions and fails if they stop agreeing.

How a frame's IFF is computed from spikes happens before the merged tables and is not in that code, so
the guide says so instead of showing a calculation.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.path import Path as GeometryPath
from ruamel.yaml import YAML

from analysis.touch_response_curves.presentation import CATEGORICAL_COLORS, HIGHLIGHT_PALE, NEUTRAL_INK, NEUTRAL_MID

GUIDE_TAG = "Made up for illustration"

_N_OUTLINE_POINTS = 180
_RASTER_STEP_MM = 0.1
_RASTER_LIMIT_MM = 26.0
_OVERLAP_TOLERANCE_MM2 = 1.5
_IGNORED_WORDS = re.compile(r"coverage.matched|foot_area_ratio|foot_dice_cm|peak_dist_cm", flags=re.IGNORECASE)
_FORBIDDEN_WORDS = re.compile(r"\b(cell|cells|leak|leaks|leakage)\b", flags=re.IGNORECASE)

_COVERAGE_INK = CATEGORICAL_COLORS[0]

_VIEWER_CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs" / "legacy" / "touch_response_curves_group_viewer.yaml"
# Copied from gui/group_drawing.py, where they are inline: _draw_record_perimeters,
# _add_line and _panel_map. tests/test_touch_response_outcome_guide.py fails if they stop agreeing.
RECORD_PERIMETER_WIDTH_PT = 1.5
PERIMETER_OUTLINE_EXTRA_PT = 1.3
PERIMETER_OUTLINE_COLOUR = "black"
PEAK_COLOUR = "lime"
NO_DATA_GREY_LEVEL = "0.86"
NO_DATA_EDGE_LEVEL = "0.6"
_NO_DATA_GREY = to_hex(NO_DATA_GREY_LEVEL)
_NO_DATA_EDGE = to_hex(NO_DATA_EDGE_LEVEL)
_SVG_UNITS_PER_POINT = 96.0 / 72.0
# The viewer shows one foot per panel; here two share a panel, so the others are told apart by their lines.
_REFERENCE_DASH = "8 4"
_MINIMUM_NUMBER_CONTRAST = 4.5

Point = tuple[float, float]
Wobble = tuple[tuple[int, float, float], ...]


class OutcomeGuideError(ValueError):
    """The made-up numbers, shapes or names of the guide do not agree."""


def _raise_unless(condition: bool, message: str) -> None:
    if not condition:
        raise OutcomeGuideError(message)


# --- The made-up values -------------------------------------------------------------------------

_TOUCH_OUTER_HZ = (30.0, 38.0)
_TOUCH_MID_HZ = (54.0, 62.0)
_TOUCH_CORE_HZ = (78.0, 84.0)
_TOUCH_FRAME_IFF_HZ = (0.0, 14.0, 22.0, 33.0, 52.0, 66.0, 84.0, 96.0, 78.0, 44.0, 0.0)

_CORE_AREA_MM2 = 60.0
_MID_AREA_MM2 = 150.0
_FOOT_AREA_MM2 = 300.0
_REFERENCE_FOOT_MM2 = 400.0
_FOOT_OVERLAP_REFERENCE_MM2 = 270.0
_COVERAGE_MM2 = 700.0
_COVERAGE_SQUARES = 2800
_COVERAGE_SQUARE_MM2 = 0.25

_GROUP_PEAK: Point = (0.0, -4.0)
_REFERENCE_PEAK: Point = (12.0, 1.0)

_GROUP_CORE_CENTRE: Point = (-1.0, -2.5)
_GROUP_MID_CENTRE: Point = (-1.5, -1.2)
_GROUP_FOOT_CENTRE: Point = (-2.0, 0.0)
# Placed so that the drawn shapes overlap by the stated areas; the check below measures them.
_REFERENCE_FOOT_CENTRE: Point = (0.8, 0.0)
_COVERAGE_CENTRE: Point = (-2.5, 0.0)
_COVERAGE_HALF_WIDTHS: Point = (13.5, 14.0)

_CORE_WOBBLE: Wobble = ((2, 0.05, 0.4), (3, 0.03, 1.0))
_MID_WOBBLE: Wobble = ((2, 0.06, 0.6), (3, 0.04, 1.2))
_FOOT_WOBBLE: Wobble = ((2, 0.07, 0.5), (3, 0.05, 1.4))
_REFERENCE_WOBBLE: Wobble = ((2, 0.06, 2.2), (3, 0.05, 0.3))

# The made-up group map's firing at each perimeter: it falls from the peak out to the edge of coverage.
_MAP_PEAK_HZ = 90.0
_MAP_CORE_LEVEL_HZ = 70.0
_MAP_MID_LEVEL_HZ = 45.0
_MAP_FOOT_LEVEL_HZ = 20.0
_MAP_EDGE_LEVEL_HZ = 8.0
_MAP_BAND_HZ = 1.5
_MAP_MARGIN_MM = 4.0  # map_margin_mm of the viewer's settings, read and compared in _read_viewer_style.
_BAND_OUTLINE_STEP = 2
_FIELD_TOLERANCE_HZ = 0.5
_HATCH_FROM_X_MM = 1.5
_CORE_WORD_MM: Point = (-1.3, 0.2)
_MID_WORD_MM: Point = (-1.5, 3.6)
_FOOT_WORD_MM: Point = (-1.8, 6.8)


def _dice(overlap: float, first: float, second: float) -> float:
    """Return Dice as the run computes it: twice the shared skin over the two areas added."""
    return 2.0 * overlap / (first + second)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _number(value: float) -> str:
    """Print a whole number without decimals; anything else raises, so a worked sum stays exact."""
    _raise_unless(float(value).is_integer(), f"{value} is not a whole number")
    return str(int(value))


def _sum_text(values: Sequence[float]) -> str:
    return f"({' + '.join(_number(value) for value in values)}) ÷ {len(values)}"


# --- Shapes, in made-up millimetres -------------------------------------------------------------


def _shoelace_area(outline: np.ndarray) -> float:
    x, y = outline[:, 0], outline[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _blob(centre: Point, area_mm2: float, wobble: Wobble) -> np.ndarray:
    """Return a closed wobbly outline holding exactly the stated area, one point per equal angle."""
    theta = np.linspace(0.0, 2.0 * math.pi, _N_OUTLINE_POINTS, endpoint=False)
    radius = np.ones_like(theta)
    for frequency, amplitude, phase in wobble:
        radius += amplitude * np.cos(frequency * theta - phase)
    unit = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
    return unit * math.sqrt(area_mm2 / _shoelace_area(unit)) + np.array(centre)


def _rounded_box(centre: Point, half_widths: Point, area_mm2: float) -> np.ndarray:
    """Return a rounded box holding exactly the stated area, one point per equal parameter step."""
    theta = np.linspace(0.0, 2.0 * math.pi, _N_OUTLINE_POINTS, endpoint=False)
    x = half_widths[0] * np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** 0.5
    y = half_widths[1] * np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** 0.5
    unit = np.column_stack((x, y))
    return unit * math.sqrt(area_mm2 / _shoelace_area(unit)) + np.array(centre)


def _at_angle(outline: np.ndarray, degrees: float) -> Point:
    """Return the outline's point at a parameter angle: where an arrow ends on a perimeter."""
    index = round(degrees / 360.0 * _N_OUTLINE_POINTS) % _N_OUTLINE_POINTS
    return float(outline[index, 0]), float(outline[index, 1])


def _is_inside(outline: np.ndarray, points: np.ndarray) -> np.ndarray:
    return GeometryPath(outline).contains_points(points)


def _raster_points() -> np.ndarray:
    axis = np.arange(-_RASTER_LIMIT_MM, _RASTER_LIMIT_MM, _RASTER_STEP_MM)
    x, y = np.meshgrid(axis, axis)
    return np.column_stack((x.ravel(), y.ravel()))


def _measured_area(points: np.ndarray, *outlines: np.ndarray) -> float:
    """Return the area inside every outline, counted on a fine grid."""
    inside = np.ones(len(points), dtype=bool)
    for outline in outlines:
        inside &= _is_inside(outline, points)
    return float(inside.sum()) * _RASTER_STEP_MM**2


@dataclass(frozen=True)
class _Shapes:
    core: np.ndarray
    mid: np.ndarray
    foot: np.ndarray
    reference: np.ndarray
    coverage: np.ndarray


def _build_shapes() -> _Shapes:
    return _Shapes(
        core=_blob(_GROUP_CORE_CENTRE, _CORE_AREA_MM2, _CORE_WOBBLE),
        mid=_blob(_GROUP_MID_CENTRE, _MID_AREA_MM2, _MID_WOBBLE),
        foot=_blob(_GROUP_FOOT_CENTRE, _FOOT_AREA_MM2, _FOOT_WOBBLE),
        reference=_blob(_REFERENCE_FOOT_CENTRE, _REFERENCE_FOOT_MM2, _REFERENCE_WOBBLE),
        coverage=_rounded_box(_COVERAGE_CENTRE, _COVERAGE_HALF_WIDTHS, _COVERAGE_MM2),
    )


def _raise_unless_mock_consistent(shapes: _Shapes) -> None:
    """Measure the drawn shapes and raise unless they hold what the page says."""
    for name, outline, stated in (
        ("core", shapes.core, _CORE_AREA_MM2),
        ("mid", shapes.mid, _MID_AREA_MM2),
        ("foot", shapes.foot, _FOOT_AREA_MM2),
        ("reference foot", shapes.reference, _REFERENCE_FOOT_MM2),
        ("coverage", shapes.coverage, _COVERAGE_MM2),
    ):
        _raise_unless(abs(_shoelace_area(outline) - stated) < 1e-6, f"{name}: drawn area differs from the stated {stated}")

    points = _raster_points()
    for name, stated, outlines in (
        ("reference", _FOOT_OVERLAP_REFERENCE_MM2, (shapes.foot, shapes.reference)),
    ):
        measured = _measured_area(points, *outlines)
        _raise_unless(
            abs(measured - stated) <= _OVERLAP_TOLERANCE_MM2,
            f"Foot overlap with the {name}: drawn {measured:.1f} mm², stated {stated} mm²",
        )

    for inner, outer, name in (
        (shapes.core, shapes.mid, "core in mid"),
        (shapes.mid, shapes.foot, "mid in foot"),
        (shapes.foot, shapes.coverage, "group foot in coverage"),
    ):
        _raise_unless(bool(_is_inside(outer, inner).all()), f"Not nested: {name}")

    for point, outline, wanted, name in (
        (_GROUP_PEAK, shapes.core, True, "group peak in its core"),
        (_REFERENCE_PEAK, shapes.reference, True, "reference peak in the reference foot"),
        (_REFERENCE_PEAK, shapes.coverage, False, "reference peak beyond the group's coverage"),
    ):
        _raise_unless(bool(_is_inside(outline, np.array([point]))[0]) == wanted, f"Peak misplaced: {name}")

    _raise_unless(_COVERAGE_SQUARES * _COVERAGE_SQUARE_MM2 == _COVERAGE_MM2, "Coverage is not squares × area of a square")
    firing_values = (*_TOUCH_OUTER_HZ, *_TOUCH_MID_HZ, *_TOUCH_CORE_HZ)
    _raise_unless(max(_TOUCH_FRAME_IFF_HZ) > max(firing_values), "The mock's raw value should top its map values")


# --- The RF viewer's look -----------------------------------------------------------------------


@dataclass(frozen=True)
class _ViewerStyle:
    """The RF viewer's colour map, its start scale in Hz and its perimeter colours."""

    colormap_name: str
    scale_hz: tuple[float, float]
    core: str
    mid: str
    foot: str

    def colour(self, value_hz: float) -> str:
        """Return what the viewer's colour map gives for this firing value on this scale."""
        low, high = self.scale_hz
        _raise_unless(low <= value_hz <= high, f"{value_hz} Hz lies outside the colour scale {self.scale_hz}")
        return to_hex(matplotlib.colormaps[self.colormap_name]((value_hz - low) / (high - low)))


def _read_viewer_style(path: Path = _VIEWER_CONFIG_PATH) -> _ViewerStyle:
    """Read the viewer's own settings. A missing file or key raises."""
    with open(path, encoding="utf-8") as handle:
        display = YAML(typ="safe").load(handle)["display"]
    _raise_unless(float(display["map_margin_mm"]) == _MAP_MARGIN_MM, f"{path}: map margin {display['map_margin_mm']}, the guide draws {_MAP_MARGIN_MM}")
    low, high = (float(value) for value in display["manual_scale_hz"])
    colours = display["perimeter_colours"]
    return _ViewerStyle(str(display["map_colormap"]), (low, high), str(colours["core"]), str(colours["mid"]), str(colours["foot"]))


def _luminance(colour: str) -> float:
    linear = [channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4 for channel in to_rgb(colour)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(first: str, second: str) -> float:
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _readable_ink(fill: str) -> str:
    """Return black or white, whichever reads better on this fill, or raise if neither reads."""
    ink = max(("#000000", "#FFFFFF"), key=lambda candidate: _contrast(candidate, fill))
    _raise_unless(_contrast(ink, fill) >= _MINIMUM_NUMBER_CONTRAST, f"No readable number on {fill}")
    return ink


# --- SVG pieces ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _View:
    """Places made-up millimetres on an SVG panel, with y upwards as on a map."""

    x0: float
    y0: float
    scale: float

    def xy(self, point: Point) -> Point:
        return self.x0 + self.scale * point[0], self.y0 - self.scale * point[1]

    def path(self, outline: np.ndarray) -> str:
        pairs = (self.xy((float(x), float(y))) for x, y in outline)
        return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pairs) + " Z"


def _perimeter(view: _View, outline: np.ndarray, colour: str, width_pt: float, dash: str = "") -> str:
    """Return a perimeter as the viewer draws it: its colour over a slightly wider black line."""
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    path = view.path(outline)
    width = width_pt * _SVG_UNITS_PER_POINT
    under = (width_pt + PERIMETER_OUTLINE_EXTRA_PT) * _SVG_UNITS_PER_POINT
    return (
        f'<path class="guide-perimeter-under" d="{path}" fill="none" stroke="{PERIMETER_OUTLINE_COLOUR}" stroke-width="{under:.2f}"{dashes}/>'
        f'<path class="guide-perimeter" d="{path}" fill="none" stroke="{colour}" stroke-width="{width:.2f}"{dashes}/>'
    )


def _field_stops(shapes: _Shapes) -> tuple[tuple[float, np.ndarray], ...]:
    """Return the map's levels: its perimeters are lines of equal firing, falling from the peak to the edge."""
    return (
        (_MAP_EDGE_LEVEL_HZ, shapes.coverage),
        (_MAP_FOOT_LEVEL_HZ, shapes.foot),
        (_MAP_MID_LEVEL_HZ, shapes.mid),
        (_MAP_CORE_LEVEL_HZ, shapes.core),
        (_MAP_PEAK_HZ, np.tile(np.array(_GROUP_PEAK), (_N_OUTLINE_POINTS, 1))),
    )


def _field_outline(shapes: _Shapes, level_hz: float) -> np.ndarray:
    """Return the line where the map holds this firing value, a blend of its two neighbouring perimeters."""
    stops = _field_stops(shapes)
    for (lower_hz, lower), (upper_hz, upper) in zip(stops[:-1], stops[1:]):
        if lower_hz <= level_hz <= upper_hz:
            return lower + (level_hz - lower_hz) / (upper_hz - lower_hz) * (upper - lower)
    raise OutcomeGuideError(f"The made-up map holds no {level_hz} Hz")


def _field_value(shapes: _Shapes, point: Point) -> float:
    """Return the map's firing at a point, or raise outside the skin the map covers."""
    array = np.array([point])
    _raise_unless(bool(_is_inside(shapes.coverage, array)[0]), f"{point} lies outside the made-up map")
    low, high = _MAP_EDGE_LEVEL_HZ, _MAP_PEAK_HZ
    for _ in range(30):
        middle = (low + high) / 2.0
        if _is_inside(_field_outline(shapes, middle), array)[0]:
            low = middle
        else:
            high = middle
    return low


def _left_crossing(outline: np.ndarray, y_mm: float) -> float:
    """Return where a closed outline first meets this height, coming from the left, or raise if it never does."""
    y_next = np.roll(outline[:, 1], -1)
    x_next = np.roll(outline[:, 0], -1)
    meets = (outline[:, 1] - y_mm) * (y_next - y_mm) <= 0
    _raise_unless(bool(meets.any()) and not bool(np.any(outline[:, 1][meets] == y_next[meets])), f"Outline does not cross height {y_mm} cleanly")
    share = (y_mm - outline[:, 1][meets]) / (y_next[meets] - outline[:, 1][meets])
    return float(np.min(outline[:, 0][meets] + share * (x_next[meets] - outline[:, 0][meets])))


def _heat_map(view: _View, shapes: _Shapes, style: _ViewerStyle) -> str:
    """Return the made-up group map: no-data grey, then firing bands coloured by the viewer's colour map."""
    x_low, y_high = view.xy((float(shapes.coverage[:, 0].min()) - _MAP_MARGIN_MM, float(shapes.coverage[:, 1].max()) + _MAP_MARGIN_MM))
    x_high, y_low = view.xy((float(shapes.coverage[:, 0].max()) + _MAP_MARGIN_MM, float(shapes.coverage[:, 1].min()) - _MAP_MARGIN_MM))
    pieces = [f'<rect x="{x_low:.1f}" y="{y_high:.1f}" width="{x_high - x_low:.1f}" height="{y_low - y_high:.1f}" fill="{_NO_DATA_GREY}" stroke="{_NO_DATA_EDGE}" stroke-width="0.8"/>']
    level = _MAP_EDGE_LEVEL_HZ
    while level < _MAP_PEAK_HZ:
        band = _field_outline(shapes, level)[:: _BAND_OUTLINE_STEP]
        middle = min(level + _MAP_BAND_HZ / 2.0, _MAP_PEAK_HZ)
        pieces.append(f'<path class="guide-heat" data-hz="{middle:g}" d="{view.path(band)}" fill="{style.colour(middle)}"/>')
        level += _MAP_BAND_HZ
    return "".join(pieces)


def _colour_bar(style: _ViewerStyle, x: float, y: float, width: float, gradient_id: str) -> str:
    """Return the Hz scale, sampled from the colour map, with the viewer's arrow ends for values beyond it."""
    low, high = style.scale_hz
    n_stops = 21
    stops = "".join(
        f'<stop offset="{index / (n_stops - 1):.3f}" stop-color="{style.colour(low + (high - low) * index / (n_stops - 1))}"/>'
        for index in range(n_stops)
    )
    height = 9.0
    pieces = [
        f'<defs><linearGradient id="{gradient_id}">{stops}</linearGradient></defs>',
        _text(x, y - 4.0, "Colour: firing (Hz)"),
        f'<polygon points="{x - 7:.1f},{y + height / 2:.1f} {x:.1f},{y:.1f} {x:.1f},{y + height:.1f}" fill="{style.colour(low)}"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" fill="url(#{gradient_id})"/>',
        f'<polygon points="{x + width + 7:.1f},{y + height / 2:.1f} {x + width:.1f},{y:.1f} {x + width:.1f},{y + height:.1f}" fill="{style.colour(high)}"/>',
    ]
    for tick in np.linspace(low, high, 5):
        tick_x = x + width * (tick - low) / (high - low)
        pieces.append(f'<line x1="{tick_x:.1f}" y1="{y + height:.1f}" x2="{tick_x:.1f}" y2="{y + height + 3:.1f}" stroke="{NEUTRAL_INK}" stroke-width="0.8"/>')
        pieces.append(_text(tick_x, y + height + 14.0, f"{tick:g}", anchor="middle"))
    return "".join(pieces)


def _halo_line(start: Point, end: Point) -> str:
    """Return a line that reads on any part of the map: white over a slightly wider black."""
    ends = f'x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" y2="{end[1]:.1f}"'
    return f'<line {ends} stroke="#000000" stroke-width="3"/><line {ends} stroke="#FFFFFF" stroke-width="1.3"/>'


def _outline(view: _View, outline: np.ndarray, *, fill: str = "none", ink: str = NEUTRAL_INK, width: float = 1.4, dash: str = "") -> str:
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{view.path(outline)}" fill="{fill}" stroke="{ink}" stroke-width="{width}"{dashes}/>'


def _text(x: float, y: float, words: str, *, anchor: str = "start", css: str = "guide-small", fill: str = "") -> str:
    ink = f' style="fill:{fill}"' if fill else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{css}"{ink}>{html.escape(words)}</text>'


def _arrow(name: str, value: str, label_xy: Point, anchor: str, start: Point, tip: Point) -> str:
    """Return one outcome's arrow, with its printed name and worked value at the tail.

    Black over a white edge, so it reads on the white panel, on dark firing and on bright firing.
    """
    head = _arrow_head_corners(start, tip)
    base = ((head[1][0] + head[2][0]) / 2.0, (head[1][1] + head[2][1]) / 2.0)
    corners = " ".join(f"{x:.1f},{y:.1f}" for x, y in head)
    return (
        f'<g class="guide-arrow" data-outcome="{html.escape(name)}">'
        f"{_text(label_xy[0], label_xy[1], name, anchor=anchor, css='guide-arrow-name')}"
        f"{_text(label_xy[0], label_xy[1] + 14.0, value, anchor=anchor, css='guide-arrow-value')}"
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{base[0]:.1f}" y2="{base[1]:.1f}" stroke="#FFFFFF" stroke-width="3.4"/>'
        f'<line class="guide-arrow-line" x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{base[0]:.1f}" y2="{base[1]:.1f}" stroke="#000000" stroke-width="1.4"/>'
        f'<polygon points="{corners}" fill="#000000" stroke="#FFFFFF" stroke-width="1"/></g>'
    )


def _peak_mark(path: str, name: str, *, fill: str = "none") -> str:
    """Return a peak mark in the viewer's peak colour, with a black edge so it reads on the bright map."""
    return (
        f'<path d="{path}" fill="none" stroke="#000000" stroke-width="4"/>'
        f'<path d="{path}" fill="{fill}" stroke="{PEAK_COLOUR}" stroke-width="2"><title>{html.escape(name)}</title></path>'
    )


def _plus(view: _View, point: Point, name: str) -> str:
    x, y = view.xy(point)
    return _peak_mark(f"M{x - 6:.1f} {y:.1f} H{x + 6:.1f} M{x:.1f} {y - 6:.1f} V{y + 6:.1f}", name)


def _cross(view: _View, point: Point, name: str) -> str:
    x, y = view.xy(point)
    return _peak_mark(f"M{x - 5:.1f} {y - 5:.1f} L{x + 5:.1f} {y + 5:.1f} M{x - 5:.1f} {y + 5:.1f} L{x + 5:.1f} {y - 5:.1f}", name)


def _scale_bar(view: _View, x: float, y: float) -> str:
    length = 10.0 * view.scale
    return (
        f'<path d="M{x:.1f} {y - 3:.1f} V{y:.1f} H{x + length:.1f} V{y - 3:.1f}" fill="none" stroke="{NEUTRAL_MID}" stroke-width="1"/>'
        + _text(x + length / 2.0, y + 12.0, "10 mm", anchor="middle")
    )


def _hatch(pattern_id: str, ink: str, spacing: int, degrees: int) -> str:
    return (
        f'<pattern id="{pattern_id}" patternUnits="userSpaceOnUse" width="{spacing}" height="{spacing}" patternTransform="rotate({degrees})">'
        f'<line x1="0" y1="0" x2="0" y2="{spacing}" stroke="{ink}" stroke-width="0.9" stroke-opacity="0.75"/></pattern>'
    )


def _svg(width: int, height: int, title: str, body: str) -> str:
    return (
        f'<svg class="guide-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
        f"<title>{html.escape(title)}</title>{body}</svg>"
    )


# --- The one drawing ----------------------------------------------------------------------------

_GLOBAL_WIDTH = 920
_GLOBAL_HEIGHT = 586
_LEFT_LABEL_X = 8.0
_LEFT_ARROW_X = 158.0
_RIGHT_LABEL_X = 670.0
_RIGHT_ARROW_X = 662.0
_SQUARE_WIDTH = 20.0
_SQUARE_HEIGHT = 15.0
# One region per entry, from the top of the left column: its values, the height of its two rows on the map
# in made-up mm (lower value on the upper row, nearer the edge), and where its mean and max labels sit.
_FIRING_ROWS_MM = {"outer": 6.2, "mid": 1.6, "core": -1.7}
# Each label sits below its arrow's tip, so the arrow rises to the tip and stays under the upper square.
_FIRING_LABEL_Y = {"outer": (192.0, 222.0), "mid": (252.0, 282.0), "core": (312.0, 342.0)}
_GLOBAL_VIEW = _View(455.0, 250.0, 12.0)
_TIP_TOUCH_TOLERANCE_PX = 0.6
_ARROW_HEAD_LENGTH = 8.0
_ARROW_HEAD_HALF_WIDTH = 3.5


@dataclass(frozen=True)
class _Square:
    """One firing value on the drawing, in SVG units."""

    value: float
    left: float
    top: float

    @property
    def right(self) -> float:
        return self.left + _SQUARE_WIDTH

    @property
    def bottom(self) -> float:
        return self.top + _SQUARE_HEIGHT

    @property
    def number_centre(self) -> Point:
        return self.left + _SQUARE_WIDTH / 2.0, self.top + _SQUARE_HEIGHT / 2.0

    @property
    def number_baseline(self) -> float:
        return self.top + 11.5

    def touches(self, point: Point) -> bool:
        """Return whether a point lies on this square's edge, or within a rounding margin of it."""
        margin = _TIP_TOUCH_TOLERANCE_PX
        inside_outer = self.left - margin <= point[0] <= self.right + margin and self.top - margin <= point[1] <= self.bottom + margin
        inside_inner = self.left + margin < point[0] < self.right - margin and self.top + margin < point[1] < self.bottom - margin
        return inside_outer and not inside_inner

    def number_is_under(self, point: Point) -> bool:
        """Return whether a point lies on the printed digits, which are about 15 wide and rest on the baseline."""
        centre_x = self.left + _SQUARE_WIDTH / 2.0
        return abs(point[0] - centre_x) <= 7.5 and self.number_baseline - 9.0 <= point[1] <= self.number_baseline


@dataclass(frozen=True)
class _FiringRegion:
    """One region's two squares and where its two arrows start and end."""

    name: str
    mean_key: str
    max_key: str
    low: _Square
    high: _Square
    mean_start: Point
    mean_tip: Point
    max_start: Point
    max_tip: Point


def _where_line_enters(start: Point, square: _Square) -> Point:
    """Return where the line from a point to a square's number first reaches the square's edge."""
    target = square.number_centre
    dx, dy = target[0] - start[0], target[1] - start[1]
    _raise_unless(dx > 0 and dy != 0, f"An arrow must come from the left, not along an edge: {start}")
    edge_y = square.bottom if dy < 0 else square.top
    share = max((square.left - start[0]) / dx, (edge_y - start[1]) / dy)
    return start[0] + share * dx, start[1] + share * dy


def _arrow_head_corners(start: Point, tip: Point) -> tuple[Point, Point, Point]:
    """Return an arrow head's tip and two back corners."""
    length = math.hypot(tip[0] - start[0], tip[1] - start[1])
    _raise_unless(length > 0, f"Arrow ending at {tip} has no length")
    ux, uy = (tip[0] - start[0]) / length, (tip[1] - start[1]) / length
    base = (tip[0] - _ARROW_HEAD_LENGTH * ux, tip[1] - _ARROW_HEAD_LENGTH * uy)
    return (
        tip,
        (base[0] - _ARROW_HEAD_HALF_WIDTH * uy, base[1] + _ARROW_HEAD_HALF_WIDTH * ux),
        (base[0] + _ARROW_HEAD_HALF_WIDTH * uy, base[1] - _ARROW_HEAD_HALF_WIDTH * ux),
    )


def _firing_layout(view: _View, shapes: _Shapes) -> tuple[_FiringRegion, ...]:
    """Place each value where the map holds it, inside its region, and end the arrows on the squares.

    A mean is neither of its two values, so its arrow ends where the two squares meet, touching both.
    A max arrow is aimed at the higher square's number and ends at that square's edge.
    """
    half_width_mm = _SQUARE_WIDTH / 2.0 / view.scale
    half_height_mm = _SQUARE_HEIGHT / 2.0 / view.scale
    regions = []
    for name, values, outside_of, inside_of, mean_key, max_key in (
        ("outer", _TOUCH_OUTER_HZ, shapes.mid, shapes.foot, "mean_outer_band_firing", "max_outer_band_firing"),
        ("mid", _TOUCH_MID_HZ, shapes.core, shapes.mid, "mean_mid_band_firing", "max_mid_band_firing"),
        ("core", _TOUCH_CORE_HZ, None, shapes.core, "mean_core_firing", "max_core_firing"),
    ):
        _raise_unless(len(values) == 2 and values[1] == max(values), f"{mean_key}: expected two values, the highest second")
        squares = []
        for row, value in enumerate(values):
            y_mm = _FIRING_ROWS_MM[name] - row * _SQUARE_HEIGHT / view.scale
            x_mm = _left_crossing(_field_outline(shapes, value), y_mm)
            drawn_value = _field_value(shapes, (x_mm, y_mm))
            _raise_unless(abs(drawn_value - value) <= _FIELD_TOLERANCE_HZ, f"The map holds {drawn_value:.2f} Hz where the square says {value} Hz")
            corners = np.array(
                [(x_mm + dx, y_mm + dy) for dx in (-half_width_mm, half_width_mm) for dy in (-half_height_mm, half_height_mm)]
            )
            _raise_unless(bool(_is_inside(inside_of, corners).all()), f"Square of {value} Hz leaves its region")
            _raise_unless(outside_of is None or not _is_inside(outside_of, corners).any(), f"Square of {value} Hz enters the region inside it")
            left, centre_y = view.xy((x_mm - half_width_mm, y_mm))
            squares.append(_Square(value, left, centre_y - _SQUARE_HEIGHT / 2.0))
        low, high = squares
        _raise_unless(low.left < high.left < low.right, f"{name}: the squares of {values} do not share an edge")
        mean_y, max_y = _FIRING_LABEL_Y[name]
        mean_start, max_start = (_LEFT_ARROW_X, mean_y - 3.0), (_LEFT_ARROW_X, max_y - 3.0)
        mean_tip = (high.left, high.top)
        max_tip = _where_line_enters(max_start, high)
        region = _FiringRegion(name, mean_key, max_key, low, high, mean_start, mean_tip, max_start, max_tip)
        _raise_unless(low.touches(mean_tip) and high.touches(mean_tip), f"{mean_key}: the arrow does not touch both squares")
        _raise_unless(high.touches(max_tip), f"{max_key}: the arrow does not touch the higher square")
        for start, tip, key in ((mean_start, mean_tip, mean_key), (max_start, max_tip, max_key)):
            for corner in _arrow_head_corners(start, tip):
                _raise_unless(not low.number_is_under(corner) and not high.number_is_under(corner), f"{key}: the arrow covers a printed number")
        regions.append(region)
    return tuple(regions)


def _firing_squares(view: _View, shapes: _Shapes, style: _ViewerStyle, label_of: Callable[[str], str]) -> tuple[list[str], list[str]]:
    """Return the squares and the firing arrows that end on them."""
    marks, arrows = [], []
    for region in _firing_layout(view, shapes):
        for square in (region.low, region.high):
            fill = style.colour(square.value)
            edge = 2.2 if square is region.high else 0.9
            marks.append(
                f'<rect class="guide-value-square" data-hz="{_number(square.value)}" x="{square.left:.1f}" y="{square.top:.1f}" width="{_SQUARE_WIDTH}" height="{_SQUARE_HEIGHT}" fill="{fill}" stroke="#000000" stroke-width="{edge}"/>'
            )
            marks.append(_text(square.number_centre[0], square.number_baseline, _number(square.value), anchor="middle", css="guide-value-in-square", fill=_readable_ink(fill)))
        mean_y, max_y = _FIRING_LABEL_Y[region.name]
        values = (region.low.value, region.high.value)
        arrows.append(_arrow(label_of(region.mean_key), f"= {_number(_mean(values))} Hz", (_LEFT_LABEL_X, mean_y), "start", region.mean_start, region.mean_tip))
        arrows.append(_arrow(label_of(region.max_key), f"= {_number(max(values))} Hz", (_LEFT_LABEL_X, max_y), "start", region.max_start, region.max_tip))
    return marks, arrows


def _raw_trace(label_of: Callable[[str], str]) -> list[str]:
    """Return the small frame-by-frame trace, the one firing outcome that is not a place on the map."""
    left, right, bottom, height = 34.0, 190.0, 452.0, 52.0
    n_steps = len(_TOUCH_FRAME_IFF_HZ) - 1
    top_value = max(_TOUCH_FRAME_IFF_HZ)

    def trace_y(value: float) -> float:
        return bottom - height * value / top_value

    step = (right - left) / n_steps
    trace = [f"M{left:.1f} {trace_y(_TOUCH_FRAME_IFF_HZ[0]):.1f}"]
    for index, value in enumerate(_TOUCH_FRAME_IFF_HZ[1:], start=1):
        trace.append(f"H{left + step * index:.1f} V{trace_y(value):.1f}")
    peak_x = left + step * _TOUCH_FRAME_IFF_HZ.index(top_value)
    return [
        f'<path d="M{left:.1f} {trace_y(top_value):.1f} V{bottom:.1f} H{right:.1f}" fill="none" stroke="{NEUTRAL_MID}" stroke-width="1"/>',
        _text(left - 4.0, bottom + 4.0, "0", anchor="end"),
        _text(left - 4.0, trace_y(top_value) + 4.0, _number(top_value), anchor="end"),
        _text(left, bottom + 14.0, "The same touch, frame by frame"),
        f'<path d="{" ".join(trace)}" fill="none" stroke="{NEUTRAL_INK}" stroke-width="1.8"/>',
        _arrow(label_of("max_raw_iff"), f"= {_number(top_value)} Hz", (_LEFT_LABEL_X, 374.0), "start", (92.0, 372.0), (peak_x + step / 2.0, trace_y(top_value) - 2.0)),
    ]


def _inside_both(point: Point, first: np.ndarray, second: np.ndarray, name: str) -> Point:
    array = np.array([point])
    _raise_unless(bool(_is_inside(first, array)[0] and _is_inside(second, array)[0]), f"{name} arrow ends outside the overlap")
    return point


def _along(start: Point, end: Point, share: float) -> Point:
    return start[0] + share * (end[0] - start[0]), start[1] + share * (end[1] - start[1])


def _global_svg(shapes: _Shapes, label_of: Callable[[str], str], style: _ViewerStyle) -> str:
    """Return the one drawing: firing arrows on its left, map arrows on its right, one made-up map between them."""
    view = _GLOBAL_VIEW
    dice = _dice(_FOOT_OVERLAP_REFERENCE_MM2, _FOOT_AREA_MM2, _REFERENCE_FOOT_MM2)
    shift = math.hypot(_REFERENCE_PEAK[0] - _GROUP_PEAK[0], _REFERENCE_PEAK[1] - _GROUP_PEAK[1])
    squares, firing_arrows = _firing_squares(view, shapes, style, label_of)
    x_split, _ = view.xy((_HATCH_FROM_X_MM, 0.0))

    def word(point: Point, words: str) -> str:
        x, y = view.xy(point)
        return _text(x, y, words, anchor="middle", css="guide-small guide-on-map")

    def right_arrow(key: str, value: str, y: float, tip: Point) -> str:
        return _arrow(label_of(key), value, (_RIGHT_LABEL_X, y), "start", (_RIGHT_ARROW_X, y - 3.0), view.xy(tip))

    box_top, box_height = 372.0, 66.0
    body = [
        "<defs>"
        f"{_hatch('guide-overlap', '#FFFFFF', 9, 45)}"
        f'<clipPath id="guide-clip-reference"><path d="{view.path(shapes.reference)}"/></clipPath>'
        f'<clipPath id="guide-clip-right"><rect x="{x_split:.1f}" y="0" width="{_GLOBAL_WIDTH}" height="{_GLOBAL_HEIGHT}"/></clipPath>'
        "</defs>",
        _text(_LEFT_LABEL_X, 18.0, "Firing outcomes", css="guide-panel-title"),
        _text(_LEFT_LABEL_X, 33.0, "One value per touch"),
        _text(_RIGHT_LABEL_X, 18.0, "Map outcomes", css="guide-panel-title"),
        _text(_RIGHT_LABEL_X, 33.0, "One value per group of similar touches"),
        _heat_map(view, shapes, style),
        '<g clip-path="url(#guide-clip-right)">'
        f'<path d="{view.path(shapes.foot)}" fill="url(#guide-overlap)" clip-path="url(#guide-clip-reference)"/></g>',
        _outline(view, shapes.coverage, ink=_COVERAGE_INK, dash="2 3", width=1.8),
        _perimeter(view, shapes.reference, style.foot, RECORD_PERIMETER_WIDTH_PT, dash=_REFERENCE_DASH),
        _perimeter(view, shapes.foot, style.foot, RECORD_PERIMETER_WIDTH_PT),
        _perimeter(view, shapes.mid, style.mid, RECORD_PERIMETER_WIDTH_PT),
        _perimeter(view, shapes.core, style.core, RECORD_PERIMETER_WIDTH_PT),
        word(_CORE_WORD_MM, "core"),
        word(_MID_WORD_MM, "mid"),
        word(_FOOT_WORD_MM, "foot"),
        _halo_line(view.xy(_GROUP_PEAK), view.xy(_REFERENCE_PEAK)),
        _plus(view, _GROUP_PEAK, "this group's peak"),
        _cross(view, _REFERENCE_PEAK, "reference peak, on skin this group did not reach"),
        *squares,
        *firing_arrows,
        *_raw_trace(label_of),
        right_arrow("area_foot_mm2", f"= {_number(_FOOT_AREA_MM2)} mm²", 70.0, _at_angle(shapes.foot, 30.0)),
        right_arrow("area_mid_mm2", f"= {_number(_MID_AREA_MM2)} mm²", 128.0, _at_angle(shapes.mid, 30.0)),
        right_arrow("area_core_mm2", f"= {_number(_CORE_AREA_MM2)} mm²", 186.0, _at_angle(shapes.core, 40.0)),
        right_arrow("peak_dist_mm", f"= {_number(shift)} mm", 244.0, _along(_GROUP_PEAK, _REFERENCE_PEAK, 0.62)),
        right_arrow("foot_dice", f"= {dice:.2f}", 302.0, _inside_both((5.2, -4.6), shapes.foot, shapes.reference, "Foot Dice")),
        f'<rect class="guide-coverage-frame" x="{_RIGHT_LABEL_X - 5.0:.1f}" y="{box_top:.1f}" width="{_GLOBAL_WIDTH - _RIGHT_LABEL_X:.1f}" height="{box_height}" fill="{HIGHLIGHT_PALE}" stroke="{_COVERAGE_INK}" stroke-width="2"/>',
        _text(_RIGHT_LABEL_X, box_top + 14.0, "Set apart: says where the touches landed"),
        _arrow(
            label_of("coverage_mm2"),
            f"= {_COVERAGE_SQUARES} squares × {_COVERAGE_SQUARE_MM2} mm² = {_number(_COVERAGE_MM2)} mm²",
            (_RIGHT_LABEL_X, box_top + 34.0), "start", (_RIGHT_LABEL_X - 7.0, box_top + 34.0), view.xy(_at_angle(shapes.coverage, 335.0)),
        ),
        _colour_bar(style, 232.0, 484.0, 210.0, "guide-scale"),
        _scale_bar(view, 510.0, 493.0),
        _text(_LEFT_LABEL_X, 526.0, "Square: a touch's value at that spot, coloured on the scale. Thick edge: the higher of the two."),
        _text(_LEFT_LABEL_X, 541.0, "A mean's arrow ends where its two squares meet. A max's arrow ends on the higher square."),
        _text(_LEFT_LABEL_X, 556.0, "Grey: no touch data. Dotted orange: edge of the skin this group reached."),
        _text(_LEFT_LABEL_X, 571.0, "Hatching, drawn on the right part only: skin in this group's foot and the reference foot."),
        _text(560.0, 526.0, "Solid cyan: this group's foot"),
        _text(560.0, 541.0, "Dashed cyan: reference foot"),
        _text(560.0, 556.0, "+ this group's peak"),
        _text(560.0, 571.0, "× reference peak"),
    ]
    return _svg(_GLOBAL_WIDTH, _GLOBAL_HEIGHT, "One made-up receptive field with an arrow to each of the 16 outcomes", "".join(body))


def _raise_unless_firing_numbers_explained(firing_svg: str, meanings: dict[str, str]) -> None:
    """Raise unless each number on the firing map enters a mean's sum, and each region's highest is a named max."""
    shown = re.findall(r'class="guide-value-square" data-hz="(\d+)"', firing_svg)
    _raise_unless(bool(shown), "The firing map shows no value")
    sums = [meanings[key] for key in ("mean_core_firing", "mean_mid_band_firing", "mean_outer_band_firing")]
    for number in shown:
        _raise_unless(
            any(re.search(rf"\([^)]*\b{number}\b[^)]*\) ÷", line) for line in sums),
            f"{number} Hz is on the firing map, yet no mean's sum uses it",
        )
    used = sorted(int(number) for line in sums for number in re.findall(r"\d+", re.search(r"\(([^)]*)\) ÷", line).group(1)))
    _raise_unless(used == sorted(int(number) for number in shown), f"The means use {used}, the map shows {sorted(shown)}")
    for key, values in (
        ("max_core_firing", _TOUCH_CORE_HZ),
        ("max_mid_band_firing", _TOUCH_MID_HZ),
        ("max_outer_band_firing", _TOUCH_OUTER_HZ),
    ):
        _raise_unless(f"{_number(max(values))} Hz" in meanings[key], f"{key} does not name the highest of {values}")


# --- The words ----------------------------------------------------------------------------------


def _meanings() -> dict[str, str]:
    """Return one plain line per outcome, each with its worked number, computed from the mock's values."""
    dice = _dice(_FOOT_OVERLAP_REFERENCE_MM2, _FOOT_AREA_MM2, _REFERENCE_FOOT_MM2)
    reference_dx, reference_dy = _REFERENCE_PEAK[0] - _GROUP_PEAK[0], _REFERENCE_PEAK[1] - _GROUP_PEAK[1]
    return {
        "mean_core_firing": f"Average firing over the skin this touch pressed inside the core: {_sum_text(_TOUCH_CORE_HZ)} = {_number(_mean(_TOUCH_CORE_HZ))} Hz.",
        "max_core_firing": f"Highest of those same core values: {_number(max(_TOUCH_CORE_HZ))} Hz.",
        "mean_mid_band_firing": f"Average firing in the ring between the core and mid perimeters: {_sum_text(_TOUCH_MID_HZ)} = {_number(_mean(_TOUCH_MID_HZ))} Hz.",
        "max_mid_band_firing": f"Highest value in that ring: {_number(max(_TOUCH_MID_HZ))} Hz.",
        "mean_outer_band_firing": f"Average firing in the ring between the mid and foot perimeters: {_sum_text(_TOUCH_OUTER_HZ)} = {_number(_mean(_TOUCH_OUTER_HZ))} Hz.",
        "max_outer_band_firing": f"Highest value in that ring: {_number(max(_TOUCH_OUTER_HZ))} Hz.",
        "max_raw_iff": f"Highest IFF in any frame of the touch, over the skin it pressed on the map, before any averaging and with no perimeter: {_number(max(_TOUCH_FRAME_IFF_HZ))} Hz.",
        "area_core_mm2": f"Skin inside the core perimeter of this group's own map: {_number(_CORE_AREA_MM2)} mm².",
        "area_mid_mm2": f"Skin inside the mid perimeter, core included: {_number(_MID_AREA_MM2)} mm².",
        "area_foot_mm2": f"Skin inside the foot perimeter, core and mid included: {_number(_FOOT_AREA_MM2)} mm².",
        "foot_dice": (
            f"Overlap of this group's foot with the reference foot, from 0 (none) to 1 (identical): "
            f"2 × {_number(_FOOT_OVERLAP_REFERENCE_MM2)} ÷ ({_number(_FOOT_AREA_MM2)} + {_number(_REFERENCE_FOOT_MM2)}) = {dice:.2f}."
        ),
        "peak_dist_mm": (
            f"Distance from this group's peak to the reference peak: "
            f"√({_number(reference_dx)}² + {_number(reference_dy)}²) = {_number(math.hypot(reference_dx, reference_dy))} mm."
        ),
        "coverage_mm2": (
            f"Skin this group's touches reached, counted as squares of the map that hold a value: "
            f"{_COVERAGE_SQUARES} × {_COVERAGE_SQUARE_MM2} mm² = {_number(_COVERAGE_MM2)} mm². It says where the touches landed, not what the neuron did."
        ),
    }


_INTRO = (
    "One imaginary receptive field (RF, the skin region where a neuron responds), not data from any neuron, "
    "so its numbers say nothing about any result. Each arrow carries the name printed above a panel in the figures. "
    "The figures plot each outcome against velocity, depth and area of the touch, three separate dimensions; "
    "the areas below are skin on the map, not that touch area. "
    "Colours follow the RF viewer: firing on its colour scale, core red, mid white, foot cyan, and peaks bright green."
)
_ONE_MAP_NOTE = (
    "Everything is drawn on one map so it can be read at a glance, which the analysis does not do. "
    "A firing value comes from one touch's own map, inside one fixed set of perimeters per neuron, drawn from all its valid taps and strokes together "
    "(valid: depth, area and velocity all above 0). A map outcome comes from one group's averaged map, with its own core, mid and foot."
)
_FIRING_NOTE = (
    "A square of skin holds the touch's average firing over the frames that pressed it. "
    "Each region shows two values: its mean averages them, and its max is the higher one. "
    "A touch that pressed no skin in a region has no value there, not 0 Hz."
)
_IFF_NOTE = (
    "IFF is instantaneous firing frequency, a rate in Hz that the merged tables store per frame. "
    "How it is worked out from the spikes happens before this analysis, and could not be established from its code, so no such calculation is shown."
)
_MAP_NOTE = (
    "Perimeters: follow the map's hill down from its highest point. Core is where the hilltop ends, "
    "mid is the steepest part of the fall, and foot is where the slope flattens out, or the lowest level the map can support if it never does. "
    "Peak: the map's highest point after smoothing. Reference: the map from all valid touches of this neuron × contact type."
)
def raise_on_ignored_outcome_words(page: str) -> None:
    """Raise if a page names what the figures now ignore. Coverage area stays."""
    found = _IGNORED_WORDS.search(page)
    _raise_unless(found is None, f"The page still says {found.group(0) if found else ''!r}")


def _lines(keys: Sequence[str], label_of: Callable[[str], str], meanings: dict[str, str]) -> str:
    items = "".join(f"<dt>{html.escape(label_of(key))}</dt><dd>{html.escape(meanings[key])}</dd>" for key in keys)
    return f'<dl class="guide-lines">{items}</dl>'


def _note(words: str) -> str:
    return f'<p class="guide-note">{html.escape(words)}</p>'


def build_guide_markup(sections: Sequence, label_of: Callable[[str], str]) -> str:
    """Return the guide's HTML, or raise if its outcomes differ from the figures' or its numbers disagree.

    ``sections`` are the figures' own three sections, firing first and coverage last, so the guide
    uses their banners and their split of the outcomes.
    """
    shapes = _build_shapes()
    _raise_unless_mock_consistent(shapes)
    style = _read_viewer_style()
    meanings = _meanings()
    _raise_unless(len(sections) == 3, f"Expected firing, map and coverage sections, got {len(sections)}")
    firing, maps, coverage = sections
    _raise_unless(coverage.is_coverage and not firing.is_coverage and not maps.is_coverage, "Coverage must be the last section, on its own")
    listed = [*firing.outcomes, *maps.outcomes, *coverage.outcomes]
    _raise_unless(sorted(listed) == sorted(meanings), f"The figures hold {sorted(listed)}, the guide explains {sorted(meanings)}")
    drawing = _global_svg(shapes, label_of, style)
    _raise_unless_firing_numbers_explained(drawing, meanings)
    markup = (
        '<aside id="outcome-guide" class="guide" aria-label="What each outcome means">'
        '<div class="guide-top"><h2>What each outcome means</h2>'
        f'<span class="guide-tag">{html.escape(GUIDE_TAG)}</span>'
        '<button id="guide-close" type="button">Close</button></div>'
        f"{_note(_INTRO)}{drawing}{_note(_ONE_MAP_NOTE)}"
        '<div class="guide-columns">'
        f'<section class="guide-section"><h3>{html.escape(firing.banner)}</h3>'
        f"{_note(_FIRING_NOTE)}{_lines(firing.outcomes, label_of, meanings)}{_note(_IFF_NOTE)}</section>"
        f'<div><section class="guide-section"><h3>{html.escape(maps.banner)}</h3>'
        f"{_note(_MAP_NOTE)}{_lines(maps.outcomes, label_of, meanings)}</section>"
        f'<section class="guide-section guide-coverage"><h3>{html.escape(coverage.banner)}</h3>'
        f"{_lines(coverage.outcomes, label_of, meanings)}</section></div>"
        "</div></aside>"
    )
    printed = re.findall(r'class="guide-arrow" data-outcome="([^"]+)"', markup)
    expected = [html.escape(label_of(key)) for key in listed]
    _raise_unless(sorted(printed) == sorted(expected), f"Arrows {sorted(printed)}, expected one each of {sorted(expected)}")
    words = re.sub(r"<[^>]+>", " ", markup)
    raise_on_ignored_outcome_words(markup)
    found = _FORBIDDEN_WORDS.search(words)
    _raise_unless(found is None, f"Forbidden word in the guide: {found.group(0) if found else ''}")
    return markup


GUIDE_BUTTON = '<button id="guide-button" type="button" aria-expanded="true" aria-controls="outcome-guide" style="margin-left:12px">Hide outcome guide</button>'


def guide_style(page_background: str) -> str:
    """Return the CSS of the guide and of the row that holds it beside the figure."""
    return """
#page-body { display: flex; align-items: flex-start; }
#page-body > main { flex: 1 1 0; min-width: 0; }
.guide { flex: 0 0 clamp(760px, 62vw, 980px); box-sizing: border-box; position: sticky; top: var(--header-height, 0px); max-height: calc(100vh - var(--header-height, 0px)); overflow-y: auto; background: PAGE_BACKGROUND; border-left: 1px solid #bbb; padding: 0 14px 14px; font-size: 13px; line-height: 1.35; }
.guide[hidden] { display: none; }
.guide-top { position: sticky; top: 0; background: PAGE_BACKGROUND; display: flex; align-items: center; gap: 10px; padding: 8px 0; border-bottom: 1px solid #bbb; z-index: 1; }
.guide-top h2 { font-size: 15px; margin: 0; flex: 1 1 auto; }
.guide-tag { font-size: 12px; font-weight: bold; padding: 2px 7px; border: 1.5px dashed INK_COLOUR; background: #fff; white-space: nowrap; }
.guide-section { margin-top: 12px; }
.guide-section h3 { font-size: 13px; margin: 0 0 4px; padding: 3px 6px; background: #E6E6E6; }
.guide-coverage { border: 2px solid COVERAGE_INK; padding: 6px; }
.guide-coverage h3 { background: COVERAGE_PALE; }
.guide-note { margin: 6px 0; }
.guide-svg { display: block; width: 100%; height: auto; background: #fff; border: 1px solid #ccc; margin: 6px 0; font-family: Arial, sans-serif; }
.guide-svg text { fill: INK_COLOUR; }
.guide-small { font-size: 11.5px; }
.guide-panel-title { font-size: 12px; font-weight: bold; }
.guide-arrow-name { font-size: 12.5px; font-weight: bold; }
.guide-arrow-value { font-size: 12px; }
.guide-value-in-square { font-size: 11.5px; font-weight: bold; }
.guide-svg text.guide-on-map { fill: #fff; stroke: #000; stroke-width: 2.6px; paint-order: stroke; font-weight: bold; }
.guide-svg text.guide-on-grey { font-weight: bold; }
.guide-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.guide-columns .guide-note { font-size: 12.5px; }
.guide-lines { margin: 6px 0; }
.guide-lines dt { font-weight: bold; margin-top: 5px; }
.guide-lines dd { margin: 0; }
@media (max-width: 1100px) {
  #page-body { flex-direction: column; align-items: stretch; }
  #page-body > main { flex: none; }
  .guide-columns { grid-template-columns: 1fr; }
  .guide { position: static; order: -1; flex: none; max-height: none; border-left: none; border-bottom: 1px solid #bbb; }
}
""".replace("PAGE_BACKGROUND", page_background).replace("COVERAGE_INK", _COVERAGE_INK).replace("COVERAGE_PALE", HIGHLIGHT_PALE).replace("INK_COLOUR", NEUTRAL_INK)


GUIDE_SCRIPT = """
const pageHeader = document.querySelector('header');
const guide = document.getElementById('outcome-guide');
const guideButton = document.getElementById('guide-button');
function placeGuideBelowHeader() {
  document.documentElement.style.setProperty('--header-height', pageHeader.offsetHeight + 'px');
}
function setGuideOpen(open) {
  guide.hidden = !open;
  guideButton.setAttribute('aria-expanded', String(open));
  guideButton.textContent = open ? 'Hide outcome guide' : 'Show outcome guide';
  placeGuideBelowHeader();
}
guideButton.addEventListener('click', () => setGuideOpen(guide.hidden));
document.getElementById('guide-close').addEventListener('click', () => { setGuideOpen(false); guideButton.focus(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape' && !guide.hidden) setGuideOpen(false); });
new ResizeObserver(placeGuideBelowHeader).observe(pageHeader);
placeGuideBelowHeader();
"""
