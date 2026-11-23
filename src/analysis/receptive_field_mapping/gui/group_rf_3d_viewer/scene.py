"""PyVista drawing of the viewer: the group scene (centre) and the reference scene (right). No Qt; works on any pyvista plotter.

Actors are named, so a test can count them and read their visibility. Outline styles: core = solid and thick, mid = dashed, foot = dotted.
Colours: the outlines without the coverage rule (0 %) and with it (25 %) have two colours from the config.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv

from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.config import ZONES, Drawing
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.data import GroupRec, HalfView, UnitBundle
from analysis.receptive_field_mapping.gui.group_rf_3d_viewer.geometry import SurfaceMapper

# zone -> (line width factor, stipple pattern, repeat factor)
ZONE_STYLE = {"core": (1.6, 0xFFFF, 1), "mid": (1.2, 0x00FF, 3), "foot": (1.0, 0x1111, 3)}
MAP_GROUP_0, MAP_GROUP_25, MAP_TWO_OF_FIVE = "group_0", "group_25", "two_of_five"
MAP_CHOICES = (MAP_GROUP_0, MAP_GROUP_25, MAP_TWO_OF_FIVE)
LAYERS = ("out0", "out25", "start0", "start25", "pressed", "ref_foot0", "ref_foot25")
START_RADIUS_MM = 1.6


@dataclass(frozen=True)
class ColourRange:
    lo: float
    hi: float


def _range(arrays: list[np.ndarray | None], what: str) -> ColourRange:
    vals = [np.asarray(a, float)[np.isfinite(a)] for a in arrays if a is not None]
    vals = [v for v in vals if len(v)]
    if not vals:
        raise ValueError(f"{what}: no finite value to set a colour range from")
    lo, hi = min(float(v.min()) for v in vals), max(float(v.max()) for v in vals)
    return ColourRange(lo, hi if hi > lo else lo + 1.0)


class _SceneBase:
    def __init__(self, plotter: pv.Plotter, drawing: Drawing, bar_title: str) -> None:
        self.plotter, self.drawing, self.bar_title = plotter, drawing, bar_title
        self.mapper: SurfaceMapper | None = None
        self.bundle: UnitBundle | None = None
        self._surface: pv.PolyData | None = None
        self._visible: dict[str, bool] = {}
        self.plotter.set_background(drawing.background)

    # -- unit
    def set_unit(self, bundle: UnitBundle, clim: ColourRange) -> None:
        self.clear()
        self.bundle = bundle
        self.mapper = SurfaceMapper(bundle.mesh, self.drawing.line_offset_mm)
        self._surface = self.mapper.poly.copy()
        self._surface.point_data["value"] = np.full(self._surface.n_points, np.nan)
        self.plotter.add_mesh(self._surface, scalars="value", cmap=self.drawing.colormap, clim=[clim.lo, clim.hi], nan_color=self.drawing.nan_colour,
                              show_scalar_bar=True, scalar_bar_args={"title": self.bar_title, "color": "white", "n_labels": 5, "vertical": True}, name="surface",
                              smooth_shading=True)
        self.clim = clim

    def clear(self) -> None:
        self.plotter.clear_actors()
        self._visible = {}
        self._surface = None

    def paint(self, grid: np.ndarray | None) -> None:
        """Colour the skin with a (150, 150) map; None paints no value."""
        if self._surface is None:
            raise RuntimeError("no unit is loaded")
        vals = np.full(self._surface.n_points, np.nan) if grid is None else self.mapper.paint(grid)
        self._surface.point_data["value"][:] = vals
        self._surface.Modified()

    # -- actors
    def _put_lines(self, name: str, mask: np.ndarray | None, colour: str, zone: str, visible: bool) -> None:
        self._remove(name)
        if mask is None:
            return
        ln = self.mapper.lines(mask)
        if ln.poly is None:
            return
        width, pattern, repeat = ZONE_STYLE[zone]
        actor = self.plotter.add_mesh(ln.poly, color=colour, line_width=self.drawing.line_width_px * width, name=name, lighting=False)
        prop = actor.GetProperty()
        prop.SetLineStipplePattern(pattern)
        prop.SetLineStippleRepeatFactor(repeat)
        actor.SetVisibility(visible)

    def _put_marker(self, name: str, cell: tuple[int, int] | None, colour: str, visible: bool) -> None:
        self._remove(name)
        if cell is None:
            return
        centre = self.mapper.cell_to_3d(cell)
        actor = self.plotter.add_mesh(pv.Sphere(radius=START_RADIUS_MM, center=centre), color=colour, name=name)
        actor.SetVisibility(visible)

    def _remove(self, name: str) -> None:
        if name in self.plotter.renderer.actors:
            self.plotter.remove_actor(name)

    def actor_names(self) -> list[str]:
        return [n for n in self.plotter.renderer.actors if not n.startswith("vtkScalarBar")]

    def is_visible(self, name: str) -> bool:
        return bool(self.plotter.renderer.actors[name].GetVisibility())

    def set_visible(self, name: str, visible: bool) -> None:
        self._visible[name] = visible
        if name in self.plotter.renderer.actors:
            self.plotter.renderer.actors[name].SetVisibility(visible)

    def render(self) -> None:
        self.plotter.render()


class GroupScene(_SceneBase):
    def __init__(self, plotter: pv.Plotter, drawing: Drawing) -> None:
        super().__init__(plotter, drawing, "mean firing (Hz)")
        self.map_choice = MAP_GROUP_0
        self.layers = {k: True for k in LAYERS}
        self.layers["ref_foot0"] = self.layers["ref_foot25"] = False
        self.group: GroupRec | None = None
        self.preview: np.ndarray | None = None          # 2-of-5 map of the current group; None until it is computed or read from the cache

    def set_unit(self, bundle: UnitBundle, clim: ColourRange | None = None) -> None:
        rng = clim or _range([g.z for g in bundle.groups], f"{bundle.unit} group maps")
        super().set_unit(bundle, rng)
        self.group = None
        self._put_reference_feet()

    def _put_reference_feet(self) -> None:
        for tag, ref, colour in (("0", self.bundle.ref0, self.drawing.colour_reference_foot), ("25", self.bundle.ref25, self.drawing.colour_25)):
            m = ref.small.masks["foot"] if ref.small.masks is not None else None
            self._put_lines(f"ref_foot{tag}", m, colour, "foot", self.layers[f"ref_foot{tag}"])

    def show_group(self, group_id: int) -> None:
        if self.bundle is None:
            raise RuntimeError("no unit is loaded")
        g = self.bundle.group(group_id)
        self.group = g
        self.preview = None
        self._paint_choice()
        for tag, out, colour in (("0", g.out0, self.drawing.colour_0), ("25", g.out25, self.drawing.colour_25)):
            for z in ZONES:
                self._put_lines(f"out{tag}_{z}", None if out.masks is None else out.masks[z], colour, z, self.layers[f"out{tag}"])
            self._put_marker(f"start{tag}", out.seed, colour, self.layers[f"start{tag}"])
        self._put_lines("pressed", g.pressed, self.drawing.colour_pressed, "mid", self.layers["pressed"])

    def _paint_choice(self) -> None:
        g = self.group
        if g is None:
            return
        if self.map_choice == MAP_TWO_OF_FIVE:
            self.paint(self.preview)                    # None: no value shown until the preview is ready
        else:
            self.paint(g.z)

    def set_preview(self, group_id: int, preview: np.ndarray) -> None:
        if self.group is None or self.group.group_id != group_id:
            return                                      # the user already stepped on
        self.preview = preview
        self._paint_choice()

    def set_map_choice(self, choice: str) -> None:
        if choice not in MAP_CHOICES:
            raise ValueError(f"unknown map choice {choice!r}")
        self.map_choice = choice
        self._paint_choice()

    def set_layer(self, layer: str, on: bool) -> None:
        if layer not in LAYERS:
            raise ValueError(f"unknown layer {layer!r}")
        self.layers[layer] = on
        names = {"out0": [f"out0_{z}" for z in ZONES], "out25": [f"out25_{z}" for z in ZONES], "start0": ["start0"], "start25": ["start25"], "pressed": ["pressed"],
                 "ref_foot0": ["ref_foot0"], "ref_foot25": ["ref_foot25"]}[layer]
        for n in names:
            self.set_visible(n, on)


class ReferenceScene(_SceneBase):
    def __init__(self, plotter: pv.Plotter, drawing: Drawing) -> None:
        super().__init__(plotter, drawing, "reference mean firing (Hz)")
        self.variant, self.half = "0", "small"

    def set_unit(self, bundle: UnitBundle, clim: ColourRange | None = None) -> None:
        super().set_unit(bundle, clim or self._half_range(bundle, self.half))
        self.show(self.variant, self.half)

    @staticmethod
    def _half_range(bundle: UnitBundle, half: str) -> ColourRange:
        return _range([bundle.ref0.half(half).z, bundle.ref25.half(half).z], f"{bundle.unit} reference {half}")

    def current_half(self) -> HalfView:
        ref = self.bundle.ref0 if self.variant == "0" else self.bundle.ref25
        return ref.half(self.half)

    def show(self, variant: str, half: str) -> None:
        if variant not in ("0", "25"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant, self.half = variant, half
        rng = self._half_range(self.bundle, half)           # one colour range for 0 % and 25 % of the same half
        self.clim = rng
        self.plotter.update_scalar_bar_range([rng.lo, rng.hi])
        h = self.current_half()
        self.paint(h.z)
        colour = self.drawing.colour_0 if variant == "0" else self.drawing.colour_25
        for z in ZONES:
            self._put_lines(f"ref_{z}", None if h.masks is None else h.masks[z], colour, z, True)
        self._put_marker("ref_start", h.start, colour, True)
