"""Compare two group runs of the same touches on one surface: what links a group in one run to groups in the other. No Qt.

Two runs differ in one box axis, so a box of one is not a box of the other and touches regroup. The only link between
groups of the two runs is the touches they share, and that is what is computed and stated here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ruamel.yaml import YAML

from analysis.touch_response_curves.gui.group_data import (
    N_TOUCHES,
    OUTCOME_NAMES,
    PAIRS,
    Group,
    GroupStore,
    MapRecord,
    UnitContext,
    ViewerConfig,
    read_viewer_config,
)

_TOP_KEYS = {"left", "right", "note", "changed_axis", "shared_axes", "cell_values", "difference_colormap"}
_SIDE_KEYS = {"label", "axis_label", "viewer_config"}


@dataclass(frozen=True)
class CompareSide:
    label: str
    axis_label: str  # what the changed axis is called on this side's grids
    config: ViewerConfig


@dataclass(frozen=True)
class CompareConfig:
    left: CompareSide
    right: Tuple[CompareSide, ...]  # the choices of the right pane
    note: str
    changed_axis: str
    shared_axes: Tuple[str, ...]
    cell_values: Tuple[str, ...]
    difference_colormap: str


def read_compare_config(path: Path, inputs_root: Path) -> CompareConfig:
    """Parse the YAML. A missing or unknown key raises; nothing has a default in code. inputs_root: see read_viewer_config."""
    with open(path, "r", encoding="utf-8") as fh:
        y = YAML(typ="safe").load(fh)
    if set(y) != _TOP_KEYS:
        raise ValueError(f"{path}: keys {sorted(y)}, expected {sorted(_TOP_KEYS)}")
    sides = [y["left"]] + list(y["right"])
    if len(sides) < 2:
        raise ValueError(f"{path}: right must name at least one run")
    for s in sides:
        if set(s) != _SIDE_KEYS:
            raise ValueError(f"{path}: side keys {sorted(s)}, expected {sorted(_SIDE_KEYS)}")
    built = [CompareSide(str(s["label"]), str(s["axis_label"]), read_viewer_config(Path(s["viewer_config"]), inputs_root)) for s in sides]
    if len({s.label for s in built}) != len(built):
        raise ValueError(f"{path}: the labels of the runs must differ")
    values = tuple(str(v) for v in y["cell_values"])
    unknown = set(values) - set(OUTCOME_NAMES) - {N_TOUCHES}
    if unknown:
        raise ValueError(f"{path}: unknown cell_values {sorted(unknown)}")
    return CompareConfig(built[0], tuple(built[1:]), str(y["note"]), str(y["changed_axis"]),
                         tuple(str(a) for a in y["shared_axes"]), values, str(y["difference_colormap"]))


def check_stores_comparable(left: GroupStore, right: GroupStore, changed_axis: str, shared_axes: Tuple[str, ...]) -> None:
    """Raises unless both runs hold the same touches per neuron x contact type, and identical boxes on the shared axes."""
    if left.units() != right.units():
        raise ValueError(f"Neuron x contact types differ: {left.units()} and {right.units()}")
    if changed_axis in shared_axes:
        raise ValueError(f"{changed_axis} is named both changed and shared")
    for unit in left.units():
        touches = [set().union(*[set(g.members.tolist()) for g in s.unit_groups[unit]]) for s in (left, right)]
        if touches[0] != touches[1]:
            raise ValueError(f"{unit}: {len(touches[0] ^ touches[1])} touches are in only one run")
        for pair in PAIRS:
            a, b = left.grid(*unit, pair), right.grid(*unit, pair)
            for spec_a, spec_b in ((a.x, b.x), (a.y, b.y)):
                if spec_a.name in shared_axes and spec_a != spec_b:
                    raise ValueError(f"{unit} {spec_a.name}: boxes differ between the runs, {spec_a} and {spec_b}")


def check_same_surface(a: UnitContext, b: UnitContext) -> None:
    """Both panes are drawn in one set of coordinates, so the surface grid and the reference must be the same."""
    ga, gb = a.geometry, b.geometry
    if not (np.array_equal(ga.u_mm, gb.u_mm) and np.array_equal(ga.v_mm, gb.v_mm) and ga.extent_mm == gb.extent_mm
            and ga.xlim == gb.xlim and ga.ylim == gb.ylim):
        raise ValueError("The two runs do not share a surface grid and view")
    if not np.array_equal(a.reference.map, b.reference.map, equal_nan=True):
        raise ValueError("The two runs do not share a reference map")


@dataclass(frozen=True)
class GroupLink:
    """A clicked group and the group of the other run sharing the most of its touches. They are never treated as one."""
    clicked: Group
    partner: Optional[Group]
    shared: Tuple[int, ...]
    n_tied: int  # other groups sharing as many touches
    rest: Tuple[Tuple[Group, Tuple[int, ...]], ...]  # groups holding the clicked touches the partner lacks
    in_no_group: Tuple[int, ...]

    @property
    def same_touches(self) -> bool:
        return self.partner is not None and self.partner.n_touches == self.clicked.n_touches == len(self.shared)


def _has_box_in(g: Group, pair: str) -> bool:
    return any(lab.split(":")[0] == pair for lab in g.labels)


def _best(touches: set, candidates: List[Group]) -> Tuple[Optional[Group], int]:
    """Most of `touches`; on a tie the smallest group, then the lowest set id. Also returns how many others tie."""
    counted = [(len(touches.intersection(g.members.tolist())), g) for g in candidates]
    top = max(n for n, _ in counted)
    if top == 0:
        return None, 0
    tied = [g for n, g in counted if n == top]
    return min(tied, key=lambda g: (g.n_touches, g.set_id)), len(tied) - 1


def link_group(clicked: Group, other_groups: List[Group], pair: str) -> GroupLink:
    """The link of `clicked` among the other run's groups with a box in the same grid.

    The grid is kept because a group of another grid can hold every clicked touch among many others, on an axis the click
    said nothing about. The rest is listed by taking, repeatedly, the group holding most of what is still unplaced.
    """
    candidates = [g for g in other_groups if _has_box_in(g, pair)]
    wanted = set(clicked.members.tolist())
    if not candidates:
        return GroupLink(clicked, None, (), 0, (), tuple(sorted(wanted)))
    partner, n_tied = _best(wanted, candidates)
    if partner is None:
        return GroupLink(clicked, None, (), 0, (), tuple(sorted(wanted)))
    shared = wanted.intersection(partner.members.tolist())
    left_over = wanted - shared
    rest = []
    while left_over:
        holder, _ = _best(left_over, candidates)
        if holder is None:
            break
        held = left_over.intersection(holder.members.tolist())
        rest.append((holder, tuple(sorted(held))))
        left_over -= held
    return GroupLink(clicked, partner, tuple(sorted(shared)), n_tied, tuple(rest), tuple(sorted(left_over)))


def _touches(n: int) -> str:
    return f"{n} touch" if n == 1 else f"{n} touches"


def link_sentences(link: GroupLink, other_label: str, box_of: Dict[str, str]) -> List[str]:
    """Plain sentences of a link. `box_of` names a group's box in the shown grid, by group key."""
    n = link.clicked.n_touches
    if link.partner is None:
        return [f"{other_label}: no group in this grid holds any of the {n} clicked touches."]
    p = link.partner
    k = len(link.shared)
    lines = [f"{other_label}: box {box_of[p.key]} is the group sharing the most: shared {k} of {n} touches."]
    if link.same_touches:
        lines.append("It holds no other touch: the same touch list, in a box defined differently.")
    else:
        beyond = f"{p.n_touches - k} of them not in the clicked group" if p.n_touches > k else "all of them in the clicked group"
        lines.append(f"It holds {_touches(p.n_touches)} in all, {beyond}. They are different groups.")
    if link.n_tied:
        lines.append(f"{link.n_tied} other group{'s' if link.n_tied > 1 else ''} share{'' if link.n_tied > 1 else 's'} "
                     "as many; the smallest is shown.")
    for g, touches in link.rest:
        lines.append(f"The rest: box {box_of[g.key]} ({_touches(g.n_touches)}) holds {len(touches)} more clicked "
                     f"{'touch' if len(touches) == 1 else 'touches'}: {', '.join(map(str, touches))}.")
    if link.in_no_group:
        lines.append(f"In no group of this grid: {', '.join(map(str, link.in_no_group))}.")
    return lines


def pooled_limits(records: List[MapRecord]) -> Tuple[float, float]:
    """1st to 99.5th percentile over the observed cells of all the maps together, so that they share one colour scale."""
    z = np.concatenate([r.map[r.valid & np.isfinite(r.map)] for r in records])
    if z.size == 0:
        raise ValueError("no map has a finite value inside its observed area")
    lo, hi = np.percentile(z, [1, 99.5])
    return float(lo), float(hi if hi > lo else lo + 1e-9)


def difference_map(a: MapRecord, b: MapRecord) -> np.ndarray:
    """a minus b where both maps have data, NaN elsewhere. Raises unless the two arrays share a grid."""
    if a.map.shape != b.map.shape:
        raise ValueError(f"The two maps do not share a grid: {a.map.shape} and {b.map.shape}")
    both = a.valid & b.valid & np.isfinite(a.map) & np.isfinite(b.map)
    return np.where(both, a.map.astype(float) - b.map.astype(float), np.nan)
