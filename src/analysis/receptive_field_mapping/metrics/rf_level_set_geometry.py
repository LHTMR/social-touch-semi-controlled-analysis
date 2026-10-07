"""Level-set geometry of a gridded hill: merge tree, join levels, pseudo-radius.

Pure grid helpers used by the ``nested_levels`` and ``area_curve`` boundary methods
(:mod:`~analysis.receptive_field_mapping.metrics.rf_nested_levels_boundary`,
:mod:`~analysis.receptive_field_mapping.metrics.rf_area_curve_boundary`). All
arrays are ``(R, C)`` grids with axis 0 = U and axis 1 = V; cells are allowed to be
non-square (``cell_mm = (du_mm, dv_mm)``). Connectivity is 8-neighbour throughout.

Definitions
-----------
join level ``m(x)``
    The highest level ``t`` at which ``x`` belongs to the superlevel component
    ``{o >= t}`` that contains the peak = max over paths peak -> x of the path
    minimum of ``o`` (priority flood).
pseudo-radius ``r(x)``
    ``sqrt(#{y : m(y) >= m(x)} * cell_area / pi)`` in mm: the radius of the disc
    whose area equals the peak component at the level where ``x`` joins it, i.e.
    the radial coordinate of ``x`` in the hill's own (irregular) level-set geometry.
merge tree
    Union-find over the region cells in descending value order; gives the
    topographic prominence of every local maximum (elder rule).

Every function raises ``ValueError`` on an empty or malformed input; none returns
a sentinel.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

__all__ = [
    "EIGHT_CONNECTIVITY",
    "merge_tree",
    "merge_tree_area",
    "join_levels",
    "pseudo_radius",
    "boundary_fractions",
    "fill_valid_holes",
    "component_of",
    "saturation_radius",
    "watershed_basins",
    "mask_island_contours",
    "contour_censored_flags",
]

EIGHT_CONNECTIVITY = np.ones((3, 3), dtype=bool)
_NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def merge_tree(f: np.ndarray, region: np.ndarray) -> list[dict]:
    """Prominence of every local maximum of ``f`` inside ``region`` (8-connected).

    Union-find over the region cells in descending ``f`` order. When two
    components meet, the one with the lower peak dies at the current level
    (elder rule); its prominence is ``peak - level``. Survivors (one per connected
    region component) get ``prominence = peak - min of their component``.

    Returns a list of ``dict(idx, value, saddle, prominence, survivor)`` sorted by
    prominence (descending); ``idx`` is the flat (C-order) cell index.
    """
    return merge_tree_area(f, region)["peaks"]


def merge_tree_area(f: np.ndarray, region: np.ndarray, track: int | None = None) -> dict:
    """:func:`merge_tree` plus the superlevel area of one tracked cell's component.

    Same union-find sweep as :func:`merge_tree`. When ``track`` (a flat C-order
    cell index inside ``region``) is given, ``area_track[k]`` is the cell count of
    the component holding ``track`` after the ``k``-th cell (in descending ``f``
    order) has been added, ``0`` before ``track`` itself is added. This is the
    exact superlevel area curve ``A(t)`` of the hill containing ``track``.

    Returns ``dict(values, order, area_track, peaks)``: ``values`` = ``f`` of the
    region cells in descending order, ``order`` = their flat indices, ``peaks`` =
    the :func:`merge_tree` list. ``area_track`` is all zeros when ``track`` is None.
    """
    H, W = f.shape
    flat = f.ravel()
    reg = region.ravel()
    order = np.flatnonzero(reg)
    if order.size == 0:
        raise ValueError("merge_tree: empty region")
    if not np.all(np.isfinite(flat[order])):
        raise ValueError("merge_tree: non-finite values inside region")
    if track is not None and not reg[track]:
        raise ValueError(f"merge_tree: tracked cell {track} is outside the region")
    order = order[np.argsort(-flat[order], kind="stable")]
    parent = np.full(H * W, -1, dtype=np.int64)
    size = np.zeros(H * W, dtype=np.int64)
    peak = np.full(H * W, -1, dtype=np.int64)
    cmin = np.full(H * W, np.inf)
    deaths: dict[int, float] = {}

    def find(a: int) -> int:
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    area_track = np.zeros(order.size, dtype=np.int64)
    for k, p in enumerate(order):
        parent[p] = p
        size[p] = 1
        peak[p] = p
        cmin[p] = flat[p]
        i, j = divmod(int(p), W)
        for di, dj in _NB8:
            ii, jj = i + di, j + dj
            if 0 <= ii < H and 0 <= jj < W:
                q = ii * W + jj
                if parent[q] < 0:
                    continue
                rp, rq = find(p), find(q)
                if rp == rq:
                    continue
                # elder rule: the component with the higher peak survives
                if flat[peak[rp]] >= flat[peak[rq]]:
                    old, young = rp, rq
                else:
                    old, young = rq, rp
                if size[young] > 1 or peak[young] != p:
                    deaths[int(peak[young])] = float(flat[p])
                if size[old] < size[young]:
                    parent[old] = young
                    size[young] += size[old]
                    peak[young] = peak[old]
                    cmin[young] = min(cmin[young], cmin[old], flat[p])
                else:
                    parent[young] = old
                    size[old] += size[young]
                    cmin[old] = min(cmin[old], cmin[young], flat[p])
        if track is not None and parent[track] >= 0:
            area_track[k] = size[find(track)]
    roots = {find(int(p)) for p in order}
    peaks = []
    for pk, sad in deaths.items():
        peaks.append(dict(idx=pk, value=float(flat[pk]), saddle=sad,
                          prominence=float(flat[pk] - sad), survivor=False))
    for r in roots:
        pk = int(peak[r])
        peaks.append(dict(idx=pk, value=float(flat[pk]), saddle=float(cmin[r]),
                          prominence=float(flat[pk] - cmin[r]), survivor=True))
    peaks.sort(key=lambda d: -d["prominence"])
    return dict(values=flat[order], order=order, area_track=area_track, peaks=peaks)


def join_levels(o: np.ndarray, region: np.ndarray, peak: tuple[int, int]) -> np.ndarray:
    """Priority-flood minimax join level of every ``region`` cell to ``peak``.

    Cells of ``region`` not reachable from ``peak`` (and every cell outside
    ``region``) are NaN.
    """
    if not region[peak]:
        raise ValueError(f"join_levels: peak {peak} is outside the region")
    H, W = o.shape
    out = np.full(o.shape, -np.inf)
    done = np.zeros(o.shape, dtype=bool)
    out[peak] = o[peak]
    heap = [(-o[peak], peak[0], peak[1])]
    while heap:
        v, i, j = heapq.heappop(heap)
        if done[i, j]:
            continue
        done[i, j] = True
        v = -v
        for di, dj in _NB8:
            ii, jj = i + di, j + dj
            if 0 <= ii < H and 0 <= jj < W and region[ii, jj] and not done[ii, jj]:
                c = min(v, o[ii, jj])
                if c > out[ii, jj]:
                    out[ii, jj] = c
                    heapq.heappush(heap, (-c, ii, jj))
    out[~done] = np.nan
    return out


def pseudo_radius(m: np.ndarray, cell_area_mm2: float) -> np.ndarray:
    """Area-equivalent radius (mm) of every finite join level; ties share the larger count."""
    fin = np.isfinite(m)
    if not fin.any():
        raise ValueError("pseudo_radius: no finite join level")
    vals = m[fin]
    order = np.sort(vals)[::-1]
    cnt = np.searchsorted(-order, -vals, side="right")  # number of cells with m >= m(x)
    r = np.full(m.shape, np.nan)
    r[fin] = np.sqrt(cnt * cell_area_mm2 / np.pi)
    return r


def boundary_fractions(comp: np.ndarray, region: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """``(blocked_frac, censored_frac)`` of the component's boundary cells.

    blocked: 8-adjacent to a cell outside ``region`` (NaN, grid edge, foreign basin).
    censored: 8-adjacent to a cell outside ``valid`` (NaN / grid edge).
    """
    def pad(a):
        return np.pad(a, 1, constant_values=False)

    c = pad(comp)
    bnd = c & ~ndimage.binary_erosion(c, structure=EIGHT_CONNECTIVITY, border_value=0)
    nb_out_reg = ndimage.binary_dilation(~pad(region), structure=EIGHT_CONNECTIVITY)
    nb_out_val = ndimage.binary_dilation(~pad(valid), structure=EIGHT_CONNECTIVITY)
    n = bnd.sum()
    if n == 0:
        raise ValueError("boundary_fractions: empty component boundary")
    return float((bnd & nb_out_reg).sum() / n), float((bnd & nb_out_val).sum() / n)


def fill_valid_holes(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill the holes of ``mask``, keeping only cells inside ``valid``."""
    return ndimage.binary_fill_holes(mask) & valid


def component_of(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """8-connected component of ``mask`` containing ``seed``; the seed cell alone if
    ``seed`` is not in ``mask`` (the seed is the hill's peak, which every level keeps)."""
    if not mask[seed]:
        out = np.zeros_like(mask)
        out[seed] = True
        return out
    lab, _ = ndimage.label(mask, structure=EIGHT_CONNECTIVITY)
    return lab == lab[seed]


def saturation_radius(
    region: np.ndarray,
    valid: np.ndarray,
    r: np.ndarray,
    cell_mm: tuple[float, float],
    *,
    sat_frac: float,
    n_probe: int,
    min_radius_cells: float,
) -> tuple[float, bool, float]:
    """Radius at which the open share of the peak component's boundary collapses.

    Probes ``n_probe`` radii between the smallest and largest pseudo-radius; at each
    the component ``{r <= q}`` and its open boundary share ``1 - blocked_frac`` are
    computed. Saturation = first probe (at radius ``>= min_radius_cells x
    max(cell_mm)``) where the open share falls below ``sat_frac`` x its running
    maximum: beyond it the component is squeezed against the coverage / basin edge
    and ``r`` no longer measures the profile.

    Returns ``(r_sat_mm, saturated, r_end_mm)``; ``r_sat = r_end`` when no collapse.
    """
    rr = r[np.isfinite(r)]
    if rr.size == 0:
        raise ValueError("saturation_radius: no finite pseudo-radius")
    r_end = float(rr.max())
    probe = np.linspace(float(rr.min()), r_end, int(n_probe))
    open_, rp = [], []
    for q in probe:
        comp = np.isfinite(r) & (r <= q + 1e-9)
        if comp.sum() < 4:
            continue
        b, _ = boundary_fractions(comp, region, valid)
        open_.append(1.0 - b)
        rp.append(q)
    open_arr, rp_arr = np.array(open_), np.array(rp)
    elig = rp_arr >= min_radius_cells * max(cell_mm)
    ref = np.maximum.accumulate(np.where(elig, open_arr, 0.0))
    idx = np.flatnonzero(elig & (open_arr < sat_frac * ref))
    return (float(rp_arr[idx[0]]) if idx.size else r_end), bool(idx.size), r_end


def watershed_basins(o: np.ndarray, region: np.ndarray, peaks: list[tuple[int, int]]) -> np.ndarray:
    """Watershed basins of ``o`` inside ``region`` seeded at ``peaks`` (label k = peaks[k-1])."""
    from skimage.segmentation import watershed

    if not peaks:
        raise ValueError("watershed_basins: no peaks")
    markers = np.zeros(o.shape, np.int32)
    for k, p in enumerate(peaks, 1):
        markers[p] = k
    filled = np.where(region, o, np.nanmin(o[region]))
    return watershed(-filled, markers, mask=region, connectivity=2)


def _shoelace_area(rc: np.ndarray) -> float:
    x, y = rc[:, 0], rc[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def mask_island_contours(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Outer boundary of every 8-connected component of ``mask``.

    Returns ``[(component_mask, contour_rc), ...]`` with ``contour_rc`` an ``(N, 2)``
    closed (first == last) array of fractional ``(row, col)`` grid positions on the
    0.5 iso-line between component and non-component cells (``find_contours`` with
    the component fully connected, on a zero-padded grid so contours at the grid
    edge close). The outer boundary is the contour enclosing the largest area
    (holes are inner contours). Components are ordered by descending cell count.
    """
    from skimage.measure import find_contours

    if mask.dtype != bool or mask.ndim != 2:
        raise ValueError("mask_island_contours: mask must be a 2-D bool array")
    if not mask.any():
        raise ValueError("mask_island_contours: empty mask")
    lab, n = ndimage.label(mask, structure=EIGHT_CONNECTIVITY)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    out = []
    for k in np.argsort(-np.asarray(sizes), kind="stable"):
        comp = lab == (k + 1)
        padded = np.pad(comp.astype(float), 1, constant_values=0.0)
        contours = find_contours(padded, 0.5, fully_connected="high")
        if not contours:
            raise ValueError("mask_island_contours: no contour around a non-empty component")
        outer = max(contours, key=_shoelace_area) - 1.0
        out.append((comp, outer))
    return out


def contour_censored_flags(contour_rc: np.ndarray, mask: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Per-vertex censoring of a mask contour.

    A contour vertex at fractional ``(row, col)`` lies between the (up to four)
    cells ``{floor, ceil}(row) x {floor, ceil}(col)``. It is CENSORED when one of
    those cells is outside the mask AND unobserved (outside ``observed`` or off the
    grid): there the boundary is set by missing data, not by the response.
    """
    H, W = mask.shape
    flags = np.zeros(len(contour_rc), dtype=bool)
    rows = (np.floor(contour_rc[:, 0]).astype(int), np.ceil(contour_rc[:, 0]).astype(int))
    cols = (np.floor(contour_rc[:, 1]).astype(int), np.ceil(contour_rc[:, 1]).astype(int))
    for ri in rows:
        for ci in cols:
            off = (ri < 0) | (ri >= H) | (ci < 0) | (ci >= W)
            rr, cc = np.clip(ri, 0, H - 1), np.clip(ci, 0, W - 1)
            flags |= off | (~mask[rr, cc] & ~observed[rr, cc])
    return flags
