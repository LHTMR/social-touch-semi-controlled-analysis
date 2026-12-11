"""Geometry of the spider figure (no drawing): axis positions, segment tests, the leader-line search, logarithmic ticks, colour contrast.

Canvas coordinates are millimetres with y running down. The three axes: velocity up (90 degrees), depth lower left (210), area lower right (330).
"""
from __future__ import annotations

import matplotlib.colors
import numpy as np

ANG = np.deg2rad([90, 210, 330])
HOLE = 0.2           # radius of the unit's minimum (inner triangle) as a share of the outer triangle
EDGE_MARGIN = 0.25   # a leader line ends at least this share of the edge length away from both vertices of that edge


def unit_vec(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([np.cos(a), -np.sin(a)])  # y runs down on the canvas


def axis_point(cx: float, cy: float, R: float, i: int, q: float) -> np.ndarray:
    """Point at relative position q (0 = the unit's minimum, 1 = its maximum) on axis i of a spider centred at (cx, cy) with outer radius R."""
    return np.array([cx, cy]) + R * (HOLE + (1 - HOLE) * q) * unit_vec(np.rad2deg(ANG[i]))


def tri(cx: float, cy: float, R: float, r) -> np.ndarray:
    r = np.asarray(r, float)
    return np.c_[cx + R * r * np.cos(ANG), cy - R * r * np.sin(ANG)]


def closed(p: np.ndarray) -> np.ndarray:
    return np.r_[p, p[:1]]


def relative_position(is_log: bool, v: float, lo: float, hi: float) -> float:
    if is_log:
        return float((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)))
    return float((v - lo) / (hi - lo))


def seg_cross(a, b, c, d) -> bool:
    """True when segment a-b properly crosses segment c-d."""
    def o(p, q, s):
        return (q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def n_cross(a, b, tri_pts) -> int:
    return sum(seg_cross(a, b, tri_pts[k], tri_pts[(k + 1) % 3]) for k in range(3))


def dist_to_outline(p, tri_pts) -> float:
    out = []
    for k in range(3):
        a, b = tri_pts[k], tri_pts[(k + 1) % 3]
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
        out.append(float(np.hypot(*(p - (a + t * ab)))))
    return min(out)


def seg_hits_box(a, b, box) -> bool:
    x0, y0, x1, y1 = box
    corners = [np.array(c) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    inside = lambda p: x0 < p[0] < x1 and y0 < p[1] < y1
    return inside(a) or inside(b) or any(seg_cross(a, b, corners[k], corners[(k + 1) % 4]) for k in range(4))


def leader(anchors, own, other):
    """End point on the inner part of an edge of the own triangle (EDGE_MARGIN from both vertices), reached from outside that triangle;
    fewest crossings of the other triangle, then clear of the other triangle's outline (0.8 mm), then the shortest.
    Returns (score, anchor, end point, edge index)."""
    best = None
    for a in anchors:
        for k in range(3):
            for t in np.linspace(EDGE_MARGIN, 1 - EDGE_MARGIN, 11):
                p = own[k] + t * (own[(k + 1) % 3] - own[k])
                if n_cross(a, a + 0.97 * (p - a), own) > 0:
                    continue
                score = (n_cross(a, p, other), dist_to_outline(p, other) < 0.8, float(np.hypot(*(p - a))))
                if best is None or score < best[0]:
                    best = (score, a, p, k)
    if best is None:
        raise ValueError("no leader line reaches the inner part of an edge from outside the triangle")
    return best


def edge_margin_ok(own, k: int, p, margin: float = EDGE_MARGIN) -> bool:
    """True when end point p of edge k of triangle own is at least margin x the edge length from both vertices of that edge."""
    e0, e1 = own[k], own[(k + 1) % 3]
    length = float(np.hypot(*(e1 - e0)))
    return length > 0 and min(np.hypot(*(p - e0)), np.hypot(*(p - e1))) >= margin * length - 1e-9


def log_ticks(lo: float, hi: float) -> tuple[list, list]:
    """Round values on a logarithmic axis: candidate sets for labelled ticks (coarsest series first, each with at least two values in range) and the small
    unlabelled ticks (1..9 times a power of ten, finer when fewer than 3)."""
    decs = range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1)
    tiers = []
    for tier in ((1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8), tuple(k / 10 for k in range(10, 100, 2)), tuple(k / 10 for k in range(10, 100))):
        major = sorted({round(m * 10.0 ** d, 6) for d in decs for m in tier if lo <= m * 10.0 ** d <= hi})
        if len(major) >= 2:
            tiers.append(major)
    if not tiers:
        raise ValueError(f"no two round values between {lo} and {hi}")
    minor = sorted({round(k * 10.0 ** d, 6) for d in decs for k in range(1, 10) if lo <= k * 10.0 ** d <= hi})
    if len(minor) < 3:
        minor = sorted({round(k * 10.0 ** (d - 1), 6) for d in decs for k in range(10, 100) if lo <= k * 10.0 ** (d - 1) <= hi})
    if len(minor) < 3:
        raise ValueError(f"fewer than 3 logarithmic ticks between {lo} and {hi}")
    return tiers, minor


def contrast(c1: str, c2: str) -> float:
    """WCAG contrast ratio of two colours."""
    def lum(c):
        rgb = np.array(matplotlib.colors.to_rgb(c))
        lin = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return float(lin @ [0.2126, 0.7152, 0.0722])
    a, b = sorted((lum(c1), lum(c2)), reverse=True)
    return (a + 0.05) / (b + 0.05)
