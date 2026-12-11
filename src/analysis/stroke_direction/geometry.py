"""Pure geometry of the stroke-direction analysis (no data access). Positions are in mm on the flattened forearm map (aligned SLIM UV)."""
from __future__ import annotations

import numpy as np


def principal_axis(vec) -> tuple[np.ndarray, float]:
    """Sign-free principal axis of 2-D displacement vectors: leading eigenvector of sum v v^T (long strokes count more). Returns (unit vector, share of the variance on it)."""
    vec = np.asarray(vec, float)
    if vec.ndim != 2 or vec.shape[1] != 2 or len(vec) < 2 or not np.isfinite(vec).all():
        raise ValueError(f"principal_axis needs at least 2 finite 2-D vectors, got shape {vec.shape}")
    w, v = np.linalg.eigh(vec.T @ vec)
    return v[:, 1], float(w[1] / w.sum())


def classify_direction(vec, u_elbow, valid_motion, min_len_mm: float, min_cos: float):
    """Direction of strokes from their line-fitted start-to-end displacement vectors (n, 2).
    u_elbow = unit vector toward the elbow. Returns (direction array of str, length, cosine to the axis).
    'proximal' = moves toward the elbow, 'distal' = toward the wrist; strokes without a fitted motion, shorter than min_len_mm or more than acos(min_cos) off the axis are 'x_no_motion',
    'x_too_short' and 'x_ambiguous'."""
    vec = np.asarray(vec, float)
    valid_motion = np.asarray(valid_motion, bool)
    ln = np.hypot(vec[:, 0], vec[:, 1])
    along = vec @ np.asarray(u_elbow, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = along / ln
    d = np.select([~valid_motion, ln < min_len_mm, np.abs(cos) < min_cos, along > 0, along < 0], ["x_no_motion", "x_too_short", "x_ambiguous", "proximal", "distal"], default="x_other")
    if (d == "x_other").any():
        raise ValueError("unclassified stroke (zero displacement along the axis)")
    return d, ln, cos


def hotspot_of_stroke(vertex_ids, values, uv_mm, max_ties: int):
    """Hotspot of one single stroke = the pressed vertex with the highest value; on an exact tie the centre of the tied vertices (raises above max_ties).
    Returns (position (2,), number tied, value)."""
    vertex_ids = np.asarray(vertex_ids)
    values = np.asarray(values, float)
    if len(vertex_ids) == 0 or len(vertex_ids) != len(values):
        raise ValueError("a stroke needs pressed vertices with one value each")
    mx = values.max()
    w = vertex_ids[values == mx]
    if len(w) > max_ties:
        raise ValueError(f"tie among {len(w)} hotspot vertices (more than {max_ties})")
    return np.asarray(uv_mm)[w].mean(0), int(len(w)), float(mx)


def average_hotspot(hot_xy) -> np.ndarray:
    """Average hotspot of a neuron = mean of its single-stroke hotspots (all analysed strokes, both directions together)."""
    h = np.asarray(hot_xy, float)
    if h.ndim != 2 or h.shape[1] != 2 or len(h) == 0 or not np.isfinite(h).all():
        raise ValueError("average_hotspot needs finite (n, 2) positions")
    return h.mean(0)


def along_arm(points, origin, w_wrist):
    """Position along the arm in mm from `origin`; positive toward the wrist (w_wrist = unit vector toward the wrist)."""
    return (np.asarray(points, float) - np.asarray(origin, float)) @ np.asarray(w_wrist, float)


def orient_axis(u_axis, along_proximal_label_agreement_plus: float) -> float:
    """Sign (+1 or -1) that turns the sign-free axis into the elbow direction, given the share of strokes whose projection on `u_axis` is positive and that carry the old label 'proximal'."""
    return 1.0 if along_proximal_label_agreement_plus >= 0.5 else -1.0
