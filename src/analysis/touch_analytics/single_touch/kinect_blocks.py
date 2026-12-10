"""One Kinect block of a session (30 Hz hand kinematics, tracked stickers, contact points) and the skin normal from pooled contact points.

Ported from the sandbox analysis_v2_velocity/av2_velocity.py (Block, parse_points, pooled, normal_at).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from analysis.touch_analytics.single_touch.config import NormalConfig
from analysis.touch_analytics.single_touch.session_io import one_file

STICKERS = ("blue", "green", "yellow")


def parse_points(cell) -> np.ndarray:
    if not isinstance(cell, str):
        raise ValueError(f"contact_points cell is not a string: {cell!r}")
    a = np.fromstring(cell.replace("[", " ").replace("]", " "), sep=" ")
    if a.size % 3:
        raise ValueError(f"contact_points length {a.size} not a multiple of 3")
    return a.reshape(-1, 3)


class Block:
    def __init__(self, kinect_session: Path, b: int):
        d = kinect_session / f"block-order-{b:02d}"
        k = pd.read_csv(one_file(d / "kinematics_analysis", "*_contact_and_kinematic_data.csv"))
        t = pd.read_csv(one_file(d / "handstickers", "*_xyz_tracked.csv"))
        if not (k.frame_index.to_numpy() == np.arange(len(k))).all():
            raise ValueError(f"{d}: kinematic frame_index not 0..n-1")
        if not (t.frame.to_numpy() == np.arange(len(t))).all() or len(t) != len(k):
            raise ValueError(f"{d}: tracked frames do not match kinematic frames")
        self.time = k.time.to_numpy(float)
        self.contact = k.contact_detected.to_numpy(int)
        self.loc = k[[f"contact_location_{a}" for a in "xyz"]].to_numpy(float)
        self.blue = k[[f"sticker_blue_position_{a}" for a in "xyz"]].to_numpy(float)
        self.gy = (k[[f"sticker_green_position_{a}" for a in "xyz"]].to_numpy(float)
                   + k[[f"sticker_yellow_position_{a}" for a in "xyz"]].to_numpy(float)) / 2
        self.cp = k.contact_points.to_numpy(object)
        self.tracked = {st: t[[f"sticker_{st}_{a}_mm" for a in "xyz"]].to_numpy(float) for st in STICKERS}
        self.genuine = np.isfinite(self.tracked["blue"]).all(1)
        self.n = len(k)


def pooled(blk: Block, frames) -> tuple:
    """KD-tree and unique (3 decimals) contact points of the given frames; (None, None) when no frame has a point."""
    pts = [parse_points(blk.cp[f]) for f in frames]
    pts = [p for p in pts if len(p)]
    if not pts:
        return None, None
    Q = np.unique(np.round(np.vstack(pts), 3), axis=0)
    return cKDTree(Q), Q


def normal_at(tree, Q, x, rule: NormalConfig):
    """(unit normal, 'ok') of the local plane around x, or (None, reason)."""
    idx = tree.query_ball_point(x, rule.radius_mm)
    if len(idx) < rule.min_points:
        return None, f"lt{rule.min_points}pts"
    P = Q[idx] - Q[idx].mean(0)
    w, V = np.linalg.eigh(P.T @ P / len(idx))
    if np.sqrt(max(w[1], 0)) < rule.min_second_sd_mm:
        return None, "linear_patch"
    return V[:, 0], "ok"
