"""Per-single-touch velocity: tap fall speed and stroke contact speed (the only two velocity definitions of the groups-of-5 pipeline).

Ported from the sandbox fs1_fall_speed.py (tap), cs1_contact_speed.py with gc1_compute.py (stroke, column v_gc) and the helpers they use from
analysis_v2_velocity/av2_velocity.py. Only the columns the table uses are computed; the sandbox comparison variants (unfiltered, blue sticker, own normal,
strict / gate / big / vec / net / nc) were never read downstream and are not ported.

Tap, per single touch (Kinect 30 Hz frames of its single_touch_id segment):
  positions    tracked stickers; per block and axis NaN filled linearly, frames beyond the hard limits (|v| or |a|) replaced linearly, then a zero-phase
               low-pass Butterworth filter.
  contact pt   x(t) = gy(t) + s (blue(t) - gy(t)), gy = midpoint of green and yellow, s = position of the contact location along gy->blue at the first
               in-contact frame of the touch.
  direction    one skin normal per trial: median of the own normals of the trial's taps, renormalised; positive = away from the skin.
  fall         y = x . n over the touch's frames; b = frame of the minimum, a = frame of the maximum at or before b;
               tap_fall_speed = (y[a] - y[b]) / (t[b] - t[a]) in mm/s.
Stroke, per single touch: contact points of each in-contact frame are grouped by linkage (specks absorbed), groups followed across consecutive contact
frames by shared contact vertices (merge and split compared with the pooled centre), event speed = |centre displacement| / dt, frame speed = median over
events, single touch = time-weighted mean over the steps that have a value; fewer than min_genuine_contact_frames genuine contact frames gives no value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analysis.touch_analytics.single_touch.config import NormalConfig, StrokeContactSpeedConfig, TapFallSpeedConfig
from analysis.touch_analytics.single_touch.kinect_blocks import Block, normal_at, parse_points, pooled
from analysis.touch_analytics.single_touch.session_io import KEY, SessionFiles, read_csv

TAP_STATUSES = ("ok", "no_contact", "no_contact_location", "no_trial_normal", "lowest_at_segment_start")


# ---------------------------------------------------------------- shared

def frames_and_hands(files: SessionFiles) -> tuple[pd.DataFrame, dict]:
    """(Kinect frames of every single touch in the series, {(block, trial, single touch): True when the contact area label says whole hand}).

    Frames: rows with a Kinect frame and trial / single-touch id above 0, one row per (block, trial, single touch, frame)."""
    s = read_csv(files.series, usecols=["frame_index", "contact_detected", "block_order_id", "trial_id", "single_touch_id", "contact_area_metadata"],
                 dtype={"block_order_id": str})
    s = s[(s.trial_id > 0) & (s.single_touch_id > 0)].copy()
    for c in KEY:
        s[c] = s[c].astype(float).astype(int)
    first = s.drop_duplicates(KEY)
    if not first.contact_area_metadata.map(lambda v: isinstance(v, str)).all():
        raise ValueError(f"{files.series}: a single touch has no contact_area_metadata text")
    hands = {(int(r.block_order_id), int(r.trial_id), int(r.single_touch_id)): "hand" in r.contact_area_metadata.lower() for r in first.itertuples()}
    fr = s[s.frame_index.notna()].copy()
    fr["frame"] = fr.frame_index.astype(int)
    fr = fr.drop_duplicates([*KEY, "frame"])
    return fr[[*KEY, "frame", "contact_detected"]], hands


# ---------------------------------------------------------------- tap fall speed

def _fill(s: np.ndarray) -> np.ndarray:
    if not np.isnan(s).any():
        return s.copy()
    v = np.flatnonzero(~np.isnan(s))
    if not len(v):
        raise ValueError("axis all NaN")
    r = s.copy()
    r[np.isnan(r)] = np.interp(np.flatnonzero(np.isnan(s)), v, s[v])
    return r


def clean_positions(raw: np.ndarray, cfg: TapFallSpeedConfig, ba: tuple) -> np.ndarray:
    """n x 3 tracked positions -> hard limits only (velocity and acceleration), then the low-pass filter."""
    b, a = ba
    out = []
    for c in range(3):
        s = _fill(raw[:, c])
        vel = np.gradient(s, 1 / cfg.fps)
        acc = np.gradient(vel, 1 / cfg.fps)
        m = (np.abs(vel) > cfg.max_velocity_mm_s) | (np.abs(acc) > cfg.max_acceleration_mm_s2)
        if m.any():
            ok = np.flatnonzero(~m)
            if not len(ok):
                raise ValueError("all frames beyond the hard limits")
            s = s.copy()
            s[m] = np.interp(np.flatnonzero(m), ok, s[ok])
        out.append(filtfilt(b, a, s))
    return np.vstack(out).T


def fall_of(y: np.ndarray, t: np.ndarray):
    """(distance, time, a, b) of the fall from the highest point before the lowest point; None when the lowest point is the first frame."""
    if len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("fall_of needs finite positions on at least 2 frames")
    b = int(np.argmin(y))
    if b == 0:
        return None
    a = int(np.argmax(y[: b + 1]))
    if a == b:
        return None
    return float(y[a] - y[b]), float(t[b] - t[a]), a, b


def tap_fall_speed(files: SessionFiles, taps: pd.DataFrame, cfg: TapFallSpeedConfig, normal: NormalConfig) -> pd.DataFrame:
    """One row per tap of the session (columns of 'taps': touch_id, neuron_id, touch, block_order_id, trial_id, single_touch_id)."""
    ba = butter(cfg.filter_order, cfg.cutoff_hz / (cfg.fps / 2))
    fr, hands = frames_and_hands(files)
    rows = []
    for b, mb in taps.groupby("block_order_id"):
        b = int(b)
        bk = Block(files.kinect, b)
        P12 = {st: clean_positions(r, cfg, ba) for st, r in bk.tracked.items()}
        gy12, bl12 = (P12["green"] + P12["yellow"]) / 2, P12["blue"]
        fb = fr[fr.block_order_id == b]
        t = bk.time
        for trial, mt in mb.groupby("trial_id"):
            items, own = [], []
            first = mt.iloc[0]   # the sandbox read the hand label of the first tap of the trial for the whole trial
            Pk = bk.gy if hands[(b, int(trial), int(first.single_touch_id))] else bk.blue
            for r in mt.itertuples():
                g = fb[(fb.trial_id == trial) & (fb.single_touch_id == r.single_touch_id)].sort_values("frame")
                frm = g.frame.to_numpy(int)
                if not len(frm):
                    raise ValueError(f"{files.neuron} {b} {trial} {r.single_touch_id}: no Kinect frame")
                fc = frm[g.contact_detected.to_numpy(int) == 1]
                nn = None
                if len(fc):
                    f0 = fc[0]
                    while f0 - 1 >= 0 and bk.contact[f0 - 1] == 1:
                        f0 -= 1
                    tree, Q = pooled(bk, np.union1d(np.arange(f0, _run_end(bk, fc[0]) + 1), fc))
                    x = bk.loc[f0]
                    if tree is not None and np.isfinite(x).all():
                        n_, _ = normal_at(tree, Q, x, normal)
                        if n_ is not None and np.isfinite(Pk[f0]).all():
                            nn = n_ if n_ @ (Pk[f0] - x) >= 0 else -n_
                            own.append(nn)
                items.append((r, frm, fc, nn))
            tn = None
            if own:
                tn = np.median(np.vstack(own), axis=0)
                tn = tn / np.linalg.norm(tn)
            for r, frm, fc, nn in items:
                rec = dict(touch_id=r.touch_id, neuron_id=files.neuron, touch=int(r.touch), block_order_id=b, trial_id=int(trial), single_touch_id=int(r.single_touch_id),
                           n_frames=len(frm), n_contact_frames=len(fc), own_normal=nn is not None, status="ok", tap_fall_speed=np.nan)
                if not len(fc):
                    rec["status"] = "no_contact"
                elif not np.isfinite(bk.loc[fc[0]]).all():
                    rec["status"] = "no_contact_location"
                elif tn is None:
                    rec["status"] = "no_trial_normal"
                else:
                    f1 = fc[0]
                    ax = bl12[f1] - gy12[f1]
                    L2 = float(ax @ ax)
                    if not L2 > 0:
                        raise ValueError(f"{files.neuron} touch {r.touch}: blue and green/yellow coincide")
                    s = float((bk.loc[f1] - gy12[f1]) @ ax / L2)
                    y = ((gy12 + s * (bl12 - gy12))[frm]) @ tn
                    res = fall_of(y, t[frm])
                    if res is None:
                        rec["status"] = "lowest_at_segment_start"
                    else:
                        A, T, a, bb = res
                        rec.update(fall_mm=A, fall_ms=T * 1000, tap_fall_speed=A / T, top_frame_rel=int(a), bottom_frame_rel=int(bb))
                rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out) != len(taps) or out.touch_id.duplicated().any():
        raise ValueError(f"{files.neuron}: {len(out)} tap rows for {len(taps)} taps")
    return out


def _run_end(bk: Block, f: int) -> int:
    while f + 1 < bk.n and bk.contact[f + 1] == 1:
        f += 1
    return f


# ---------------------------------------------------------------- stroke contact speed

def _groups_of(p: np.ndarray, cfg: StrokeContactSpeedConfig) -> np.ndarray:
    pairs = cKDTree(p).query_pairs(cfg.linkage_mm, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    _, lab = connected_components(g, directed=False)
    sz = np.bincount(lab)
    keep = np.flatnonzero(sz >= cfg.min_group_points)
    if len(keep) == 0:
        return np.zeros(len(p), int)
    if len(keep) < len(sz):
        stray = ~np.isin(lab, keep)
        solid = np.flatnonzero(~stray)
        _, near = cKDTree(p[solid]).query(p[stray])
        lab = lab.copy()
        lab[stray] = lab[solid[np.atleast_1d(near)]]
    return np.unique(lab, return_inverse=True)[1]


def _vertex_keys(p: np.ndarray) -> np.ndarray:
    q = np.round(p * 1000).astype(np.int64)
    return q[:, 0] * 2_000_003 * 2_000_003 + q[:, 1] * 2_000_003 + q[:, 2]


class _Frame:
    __slots__ = ("p", "lab", "k", "n")

    def __init__(self, cell, cfg: StrokeContactSpeedConfig):
        self.p = parse_points(cell)
        if not len(self.p):
            raise ValueError("contact frame without contact points")
        self.lab = _groups_of(self.p, cfg)
        self.k = _vertex_keys(self.p)
        self.n = int(self.lab.max()) + 1


def _events(A: _Frame, B: _Frame):
    """Connected pieces of the shared-vertex graph between the groups of two frames: list of (parent group ids, child group ids)."""
    ka, ia = np.unique(A.k, return_index=True)
    kc, ic = np.unique(B.k, return_index=True)
    sh, xa, xc = np.intersect1d(ka, kc, assume_unique=True, return_indices=True)
    la, lc = A.lab[ia[xa]], B.lab[ic[xc]]
    edges = np.unique(np.c_[la, lc], axis=0) if len(sh) else np.zeros((0, 2), int)
    n = A.n + B.n
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1] + A.n)), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    out = []
    for c in np.unique(comp):
        m = np.flatnonzero(comp == c)
        out.append((m[m < A.n], m[m >= A.n] - A.n))
    return out


def _pooled_centre(f: _Frame, idx) -> np.ndarray:
    return f.p[np.isin(f.lab, idx)].mean(0)


def stroke_contact_speed(files: SessionFiles, strokes: pd.DataFrame, cfg: StrokeContactSpeedConfig) -> pd.DataFrame:
    """One row per stroke of the session. status: ok, no_consecutive_contact_frames, no_shared_vertex_any_step, lt2_genuine."""
    fr, _ = frames_and_hands(files)
    rows = []
    for b, mb in strokes.groupby("block_order_id"):
        b = int(b)
        bk = Block(files.kinect, b)
        sb = fr[fr.block_order_id == b]
        cache: dict = {}

        def frame(f: int) -> _Frame:
            if f not in cache:
                cache[f] = _Frame(bk.cp[f], cfg)
            return cache[f]

        for r in mb.itertuples():
            g = sb[(sb.trial_id == r.trial_id) & (sb.single_touch_id == r.single_touch_id)].sort_values("frame")
            fall = g.frame.to_numpy(int)
            fc = np.sort(fall[g.contact_detected.to_numpy(int) == 1])
            segs = [(a, c) for a, c in zip(fc[:-1], fc[1:]) if c == a + 1]
            num = den = 0.0
            for a, c in segs:
                dt = bk.time[c] - bk.time[a]
                Fa, Fc = frame(a), frame(c)
                vals = [float(np.linalg.norm(_pooled_centre(Fc, pc) - _pooled_centre(Fa, pa)) / dt) for pa, pc in _events(Fa, Fc) if len(pa) and len(pc)]
                if vals:
                    num += float(np.median(vals)) * dt
                    den += dt
            v = num / den if den > 0 else np.nan
            n_gen = int(bk.genuine[fc].sum()) if len(fc) else 0
            if not segs:
                status = "no_consecutive_contact_frames"
            elif np.isnan(v):
                status = "no_shared_vertex_any_step"
            elif n_gen < cfg.min_genuine_contact_frames:
                status = "lt2_genuine"
            else:
                status = "ok"
            rows.append(dict(touch_id=r.touch_id, neuron_id=files.neuron, touch=int(r.touch), block_order_id=b, trial_id=int(r.trial_id), single_touch_id=int(r.single_touch_id),
                             n_contact_frames=len(fc), n_segments=len(segs), n_genuine_contact_frames=n_gen, v_gc=v, status=status,
                             stroke_contact_speed=v if status == "ok" else np.nan))
    out = pd.DataFrame(rows)
    if len(out) != len(strokes) or out.touch_id.duplicated().any():
        raise ValueError(f"{files.neuron}: {len(out)} stroke rows for {len(strokes)} strokes")
    return out
