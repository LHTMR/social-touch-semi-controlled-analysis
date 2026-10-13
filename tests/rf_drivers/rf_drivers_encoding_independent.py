"""Independent 1 kHz spike generator for the encoding-model tests.

Written by the independent reviewer of the encoding model (2026-10-13): it shares no code with
``encoding_model.driven_rate`` or ``stroke_frames.bin_design``. Spikes are drawn per 1 kHz row from a rate
computed here, so a unit, lag-sign, binning or blur error in the package cannot cancel out.
"""
import numpy as np
import pandas as pd
from dataclasses import replace

from analysis.rf_drivers.encoding_config import DEFAULT_ENCODING_CONFIG_PATH, load_encoding_config
from analysis.rf_drivers.io.stroke_frames import StrokeFrames, STROKE_TABLE_COLUMNS

LEVELS = ((1.0, 10.0, 12), (3.0, 30.0, 20), (9.0, 90.0, 40), (18.0, 180.0, 60))  # cm/s label, mm/s, strokes per trial


def make_session(rng, *, lag_ms=20, kappa=0.0, b_hz=5.0, peak_hz=80.0, su=8.0, sv=5.0, mu=(3.0, -2.0),
                 n_blocks=3, pad=120, bin_width=5, expo_jitter_ms=0.0, gamma_u=0.0, levels=LEVELS,
                 one_direction=False):
    """Spikes drawn per 1 kHz row: rate(r) = b + peak * exp(-q/2) at position of row r - lag.

    q uses variance su^2 + rho^2 (along u), sv^2 + rho^2 (across v). Field centre for stroke i is
    mu + kappa * motion_i. If expo_jitter_ms > 0 every spike is delayed by a further Exp(mean) ms
    (a causal temporal kernel); then lag_ms is the pure delay.
    """
    rows_u, rows_v, rows_tr, rows_area, rows_spk = [], [], [], [], []
    strokes = []
    row0 = 0
    trial = 0
    for block in range(1, n_blocks + 1):
        contactor = "whole hand" if block % 2 == 0 else "one finger tip"
        area0 = 900.0 if block % 2 == 0 else 150.0
        for (label, speed0, n) in levels:
            for s in range(n):
                speed = speed0 * np.exp(rng.normal(0, 0.1))
                d = 1 if one_direction else (1 if s % 2 == 0 else -1)
                length = 70.0
                n_contact = int(round(length / speed * 1000))
                t = np.arange(n_contact)
                u = d * (-length / 2 + speed * t / 1000.0)
                v0 = rng.normal(0, 4.0)
                v = np.full(n_contact, v0) + 0.5 * np.sin(t / 200.0)
                area = area0 * (1 + 0.2 * np.sin(t / 150.0 + s))
                n_rows = n_contact + 2 * pad
                U = np.full(n_rows, np.nan); V = np.full(n_rows, np.nan); A = np.full(n_rows, np.nan)
                T = np.zeros(n_rows, bool)
                U[pad:pad + n_contact] = u; V[pad:pad + n_contact] = v; A[pad:pad + n_contact] = area
                T[pad:pad + n_contact] = True
                # ---- independent rate, per 1 kHz row
                rate = np.full(n_rows, b_hz)
                src = np.arange(n_rows) - lag_ms
                ok = src >= 0
                ok[ok] = T[src[ok]]
                motion = np.array([float(d), 0.0])
                cu, cv = mu[0] + kappa * motion[0], mu[1] + kappa * motion[1]
                rho2 = A[src[ok]] / (4 * np.pi)
                z = np.log2(speed / 100.0)
                su_i = su * 2 ** (gamma_u * z)
                q = (U[src[ok]] - cu) ** 2 / (su_i ** 2 + rho2) + (V[src[ok]] - cv) ** 2 / (sv ** 2 + rho2)
                rate[ok] += peak_hz * np.exp(-0.5 * q)
                spk = (rng.random(n_rows) < rate / 1000.0).astype(float)
                if expo_jitter_ms > 0:
                    idx = np.flatnonzero(spk)
                    new = idx + np.round(rng.exponential(expo_jitter_ms, size=len(idx))).astype(int)
                    new = new[new < n_rows]
                    spk = np.zeros(n_rows)
                    np.add.at(spk, new, 1.0)
                n_bins = n_rows // bin_width
                strokes.append(dict(
                    block_order_id=block, trial_id=trial, single_touch_id=len(strokes), trial=trial,
                    speed_instructed_cm_s=label, contactor_instructed=contactor, force_instructed="light",
                    gesture_type="stroke_proximal", n_rows=n_rows, n_contact_rows=n_contact, n_tracked_rows=n_contact,
                    n_area_filled_rows=0, n_bins=n_bins, spike_count=int(spk.sum()),
                    spikes_in_bins=int(spk[:n_bins * bin_width].sum()), speed_mm_s=speed, z_speed=z,
                    direction=d, motion_u=float(d), motion_v=0.0, path_speed_mm_s=speed, mean_v_mm=float(v.mean()),
                    span_u_mm=length, contact_area_mm2=float(area.mean()), contact_depth_mm=1.0,
                    rho_median_mm=float(np.sqrt(np.median(area) / (4 * np.pi))),
                    contact_size_score=float(rng.normal()), row_start=row0, row_stop=row0 + n_rows))
                rows_u.append(U); rows_v.append(V); rows_tr.append(T); rows_area.append(A); rows_spk.append(spk)
                row0 += n_rows
            trial += 1
    st = pd.DataFrame(strokes)
    st["bin_start"] = np.concatenate([[0], np.cumsum(st["n_bins"].to_numpy())[:-1]])
    spikes = np.concatenate(rows_spk)
    counts = np.concatenate([spikes[s:s + n * bin_width].reshape(n, bin_width).sum(axis=1)
                             for s, n in zip(st["row_start"], st["n_bins"])])
    cols = [c for c in STROKE_TABLE_COLUMNS if c in st.columns]
    missing = [c for c in STROKE_TABLE_COLUMNS if c not in st.columns]
    assert not missing, missing
    return StrokeFrames(
        session_id="indep", bin_width_ms=bin_width, strokes=st[list(STROKE_TABLE_COLUMNS)],
        uv=np.column_stack([np.concatenate(rows_u), np.concatenate(rows_v)]), tracked=np.concatenate(rows_tr),
        contact=np.concatenate(rows_tr),
        n_bridged_rows=0, n_bridged_runs=0, bridged_spike_share=0.0, n_unbridged_runs=0, n_unbridged_rows=0,
        run_start=np.repeat(st["row_start"].to_numpy(), st["n_rows"].to_numpy()),
        area_mm2=np.concatenate(rows_area), spikes=spikes, plane_origin=np.zeros(3), plane_axes=np.eye(3)[:2],
        out_of_plane_rms_mm=0.0, dropped=pd.DataFrame(), counts=counts)


def settings(**fit):
    s = load_encoding_config(DEFAULT_ENCODING_CONFIG_PATH)
    if fit:
        s = replace(s, fit=replace(s.fit, **fit))
    return s
