"""
forearm_slim_uv.py
==================

Per-session SLIM UV precompute and cache I/O for the production RF mapping
pipeline.

The two public functions are:

precompute_forearm_slim_uv
    Build a SLIM UV map for a single session and write it to a ``.npz`` cache
    next to the forearm PLY.  Raises loudly on any failure — no silent
    fallbacks.

load_slim_uv_cache
    Load the ``.npz`` cache and optionally verify that the source PLY and
    single-touch RF maps NPZ have not changed since the cache was written.

The cached data is described by :class:`SlimUvCache`.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from analysis.pipeline.shared_constants import require_single_touch_rf_estimator
from analysis.receptive_field_mapping.data.rf_data_loader import (
    load_forearm_vertices,
    load_forearm_vertex_colors,
    _transfer_ply_colors,
)
from .rf_surface_utils import load_or_build_forearm_mesh, _VALID_MESH_METHODS
from .slim_helpers import clean_mesh, boundary_loop, flatten_slim
from .slim_uv_config_io import (
    config_hash as _compute_config_hash,
    make_default_config,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache schema
# ---------------------------------------------------------------------------

@dataclass
class SlimUvCache:
    V: np.ndarray          # (N_v, 3) float64 — cleaned mesh vertices
    F: np.ndarray          # (N_f, 3) int32   — face indices
    uv: np.ndarray         # (N_v, 2) float64 — SLIM UV per vertex
    center_vid: int        # interior vertex at UV origin
    boundary_vid: int      # boundary anchor vertex (boundary[0])
    ply_mtime: float       # PLY mtime at cache-write time
    ply_hash: str          # SHA-256 of first 4 kB of PLY
    rf_npz_mtime: float    # single-touch RF maps NPZ mtime at cache-write time
    centroid_3d: np.ndarray  # (3,) float64 — peak-IFF centre (raw-PLY position of the max total-IFF vertex); key name kept for cache compatibility
    mesh_method: str = "bpa"  # mesh construction method used ("bpa" or "delaunay" = camera-view Delaunay)
    config_hash: str = ""  # SHA-256 of the full SLIM UV config parameter set


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _ply_hash(ply_path: Path) -> str:
    """SHA-256 hex digest of the first 4 kB of the PLY file."""
    with open(ply_path, 'rb') as f:
        data = f.read(4096)
    return hashlib.sha256(data).hexdigest()


# ``_transfer_ply_colors`` (PLY→mesh nearest-neighbour colour transfer) now lives
# in ``data.rf_data_loader`` as the single source of truth, imported above.


# ---------------------------------------------------------------------------
# Reusable processing core
# ---------------------------------------------------------------------------

def run_slim_pipeline_core(
    forearm_ply_path: Path,
    rf_maps_npz: Path,
    *,
    mesh_method: str = "bpa",
    max_edge_mm: float | None = None,
    clean_steps: dict | None = None,
    n_iter: int = 40,
    collect_diagnostics: bool = True,
    clean_diag_out: dict | None = None,
    slim_diag_out: dict | None = None,
    partial_out: dict | None = None,
    max_degenerate_faces_removed: int,
    session_id: str,
) -> dict[str, Any]:
    """Run mesh-build → clean → peak-IFF centre → SLIM flatten and return raw results.

    Pure-data function shared by the batch ``precompute_forearm_slim_uv`` and
    the interactive GUI worker thread. Does **not** write any files, launch
    viewers, or load camera settings — those are caller concerns.

    Raises loudly on any failure (no silent fallbacks). When ``collect_diagnostics``
    is ``False`` the returned ``clean_diag`` and ``slim_diag`` are ``None``.

    The caller may pass ``clean_diag_out`` / ``slim_diag_out`` to receive the
    in-progress diagnostics even if ``flatten_slim`` raises — these are mutated
    in place by ``clean_mesh`` / ``flatten_slim``. ``partial_out`` is filled
    incrementally as each stage completes: ``stage`` names the stage currently
    running (so after a raise it names the failing stage), and the arrays
    ``V_raw``/``F_raw`` (after mesh build), ``V_clean``/``F_clean`` (after
    cleaning), ``raw_mesh_colors``/``clean_mesh_colors`` (after colour
    transfer), ``centre_3d``/``center_vid`` (after the centre) and
    ``bloop_pre`` (after the boundary loop) appear as soon as they exist.
    See :func:`build_partial_slim_steps`.

    Returns a dict with keys: ``V_raw``, ``F_raw``, ``clean_diag``, ``V_clean``,
    ``F_clean``, ``V_final``, ``F_final``, ``uv_final``, ``centre_3d``,
    ``center_vid``, ``bloop_pre``, ``slim_diag``, ``raw_mesh_colors``,
    ``clean_mesh_colors``.
    """
    # Throwaway sink when the caller does not want partial results, so each
    # stage below can record unconditionally.
    partial: dict = partial_out if partial_out is not None else {}

    # Validate mesh_method.
    partial["stage"] = "input validation"
    if mesh_method not in _VALID_MESH_METHODS:
        raise ValueError(
            f"Unknown mesh_method {mesh_method!r}. "
            f"Valid options are: {_VALID_MESH_METHODS}"
        )

    # 2. Build mesh.
    partial["stage"] = "mesh build"
    raw_mesh = load_or_build_forearm_mesh(
        forearm_ply_path,
        mesh_method=mesh_method,
        max_edge_mm=max_edge_mm,
    )
    if raw_mesh is None:
        raise ValueError(
            f"load_or_build_forearm_mesh returned None for {forearm_ply_path}. "
            "The PLY may be empty, too sparse, or not a forearm segmentation."
        )
    V_raw = np.asarray(raw_mesh.vertices, dtype=np.float64)
    F_raw = np.asarray(raw_mesh.faces, dtype=np.int32)
    partial.update({"V_raw": V_raw, "F_raw": F_raw})

    # 3. Clean mesh.
    partial["stage"] = "mesh cleaning"
    if clean_diag_out is not None:
        clean_diag_out.setdefault("clean_steps", [])
        clean_diag: dict | None = clean_diag_out
    else:
        clean_diag = {"clean_steps": []} if collect_diagnostics else None
    V, F = clean_mesh(
        raw_mesh, diagnostics=clean_diag, clean_steps=clean_steps,
        max_degenerate_faces_removed=max_degenerate_faces_removed,
        session_id=session_id,
    )
    logger.info(
        "Cleaned mesh: %d vertices, %d faces (source: %s)",
        V.shape[0], F.shape[0], forearm_ply_path.name,
    )
    partial.update({"V_clean": V.copy(), "F_clean": F.copy()})

    # 4. Load single-touch RF maps NPZ.
    partial["stage"] = "RF maps load"
    if not rf_maps_npz.exists():
        raise FileNotFoundError(
            f"Single-touch RF maps NPZ not found: {rf_maps_npz}\n"
            "Run 'spatial_map_single_touch' before 'spatial_precompute_slim_uv'."
        )

    npz = np.load(rf_maps_npz, allow_pickle=True)
    require_single_touch_rf_estimator(npz, rf_maps_npz)
    rf_data: dict = npz["rf_data"].item()

    if not rf_data:
        raise ValueError(
            f"No touches in {rf_maps_npz} — cannot determine forearm "
            "hotspot centre."
        )

    # 5. Load raw PLY vertices to resolve NPZ vertex indices to 3D positions.
    raw_verts = load_forearm_vertices(forearm_ply_path)
    if raw_verts is None:
        raise ValueError(
            f"load_forearm_vertices returned None for {forearm_ply_path}. "
            "The PLY may be empty or unreadable."
        )
    n_verts = len(raw_verts)

    # 5b. Load PLY vertex colours and transfer to raw / cleaned mesh vertices.
    ply_colors_uint8 = load_forearm_vertex_colors(forearm_ply_path)
    if ply_colors_uint8 is not None:
        raw_mesh_colors = _transfer_ply_colors(raw_verts, ply_colors_uint8, V_raw)
        clean_mesh_colors = _transfer_ply_colors(raw_verts, ply_colors_uint8, V)
    else:
        raw_mesh_colors = None
        clean_mesh_colors = None
    partial.update({
        "raw_mesh_colors": raw_mesh_colors,
        "clean_mesh_colors": clean_mesh_colors,
    })
    partial["stage"] = "peak-IFF centre"

    # 6. Aggregate per-vertex TOTAL IFF across all touches: the sum over touches
    #    of each touch's per-vertex value (the depth-weighted mean IFF over the
    #    frames that pressed the vertex in). Not divided by the per-vertex touch
    #    count, so a vertex touched 50 times outweighs one touched once at the
    #    same per-touch IFF — the centre follows where the neuron fired most in
    #    total, not where a single touch happened to fire highest.
    iff_sum = np.zeros(n_verts, dtype=np.float64)
    touch_count = np.zeros(n_verts, dtype=np.int64)

    for pairs in rf_data.values():
        for vertex_idx, mean_iff in pairs:
            idx = int(vertex_idx)
            if idx < 0 or idx >= n_verts:
                # Out-of-bounds index — skip silently (safety guard).
                continue
            iff_sum[idx] += float(mean_iff)
            touch_count[idx] += 1

    contacted_mask = touch_count > 0
    contacted_indices = np.where(contacted_mask)[0]

    if len(contacted_indices) == 0:
        raise ValueError(
            f"No contacted vertices found in {rf_maps_npz} — cannot determine "
            "forearm hotspot centre."
        )

    per_vertex_total_iff = iff_sum[contacted_indices]

    # 7. Centre = the single contacted vertex with the highest total IFF. A
    #    weighted average of positions is not used: with two separated hot
    #    regions (e.g. thumb and hand) it lands in the empty space between them.
    peak_total_iff = per_vertex_total_iff.max()
    if peak_total_iff == 0.0:
        raise ValueError(
            f"All aggregated per-vertex IFF values are zero in {rf_maps_npz}. "
            "Cannot locate the peak-IFF centre — check that the neuron was "
            "responding during the recorded touches."
        )
    peak_vids = contacted_indices[per_vertex_total_iff == peak_total_iff]
    if len(peak_vids) > 1:
        raise ValueError(
            f"Peak total IFF {peak_total_iff!r} in {rf_maps_npz} is shared by "
            f"{len(peak_vids)} PLY vertices {peak_vids.tolist()} — the "
            "peak-IFF centre is ambiguous."
        )
    peak_ply_vid = int(peak_vids[0])
    centre_3d = raw_verts[peak_ply_vid].astype(np.float64)

    # 8. KDTree → nearest cleaned-mesh vertex (cleaning may have removed the
    #    PLY point itself).
    tree = KDTree(V)
    snap_dist, center_vid = tree.query(centre_3d)
    center_vid = int(center_vid)
    logger.info(
        "Peak-IFF centre: PLY vertex %d (total IFF %.3f) snapped to cleaned "
        "vertex %d, %.3f mm away",
        peak_ply_vid, peak_total_iff, center_vid, snap_dist,
    )
    partial.update({"centre_3d": centre_3d, "center_vid": center_vid})

    # 9. Boundary loop.
    partial["stage"] = "boundary loop"
    bloop = boundary_loop(F)
    partial["bloop_pre"] = bloop.copy()

    # 10. Fail-fast if the centre maps to a boundary vertex.
    partial["stage"] = "centre-on-boundary check"
    boundary_set = set(int(v) for v in bloop)
    if center_vid in boundary_set:
        raise ValueError(
            f"Peak-IFF centre maps to mesh boundary vertex {center_vid}. "
            "The forearm mesh boundary does not cover the neuron hotspot — "
            "consider re-extracting the forearm PLY with a larger skin region."
        )

    # 11. SLIM flattening.
    partial["stage"] = "SLIM flatten"
    logger.info(
        "Running SLIM (n_iter=%d, center_vid=%d) for %s ...",
        n_iter, center_vid, forearm_ply_path.name,
    )
    V_clean = partial["V_clean"]
    F_clean = partial["F_clean"]
    bloop_pre = partial["bloop_pre"]
    if slim_diag_out is not None:
        slim_diag: dict | None = slim_diag_out
    else:
        slim_diag = {} if collect_diagnostics else None
    # flatten_slim raises RuntimeError on Tutte-init failure; let it propagate so
    # the caller can launch a diagnostic viewer (slim_diag already holds the
    # tutte_fail_* keys populated by flatten_slim before raising).
    V_final, F_final, uv_final = flatten_slim(
        V, F, bloop,
        center_vid=center_vid,
        n_iter=n_iter,
        diagnostics=slim_diag,
    )

    return {
        "V_raw": V_raw,
        "F_raw": F_raw,
        "clean_diag": clean_diag,
        "V_clean": V_clean,
        "F_clean": F_clean,
        "V_final": V_final,
        "F_final": F_final,
        "uv_final": uv_final,
        "centre_3d": centre_3d,
        "center_vid": center_vid,
        "bloop_pre": bloop_pre,
        "slim_diag": slim_diag,
        "raw_mesh_colors": raw_mesh_colors,
        "clean_mesh_colors": clean_mesh_colors,
    }


# ---------------------------------------------------------------------------
# Step-list construction (shared with GUI worker)
# ---------------------------------------------------------------------------

def _raw_steps(
    SlimStep: type,
    V_raw: np.ndarray,
    F_raw: np.ndarray,
    raw_mesh_colors: np.ndarray | None,
    mesh_method: str,
) -> list:
    """Raw point cloud + raw mesh snapshots."""
    return [
        # 0. Raw point cloud (PLY vertices before meshing).
        SlimStep(
            label="Raw point cloud",
            info=f"{V_raw.shape[0]} points",
            V=V_raw,
            F=np.empty((0, 3), dtype=np.int64),
            vertex_colors=raw_mesh_colors,
        ),
        # 1. Raw mesh.
        SlimStep(
            label=f"Raw mesh ({mesh_method.upper()})",
            info=f"{V_raw.shape[0]} verts, {F_raw.shape[0]} faces",
            V=V_raw,
            F=F_raw,
            vertex_colors=raw_mesh_colors,
        ),
    ]


def _clean_sub_steps(
    SlimStep: type,
    clean_entries: list,
    V_clean: np.ndarray | None,
    clean_mesh_colors: np.ndarray | None,
) -> list:
    """One snapshot per ``clean_diag["clean_steps"]`` entry.

    Skin colours are transferred from the cleaned mesh by nearest neighbour;
    ``clean_mesh_colors`` ``None`` (no PLY colours, or the run failed before
    colour transfer) leaves the snapshots uncoloured.
    """
    if clean_mesh_colors is not None and V_clean is None:
        raise ValueError("clean_mesh_colors given without V_clean to map them from.")
    steps: list = []
    for entry in clean_entries:
        if len(entry) == 5:
            V_step, F_step, label, info, overlay = entry
        else:
            V_step, F_step, label, info = entry
            overlay = None
        # Transfer skin colours to this snapshot's vertices via nearest-neighbour.
        if clean_mesh_colors is not None:
            tree = KDTree(V_clean)
            _, idx = tree.query(V_step)
            step_colors = clean_mesh_colors[idx]
        else:
            step_colors = None
        overlay_points = dict(overlay) if overlay else {}
        overlay_colors = {k: "red" for k in overlay_points}
        steps.append(SlimStep(
            label=label,
            info=info,
            V=V_step,
            F=F_step,
            vertex_colors=step_colors,
            overlay_points=overlay_points,
            overlay_colors=overlay_colors,
        ))
    return steps


def _centre_overlay_step(
    SlimStep: type,
    V_clean: np.ndarray,
    F_clean: np.ndarray,
    centre_3d: np.ndarray,
    bloop_pre: np.ndarray,
    clean_mesh_colors: np.ndarray | None,
):
    """Peak-IFF centre + boundary overlay on the cleaned mesh."""
    boundary_points = V_clean[bloop_pre]
    return SlimStep(
        label="Peak-IFF centre + boundary overlay",
        info=(
            f"centre_3d=({centre_3d[0]:.1f}, {centre_3d[1]:.1f}, "
            f"{centre_3d[2]:.1f}); boundary={len(bloop_pre)} verts"
        ),
        V=V_clean,
        F=F_clean,
        vertex_colors=clean_mesh_colors,
        overlay_points={
            "boundary": boundary_points,
            "centre": centre_3d.reshape(1, 3),
        },
        overlay_colors={
            "boundary": "gold",
            "centre": "red",
        },
    )


def _tutte_failure_steps(SlimStep: type, slim_diag: dict) -> list:
    """Flipped-triangle diagnostics for a Tutte init that exceeded the
    trim-retry budget (``slim_diag`` holds the ``tutte_fail_*`` keys)."""
    V_fail = slim_diag["tutte_fail_V"]
    F_fail = slim_diag["tutte_fail_F"]
    uv_fail = slim_diag["tutte_fail_uv"]
    flipped_mask = np.asarray(slim_diag["tutte_fail_flipped"], dtype=bool)
    n_flipped = int(slim_diag.get("tutte_fail_n_flipped", int(flipped_mask.sum())))
    fail_round = int(slim_diag.get("tutte_fail_round", 0))
    face_scalars = flipped_mask.astype(np.float64)

    return [
        # Failing Tutte init in UV space.
        SlimStep(
            label=f"Tutte init (FAILED: {n_flipped} flipped, round {fail_round + 1})",
            info=(
                f"{V_fail.shape[0]} verts, {F_fail.shape[0]} faces; "
                f"red = flipped, white = valid"
            ),
            V=uv_fail,
            F=F_fail,
            face_scalars=face_scalars,
            cmap="Reds",
            clim=(0.0, 1.0),
            scalar_bar_title="flipped",
        ),
        # Same flipped faces shown on the 3D mesh — locates the anatomy
        # responsible for the failure (e.g. thumb junction, BPA seam).
        SlimStep(
            label=f"Flipped triangles in 3D ({n_flipped} face(s))",
            info=(
                f"{V_fail.shape[0]} verts, {F_fail.shape[0]} faces; "
                f"red = flipped in UV"
            ),
            V=V_fail,
            F=F_fail,
            face_scalars=face_scalars,
            cmap="Reds",
            clim=(0.0, 1.0),
            scalar_bar_title="flipped",
        ),
    ]


def _uv_init_step(
    SlimStep: type,
    slim_diag: dict,
    V_clean: np.ndarray,
    clean_mesh_colors: np.ndarray | None,
):
    """UV initialisation snapshot (UV rendered as 3D with z=0)."""
    init_uv = slim_diag["init_uv"]
    V_trim = slim_diag["V_trimmed"]
    F_trim = slim_diag["F_trimmed"]
    init_method = slim_diag.get("init_method", "?")
    trimmed = slim_diag.get("trimmed", False)
    trim_label = " (mesh trimmed)" if trimmed else ""

    # Colours for the (possibly trimmed) mesh used by UV-init step.
    if clean_mesh_colors is not None and trimmed:
        tree = KDTree(V_clean)
        _, idx = tree.query(V_trim)
        trim_colors = clean_mesh_colors[idx]
    else:
        trim_colors = clean_mesh_colors

    return SlimStep(
        label=f"UV initialisation ({init_method}){trim_label}",
        info=f"{V_trim.shape[0]} verts, {F_trim.shape[0]} faces",
        V=init_uv,
        F=F_trim,
        vertex_colors=trim_colors,
    )


def build_slim_steps(
    *,
    V_raw: np.ndarray,
    F_raw: np.ndarray,
    clean_diag: dict,
    V_clean: np.ndarray,
    F_clean: np.ndarray,
    centre_3d: np.ndarray,
    bloop_pre: np.ndarray,
    slim_diag: dict,
    V_final: np.ndarray | None,
    F_final: np.ndarray | None,
    uv_final: np.ndarray | None,
    raw_mesh_colors: np.ndarray | None,
    clean_mesh_colors: np.ndarray | None,
    mesh_method: str = "bpa",
) -> list:
    """Build the ordered list of :class:`SlimStep` snapshots for the viewer.

    When ``slim_diag`` contains ``tutte_fail_uv`` (flatten_slim raised), the
    list is built in *failure* mode: cleaning + boundary steps as usual,
    followed by flipped-triangle diagnostics on the failing Tutte init. In
    that case ``V_final``/``F_final``/``uv_final`` are ignored and may be
    ``None``.
    """
    from analysis.receptive_field_mapping.gui.slim_uv_steps_viewer import SlimStep
    from .slim_helpers import compute_face_distortion, _identify_flipped_triangles

    failure_mode = "tutte_fail_uv" in slim_diag

    # 0-1. Raw point cloud + raw mesh.
    steps: list = _raw_steps(SlimStep, V_raw, F_raw, raw_mesh_colors, mesh_method)

    # 2-8. Clean sub-steps from clean_diag.
    steps.extend(_clean_sub_steps(
        SlimStep, clean_diag["clean_steps"], V_clean, clean_mesh_colors,
    ))

    # 9. Peak-IFF centre + boundary overlay on cleaned mesh.
    steps.append(_centre_overlay_step(
        SlimStep, V_clean, F_clean, centre_3d, bloop_pre, clean_mesh_colors,
    ))

    if failure_mode:
        # 10-11: Failure-diagnostic steps. Show which triangles flipped during
        # the Tutte init that exceeded the trim-retry budget.
        steps.extend(_tutte_failure_steps(SlimStep, slim_diag))
    else:
        # 10-13: UV-space steps.  Render UV as 3D with z=0.
        # 10. UV initialisation.
        steps.append(_uv_init_step(SlimStep, slim_diag, V_clean, clean_mesh_colors))

        # 11. SLIM optimised UV — overlay residual flipped triangles (should
        # be zero on a clean run; visible red flecks indicate SLIM did not
        # fully repair what the init left behind).
        if clean_mesh_colors is not None:
            tree = KDTree(V_clean)
            _, idx = tree.query(V_final)
            final_colors = clean_mesh_colors[idx]
        else:
            final_colors = None
        final_flipped = _identify_flipped_triangles(uv_final, F_final)
        n_final_flipped = int(final_flipped.sum())
        if n_final_flipped > 0:
            steps.append(SlimStep(
                label=f"SLIM optimised UV ({n_final_flipped} flipped)",
                info=(
                    f"{V_final.shape[0]} verts, {F_final.shape[0]} faces; "
                    f"red = flipped"
                ),
                V=uv_final,
                F=F_final,
                face_scalars=final_flipped.astype(np.float64),
                cmap="Reds",
                clim=(0.0, 1.0),
                scalar_bar_title="flipped",
            ))
        else:
            steps.append(SlimStep(
                label="SLIM optimised UV",
                info=f"{V_final.shape[0]} verts, {F_final.shape[0]} faces",
                V=uv_final,
                F=F_final,
                vertex_colors=final_colors,
            ))

        # 12-13. Distortion overlays.
        conformal, area = compute_face_distortion(V_final, F_final, uv_final)
        steps.append(SlimStep(
            label="Conformal distortion (σ_max / σ_min)",
            info=(
                f"median={float(np.median(conformal)):.3f}, "
                f"max={float(conformal.max()):.3f}"
            ),
            V=uv_final,
            F=F_final,
            face_scalars=conformal,
            cmap="YlOrRd",
            clim=(1.0, float(np.percentile(conformal, 99))),
            scalar_bar_title="σ_max/σ_min",
        ))
        steps.append(SlimStep(
            label="Area distortion (log2 ratio)",
            info=(
                f"abs-median={float(np.median(np.abs(area))):.3f}, "
                f"range=[{float(area.min()):.2f}, {float(area.max()):.2f}]"
            ),
            V=uv_final,
            F=F_final,
            face_scalars=area,
            cmap="RdBu_r",
            clim=(-float(np.abs(area).max()), float(np.abs(area).max())),
            scalar_bar_title="log2(area)",
        ))

    return steps


def build_partial_slim_steps(
    *,
    partial: dict,
    clean_diag: dict,
    slim_diag: dict,
    mesh_method: str,
) -> list:
    """Build the :class:`SlimStep` snapshots completed before a failed run.

    ``partial``, ``clean_diag`` and ``slim_diag`` are the out-dicts passed to
    :func:`run_slim_pipeline_core` as ``partial_out`` / ``clean_diag_out`` /
    ``slim_diag_out``; each step group is emitted only if the stage that
    produces it finished (its key is present), in the same order as
    :func:`build_slim_steps`. Returns an empty list when the run failed during
    mesh build. A group whose marker key is present but whose companion data
    is missing or malformed raises — partial capture is never silently thinned.
    """
    from analysis.receptive_field_mapping.gui.slim_uv_steps_viewer import SlimStep

    steps: list = []
    if "V_raw" not in partial:
        return steps

    # Raw point cloud + raw mesh. PLY colours are transferred after cleaning
    # and the RF-map load, so an earlier failure leaves these uncoloured.
    colors_known = "clean_mesh_colors" in partial
    raw_mesh_colors = partial["raw_mesh_colors"] if colors_known else None
    clean_mesh_colors = partial["clean_mesh_colors"] if colors_known else None
    steps.extend(_raw_steps(
        SlimStep, partial["V_raw"], partial["F_raw"], raw_mesh_colors, mesh_method,
    ))

    # Clean sub-steps captured so far (all of them once cleaning finished).
    V_clean = partial["V_clean"] if "V_clean" in partial else None
    steps.extend(_clean_sub_steps(
        SlimStep, clean_diag["clean_steps"], V_clean, clean_mesh_colors,
    ))

    if "bloop_pre" in partial:
        steps.append(_centre_overlay_step(
            SlimStep, partial["V_clean"], partial["F_clean"],
            partial["centre_3d"], partial["bloop_pre"], clean_mesh_colors,
        ))

    if "tutte_fail_uv" in slim_diag:
        steps.extend(_tutte_failure_steps(SlimStep, slim_diag))
    elif "init_uv" in slim_diag:
        steps.append(_uv_init_step(
            SlimStep, slim_diag, partial["V_clean"], clean_mesh_colors,
        ))

    return steps


# ---------------------------------------------------------------------------
# Interactive step-by-step viewer
# ---------------------------------------------------------------------------

def _launch_slim_steps_viewer(
    *,
    session_id: str,
    V_raw: np.ndarray,
    F_raw: np.ndarray,
    clean_diag: dict,
    V_clean: np.ndarray,
    F_clean: np.ndarray,
    centre_3d: np.ndarray,
    bloop_pre: np.ndarray,
    slim_diag: dict,
    V_final: np.ndarray | None,
    F_final: np.ndarray | None,
    uv_final: np.ndarray | None,
    raw_mesh_colors: np.ndarray | None,
    clean_mesh_colors: np.ndarray | None,
    mesh_method: str = "bpa",
) -> None:
    """Build the step list and open a blocking SlimUvStepsViewer."""
    import sys
    from PyQt5.QtWidgets import QApplication
    from analysis.receptive_field_mapping.gui.slim_uv_steps_viewer import (
        SlimUvStepsViewer,
    )

    steps = build_slim_steps(
        V_raw=V_raw,
        F_raw=F_raw,
        clean_diag=clean_diag,
        V_clean=V_clean,
        F_clean=F_clean,
        centre_3d=centre_3d,
        bloop_pre=bloop_pre,
        slim_diag=slim_diag,
        V_final=V_final,
        F_final=F_final,
        uv_final=uv_final,
        raw_mesh_colors=raw_mesh_colors,
        clean_mesh_colors=clean_mesh_colors,
        mesh_method=mesh_method,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = SlimUvStepsViewer(session_id=session_id, steps=steps)
    viewer.show()
    app.exec_()


# ---------------------------------------------------------------------------
# Precompute
# ---------------------------------------------------------------------------

def _load_session_camera_settings(camera_settings_dir: Path, session_id: str) -> dict:
    """Return the ``spatial_set_camera`` entry for *session_id*.

    Raises ``FileNotFoundError`` when ``rf_camera_settings.json`` is missing,
    ``ValueError`` when it is not valid JSON or has no entry for *session_id*.
    """
    from analysis.receptive_field_mapping.data.rf_extraction_io import (
        RF_CAMERA_SETTINGS_FILENAME,
    )

    settings_path = Path(camera_settings_dir) / RF_CAMERA_SETTINGS_FILENAME
    if not settings_path.is_file():
        raise FileNotFoundError(
            f"precompute_forearm_slim_uv: session '{session_id}': camera settings "
            f"file not found: {settings_path}. Run 'spatial_set_camera' first."
        )
    try:
        with open(settings_path) as f:
            all_cameras = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"precompute_forearm_slim_uv: session '{session_id}': unreadable "
            f"camera settings file {settings_path}: {exc}"
        ) from exc
    if not isinstance(all_cameras, dict) or session_id not in all_cameras:
        available = sorted(all_cameras) if isinstance(all_cameras, dict) else []
        raise ValueError(
            f"precompute_forearm_slim_uv: session '{session_id}' has no entry in "
            f"{settings_path} (available: {available}). Run 'spatial_set_camera' first."
        )
    return all_cameras[session_id]


def precompute_forearm_slim_uv(
    forearm_ply_path: Path,
    rf_maps_npz: Path,
    cache_path: Path | None = None,
    n_iter: int = 40,
    save_diagnostics: bool = False,
    camera_settings_dir: Path | None = None,
    interactive: bool = False,
    clean_steps: dict | None = None,
    mesh_method: str = "bpa",
    max_edge_mm: float | None = None,
    *,
    session_id: str,
    max_degenerate_faces_removed: int,
) -> Path:
    """Build SLIM UV cache for a single session.  Raises on any failure.

    Parameters
    ----------
    max_degenerate_faces_removed:
        Keyword-only, required (set in the DAG task options). Most degenerate
        mesh faces cleaning may remove and log; more raises ``ValueError``.
    session_id:
        Session identifier (keyword-only, required, non-empty). Used for the
        config hash, the camera-settings lookup and diagnostic labels; it is
        never guessed from the cache path.
    forearm_ply_path:
        Path to the forearm point-cloud PLY file.
    rf_maps_npz:
        Path to the ``single_touch_rf_maps.npz`` produced by
        ``spatial_map_single_touch``.  Its ``rf_data`` key must contain at least
        one touch with at least one contacted vertex carrying a nonzero IFF.
    cache_path:
        Destination path for the ``.npz`` cache.  Defaults to
        ``<forearm_ply_stem>_slim_uv.npz`` in the same directory.
    n_iter:
        Number of SLIM iterations (default 40).
    mesh_method:
        Mesh construction method: ``"bpa"`` (Ball Pivoting Algorithm, default)
        or ``"delaunay"`` (camera-view Delaunay: triangulated on the
        line-of-sight projection ``(x/z, y/z)``; needs camera-frame
        coordinates).  Raises
        :class:`ValueError` for unknown values.
    max_edge_mm:
        Maximum 3D edge length (mm) for camera-view Delaunay edge filtering.  Only used when
        ``mesh_method="delaunay"``.  When ``None``, defaults to
        ``3.0 * avg_nn`` (auto-computed from point density).
    save_diagnostics:
        When True, write the step-by-step diagnostic figures. Requires
        *camera_settings_dir*.
    camera_settings_dir:
        Resolved ``spatial_set_camera`` folder holding
        ``rf_camera_settings.json``. Required when *save_diagnostics* is True.
        When given, the file must exist and hold an entry for *session_id*
        (checked before any computation); the QC and diagnostic figures then
        use that camera. When ``None``, the camera file is not read and the QC
        figures use the computed skin-normal view.

    Returns
    -------
    Path
        The path to the written ``.npz`` cache file.

    Raises
    ------
    ValueError
        If ``mesh_method`` is not a recognised value.
    ValueError
        If ``load_or_build_forearm_mesh`` returns ``None`` (degenerate PLY).
    FileNotFoundError
        If ``rf_maps_npz`` does not exist.
    ValueError
        If ``rf_maps_npz`` contains no touches (empty ``rf_data`` dict).
    ValueError
        If all aggregated per-vertex IFF values are zero (no peak-IFF centre).
    ValueError
        If the maximum total IFF is shared by more than one vertex (ambiguous
        peak-IFF centre).
    ValueError
        If the peak-IFF centre maps to a boundary vertex.
    RuntimeError
        If the cotangent-harmonic initialisation has flipped triangles
        (propagated from ``flatten_slim``).
    """
    if not session_id:
        raise ValueError(
            "precompute_forearm_slim_uv: session_id must be a non-empty string."
        )
    if save_diagnostics and camera_settings_dir is None:
        raise ValueError(
            f"precompute_forearm_slim_uv: session '{session_id}': "
            "save_diagnostics=True requires camera_settings_dir (the "
            "spatial_set_camera folder) for the diagnostic figures."
        )

    # 0. Load the session camera up front so a missing or unreadable file
    # fails before the expensive SLIM computation.
    cam_settings: dict | None = (
        _load_session_camera_settings(camera_settings_dir, session_id)
        if camera_settings_dir is not None
        else None
    )

    # 1. Default cache path.
    if cache_path is None:
        cache_path = forearm_ply_path.with_name(
            forearm_ply_path.stem + "_slim_uv.npz"
        )

    # 2-11. Run the shared processing core. Pass out-dicts so partial diagnostics
    # and the pre-flatten arrays survive a flatten_slim RuntimeError (used by
    # the interactive diagnostic viewer).
    collect_diag = bool(save_diagnostics or interactive)
    clean_diag_capture: dict | None = {"clean_steps": []} if interactive else None
    slim_diag_capture: dict | None = {} if collect_diag else None
    partial_capture: dict = {}
    try:
        result = run_slim_pipeline_core(
            forearm_ply_path,
            rf_maps_npz,
            mesh_method=mesh_method,
            max_edge_mm=max_edge_mm,
            clean_steps=clean_steps,
            n_iter=n_iter,
            collect_diagnostics=collect_diag,
            clean_diag_out=clean_diag_capture,
            slim_diag_out=slim_diag_capture,
            partial_out=partial_capture,
            max_degenerate_faces_removed=max_degenerate_faces_removed,
            session_id=session_id,
        )
    except RuntimeError as exc:
        if (
            interactive
            and slim_diag_capture is not None
            and "tutte_fail_uv" in slim_diag_capture
            and partial_capture
        ):
            logger.warning(
                "flatten_slim failed; launching diagnostic viewer before re-raising: %s",
                exc,
            )
            _launch_slim_steps_viewer(
                session_id=session_id,
                V_raw=partial_capture["V_raw"],
                F_raw=partial_capture["F_raw"],
                clean_diag=clean_diag_capture,
                V_clean=partial_capture["V_clean"],
                F_clean=partial_capture["F_clean"],
                centre_3d=partial_capture["centre_3d"],
                bloop_pre=partial_capture["bloop_pre"],
                slim_diag=slim_diag_capture,
                V_final=None,
                F_final=None,
                uv_final=None,
                raw_mesh_colors=partial_capture["raw_mesh_colors"],
                clean_mesh_colors=partial_capture["clean_mesh_colors"],
                mesh_method=mesh_method,
            )
        raise

    V_raw = result["V_raw"]
    F_raw = result["F_raw"]
    clean_diag = result["clean_diag"]
    V_clean = result["V_clean"]
    F_clean = result["F_clean"]
    V = result["V_final"]
    F = result["F_final"]
    uv = result["uv_final"]
    centre_3d = result["centre_3d"]
    center_vid_pre = result["center_vid"]
    bloop_pre = result["bloop_pre"]
    slim_diag = result["slim_diag"]
    raw_mesh_colors = result["raw_mesh_colors"]
    clean_mesh_colors = result["clean_mesh_colors"]

    # 12. Re-derive center_vid and boundary after potential mesh trimming inside
    #     flatten_slim.  In the common (no-trim) case these are unchanged.
    _, center_vid = KDTree(V).query(centre_3d)
    center_vid = int(center_vid)
    bloop = boundary_loop(F)

    # 12b. Recompute colours for the (possibly trimmed) final mesh.
    raw_verts = load_forearm_vertices(forearm_ply_path)
    ply_colors_uint8 = load_forearm_vertex_colors(forearm_ply_path)
    if ply_colors_uint8 is not None:
        final_mesh_colors = _transfer_ply_colors(raw_verts, ply_colors_uint8, V)
    else:
        final_mesh_colors = None

    # 13. Collect provenance.
    ply_mtime = forearm_ply_path.stat().st_mtime
    rf_npz_mtime = rf_maps_npz.stat().st_mtime
    phash = _ply_hash(forearm_ply_path)

    # 13b. Compute config hash from current parameters for staleness detection.
    clean_steps_dict = (
        dict(clean_steps) if clean_steps is not None
        else {
            "remove_non_manifold": True,
            "repair_pinch_vertices": True,
            "remove_slivers": True,
            "stitch_boundary_gaps": True,
            "fill_interior_holes": True,
        }
    )
    cfg = make_default_config(
        session_id=session_id,
        mesh_method=mesh_method,
        max_edge_mm=float(max_edge_mm) if max_edge_mm is not None else 0.0,
        n_iter=n_iter,
        save_diagnostics=bool(save_diagnostics),
        clean_steps=clean_steps_dict,
    )
    cfg_hash = _compute_config_hash(cfg)

    # 14. Write cache.
    np.savez(
        cache_path,
        V=V.astype(np.float64),
        F=F.astype(np.int32),
        uv=uv.astype(np.float64),
        center_vid=np.int32(center_vid),
        boundary_vid=np.int32(int(bloop[0])),
        ply_mtime=np.float64(ply_mtime),
        ply_hash=np.array(phash, dtype='U64'),
        rf_npz_mtime=np.float64(rf_npz_mtime),
        # NPZ key kept as 'centroid_3d' for cache-reader compatibility; it holds
        # the peak-IFF centre.
        centroid_3d=centre_3d.astype(np.float64),
        mesh_method=np.array(mesh_method, dtype='U16'),
        config_hash=np.array(cfg_hash, dtype='U64'),
    )

    logger.info("SLIM UV cache written → %s", cache_path)

    # 15. RF camera settings were loaded in step 0 (used by both QC and
    # diagnostic figures).
    out_dir = cache_path.parent

    # 16. Save QC figures (300 DPI) next to the cache for visual verification.
    from .slim_qc_figures import save_slim_qc_figures, save_slim_diagnostic_figures
    qc_path, dist_path = save_slim_qc_figures(V, F, uv, center_vid, cache_path,
                                              vertex_colors=final_mesh_colors,
                                              cam_settings=cam_settings)
    logger.info("QC figures written → %s, %s", qc_path, dist_path)

    # 17. Save step-by-step diagnostic figures when requested.
    if save_diagnostics:
        diag_paths = save_slim_diagnostic_figures(
            out_dir=out_dir,
            session_id=session_id,
            V_raw=V_raw,
            F_raw=F_raw,
            V=V_clean,
            F=F_clean,
            center_vid=center_vid_pre,
            boundary=bloop_pre,
            slim_diag=slim_diag,
            uv_final=uv,
            cam_settings=cam_settings,
            raw_mesh_colors=raw_mesh_colors,
            clean_mesh_colors=clean_mesh_colors,
        )
        logger.info("Saved %d diagnostic figures to %s", len(diag_paths), out_dir / "diagnostics")

    # 18. Launch interactive step-by-step viewer when requested.
    if interactive:
        _launch_slim_steps_viewer(
            session_id=session_id,
            V_raw=V_raw,
            F_raw=F_raw,
            clean_diag=clean_diag,
            V_clean=V_clean,
            F_clean=F_clean,
            centre_3d=centre_3d,
            bloop_pre=bloop_pre,
            slim_diag=slim_diag,
            V_final=V,
            F_final=F,
            uv_final=uv,
            raw_mesh_colors=raw_mesh_colors,
            clean_mesh_colors=clean_mesh_colors,
            mesh_method=mesh_method,
        )

    # 19. Return cache path.
    return cache_path


# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------

def load_slim_uv_cache(
    cache_path: Path,
    *,
    forearm_ply_path: Path | None = None,
    rf_maps_npz: Path | None = None,
) -> SlimUvCache:
    """Load cached UV + mesh data.

    Parameters
    ----------
    cache_path:
        Path to the ``.npz`` cache file.
    forearm_ply_path:
        When provided, verify that the PLY mtime and hash match the cached
        values.  Raises :class:`RuntimeError` if stale.
    rf_maps_npz:
        When provided, verify that the single-touch RF maps NPZ mtime matches
        the cached value.  Raises :class:`RuntimeError` if stale.

    Returns
    -------
    SlimUvCache

    Raises
    ------
    FileNotFoundError
        If the cache file does not exist.
    RuntimeError
        If the cache was written with the old ``spike_csv_mtime`` schema
        (pre-IFF-weighted centroid).  Delete the cache and re-run
        ``precompute_forearm_slim_uv`` to rebuild it.
    RuntimeError
        If mtime/hash staleness check fails (inputs changed since cache).
    """
    # 1. Guard: cache must exist.
    if not cache_path.exists():
        raise FileNotFoundError(
            f"SLIM UV cache not found: {cache_path}\n"
            "Run 'spatial_precompute_slim_uv' first."
        )

    # 2. Load arrays.
    data = np.load(cache_path, allow_pickle=False)

    # 3. Old-cache guard: reject caches written before the IFF-weighted centroid
    #    migration.  A cache with spike_csv_mtime but without rf_npz_mtime was
    #    produced by the old CSV-based code.
    if "spike_csv_mtime" in data and "rf_npz_mtime" not in data:
        raise RuntimeError(
            f"Old-format SLIM UV cache detected at {cache_path}: contains "
            "'spike_csv_mtime' but not 'rf_npz_mtime'. "
            "Delete the cache and re-run 'precompute_forearm_slim_uv' to "
            "rebuild it with the IFF-weighted centroid schema."
        )

    # 4. Build dataclass.
    # Backward-compat: caches written before config_hash field default to empty string.
    cache = SlimUvCache(
        V=data['V'],
        F=data['F'],
        uv=data['uv'],
        center_vid=int(data['center_vid']),
        boundary_vid=int(data['boundary_vid']),
        ply_mtime=float(data['ply_mtime']),
        ply_hash=str(data['ply_hash']),
        rf_npz_mtime=float(data['rf_npz_mtime']),
        centroid_3d=data['centroid_3d'],
        mesh_method=str(data.get('mesh_method', np.array("bpa"))),
        config_hash=str(data['config_hash']) if 'config_hash' in data.files else "",
    )

    # 5. Optional PLY staleness check.
    if forearm_ply_path is not None:
        current_mtime = forearm_ply_path.stat().st_mtime
        if current_mtime > cache.ply_mtime + 1e-3:
            raise RuntimeError(
                f"SLIM UV cache is stale: forearm PLY has been modified since the "
                f"cache was written.\n"
                f"  PLY mtime:   {current_mtime}\n"
                f"  Cache mtime: {cache.ply_mtime}\n"
                f"  Cache path:  {cache_path}\n"
                "Re-run 'precompute_forearm_slim_uv' to rebuild the cache."
            )
        current_hash = _ply_hash(forearm_ply_path)
        if current_hash != cache.ply_hash:
            raise RuntimeError(
                f"SLIM UV cache is stale: forearm PLY content has changed "
                f"(hash mismatch) since the cache was written.\n"
                f"  Current hash: {current_hash}\n"
                f"  Cached hash:  {cache.ply_hash}\n"
                f"  Cache path:   {cache_path}\n"
                "Re-run 'precompute_forearm_slim_uv' to rebuild the cache."
            )

    # 6. Optional RF maps NPZ staleness check.
    if rf_maps_npz is not None:
        current_mtime = rf_maps_npz.stat().st_mtime
        if current_mtime > cache.rf_npz_mtime + 1e-3:
            raise RuntimeError(
                f"SLIM UV cache is stale: single-touch RF maps NPZ has been "
                f"modified since the cache was written.\n"
                f"  NPZ mtime:   {current_mtime}\n"
                f"  Cache mtime: {cache.rf_npz_mtime}\n"
                f"  Cache path:  {cache_path}\n"
                "Re-run 'precompute_forearm_slim_uv' to rebuild the cache."
            )

    return cache


# ---------------------------------------------------------------------------
# UV → 3D world mapping
# ---------------------------------------------------------------------------

def uv_points_to_xyz(
    uv_points: np.ndarray,
    forearm_uv: np.ndarray,
    forearm_faces: np.ndarray,
    forearm_V: np.ndarray,
) -> np.ndarray:
    """Map UV points to 3D world (mm) via barycentric interpolation on the SLIM mesh.

    Uses matplotlib.tri.Triangulation + get_trifinder() to locate the containing
    triangle for each UV point, then interpolates forearm_V with barycentric weights.
    Points that fall epsilon-outside the mesh boundary (e.g. contour vertices from
    an interpolation grid that slightly overshoots the triangulation) are snapped to
    the nearest triangle boundary via clamped barycentric coords; a warning is logged.
    """
    import logging
    import matplotlib.tri as mtri

    uv_points = np.asarray(uv_points, dtype=np.float64)
    forearm_uv = np.asarray(forearm_uv, dtype=np.float64)
    forearm_V = np.asarray(forearm_V, dtype=np.float64)

    triang = mtri.Triangulation(forearm_uv[:, 0], forearm_uv[:, 1], forearm_faces)
    trifinder = triang.get_trifinder()

    tri_idx = trifinder(uv_points[:, 0], uv_points[:, 1])
    outside = tri_idx < 0
    if np.any(outside):
        n_out = int(outside.sum())
        logging.getLogger(__name__).warning(
            "uv_points_to_xyz: %d/%d UV point(s) lie outside the SLIM mesh "
            "and will be snapped to the nearest triangle boundary.",
            n_out, len(uv_points),
        )
        # For each outside point, assign the nearest triangle by centroid distance.
        tri_centroids = forearm_uv[forearm_faces].mean(axis=1)  # (n_F, 2)
        diffs = tri_centroids[np.newaxis, :, :] - uv_points[outside, np.newaxis, :]
        tri_idx[outside] = (diffs ** 2).sum(axis=-1).argmin(axis=-1)

    face_vids = forearm_faces[tri_idx]  # (N, 3)
    A = forearm_uv[face_vids[:, 0]]
    B = forearm_uv[face_vids[:, 1]]
    C = forearm_uv[face_vids[:, 2]]

    v0 = B - A
    v1 = C - A
    v2 = uv_points - A

    d00 = np.einsum('ij,ij->i', v0, v0)
    d01 = np.einsum('ij,ij->i', v0, v1)
    d11 = np.einsum('ij,ij->i', v1, v1)
    d20 = np.einsum('ij,ij->i', v2, v0)
    d21 = np.einsum('ij,ij->i', v2, v1)

    denom = d00 * d11 - d01 * d01
    if np.any(np.abs(denom) < 1e-30):
        raise ValueError(
            "uv_points_to_xyz: degenerate triangle(s) in SLIM mesh (near-zero "
            "UV area). The SLIM UV map may be invalid."
        )

    lam1 = (d11 * d20 - d01 * d21) / denom
    lam2 = (d00 * d21 - d01 * d20) / denom
    lam0 = 1.0 - lam1 - lam2

    # Snapped points land outside their assigned triangle; clamp to the nearest
    # edge/vertex by zeroing negative weights and renormalising.
    if np.any(outside):
        lams = np.stack([lam0, lam1, lam2], axis=1)
        lams[outside] = np.clip(lams[outside], 0.0, None)
        lams[outside] /= lams[outside].sum(axis=1, keepdims=True)
        lam0, lam1, lam2 = lams[:, 0], lams[:, 1], lams[:, 2]

    V0 = forearm_V[face_vids[:, 0]]
    V1 = forearm_V[face_vids[:, 1]]
    V2 = forearm_V[face_vids[:, 2]]

    xyz = (
        lam0[:, np.newaxis] * V0
        + lam1[:, np.newaxis] * V1
        + lam2[:, np.newaxis] * V2
    )
    return xyz.astype(np.float64)


# ---------------------------------------------------------------------------
# Barycentric UV lookup
# ---------------------------------------------------------------------------

def barycentric_uv_lookup(
    cache: 'SlimUvCache',
    query_points_3d: np.ndarray,
) -> np.ndarray:
    """For each query point, find the nearest face and barycentric-interpolate UV.

    Parameters
    ----------
    cache:
        Loaded SLIM UV cache from ``load_slim_uv_cache()``.
    query_points_3d:
        (N, 3) array of 3D query positions in mesh coordinates.

    Returns
    -------
    np.ndarray
        (N, 2) float64 UV coordinates.
    """
    V = cache.V
    F = cache.F
    uv = cache.uv
    P = np.asarray(query_points_3d, dtype=np.float64)

    # Face centroids — KDTree finds the nearest face for each query point.
    face_centroids = V[F].mean(axis=1)          # (M, 3)
    tree = KDTree(face_centroids)
    _, face_idx = tree.query(P)                  # (N,)

    # Face vertices
    A = V[F[face_idx, 0]]                        # (N, 3)
    B = V[F[face_idx, 1]]                        # (N, 3)
    C = V[F[face_idx, 2]]                        # (N, 3)

    # Face normals (unnormalized)
    n = np.cross(B - A, C - A)                   # (N, 3)
    nn = np.einsum('ij,ij->i', n, n)             # (N,)
    degenerate = nn < 1e-20
    nn_safe = np.where(degenerate, 1.0, nn)
    n_hat = n / np.sqrt(nn_safe)[:, np.newaxis]  # (N, 3)

    # Project query points onto the face plane.
    PA = P - A
    d_plane = np.einsum('ij,ij->i', PA, n_hat)
    P_proj = P - d_plane[:, np.newaxis] * n_hat  # (N, 3)

    # Barycentric coordinates (Cramer's rule on the face plane).
    v0 = B - A
    v1 = C - A
    v2 = P_proj - A

    d00 = np.einsum('ij,ij->i', v0, v0)
    d01 = np.einsum('ij,ij->i', v0, v1)
    d11 = np.einsum('ij,ij->i', v1, v1)
    d20 = np.einsum('ij,ij->i', v2, v0)
    d21 = np.einsum('ij,ij->i', v2, v1)

    denom = d00 * d11 - d01 * d01
    bad = degenerate | (np.abs(denom) < 1e-20)
    denom_safe = np.where(bad, 1.0, denom)

    lam1 = (d11 * d20 - d01 * d21) / denom_safe
    lam2 = (d00 * d21 - d01 * d20) / denom_safe
    lam0 = 1.0 - lam1 - lam2

    # Interpolate UV.
    uv0 = uv[F[face_idx, 0]]                     # (N, 2)
    uv1 = uv[F[face_idx, 1]]                     # (N, 2)
    uv2 = uv[F[face_idx, 2]]                     # (N, 2)

    result = (
        lam0[:, np.newaxis] * uv0
        + lam1[:, np.newaxis] * uv1
        + lam2[:, np.newaxis] * uv2
    )

    # For degenerate faces, fall back to the face centroid UV.
    face_centroid_uv = (uv0 + uv1 + uv2) / 3.0
    result = np.where(bad[:, np.newaxis], face_centroid_uv, result)

    return result.astype(np.float64)
