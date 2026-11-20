"""Single-touch inputs of the groups-of-5 chain, read from the repo's own DAG outputs (plan phase 6a).

Replaces the frozen sandbox caches of the 2026-11-19 run (rfb results _touch / _sessions and the single-touch map caches). Per neuron:

    4_analysed/2_spatial/10_map_single_touch/<session>/single_touch_rf_mean_depthw.npz    R  (depth-weighted rate; its entries also define M)
    4_analysed/2_spatial/10_map_single_touch/<session>/single_touch_rf_mean_basic.npz     R_basic (plain rate; the single-touch maps of the outcomes)
    4_analysed/2_spatial/10_map_single_touch/<session>/single_touch_rf_max_basic.npz      largest raw IFF per single touch and vertex (load_raw_max, plan phase 6b)
    4_analysed/0_foundation/20_compute_series/<session>_series_augmented_population_cache.npz   contact points (C), single-touch gesture labels, raw mesh
    4_analysed/2_spatial/50_extract_boundaries/iff_mean/<session>/radial/<session>_population_response_fields.npz   SLIM mesh, aligned UV, 150 x 150 grids

All matrices are (single touches x SLIM vertices); each raw-mesh vertex is mapped to its nearest SLIM vertex exactly as the repo's boundary stage does
(rf_boundary_vertex_context.build_touch_response_matrices). Parity with the 2026-11-19 sandbox caches is exact for R, M, C and the geometry
(tests/test_single_touch_inputs.py, plan 'Phase 6a results'). Nothing is guessed: a missing file, a key mismatch or a distance above the limit raises.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.spatial import KDTree

from analysis.pipeline.shared_constants import single_touch_rf_store_filename
from analysis.receptive_field_mapping.data.rf_grid_interpolation import interpolate_on_mesh
from analysis.receptive_field_mapping.data.rf_population_heatmap import clean_heatmap_islands
from analysis.receptive_field_mapping.data.single_touch_rf_store import load_touch_rfs, read_store_metadata
from analysis.receptive_field_mapping.rendering.rf_population_map_renderer import compute_uv_to_mm_scale

CONTACTS = ("tap", "stroke")
MIN_VERTICES_FOR_A_MAP = 4


@dataclass(frozen=True)
class SingleTouchInputs:
    """Where the single-touch inputs live. data_root is resolved when the config is loaded (an absolute folder)."""
    data_root: Path
    store_dir: str                  # <data_root>/<store_dir>/<session>/single_touch_rf_<stat>_<weighting>.npz
    population_cache_dir: str       # <data_root>/<population_cache_dir>/<session><population_cache_suffix>
    population_cache_suffix: str
    geometry_dir: str               # <data_root>/<geometry_dir>/<session>/<geometry_method>/<session>_population_response_fields.npz
    geometry_method: str
    max_slim_to_raw_distance_mm: float

    def session_of(self, neuron: str) -> str:
        found = sorted(p.name for p in (self.data_root / self.store_dir).glob(f"*_{neuron}") if p.is_dir())
        if len(found) != 1:
            raise FileNotFoundError(f"{self.data_root / self.store_dir}: {len(found)} session folders for {neuron}, expected 1")
        return found[0]

    def store_folder(self, session: str) -> Path:
        return self.data_root / self.store_dir / session

    def population_cache(self, session: str) -> Path:
        return self.data_root / self.population_cache_dir / f"{session}{self.population_cache_suffix}"

    def geometry_file(self, session: str) -> Path:
        return self.data_root / self.geometry_dir / session / self.geometry_method / f"{session}_population_response_fields.npz"

    def files_of(self, neuron: str) -> dict[str, Path]:
        """Every file read for one neuron (for the inputs manifest)."""
        s = self.session_of(neuron)
        d = self.store_folder(s)
        return {"store_mean_depthw": d / single_touch_rf_store_filename("mean", "depthw"), "store_mean_basic": d / single_touch_rf_store_filename("mean", "basic"),
                "store_max_basic": d / single_touch_rf_store_filename("max", "basic"),
                "population_cache": self.population_cache(s), "geometry": self.geometry_file(s)}


def _need(p: Path) -> Path:
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def _store_matrix(folder: Path, weighting: str, uids: list, nn: np.ndarray, n_raw: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix, list, list]:
    """(values, support, per-touch sorted raw vertex sets, the values in that vertex order) of one single-touch store on the SLIM vertices; rows follow uids."""
    meta = read_store_metadata(folder, "mean", weighting)
    if meta["mesh"]["n_vertices"] != n_raw:
        raise ValueError(f"{folder} mean_{weighting}: store mesh has {meta['mesh']['n_vertices']} vertices, population cache {n_raw}")
    st = load_touch_rfs(folder, "mean", weighting, uids)
    rows, cols, vals, sets, sorted_vals = [], [], [], [], []
    for t, u in enumerate(uids):
        tr = st[u]
        rows.append(np.full(len(tr.vertex_index), t))
        cols.append(tr.vertex_index.astype(np.int64))
        vals.append(tr.value)
        o = np.argsort(tr.vertex_index, kind="stable")
        sets.append(tr.vertex_index[o])
        sorted_vals.append(tr.value[o])
    rows, cols, vals = (np.concatenate(x) for x in (rows, cols, vals))
    shape = (len(uids), n_raw)
    R = sparse.csr_matrix((vals, (rows, cols)), shape=shape)
    M = sparse.csr_matrix((np.ones_like(vals), (rows, cols)), shape=shape)
    if M.nnz and M.max() > 1:
        raise ValueError(f"{folder} mean_{weighting}: duplicate (single touch, vertex) entries")
    return R.tocsc()[:, nn].tocsr(), M.tocsc()[:, nn].tocsr(), sets, sorted_vals


def _raw_max(folder: Path, uids: list, nn: np.ndarray, n_raw: int, mean_sets: list, mean_values: list, neuron: str) -> np.ndarray:
    """Largest raw IFF (Hz) of each single touch: the maximum of the max_basic store (unweighted largest frame IFF per vertex over the frames in which the vertex
    was pressed in) over the vertices that reach the SLIM map (a raw vertex that is the nearest raw vertex of some SLIM vertex), as the sandbox
    touch_raw_max did. NaN for a single touch with no such vertex. Checks: same vertices as mean_basic, finite values, max >= mean at every vertex."""
    st = load_touch_rfs(folder, "max", "basic", uids)
    on_map = np.zeros(n_raw, bool)
    on_map[nn] = True
    out = np.full(len(uids), np.nan)
    for t, u in enumerate(uids):
        tr = st[u]
        if not np.isfinite(tr.value).all():
            raise ValueError(f"{neuron}: single touch {t} has a non-finite largest raw IFF")
        order = np.argsort(tr.vertex_index, kind="stable")
        if not np.array_equal(tr.vertex_index[order], mean_sets[t]):
            raise ValueError(f"{neuron}: single touch {t}: max_basic and mean_basic hold different vertices")
        if (tr.value[order] < mean_values[t] - 1e-9).any():
            raise ValueError(f"{neuron}: single touch {t}: largest raw IFF below the mean at some vertex")
        sel = on_map[tr.vertex_index.astype(np.int64)]
        if sel.any():
            out[t] = float(tr.value[sel].max())
    return out


def load_touch_data(inp: SingleTouchInputs, neuron: str) -> dict[str, Any]:
    """Per-single-touch sparse matrices of one neuron on the SLIM vertices: R (depth-weighted rate), M (vertex has an estimate), C (vertex contacted),
    R_basic (plain rate). Rows follow the population cache (the single-touch indices of the groups table)."""
    session = inp.session_of(neuron)
    pop = np.load(_need(inp.population_cache(session)), allow_pickle=True)
    keys = pop["touch_triple_keys"].astype(np.int64)
    gtypes = pop["gesture_type_labels"][pop["gesture_type_codes"]].astype(str)
    raw_V = pop["forearm_vertices"]
    T, n_raw = len(keys), len(raw_V)
    geo = np.load(_need(inp.geometry_file(session)), allow_pickle=True)
    dist, nn = KDTree(raw_V).query(geo["forearm_V"])
    if dist.max() > inp.max_slim_to_raw_distance_mm:
        raise ValueError(f"{neuron}: SLIM to raw nearest-neighbour distance {dist.max():.2f} mm exceeds {inp.max_slim_to_raw_distance_mm} mm")
    ct, cv = pop["cp_touch_idx"].astype(np.int64), pop["cp_vertex_idx"].astype(np.int64)
    pair = np.unique(ct * n_raw + cv)
    C = sparse.csr_matrix((np.ones(pair.size), (pair // n_raw, pair % n_raw)), shape=(T, n_raw)).tocsc()[:, nn].tocsr()
    folder = inp.store_folder(session)
    uids = [tuple(int(c) for c in k) for k in keys]
    with np.load(_need(folder / single_touch_rf_store_filename("mean", "depthw")), allow_pickle=False) as z:
        store_keys, store_gestures = z["touch_keys"].astype(np.int64), z["touch_gesture_type"].astype(str)
    if set(map(tuple, store_keys.tolist())) != set(uids):
        raise ValueError(f"{neuron}: single touches of the store differ from the population cache ({len(store_keys)} vs {T})")
    row_of = {tuple(k): i for i, k in enumerate(store_keys.tolist())}
    if not np.array_equal(store_gestures[[row_of[u] for u in uids]], gtypes):
        raise ValueError(f"{neuron}: gesture labels of the store differ from the population cache")
    R, M, sets_dw, _ = _store_matrix(folder, "depthw", uids, nn, n_raw)
    R_basic, _, sets_b, vals_b = _store_matrix(folder, "basic", uids, nn, n_raw)
    if any(not np.array_equal(a, b) for a, b in zip(sets_dw, sets_b)):
        raise ValueError(f"{neuron}: mean_basic and mean_depthw hold different vertex sets for some single touch")
    return dict(session_id=neuron, full_id=session, gtypes=gtypes, R=R, M=M, C=C, R_basic=R_basic, n_touches=T, touch_keys=keys)


def load_raw_max(inp: SingleTouchInputs, neuron: str) -> np.ndarray:
    """Largest raw IFF (Hz) of every single touch of a neuron, in the row order of load_touch_data (population cache order); NaN when no vertex reaches the map."""
    session = inp.session_of(neuron)
    pop = np.load(_need(inp.population_cache(session)), allow_pickle=True)
    keys, raw_V = pop["touch_triple_keys"].astype(np.int64), pop["forearm_vertices"]
    geo = np.load(_need(inp.geometry_file(session)), allow_pickle=True)
    dist, nn = KDTree(raw_V).query(geo["forearm_V"])
    if dist.max() > inp.max_slim_to_raw_distance_mm:
        raise ValueError(f"{neuron}: SLIM to raw nearest-neighbour distance {dist.max():.2f} mm exceeds {inp.max_slim_to_raw_distance_mm} mm")
    folder = inp.store_folder(session)
    uids = [tuple(int(c) for c in k) for k in keys]
    _, _, sets_b, vals_b = _store_matrix(folder, "basic", uids, nn, len(raw_V))
    return _raw_max(folder, uids, nn, len(raw_V), sets_b, vals_b, neuron)


def load_session(inp: SingleTouchInputs, neuron: str, contact: str) -> dict[str, Any]:
    """Geometry of one neuron x contact type: SLIM mesh, aligned UV, 150 x 150 UV grid, cell size in mm."""
    if contact not in CONTACTS:
        raise ValueError(f"unknown contact type {contact!r}")
    session = inp.session_of(neuron)
    p = _need(inp.geometry_file(session))
    z = np.load(p, allow_pickle=True)
    need = {"forearm_uv", "forearm_faces", "forearm_V", f"grid_u_{contact}", f"grid_v_{contact}"}
    if not need <= set(z.files):
        raise ValueError(f"{p}: missing arrays {sorted(need - set(z.files))}")
    uv, faces, V = z["forearm_uv"], z["forearm_faces"], z["forearm_V"]
    gu, gv = z[f"grid_u_{contact}"], z[f"grid_v_{contact}"]
    if gu.shape != (150, 150) or gv.shape != (150, 150):
        raise ValueError(f"{p}: grid is {gu.shape}, expected (150, 150)")
    du, dv = float(gu[1, 0] - gu[0, 0]), float(gv[0, 1] - gv[0, 0])
    if not (np.allclose(np.diff(gu[:, 0]), du) and np.allclose(np.diff(gv[0, :]), dv) and np.allclose(gu, gu[:, :1]) and np.allclose(gv, gv[:1, :])):
        raise ValueError(f"{p}: grid is not a regular mgrid (axis 0 = U, axis 1 = V)")
    scale = compute_uv_to_mm_scale(uv, V, faces)
    return dict(session_id=neuron, gesture=contact, grid_u=gu, grid_v=gv, uv_to_mm=float(scale), cell_mm=(du * scale, dv * scale), vertex=dict(uv=uv, faces=faces, V=V))


def single_touch_basic_map(session: dict[str, Any], touch_data: dict[str, Any], t: int) -> np.ndarray:
    """Plain-rate (basic) map of one single touch on the 150 x 150 grid: interpolation as the group maps, then the largest island.
    Raises when the single touch has fewer than 4 vertices with an estimate."""
    t = int(t)
    if not 0 <= t < touch_data["n_touches"]:
        raise ValueError(f"single touch {t} outside 0..{touch_data['n_touches'] - 1}")
    row = touch_data["R_basic"].getrow(t)
    if len(row.indices) < MIN_VERTICES_FOR_A_MAP:
        raise ValueError(f"{touch_data['session_id']}: single touch {t} has {len(row.indices)} vertices with an estimate, a map needs {MIN_VERTICES_FOR_A_MAP}")
    pre = np.full(touch_data["R_basic"].shape[1], np.nan)
    pre[row.indices] = row.data
    vx = session["vertex"]
    z = interpolate_on_mesh(vx["uv"], vx["faces"], vx["V"], pre, session["grid_u"], session["grid_v"], median_filter_size=None)
    return clean_heatmap_islands(z)
