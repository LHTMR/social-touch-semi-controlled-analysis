"""Deterministic search for groups of 5 single touches of one neuron x contact type.

Ported unchanged in its numerics from the 2026-11-19 groups-of-5 run (sandbox core_repro.py). A group is exactly 5 single touches of one
neuron x contact type, disjoint from the other groups of that unit, whose spread on velocity, depth and log10 area stays within the configured limits.
Methods 2 to 6 build starting packings, method 8 (ruin and recreate local search) improves the best one for a fixed number of steps. The random
generator is seeded from the unit name and contact type only (sha256 of "neuron|contact type", first 8 bytes, big endian), no clock is read, so equal
inputs give equal groups on any machine and with any number of workers. Everything raises on bad input; nothing has a default.
"""
import hashlib
import random

import numpy as np
import scipy.sparse as sp

N = 5   # group size; GroupsSearchConfig.group_size must equal it (checked when the config is loaded)
EPS = 1e-9
def validate(groups, P, T):
    """Every group has 5 distinct touches, groups disjoint, range <= T on each feature."""
    seen = set()
    for grp in groups:
        grp = [int(v) for v in grp]
        if len(grp) != N or len(set(grp)) != N:
            raise AssertionError(f"group size {len(grp)}")
        if seen & set(grp):
            raise AssertionError("groups overlap")
        seen |= set(grp)
        rng = P[grp].max(0) - P[grp].min(0)
        if (rng > np.asarray(T) + 1e-7).any():
            raise AssertionError(f"range {rng} exceeds {T}")
    return len(seen)


# ----------------------------------------------------------------------------- graph
def adjacency(P, T):
    n = len(P)
    A = np.ones((n, n), bool)
    for k in range(3):
        A &= np.abs(P[:, k][:, None] - P[:, k][None, :]) <= T[k] + EPS
    np.fill_diagonal(A, False)
    return A


def bitmasks(A):
    pk = np.packbits(A, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in pk]


def bits(m):
    out = []
    while m:
        low = m & -m
        out.append(low.bit_length() - 1)
        m ^= low
    return out


def popcount(m):
    return bin(m).count("1")


# ----------------------------------------------------------------------------- bounds
def bound_floor(n):
    return n // N


def bound_deg4(A):
    """Touches in the 4-core (iterated: >= 4 compatible neighbours among the survivors), / 5."""
    alive = np.ones(len(A), bool)
    while True:
        deg = A[:, alive].sum(1)
        new = alive & (deg >= N - 1)
        if new.sum() == alive.sum():
            return int(alive.sum()) // N
        alive = new



def _cells(P, T, org):
    ij = np.floor((P - org) / np.asarray(T) + 1e-12).astype(np.int64)
    ij -= ij.min(0)
    dims = ij.max(0) + 1
    return (ij[:, 0] * dims[1] + ij[:, 1]) * dims[2] + ij[:, 2]


def count_grid(P, T, lo, shift):
    key = _cells(P, T, lo - shift * np.asarray(T))
    return int((np.unique(key, return_counts=True)[1] // N).sum())


def grid_groups(P, T, lo, shift):
    """Cells of size T, origin lo - shift*T. floor(count/5) groups per cell, members closest to the centroid."""
    T = np.asarray(T)
    key = _cells(P, T, lo - shift * T)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    groups = []
    for s, e in zip(starts, ends):
        m = (e - s) // N
        if m == 0:
            continue
        mem = order[s:e]
        dist = np.abs((P[mem] - P[mem].mean(0)) / T).max(1)
        mem = mem[np.argsort(dist, kind="stable")]
        for q in range(m):
            groups.append(mem[q * N:(q + 1) * N].tolist())
    return groups


def m3_optimised_grid(P, T, steps=8):
    best, arg = -1, None
    lo = P.min(0)
    for a in range(steps):
        for b in range(steps):
            for c in range(steps):
                sh = np.array([a, b, c]) / steps
                k = count_grid(P, T, lo, sh)
                if k > best:
                    best, arg = k, sh
    g = grid_groups(P, T, lo, arg)
    assert len(g) == best
    return g



class TooLarge(Exception):
    pass


def enum_sets(P, T, max_nnz=25_000_000):
    """Contents (>=5 touches) of axis-aligned T-boxes, maximal at each sweep stage; deduplicated."""
    n = len(P)
    ov = np.argsort(P[:, 0], kind="stable")
    vs = P[ov, 0]
    hv = np.searchsorted(vs, vs + T[0] + EPS, "right")
    seen, sets, nnz = set(), [], 0
    for i in range(n):
        if (i > 0 and hv[i] == hv[i - 1]) or hv[i] - i < N:
            continue
        arr = ov[i:hv[i]]
        a1 = arr[np.argsort(P[arr, 1], kind="stable")]
        ds = P[a1, 1]
        hd = np.searchsorted(ds, ds + T[1] + EPS, "right")
        chg = np.r_[True, hd[1:] != hd[:-1]]
        for j in np.flatnonzero(chg & (hd - np.arange(len(a1)) >= N)):
            sub = a1[j:hd[j]]
            a2 = sub[np.argsort(P[sub, 2], kind="stable")]
            as_ = P[a2, 2]
            ha = np.searchsorted(as_, as_ + T[2] + EPS, "right")
            chg2 = np.r_[True, ha[1:] != ha[:-1]]
            for k in np.flatnonzero(chg2 & (ha - np.arange(len(a2)) >= N)):
                s = np.sort(a2[k:ha[k]])
                kb = s.tobytes()
                if kb in seen:
                    continue
                seen.add(kb)
                sets.append(s.astype(np.int32))
                nnz += len(s)
                if nnz > max_nnz:
                    raise TooLarge(f"candidate boxes exceed {max_nnz} memberships")
    return sets


def remove_dominated(sets, n):
    """Drop sets contained in a larger (or equal-and-earlier) kept set."""
    order = sorted(range(len(sets)), key=lambda i: -len(sets[i]))
    kept = []
    by_touch = [[] for _ in range(n)]
    for i in order:
        s = sets[i]
        cand = None
        for t in s:
            lst = by_touch[t]
            if not lst:
                cand = set()
                break
            cand = set(lst) if cand is None else cand & set(lst)
            if not cand:
                break
        if cand:
            continue
        kid = len(kept)
        kept.append(s)
        for t in s:
            by_touch[t].append(kid)
    return kept


def covered_touches(sets, n):
    c = np.zeros(n, bool)
    for s in sets:
        c[s] = True
    return int(c.sum())


# ----------------------------------------------------------------------------- method 4
def m4_densest_box(P, T, sets):
    n = len(P)
    indptr = np.r_[0, np.cumsum([len(s) for s in sets])]
    M = sp.csr_matrix((np.ones(indptr[-1], np.int32), np.concatenate(sets), indptr), shape=(len(sets), n))
    Mt = M.T.tocsr()
    counts = np.asarray(M.sum(1)).ravel().astype(np.int64)
    rem = np.ones(n, bool)
    groups = []
    Tn = np.asarray(T)
    while True:
        b = int(np.argmax(counts))
        if counts[b] < N:
            break
        mem = sets[b][rem[sets[b]]]
        dist = np.abs((P[mem] - P[mem].mean(0)) / Tn).max(1)
        sel = mem[np.argsort(dist, kind="stable")[:N]]
        groups.append(sel.tolist())
        rem[sel] = False
        for t in sel:
            counts[Mt.indices[Mt.indptr[t]:Mt.indptr[t + 1]]] -= 1
    return groups


# ----------------------------------------------------------------------------- method 5
def find_clique(adj, cand, need, deg, chosen):
    """Exact DFS: extend `chosen` by `need` mutually compatible vertices from bitmask cand (low degree first)."""
    if need == 0:
        return chosen
    if popcount(cand) < need:
        return None
    for v in sorted(bits(cand), key=lambda u: deg[u]):
        cand &= ~(1 << v)
        r = find_clique(adj, cand & adj[v], need - 1, deg, chosen + [v])
        if r is not None:
            return r
        if popcount(cand) < need:
            return None
    return None


def m5_min_degree(A, adj):
    n = len(A)
    rem_mask = (1 << n) - 1
    Ai = A.astype(np.int32)
    deg = Ai.sum(1)
    skip = np.zeros(n, bool)      # proven unable to complete a group (monotone: removals only hurt)
    removed = np.zeros(n, bool)
    groups = []
    while True:
        cand_t = np.flatnonzero(~skip & ~removed & (deg >= N - 1))
        if cand_t.size == 0:
            break
        t = int(cand_t[np.argmin(deg[cand_t])])
        r = find_clique(adj, adj[t] & rem_mask, N - 1, deg.tolist(), [t])
        if r is None:
            skip[t] = True
            continue
        groups.append(r)
        for v in r:
            rem_mask &= ~(1 << v)
            removed[v] = True
        deg = deg - Ai[r].sum(0)
    return groups


# ----------------------------------------------------------------------------- method 6
def m6_sweep(P, T, key):
    n = len(P)
    order = np.argsort(P[:, key], kind="stable")
    used = np.zeros(n, bool)
    Tn = np.asarray(T) + EPS
    groups = []
    for si in range(n):
        s = order[si]
        if used[s]:
            continue
        lo = P[s].copy()
        hi = P[s].copy()
        grp = [int(s)]
        for qi in range(si + 1, n):
            q = order[qi]
            if used[q]:
                continue
            if P[q, key] - P[s, key] > Tn[key]:
                break
            nlo, nhi = np.minimum(lo, P[q]), np.maximum(hi, P[q])
            if ((nhi - nlo) <= Tn).all():
                lo, hi = nlo, nhi
                grp.append(int(q))
                if len(grp) == N:
                    break
        if len(grp) == N:
            used[grp] = True
            groups.append(grp)
    return groups

def _greedy_pool(adj, pool_mask, rng, tries):
    best = []
    for _ in range(tries):
        rem = pool_mask
        groups = []
        deg = {v: popcount(adj[v] & rem) for v in bits(rem)}
        dead = set()
        while True:
            cs = [v for v in bits(rem) if v not in dead and deg[v] >= N - 1]
            if not cs:
                break
            mn = min(deg[v] for v in cs)
            slack = rng.choice([0, 0, 1, 2])
            t = rng.choice([v for v in cs if deg[v] <= mn + slack])
            noisy = {v: deg[v] + rng.random() * 2 for v in bits(rem)}
            r = find_clique(adj, adj[t] & rem, N - 1, noisy, [t])
            if r is None:
                dead.add(t)
                continue
            groups.append(r)
            for v in r:
                rem &= ~(1 << v)
            deg = {v: popcount(adj[v] & rem) for v in bits(rem)}
        if len(groups) > len(best):
            best = groups
    return best



# ----------------------------------------------------------------------------- method 8: local search, fixed budget, seeded
def unit_seed(neuron, contact):
    """Seed from the unit name and contact type only (first 8 bytes of sha256 of 'ST13-01|tap')."""
    return int.from_bytes(hashlib.sha256(f"{neuron}|{contact}".encode()).digest()[:8], "big")


def local_search(A, adj, groups, bound, iterations, seed):
    """Ruin and recreate: free groups near a random touch, re-pack the freed + idle touches; keep if not worse.
    Runs exactly min(iterations, until the bound is reached) iterations of a generator seeded with `seed`; no clock is read.
    Returns (groups, trajectory) where trajectory = [(iteration, group count)] at the start and at every strict improvement,
    so the result of any smaller budget is read off the trajectory (the run is a prefix of the longer run)."""
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    rng = random.Random(seed)
    n = len(A)
    groups = [list(g) for g in groups]
    traj = [(0, len(groups))]
    coverable = [v for v in range(n) if A[v].sum() >= N - 1]
    if not coverable:
        return groups, traj
    it = 0
    while len(groups) < bound and it < iterations:
        it += 1
        gid = {v: k for k, g in enumerate(groups) for v in g}
        s = rng.choice(coverable)
        nbr = bits(adj[s] | (1 << s))
        near = sorted({gid[v] for v in nbr if v in gid})
        freed = rng.sample(near, min(len(near), rng.choice([1, 2, 3, 4])))
        pool = 0
        for v in nbr:
            if v not in gid:
                pool |= 1 << v
        for f in freed:
            for v in groups[f]:
                pool |= 1 << v
                for u in bits(adj[v]):
                    if u not in gid:
                        pool |= 1 << u
        new = _greedy_pool(adj, pool, rng, tries=5)
        if len(new) >= len(freed) and (freed or new):
            fs = set(freed)
            before = len(groups)
            groups = [g for i, g in enumerate(groups) if i not in fs] + new
            if len(groups) > before:
                traj.append((it, len(groups)))
    return groups, traj


def search_unit(P, T, neuron, contact, iterations):
    """Methods 2-6 on one unit alone, then method 8 from the best of them. Returns (groups, info)."""
    T = np.asarray(T, float)
    n = len(P)
    A = adjacency(P, T)
    adj = bitmasks(A)
    b_floor, b_deg4 = bound_floor(n), bound_deg4(A)
    sets, enum_note = None, ""
    try:
        sets = remove_dominated(enum_sets(P, T), n)
    except TooLarge as e:
        enum_note = str(e)
    b_cover = covered_touches(sets, n) // N if sets is not None else None
    groups = {"2": grid_groups(P, T, P.min(0), np.zeros(3)),      # unit's own minimum as origin
              "3": m3_optimised_grid(P, T)}
    if sets is not None:
        groups["4"] = m4_densest_box(P, T, sets)
    groups["5"] = m5_min_degree(A, adj)
    for k, nm in enumerate(("velocity", "depth", "area")):
        groups["6" + nm] = m6_sweep(P, T, k)
    for v in groups.values():
        validate(v, P, T)
    bound = min(b for b in (b_floor, b_deg4, b_cover) if b is not None)
    start = max(groups, key=lambda m: len(groups[m]))
    seed = unit_seed(neuron, contact)
    gl, traj = local_search(A, adj, groups[start], bound, iterations, seed)
    used = validate(gl, P, T)
    if len(gl) > bound:
        raise AssertionError("local search exceeds the upper bound")
    info = dict(n=n, bound=bound, b_floor=b_floor, b_deg4=b_deg4, b_cover=b_cover, enum_note=enum_note, seed=seed,
                counts={k: len(v) for k, v in groups.items()}, start=start, start_count=len(groups[start]),
                groups8=len(gl), touches_used=used, iterations=iterations, trajectory=traj)
    return [list(map(int, g)) for g in gl], info
