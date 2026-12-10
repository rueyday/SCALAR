"""Oxford Spires TLS reference lines without redundant lines (Ruey 2026-11-04: "can you make it ... so that it prevents
redundant lines", outdoor only).

    python research/studies/outdoor/ref_lines_v2.py edges [--sites all]       # heavy, once per site: edge points (tiled, ~6 GB)
    python research/studies/outdoor/ref_lines_v2.py lines --tag v2 [params]   # light, per walk: thinned + suppressed growing
    python research/studies/outdoor/ref_lines_v2.py eval --tags v1,v2         # GT oracle on the 97 pairs (data_prep/outdoor/merge_study)

Census of the v1 references (pipeline.ref_tls, 2026-11-04): ~30% of segments have a parallel overlapping twin 5-30 cm
away (crease/boundary detection marks a ~30 cm band around each edge -- normals over 5 voxels -- and the grower,
perp_tol 4 cm, cuts the band into 2-3 side-by-side segments); ~8% are collinear fragments (gaps < 1 m).  v2 keeps the
v1 edge detector (cloud_edges._tile_edges: planar crease + boundary, 3 cm voxels) and changes the line step:
  1. thin: each edge point moves to the mean of its edge neighbours within thin_r, perpendicular to the local edge
     direction only (`thin_iters` mean-shift steps), then re-voxelised -> the band collapses to its centreline;
  2. grow: seeds in order of local linearity (strongest first, not random); members within perp_tol; extension steps
     bridge gaps up to `gap`;
  3. suppress: an accepted segment consumes every remaining edge point within sup_r of it whose local direction is
     within 20 deg (so a crossing edge survives), so no parallel twin can seed later;
  4. join: collinear segments (< 3 deg, endpoints within join_perp of the other's line, gap < gap) are joined.
Edges are computed per SITE from the 2 cm cache (pipeline.tls_site) in 15 m tiles + 1 m halo, voxelised per tile, so
memory follows a tile, not the walk (the v1 walk-level build needed a 28 GB unit).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SP = f"{R}/test_data/spires"
SITES = ["keble-college", "observatory-quarter", "blenheim-palace", "christ-church", "bodleian-library"]
VOXEL, TILE, HALO = 0.03, 15.0, 1.0


# ── edges (heavy, per site) ──────────────────────────────────────────────────
def cmd_edges(a):
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), d) for d in ('data_prep/outdoor',)]   # repo layout 2026-11-06
    from cloud_edges import voxelize, _tile_edges
    os.makedirs(f"{SP}/ref_v2", exist_ok=True)
    for site in (SITES if a.sites == "all" else a.sites.split(",")):
        out = f"{SP}/ref_v2/{site}__edges.npz"
        if os.path.exists(out):
            continue
        t0 = time.time()
        P = np.load(f"{SP}/tls/{site}_2cm.npy", mmap_mode="r")
        kx = np.floor(P[:, 0] / TILE).astype(np.int32); ky = np.floor(P[:, 1] / TILE).astype(np.int32)
        x0, y0 = kx.min(), ky.min(); ny = int(ky.max() - y0 + 1)
        key = (kx - x0).astype(np.int64) * ny + (ky - y0); del kx, ky
        order = np.argsort(key, kind="stable"); ks = key[order]; del key
        uk = np.unique(ks)
        lo_i = np.searchsorted(ks, uk); hi_i = np.searchsorted(ks, uk, side="right")
        span = {int(k): (int(l), int(h)) for k, l, h in zip(uk, lo_i, hi_i)}
        Xs, Ts = [], []
        for k in uk:
            ix, iy = divmod(int(k), ny)
            idx = np.concatenate([order[slice(*span[(ix + dx) * ny + iy + dy])] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                                  if (ix + dx) * ny + iy + dy in span and 0 <= iy + dy < ny])
            Q = np.asarray(P[np.sort(idx)], np.float64)
            lo = np.array([(ix + x0) * TILE, (iy + y0) * TILE]); hi = lo + TILE
            Q = Q[np.all((Q[:, :2] >= lo - HALO) & (Q[:, :2] < hi + HALO), axis=1)]
            if len(Q) < 200:
                continue
            X, _ = voxelize(Q, [], VOXEL)
            inner = np.all((X[:, :2] >= lo) & (X[:, :2] < hi), axis=1)
            if inner.sum() < 50:
                continue
            r = _tile_edges(X, None, inner, VOXEL, 5 * VOXEL, 35.0, 0.02, None)
            Xi = X[inner]; m = r["crease"] | r["boundary"]
            Xs.append(Xi[m].astype(np.float32)); Ts.append((r["crease"][m] * 1 + r["boundary"][m] * 2).astype(np.uint8))
        X = np.concatenate(Xs); T = np.concatenate(Ts)
        np.savez_compressed(out, X=X, type=T, voxel=VOXEL, tile=TILE)
        print(f"{site}: {len(uk)} tiles, {len(X)} edge pts ({(T & 1).sum()} crease, {((T & 2) > 0).sum()} boundary), "
              f"{time.time() - t0:.0f}s", flush=True)


# ── lines (light, per walk) ──────────────────────────────────────────────────
def local_dirs(X, tree, r):
    """Principal direction and linearity (l1/l2) of the edge points within r of each point."""
    nb = tree.query_ball_point(X, r)
    D = np.zeros((len(X), 3)); lin = np.zeros(len(X))
    for i, l in enumerate(nb):
        if len(l) < 4:
            continue
        Q = X[l] - X[l].mean(0)
        w, v = np.linalg.eigh(Q.T @ Q)
        D[i] = v[:, 2]; lin[i] = w[2] / max(w[1], 1e-12)
    return D, lin, nb


def thin(X, r, iters, voxel):
    for _ in range(iters):
        tree = cKDTree(X)
        D, lin, nb = local_dirs(X, tree, r)
        Y = X.copy()
        for i, l in enumerate(nb):
            if len(l) < 4:
                continue
            dv = X[l].mean(0) - X[i]
            Y[i] = X[i] + dv - (dv @ D[i]) * D[i]          # move across the edge only
        X = np.unique(np.floor(Y / voxel).astype(np.int64), axis=0) * voxel + voxel / 2
    return X


def grow_suppress(X, p):
    tree = cKDTree(X)
    D, lin, _ = local_dirs(X, tree, p["seed_r"])
    used = np.zeros(len(X), bool)
    segs = []
    cos_sup = np.cos(np.radians(20))
    for seed in np.argsort(-lin, kind="stable"):
        if used[seed] or lin[seed] < p["linearity"]:
            continue
        idx = [i for i in tree.query_ball_point(X[seed], p["seed_r"]) if not used[i]]
        if len(idx) < p["min_pts"]:
            continue
        Q = X[idx]; c = Q.mean(0)
        w, v = np.linalg.eigh(np.cov((Q - c).T))
        if w[2] < p["linearity"] * max(w[1], 1e-9):
            continue
        d = v[:, 2]
        member = set(idx)
        t = (Q - c) @ d; lo, hi = t.min(), t.max()
        for _ in range(200):
            grew = False
            for end, sgn in ((hi, 1.0), (lo, -1.0)):
                for step in np.arange(p["step"], p["gap"] + p["step"] + 1e-9, p["step"]):    # bridge gaps
                    q = c + d * (end + sgn * step)
                    cand = [i for i in tree.query_ball_point(q, p["step"]) if not used[i] and i not in member
                            and np.linalg.norm(np.cross(X[i] - c, d)) < p["perp_tol"]]
                    if cand:
                        member.update(cand); grew = True
                        break
            if not grew:
                break
            M = X[list(member)]; c = M.mean(0)
            w, v = np.linalg.eigh(np.cov((M - c).T)); d = v[:, 2]
            t = (M - c) @ d; lo, hi = t.min(), t.max()
        if len(member) < p["min_pts"] or not (p["min_len"] < hi - lo < 40.0):
            continue
        a, b = c + d * lo, c + d * hi
        used[list(member)] = True
        # suppression: the band around the accepted segment, same direction only
        n = max(int((hi - lo) / max(p["sup_r"], 0.1)) + 1, 2)
        near = set()
        for q in np.linspace(a, b, n):
            near.update(tree.query_ball_point(q, p["sup_r"] * 1.5))
        near = np.array([i for i in near if not used[i]], int)
        if len(near):
            off = np.linalg.norm(np.cross(X[near] - c, d), axis=1)
            tt = (X[near] - c) @ d
            ok = (off < p["sup_r"]) & (tt > lo - p["sup_r"]) & (tt < hi + p["sup_r"]) & (np.abs(D[near] @ d) > cos_sup)
            used[near[ok]] = True
        segs.append(np.r_[a, b])
    return np.array(segs).reshape(-1, 6)


def join(S, p):
    """Greedy collinear join (< 3 deg, endpoints within join_perp of the other's line, gap < p['gap'])."""
    from merge_study import candidates, pair_geometry, cluster, represent
    if len(S) < 2:
        return S
    A, B = S[:, :3], S[:, 3:]
    ii, jj = candidates(A, B, p["join_perp"] + p["gap"], 3)
    ang, perp, gap = pair_geometry(A, B, ii, jj)
    ok = (ang < 3) & (perp < p["join_perp"]) & (gap < p["gap"])
    lab = cluster(len(S), ii, jj, ok, None, "seed")
    A2, B2 = represent(A, B, lab, "longest")
    return np.c_[A2, B2]


DEFAULTS = dict(thin_r=0.15, thin_iters=2, seed_r=0.12, min_pts=8, linearity=3.0, perp_tol=0.04, step=0.15, gap=0.3,
                sup_r=0.25, min_len=0.4, join_perp=0.0)   # join adds nothing after suppression (keble-03: 7012 -> 7001)


def walk_lines(seq, p):
    from pipeline import walk_area, site_of
    lo, hi = walk_area(seq)
    E = np.load(f"{SP}/ref_v2/{site_of(seq)}__edges.npz")
    X = E["X"].astype(np.float64)
    X = X[np.all((X > lo) & (X < hi), axis=1)]
    if p["thin_iters"]:
        X = thin(X, p["thin_r"], p["thin_iters"], VOXEL)
    S = grow_suppress(X, p)
    return join(S, p) if p["join_perp"] > 0 else S


def cmd_lines(a):
    from pipeline import full_seqs
    p = dict(DEFAULTS, **json.loads(a.params or "{}"))
    os.makedirs(f"{SP}/ref_v2/{a.tag}", exist_ok=True)
    json.dump(p, open(f"{SP}/ref_v2/{a.tag}/params.json", "w"), indent=1)
    for seq in full_seqs():
        out = f"{SP}/ref_v2/{a.tag}/{seq}__tls.npz"
        if os.path.exists(out):
            continue
        t0 = time.time()
        L = walk_lines(seq, p).astype(np.float32)
        np.savez_compressed(out, lines=L, params=json.dumps(p))
        ln = np.linalg.norm(L[:, 3:] - L[:, :3], axis=1)
        print(f"{a.tag} {seq}: {len(L)} lines, len med {np.median(ln):.2f} p90 {np.percentile(ln, 90):.2f}, "
              f"{time.time() - t0:.0f}s", flush=True)


# ── eval (GT oracle, same as merge_study) ────────────────────────────────────
def _eval_one(task):
    from merge_study import evaluate
    f, cell, tag = task
    pid = os.path.basename(f)[:-4]
    path = f"{R}/evaluation/ref_v2/{tag}/{cell}/{pid}.json"
    if os.path.exists(path):
        return
    g = np.load(f)
    seq = pid.split("__")[0]
    if tag == "v1":
        Ar, Br = g["r1"].astype(float), g["r2"].astype(float)
    else:
        L = np.load(f"{SP}/ref_v2/{tag}/{seq}__tls.npz")["lines"].astype(float)
        Ar, Br = L[:, :3], L[:, 3:]
    s, Rg, t, perp = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3), float(g["perp"])
    r = evaluate(pid, g["q1"].astype(float), g["q2"].astype(float), Ar, Br, s, Rg, t, perp)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path, "w"))


def cmd_eval(a):
    from concurrent.futures import ProcessPoolExecutor
    from merge_study import CELLS
    tags = a.tags.split(",")
    tasks = [(f, c, tag) for tag in tags for c, d in CELLS.items() for f in sorted(glob.glob(f"{d}/*.npz"))
             if bool(np.load(f)["usable"])]
    with ProcessPoolExecutor(a.procs) as ex:
        list(ex.map(_eval_one, tasks))
    for tag in tags:
        rows = {c: [json.load(open(p)) for p in sorted(glob.glob(f"{R}/evaluation/ref_v2/{tag}/{c}/*.json"))] for c in CELLS}
        line = f"{tag:12s}"
        tot = 0
        for c, rs in rows.items():
            st = sum(int(bool(r.get(k)) and r[k][0] < 5 and r[k][1] < 10) for r in rs for k in ("shipped", "outdoor-tuned"))
            r5 = sum(int(bool(r.get(k)) and r[k][0] < 5) for r in rs for k in ("shipped", "outdoor-tuned"))
            tot += st
            line += (f" | {c}: n_ref {np.median([r['n'][1] for r in rs]):5.0f} GT med {np.median([r['gt'] for r in rs]):3.0f} "
                     f"<3 {sum(r['gt'] < 3 for r in rs):2d} strict {st:3d} rot5 {r5:3d}")
        print(line + f" | strict total {tot}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["edges", "lines", "eval"])
    ap.add_argument("--sites", default="all")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--params", default="", help="JSON overrides of DEFAULTS")
    ap.add_argument("--tags", default="v1,v2")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    {"edges": cmd_edges, "lines": cmd_lines, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
