"""Which line merge suits the outdoor (Oxford Spires) maps?  A GT-correspondence oracle, no matcher
(Ruey 2026-11-04: "apply the old merge idea to outdoor ... test with gt correspondence how to merge the outdoor map
is the best (mean or median of a cluster, how to define a cluster)").

    OMP_NUM_THREADS=1 python data_prep/outdoor/merge_study.py run --stage 1 [--procs 4]
    python data_prep/outdoor/merge_study.py report --stage 1

A merge = a CLUSTER rule + a REPRESENTATIVE.  Thresholds are fractions of the map extent (line_prep.extent, p90 foot
radius), so the same rule applies to a metric TLS map and to a scale-free mono map.
  cluster: two raw segments are the same edge when their directions differ by < ang, both endpoints of the shorter lie
           within tol of the longer's infinite line, and the gap between their intervals along the line is < gap
           (overlap counts as gap 0).  Linkage 'seed' = the greedy seed rule of line_prep.merge_lines (members must be
           near-identical to the seed: no chaining); 'cc' = connected components (chains).
  representative: 'mean' (line_prep.merge_lines: sign-aligned mean direction through the mean closest point),
           'median' (component-wise medians of both), 'fit' (length-weighted principal axis of all member endpoints),
           'longest' (the longest member's line).  The merged SEGMENT spans the members' endpoint projections.
Per pair and variant: merge the reference (and with --qmerge the query, same rule), uniform 4000 cap seeded as
eval_matchers_real.cap_lines, GT recomputed on the capped segments with the benchmark rule (space_common.gt_corr, the
pair's perp: a sloppy merged line loses its GT), then the oracle_cap solve (15% inliers, all scored 1, 11 seeds,
median-rotation seed, shipped + outdoor-tuned configs).  One JSON per pair and stage under evaluation/merge_study/.
Candidates: points every s along each segment in a kd-tree, so the cost follows local density, not the number of
near-parallel pairs (line_prep.merge_lines does not finish a 41k-segment TLS map).
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
import zlib

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import gt_corr  # noqa: E402
from line_prep import segments_to_plucker, extent  # noqa: E402
from registration import solve_sim3  # noqa: E402

OUT = f"{R}/evaluation/merge_study"
CELLS = {c: f"{R}/test_data/spires/pairs_best_cap4000_all/spires_{c}" for c in ("submap", "full")}
CAP, INLIER, SEEDS = 4000, 0.15, 11
# 2026-12-16 cleanup: skew_min was removed from the solver (rank check since 2026-12-11); "shipped" = today's registration
# default, "outdoor-tuned" keeps its threshold / budget with the sample gate off (rank_min 0).  Results cached before this
# date were made with the old solver and settings: clear the cache before comparing.
CFGS = {"shipped": dict(proj_thresh=1.97, nsamp=3000),
        "outdoor-tuned": dict(proj_thresh=1.995, rank_min=0.0, nsamp=10000)}


def variants(stage):
    """name -> dict(ang, tol, gap, link, rep, qmerge); 'raw' = no merge.  tol/gap are fractions of the extent."""
    V = {"raw": None}
    if stage == 1:
        for ang, tol, gap, link in itertools.product((3, 5, 10), (0.001, 0.0025, 0.005, 0.01), (0.005, 0.02, 0.05),
                                                     ("seed", "cc")):
            V[f"a{ang}_t{tol * 100:g}_g{gap * 100:g}_{link}_mean"] = dict(ang=ang, tol=tol, gap=gap, link=link,
                                                                         rep="mean", qmerge=False)
    elif stage == 3:
        # reference fixed at the stage-2 winner; the QUERY gets its own rule (Ruey 2026-11-04: "the merge rules don't
        # have to be the same").  'oc' = merge the query only when it exceeds the cap.
        ref = dict(ang=10, tol=0.01, gap=0.02, link="seed", rep="median")
        V["ref_only"] = dict(ref, qmerge=False)
        for ang, tol, gap, link in itertools.product((3, 5, 10), (0.001, 0.0025, 0.005), (0.005, 0.02), ("seed", "cc")):
            q = dict(ang=ang, tol=tol, gap=gap, link=link, rep="median")
            V[f"q_a{ang}_t{tol * 100:g}_g{gap * 100:g}_{link}"] = dict(ref, qmerge=True, q=q)
            if (ang, link) in ((5, "seed"), (10, "seed")):
                V[f"q_a{ang}_t{tol * 100:g}_g{gap * 100:g}_{link}_oc"] = dict(ref, qmerge=True, q=q, oc=True)
    else:
        for name in STAGE2_CLUSTERS:
            ang, tol, gap, link = name
            for rep in ("mean", "median", "fit", "longest"):
                for qm in (False, True):
                    V[f"a{ang}_t{tol * 100:g}_g{gap * 100:g}_{link}_{rep}{'_qm' if qm else ''}"] = dict(
                        ang=ang, tol=tol, gap=gap, link=link, rep=rep, qmerge=qm)
    return V


STAGE2_CLUSTERS = []      # filled from the stage-1 report (ang, tol, gap, link)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def candidates(A, B, rad, ang_max):
    """Segment pairs (i<j) with sampled points within rad and direction angle < ang_max."""
    d = B - A; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-12)[:, None]
    s = rad / 2
    k = np.maximum(np.ceil(L / s).astype(int), 1) + 1
    owner = np.repeat(np.arange(len(A)), k)
    t = np.concatenate([np.linspace(0, 1, n) for n in k])
    pts = A[owner] + t[:, None] * d[owner]
    tree = cKDTree(pts)
    cosmax = np.cos(np.radians(ang_max))
    out = []
    for i0 in range(0, len(pts), 20000):
        nb = tree.query_ball_point(pts[i0:i0 + 20000], rad)
        ii = np.repeat(owner[i0:i0 + 20000], [len(x) for x in nb])
        jj = owner[np.concatenate([np.asarray(x, int) for x in nb])]
        m = ii < jj
        ii, jj = ii[m], jj[m]
        m = np.abs((u[ii] * u[jj]).sum(1)) > cosmax
        out.append(np.unique(ii[m].astype(np.int64) * len(A) + jj[m]))
    c = np.unique(np.concatenate(out))
    return c // len(A), c % len(A)


def pair_geometry(A, B, ii, jj):
    """angle (deg), perpendicular distance of the shorter's endpoints to the longer's line, gap along the longer."""
    d = B - A; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-12)[:, None]
    lo = np.where(L[ii] >= L[jj], ii, jj); sh = np.where(L[ii] >= L[jj], jj, ii)
    ang = np.degrees(np.arccos(np.clip(np.abs((u[ii] * u[jj]).sum(1)), 0, 1)))
    a, b, c, ul = A[sh], B[sh], A[lo], u[lo]
    pa = np.linalg.norm(np.cross(a - c, ul), axis=1); pb = np.linalg.norm(np.cross(b - c, ul), axis=1)
    ta, tb = ((a - c) * ul).sum(1), ((b - c) * ul).sum(1)
    gap = np.maximum(np.maximum(np.minimum(ta, tb) - L[lo], 0), np.maximum(-np.maximum(ta, tb), 0))
    return ang, np.maximum(pa, pb), gap


def cluster(n, ii, jj, ok, deg_order, link):
    ii, jj = ii[ok], jj[ok]
    if link == "cc":
        g = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
        return connected_components(g, directed=False)[1]
    I, J = np.r_[ii, jj], np.r_[jj, ii]
    o = np.argsort(I, kind="stable"); I, J = I[o], J[o]
    nbr = np.split(J, np.searchsorted(I, np.arange(1, n)))
    lab = -np.ones(n, int); k = 0
    for i in np.argsort([-len(x) for x in nbr], kind="stable"):
        if lab[i] >= 0:
            continue
        m = nbr[i][lab[nbr[i]] < 0]
        lab[i] = k; lab[m] = k; k += 1
    return lab


def represent(A, B, lab, rep):
    """Merged segments (K,3),(K,3) from the member segments."""
    o = np.argsort(lab, kind="stable"); ls = lab[o]
    starts = np.r_[0, np.nonzero(np.diff(ls))[0] + 1, len(ls)]
    d = B - A; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-12)[:, None]
    A2, B2 = [], []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        mem = o[s0:s1]
        if len(mem) == 1:
            A2.append(A[mem[0]]); B2.append(B[mem[0]]); continue
        big = mem[np.argmax(L[mem])]
        sg = np.sign(u[mem] @ u[big]); sg[sg == 0] = 1
        U = u[mem] * sg[:, None]
        mid = (A[mem] + B[mem]) / 2
        if rep == "longest":
            dm, p = u[big], mid[np.argmax(L[mem])]
        elif rep == "fit":
            E = np.r_[A[mem], B[mem]]; w = np.r_[L[mem], L[mem]] + 1e-9
            p = (E * w[:, None]).sum(0) / w.sum()
            C = ((E - p) * w[:, None]).T @ (E - p)
            dm = np.linalg.eigh(C)[1][:, -1]
        else:
            agg = np.mean if rep == "mean" else np.median
            dm = unit(agg(U, 0))
            c = agg(mid, 0)
            # closest point on each member line to the cluster centre, aggregated -> a point on the merged line
            p = agg(mid + ((c - mid) * U).sum(1, keepdims=True) * U, 0)
        t = ((np.r_[A[mem], B[mem]] - p) @ dm)
        A2.append(p + t.min() * dm); B2.append(p + t.max() * dm)
    return np.array(A2), np.array(B2)


def cap_idx(n, key, cap=CAP):
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


class Merger:
    """Candidate pairs once per map at the largest radius, then each variant filters them."""

    def __init__(self, A, B, V):
        self.A, self.B = A, B
        self.ext = extent(segments_to_plucker(A, B))
        vs = [v for v in V.values() if v]
        if not vs:
            return
        rad = self.ext * max(v["tol"] + v["gap"] for v in vs)
        rad = max(rad, 1e-9)
        self.ii, self.jj = candidates(A, B, rad, max(v["ang"] for v in vs))
        self.ang, self.perp, self.gap = pair_geometry(A, B, self.ii, self.jj)

    def __call__(self, v):
        if v is None:
            return self.A, self.B
        ok = (self.ang < v["ang"]) & (self.perp < v["tol"] * self.ext) & (self.gap < v["gap"] * self.ext)
        lab = cluster(len(self.A), self.ii, self.jj, ok, None, v["link"])
        return represent(self.A, self.B, lab, v["rep"])


def evaluate(pid, Aq, Bq, Ar, Br, s, Rg, t, perp):
    kq, kr = cap_idx(len(Aq), f"{pid}|q"), cap_idx(len(Ar), f"{pid}|r")
    Aq, Bq, Ar, Br = Aq[kq], Bq[kq], Ar[kr], Br[kr]
    Mt = np.hstack([s * Aq @ Rg.T + t, s * Bq @ Rg.T + t]); Lr = np.hstack([Ar, Br])
    qi, ri = [], []
    for i in range(0, len(Mt), 32):
        a, b = gt_corr(Mt[i:i + 32], Lr, perp=perp)
        qi.append(a + i); ri.append(b)
    G = np.stack([np.concatenate(ri), np.concatenate(qi)], 1).astype(int)       # (ref, query)
    res = dict(n=[int(len(kq)), int(len(kr))], gt=int(len(G)), gt_ref_lines=int(len(np.unique(G[:, 0]))),
               gt_q_lines=int(len(np.unique(G[:, 1]))))
    Lq, Lref = np.linalg.norm(Bq - Aq, axis=1) * s, np.linalg.norm(Br - Ar, axis=1)
    res["len_med"] = [float(np.median(Lq)), float(np.median(Lref))]
    if len(G) >= 3:
        rng = np.random.default_rng(zlib.crc32(f"{pid}|{CAP}".encode()))
        S, extra = set(map(tuple, G.tolist())), []
        n_wrong = int(round(len(G) * (1 - INLIER) / INLIER))
        while len(extra) < n_wrong:
            a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
            if (a, b) not in S:
                extra.append((a, b)); S.add((a, b))
        C = np.r_[G, np.array(extra, int)]
        ur, iR = np.unique(C[:, 0], return_inverse=True)
        uq, iQ = np.unique(C[:, 1], return_inverse=True)
        P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
        p_q, p_r = segments_to_plucker(Aq[uq], Bq[uq]), segments_to_plucker(Ar[ur], Br[ur])
        for name, cfg in CFGS.items():
            es = []
            for sd in range(SEEDS):
                Rm, tt, ss = solve_sim3(p_q, p_r, P, topk=len(C), seed=sd, **cfg)
                es.append((rot_err(Rm, Rg), abs(float(ss) / s - 1) * 100))
            E = np.array(es)
            res[name] = E[np.argsort(E[:, 0], kind="stable")[len(E) // 2]].tolist()
    return res


def one(task):
    f, cell, stage = task
    pid = os.path.basename(f)[:-4]
    path = f"{OUT}/stage{stage}/{cell}/{pid}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    V = {k: v for k, v in variants(stage).items() if k not in done}
    if not V:
        return path
    g = np.load(f)
    s, Rg, t, perp = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3), float(g["perp"])
    Aq, Bq, Ar, Br = (g[k].astype(float) for k in ("q1", "q2", "r1", "r2"))
    t0 = time.time()
    Mr = Merger(Ar, Br, V)
    Vq = {k: (v.get("q", v) if v and v["qmerge"] else None) for k, v in V.items()}
    Mq = Merger(Aq, Bq, Vq) if any(Vq.values()) else None
    for k, v in V.items():
        a, b = Mr(v)
        qm = Mq and v and v["qmerge"] and not (v.get("oc") and len(Aq) <= CAP)
        qa, qb = Mq(v.get("q", v)) if qm else (Aq, Bq)
        r = evaluate(pid, qa, qb, a, b, s, Rg, t, perp)
        r["n_merged"] = [int(len(qa)), int(len(a))]
        r["ext"] = Mr.ext
        done[k] = r
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(done, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(f"{cell}/{pid}: {len(V)} variants, {len(Ar)} ref segs, {time.time() - t0:.0f}s", flush=True)
    return path


def report(stage, top=15):
    rows = []
    for cell in CELLS:
        for p in sorted(glob.glob(f"{OUT}/stage{stage}/{cell}/*.json")):
            for k, r in json.load(open(p)).items():
                rows.append(dict(cell=cell, pid=os.path.basename(p)[:-5], var=k, **r))
    import pandas as pd
    d = pd.DataFrame(rows)
    for name in CFGS:
        E = np.array([x if isinstance(x, list) else [180.0, 1e9] for x in d[name]]) if name in d else np.full((len(d), 2), [180.0, 1e9])
        d[f"strict_{name}"] = (E[:, 0] < 5) & (E[:, 1] < 10)
        d[f"rot5_{name}"] = E[:, 0] < 5
        d[f"eR_{name}"] = E[:, 0]
    d["n_ref"] = d.n_merged.str[1]; d["n_q"] = d.n_merged.str[0]
    d["ext"] = d["ext"].astype(float)
    print("pairs:", d.groupby("cell").pid.nunique().to_dict())
    agg = dict(pairs=("gt", "size"), n_ref=("n_ref", "median"), n_q=("n_q", "median"), gt=("gt", "median"),
               gt_lt3=("gt", lambda x: int((x < 3).sum())))
    for name in CFGS:
        agg[f"strict_{name[:4]}"] = (f"strict_{name}", "sum"); agg[f"rot5_{name[:4]}"] = (f"rot5_{name}", "sum")
        agg[f"medR_{name[:4]}"] = (f"eR_{name}", "median")
    T = d.groupby(["var", "cell"]).agg(**agg).unstack("cell")
    T["score"] = T[[c for c in T.columns if c[0].startswith("strict_")]].sum(1)
    T = T.sort_values("score", ascending=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    print(T.head(top).to_string())
    print("...\n", T.loc[["raw"]].to_string())
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--clusters", default="", help="stage 2: ang,tol,gap,link;... from the stage-1 report")
    ap.add_argument("--only", default="", help="comma list of pids (smoke test)")
    a = ap.parse_args()
    if a.clusters:
        for c in a.clusters.split(";"):
            x = c.split(","); STAGE2_CLUSTERS.append((int(x[0]), float(x[1]), float(x[2]), x[3]))
    if a.cmd == "report":
        return report(a.stage)
    tasks = [(f, c, a.stage) for c, dd in CELLS.items() for f in sorted(glob.glob(f"{dd}/*.npz"))
             if bool(np.load(f)["usable"]) and (not a.only or os.path.basename(f)[:-4] in a.only.split(","))]
    tasks.sort(key=lambda x: -np.load(x[0])["r1"].shape[0])          # biggest first
    with ProcessPoolExecutor(a.procs) as ex:          # fork: workers inherit STAGE2_CLUSTERS
        for p in ex.map(one, tasks):
            pass


if __name__ == "__main__":
    main()
