"""Oracle upper bound for the minimal solve: all 4 sign candidates per 2-line sample, each refined, refit at the end
(Ruey 2026-11-21: "4 sign candidates and each candidate with a close form refinement with refit at the end ... like the
oracle on how good it can be"; runtime not a concern).  GT-oracle correspondences, pairs / seeds / samples identical to
research/studies/grass_svd.py and grass_minimal.py (whose A must reproduce: parity flag vs the stored A).

    OMP_NUM_THREADS=1 python research/studies/grass_4sign.py [--procs 10] [--seeds 11] [--alt 3]
    -> evaluation/grass_minimal/q4_in10_alt3/<cell>/<pid>.json + summary.txt (merged with svd_in10 and in10_alt3 arms)

Candidates per sample: Kabsch on (d1, d2) and on (d1, -d2) -> (d1', d2'), each with its 180-deg twin about the
reference common normal (4 rotations, (t,s) by the shipped LS).
  Qc   4 candidates, closed form -> most G(2,4) inliers -> refit (3 alternating steps on the inliers)
  Qc0  Qc without the refit
  Q    4 candidates, each + `--alt` alternating steps on its own 2 lines (a failed step freezes it) -> best -> refit
  Q0   Q without the refit
"""
import argparse, glob, json, os, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grass_minimal import (R, CELLS, CFG, cap_idx, rot_err, alt_step_batch, segments_to_plucker,  # noqa: E402
                           _dir_foot, _basis, _procrustes, _solve_ts, _observable, _best_hypothesis, _refit)

ARMS = ["Qc", "Qc0", "Q", "Q0"]


def solve_arms(p_q, p_r, prob, seed, n_alt):
    k = int((prob > 0).sum())
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:])
    ir, iq = np.divmod(flat, prob.shape[1])
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq)
    dr, fr = _dir_foot(Lr)
    mq, mr = Lq[:, :3], Lr[:, :3]
    T = np.random.default_rng(seed).integers(0, k, (CFG["nsamp"], 2))
    T = T[T[:, 0] != T[:, 1]]
    T = T[_observable(dq, T, CFG["skew_min"]) & _observable(dr, T, CFG["skew_min"])]
    ident = (np.eye(3), np.zeros(3), 1.0)
    if len(T) == 0:
        return {a: ident for a in ARMS}
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    Rpp = _procrustes(dq[T], dr[T])
    Rpm = _procrustes(dq[T] * np.array([1.0, -1.0])[None, :, None], dr[T])
    Rh = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm])
    TT = np.concatenate([T, T, T, T])
    th, sh = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], Rh)
    ok = np.isfinite(th).all(1) & np.isfinite(sh)
    Rh, th, sh, TT = Rh[ok], th[ok], sh[ok], TT[ok]
    if len(Rh) == 0:
        return {a: ident for a in ARMS}
    Yr = _basis(dr, fr)
    Rb, tb, sb = Rh.copy(), th.copy(), sh.copy()
    live = np.ones(len(Rb), bool)
    for _ in range(n_alt):
        idx = np.flatnonzero(live)
        if len(idx) == 0:
            break
        Tl = TT[idx]
        Rn, tn, sn, okk = alt_step_batch(dq[Tl], fq[Tl], dr[Tl], fr[Tl], Rb[idx], tb[idx], sb[idx], CFG["sx_max"])
        g = idx[okk]
        Rb[g], tb[g], sb[g] = Rn[okk], tn[okk], sn[okk]
        live[idx[~okk]] = False
    out = {}
    for key, (RR, tt, ss) in (("Qc", (Rh, th, sh)), ("Q", (Rb, tb, sb))):
        b = _best_hypothesis(RR, tt, ss, dq, fq, Yr, CFG["proj_thresh"])
        out[key + "0"] = (RR[b], tt[b], float(ss[b]))
        out[key] = _refit(dq, fq, dr, fr, Yr, RR[b], tt[b], float(ss[b]), CFG["proj_thresh"],
                          CFG["refit_iters"], CFG["sx_max"])
    return out


def one(task):
    cell, f, cap, seeds, inlier, n_alt, outdir = task
    pid = os.path.basename(f)[:-4]
    dst = f"{outdir}/{cell}/{pid}.json"
    if os.path.exists(dst):
        return json.load(open(dst))
    g = np.load(f)
    Q, L = np.hstack([g["q1"], g["q2"]]).astype(float), np.hstack([g["r1"], g["r2"]]).astype(float)
    s_gt, Rg = float(g["s_gt"]), np.asarray(g["R_gt"])
    qi, ri = np.asarray(g["qi"], int), np.asarray(g["ri"], int)
    Pq, Pr = segments_to_plucker(Q[:, :3], Q[:, 3:6]), segments_to_plucker(L[:, :3], L[:, 3:6])
    kq, kr = cap_idx(len(Pq), f"{pid}|q", cap), cap_idx(len(Pr), f"{pid}|r", cap)
    mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq))
    mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
    G = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int)
    G = G[(G >= 0).all(1)]
    res = dict(cell=cell, pid=pid, gt=int(len(G)), arms={})
    if len(G) >= 3:
        rng = np.random.default_rng(zlib.crc32(f"{pid}|{cap}".encode()))
        S, extra = set(map(tuple, G.tolist())), []
        n_wrong = int(round(len(G) * (1 - inlier) / inlier))
        while len(extra) < n_wrong:
            a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
            if (a, b) not in S:
                extra.append((a, b)); S.add((a, b))
        C = np.r_[G, np.array(extra, int).reshape(-1, 2)]
        ur, iR = np.unique(C[:, 0], return_inverse=True)
        uq, iQ = np.unique(C[:, 1], return_inverse=True)
        P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
        p_q, p_r = Pq[kq][uq], Pr[kr][ur]
        E = {a: [] for a in ARMS}
        for sd in range(seeds):
            out = solve_arms(p_q, p_r, P, sd, n_alt)
            for a in ARMS:
                Rm, _, ss = out[a]
                E[a].append([float(rot_err(np.asarray(Rm), Rg)), abs(float(ss) / s_gt - 1) * 100])
        for a in ARMS:
            A = np.array(E[a])
            res["arms"][a] = A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]].tolist()
            res["arms"][a + "_seeds"] = A.round(4).tolist()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(res, open(dst, "w"))
    return res


def summarize(rows, outdir, others):
    def arm(r, a):
        if a in ARMS:
            return r["arms"].get(a)
        for d in others:
            p = f"{d}/{r['cell']}/{r['pid']}.json"
            if os.path.exists(p):
                e = json.load(open(p))["arms"].get(a)
                if e is not None:
                    return e
        return None
    allarms = ["A", "A0", "B", "C", "S", "S0", "Qc", "Qc0", "Q", "Q0"]
    cache = {(r["cell"], r["pid"], a): arm(r, a) for r in rows for a in allarms}
    strict = lambda e: bool(e) and e[0] < 5 and e[1] < 10
    groups = {"ScanNet++": ["ScanNet++"], "Spires": ["spires_submap"],
              "Space (all)": ["space_cad", "space_flash_same", "space_flash_cross"],
              "space_cad": ["space_cad"], "space_flash_same": ["space_flash_same"],
              "space_flash_cross": ["space_flash_cross"], "ALL": list(CELLS)}
    lines, out = [], {}
    for gname, cs in groups.items():
        rs = [r for r in rows if r["cell"] in cs]
        lines.append(f"== {gname} (n {len(rs)})")
        st = {}
        for a in allarms:
            E = [cache[(r["cell"], r["pid"], a)] or [180.0, 1e9] for r in rs]   # < 3 GT after the cap = failure
            er = np.array([e[0] for e in E])
            st[a] = dict(strict=int(sum(map(strict, E))), rot5=int((er < 5).sum()), rot10=int((er < 10).sum()),
                         med=float(np.median(er)), flips=int((er > 150).sum()))
            d = st[a]
            lines.append(f"  {a:3s} strict {d['strict']:5d}  rot<5 {d['rot5']:5d}  rot<10 {d['rot10']:5d}  "
                         f"med {d['med']:7.2f}  flips {d['flips']}")
        tests = {}
        for x, y in (("Q", "A"), ("Q", "S"), ("Q", "B"), ("Qc", "A"), ("Qc", "S"), ("Q", "Qc"), ("Q0", "A0")):
            if x in st and y in st:
                w = sum(strict(cache[(r["cell"], r["pid"], x)]) and not strict(cache[(r["cell"], r["pid"], y)]) for r in rs)
                l = sum(strict(cache[(r["cell"], r["pid"], y)]) and not strict(cache[(r["cell"], r["pid"], x)]) for r in rs)
                tests[f"{x}_vs_{y}"] = (w, l, float(binomtest(w, w + l).pvalue) if w + l else 1.0)
        lines.append("  " + "  ".join(f"{k} +{w}/-{l} p{p:.3g}" for k, (w, l, p) in tests.items()))
        out[gname] = dict(n=len(rs), arms=st, tests=tests)
    txt = "\n".join(lines)
    print(txt)
    json.dump(out, open(f"{outdir}/summary.json", "w"), indent=1)
    open(f"{outdir}/summary.txt", "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--seeds", type=int, default=11)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--inlier", type=float, default=0.10)
    ap.add_argument("--alt", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary_only", action="store_true")
    a = ap.parse_args()
    tag = f"in{round(a.inlier * 100)}"
    outdir = f"{R}/evaluation/grass_minimal/q4_{tag}_alt{a.alt}"
    others = [f"{R}/evaluation/grass_minimal/svd_{tag}", f"{R}/evaluation/grass_minimal/{tag}_alt3"]
    tasks = []
    for cell in a.cells.split(","):
        d, ud, cap = CELLS[cell]
        fs = sorted(glob.glob(f"{R}/{d}/*.npz"))
        keep = [f for f in fs if bool(np.load(f if ud is None else f"{R}/{ud}/{os.path.basename(f)}")["usable"])]
        if a.limit:
            keep = keep[:a.limit]
        tasks += [(cell, f, cap, a.seeds, a.inlier, a.alt, outdir) for f in keep]
    tasks.sort(key=lambda x: -os.path.getsize(x[1]))
    rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for k, r in enumerate(ex.map(one, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(tasks)}", flush=True)
    os.makedirs(outdir, exist_ok=True)
    summarize(rows, outdir, others)


if __name__ == "__main__":
    main()
