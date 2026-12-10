"""Sign-correct SVD minimal solve (+ one latent update) vs the shipped closed form, GT-oracle data (Ruey 2026-11-21).

    OMP_NUM_THREADS=1 python research/studies/grass_svd.py [--cells ...] [--seeds 11] [--procs 10] [--inlier 0.10]
    -> evaluation/grass_minimal/svd_in10/<cell>/<pid>.json (per pair, resumable) + summary.json

Same correspondences, seeds and samples as research/studies/grass_minimal.py (its A must reproduce exactly).
Why: a 2-line Sim(3) has exactly two solutions, R and F_n R (F_n = 180 deg about the common normal n = d1' x d2'),
and only the sign family with sign(d1.d2) equal in both maps fits (pose-free).  The shipped pair (raw-sign Kabsch +
flip about reference line 1) is exact only for the (+,+) sign pattern or perpendicular lines.
Arms:
  A   shipped (closed form -> most G(2,4) inliers -> refit 3 alternating steps); parity vs C++
  A0  A without the refit
  S   SVD init: Kabsch on (d1, sg d2) -> (d1', d2'), sg = sign((d1.d2)(d1'.d2')), + its F_n twin; (t,s) LS; refit
  S0  S without the refit
  L   S + ONE alternating step (latents, then similarity Procrustes) on the sample's own 2 lines; refit
  L0  L without the refit
  (dropped 2026-11-21, no effect: L, G, T)
  G   sign fix only: S's sign-aligned Kabsch + the shipped flip about reference line 1; refit (G0 without)
  T   twin axis only: the shipped raw-sign Kabsch + its F_n twin; refit (T0 without)
Diagnostic: GT samples -> rotation / scale error of the better twin for A (closed), S and L.
"""
import argparse, glob, json, os, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grass_minimal import (R, CELLS, CFG, cap_idx, rot_err, alt_step_batch, segments_to_plucker,  # noqa: E402
                           _dir_foot, _basis, _procrustes, _solve_ts, _observable, _best_hypothesis, _refit,
                           solve_cpp)

ARMS = ["A", "A0", "S", "S0"]   # G/T/L dropped 2026-11-21 (no effect; Ruey)


def solve_arms(p_q, p_r, prob, gtmask, seed):
    k = int((prob > 0).sum())
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:])
    ir, iq = np.divmod(flat, prob.shape[1])
    isgt = gtmask.ravel()[flat]
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq)
    dr, fr = _dir_foot(Lr)
    mq, mr = Lq[:, :3], Lr[:, :3]
    T = np.random.default_rng(seed).integers(0, k, (CFG["nsamp"], 2))
    T = T[T[:, 0] != T[:, 1]]
    T = T[_observable(dq, T, CFG["skew_min"]) & _observable(dr, T, CFG["skew_min"])]
    ident = (np.eye(3), np.zeros(3), 1.0)
    if len(T) == 0:
        return {a: ident for a in ARMS}, None
    Yr = _basis(dr, fr)
    TT = np.concatenate([T, T])
    sets = {}
    # shipped hypotheses
    R0 = _procrustes(dq[T], dr[T])
    a = dr[T[:, 0]]
    sets["A"] = np.concatenate([R0, (2 * a[:, :, None] * a[:, None, :] - np.eye(3)) @ R0])
    # sign-correct SVD init + common-normal twin
    sg = np.sign((dq[T[:, 0]] * dq[T[:, 1]]).sum(-1) * (dr[T[:, 0]] * dr[T[:, 1]]).sum(-1))
    sg[sg == 0] = 1.0
    Dq = dq[T].copy(); Dq[:, 1] *= sg[:, None]
    Rs = _procrustes(Dq, dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    sets["S"] = np.concatenate([Rs, Fn @ Rs])
    hyp = {}
    for key, RR in sets.items():
        tt, ss = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], RR)
        ok = np.isfinite(tt).all(1) & np.isfinite(ss)
        hyp[key] = (RR, tt, ss, ok)
    out = {}
    for key, (RR, tt, ss, ok) in hyp.items():
        if not ok.any():
            out[key] = out[key + "0"] = ident
            continue
        Rk, tk, sk = RR[ok], tt[ok], ss[ok]
        b = _best_hypothesis(Rk, tk, sk, dq, fq, Yr, CFG["proj_thresh"])
        out[key + "0"] = (Rk[b], tk[b], float(sk[b]))
        out[key] = _refit(dq, fq, dr, fr, Yr, Rk[b], tk[b], float(sk[b]), CFG["proj_thresh"],
                          CFG["refit_iters"], CFG["sx_max"])
    nT = len(T)
    gsel = np.flatnonzero(isgt[T[:, 0]] & isgt[T[:, 1]])
    diag = None
    if len(gsel):
        sk = np.minimum(np.linalg.norm(np.cross(dq[T[gsel, 0]], dq[T[gsel, 1]]), axis=-1),
                        np.linalg.norm(np.cross(dr[T[gsel, 0]], dr[T[gsel, 1]]), axis=-1))
        diag = dict(idx=gsel, other=gsel + nT, skew=sk, hyp=hyp)
    return out, diag


def one(task):
    cell, f, uf, cap, seeds, inlier, outdir = task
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
    res = dict(cell=cell, pid=pid, gt=int(len(G)), arms={}, parity=[], diag=[], ms={})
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
        Gm = np.zeros_like(P, bool); Gm[iR[:len(G)], iQ[:len(G)]] = True
        p_q, p_r = Pq[kq][uq], Pr[kr][ur]
        E = {a: [] for a in ARMS}
        tm = []
        for sd in range(seeds):
            t0 = time.perf_counter()
            out, diag = solve_arms(p_q, p_r, P, Gm, sd)
            tm.append(time.perf_counter() - t0)
            for a in ARMS:
                Rm, _, ss = out[a]
                E[a].append([float(rot_err(np.asarray(Rm), Rg)), abs(float(ss) / s_gt - 1) * 100])
            Rc, tc, sc = solve_cpp(p_q, p_r, P, topk=int(len(C)), seed=sd, nsamp=CFG["nsamp"],
                                   proj_thresh=CFG["proj_thresh"], skew_min=CFG["skew_min"],
                                   refit_iters=CFG["refit_iters"], sx_max=CFG["sx_max"])
            RA, tA, sA = out["A"]
            res["parity"].append(bool(np.abs(np.asarray(Rc) - RA).max() < 1e-6 and abs(float(sc) - sA) < 1e-6 * sA))
            if diag is not None:
                i, o = diag["idx"], diag["other"]
                row = dict(seed=sd, skew=diag["skew"].round(4).tolist())
                for key, (RR, tt, ss, ok) in diag["hyp"].items():
                    e1, e2 = rot_err(RR[i], Rg), rot_err(RR[o], Rg)
                    pick = np.where(e1 <= e2, i, o)
                    row[f"rot_{key}"] = np.minimum(e1, e2).round(4).tolist()
                    row[f"sc_{key}"] = (np.abs(ss[pick] / s_gt - 1) * 100).round(3).tolist()
                res["diag"].append(row)
        for a in ARMS:
            A = np.array(E[a])
            res["arms"][a] = A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]].tolist()
            res["arms"][a + "_seeds"] = A.round(4).tolist()
        res["ms"] = float(np.median(tm) * 1e3)
        res["n_corr"] = int(len(C))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(res, open(dst, "w"))
    return res


def summarize(rows, outdir, olddir):
    old = {}
    for r in rows:                                     # last run's arms (same pairs / seeds) for B, C
        p = f"{olddir}/{r['cell']}/{r['pid']}.json"
        if os.path.exists(p):
            old[(r["cell"], r["pid"])] = json.load(open(p))
    arms = ARMS + ["B", "C"]
    get = lambda r, a: (r["arms"].get(a) if a in ARMS else old.get((r["cell"], r["pid"]), {}).get("arms", {}).get(a))
    strict = lambda e: e is not None and e[0] < 5 and e[1] < 10
    out, lines = {}, []
    cells = sorted(set(r["cell"] for r in rows)) + ["ALL"]
    for cell in cells:
        rs = [r for r in rows if cell == "ALL" or r["cell"] == cell]
        st = {}
        for a in arms:
            E = [get(r, a) for r in rs]
            er = np.array([e[0] if e else 180.0 for e in E])
            st[a] = dict(strict=int(sum(strict(e) for e in E)), rot5=int((er < 5).sum()), rot10=int((er < 10).sum()),
                         med=float(np.median(er)), flips=int((er > 150).sum()))
        tests = {}
        for x, y in (("S", "A"), ("S", "B"), ("S0", "A0"), ("S0", "C")):
            w = sum(strict(get(r, x)) and not strict(get(r, y)) for r in rs)
            l = sum(strict(get(r, y)) and not strict(get(r, x)) for r in rs)
            tests[f"{x}_vs_{y}"] = (w, l, float(binomtest(w, w + l).pvalue) if w + l else 1.0)
        out[cell] = dict(n=len(rs), arms=st, tests=tests)
        lines.append(f"== {cell} (n {len(rs)})")
        for a in arms:
            d = st[a]
            lines.append(f"  {a:3s} strict {d['strict']:5d}  rot<5 {d['rot5']:5d}  rot<10 {d['rot10']:5d}  "
                         f"med {d['med']:7.2f}  flips {d['flips']}")
        lines.append("  " + "  ".join(f"{k} +{w}/-{l} p{p:.3g}" for k, (w, l, p) in tests.items()))
    # diagnostic
    D = {k: [] for k in ["skew"] + [f"{p}_{x}" for p in ("rot", "sc") for x in "AS"]}
    for r in rows:
        for row in r.get("diag", []):
            for k in D:
                D[k] += row[k]
    D = {k: np.array(v) for k, v in D.items()}
    if len(D["skew"]):
        lines.append(f"== diagnostic: {len(D['skew'])} GT samples (better twin)")
        for key in "AS":
            e, s = D[f"rot_{key}"], D[f"sc_{key}"]
            lines.append(f"  {key}: <2 {np.mean(e < 2):.3f}  <5 {np.mean(e < 5):.3f}  <10 {np.mean(e < 10):.3f}  "
                         f"med rot {np.median(e):.2f}  med scale% {np.median(s):.2f}  "
                         f"pose<5&sc<10 {np.mean((e < 5) & (s < 10)):.3f}")
        bins = [0.3, 0.5, 0.7, 0.9, 1.01]
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (D["skew"] >= lo) & (D["skew"] < hi)
            lines.append(f"  skew [{lo},{hi}) n {m.sum()}: " + "  ".join(
                f"{key} <5 {np.mean(D[f'rot_{key}'][m] < 5):.3f} med {np.median(D[f'rot_{key}'][m]):.2f}"
                for key in "AS"))
    par = [p for r in rows for p in r.get("parity", [])]
    lines.append(f"parity A vs C++: {sum(par)}/{len(par)}")
    ms = [r["ms"] for r in rows if isinstance(r.get("ms"), float)]
    lines.append(f"median ms/solve (all arms, numpy): {np.median(ms):.0f}")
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
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tag = f"in{round(a.inlier * 100)}"
    outdir = f"{R}/evaluation/grass_minimal/svd_{tag}"
    olddir = f"{R}/evaluation/grass_minimal/{tag}_alt3"
    tasks = []
    for cell in a.cells.split(","):
        d, ud, cap = CELLS[cell]
        fs = sorted(glob.glob(f"{R}/{d}/*.npz"))
        keep = [f for f in fs if bool(np.load(f if ud is None else f"{R}/{ud}/{os.path.basename(f)}")["usable"])]
        if a.limit:
            keep = keep[:a.limit]
        tasks += [(cell, f, ud, cap, a.seeds, a.inlier, outdir) for f in keep]
    tasks.sort(key=lambda x: -os.path.getsize(x[1]))
    rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for k, r in enumerate(ex.map(one, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(tasks)}", flush=True)
    summarize(rows, outdir, olddir)


if __name__ == "__main__":
    main()
