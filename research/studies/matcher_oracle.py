#!/usr/bin/env python3
"""How good is the matcher, and can whole-map re-ranking recover the right pose?  (Ruey 2026-12-11: "I want to see how good our
matcher is ... the oracle style study ... show me the results from less lines like top 200, then extend")
v150 ep200 forward (evaluation/failure_v150/fwd.pkl, top 1000 per pair), shipped solver (reference-frame G(2,4), rank check, L2 +
exact refit) with the cell presets EXCEPT topk = K (200, then 300 / 600 / 1000).  Per pair and seed (SEEDS, median-rotation seed):
  matcher   correct matches in the top-K under GT (angle < 5 deg, perpendicular offset < 2% of the reference extent; why.py rule)
  shipped   most top-K inliers wins + refit (= registration.solve_sim3 at topk K; checked against the C++ solver every solve)
  any       ORACLE: some hypothesis (before refit) within 5 deg and 10% scale of GT exists
  top20     ORACLE: one of the 20 hypotheses with the most top-K inliers is within 5 deg / 10%
  wholemap  among those 20, the one with the most WHOLE-MAP inliers (query lines whose best reference line has overlap > thr, all
            lines of both maps, reference frame, cell threshold; ties -> more top-K inliers), refit as shipped
    python matcher_oracle.py run --k 200 [--procs P]      python matcher_oracle.py summary [--k ...]"""
import argparse, glob, json, os, pickle, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
# ORACLE_MODEL=v156 -> evaluation/matcher_oracle_v156 from evaluation/failure_v156/fwd.pkl; default v150
_MODEL = os.environ.get("ORACLE_MODEL", "v150")
OUT = f"{R0}/evaluation/matcher_oracle" + ("" if _MODEL == "v150" else f"_{_MODEL}")
FWD = f"{R0}/evaluation/failure_{_MODEL}/fwd.pkl"
SEEDS, M = 5, 20


def hypotheses(p_q, p_r, prob, topk, nsamp, rank_min, seed):
    """solve_sim3's steps 1-3 + the frame conversion, verbatim (lib.sim3_solver)."""
    from solver_legacy import (_dir_foot, _ref_frame, _frame_feet, _rank_ratio, _procrustes, _solve_ts, _pair_cost)
    k = min(topk, prob.size)
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:]); ir, iq = np.divmod(flat, prob.shape[1])
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq); dr, fr = _dir_foot(Lr); mq, mr = Lq[:, :3], Lr[:, :3]
    cq, Lsq = _ref_frame(*_dir_foot(np.asarray(p_q, float))); c, Ls = _ref_frame(*_dir_foot(np.asarray(p_r, float)))
    fn = _frame_feet(dr, fr, c, Ls)
    T = np.random.default_rng(seed).integers(0, k, (nsamp, 2)); T = T[T[:, 0] != T[:, 1]]
    T = T[(_rank_ratio(dq, _frame_feet(dq, fq, cq, Lsq), T) > rank_min) & (_rank_ratio(dr, fn, T) > rank_min)]
    C = dict(dq=dq, fq=fq, dr=dr, fr=fr, fn=fn, c=c, Ls=Ls, iq=iq, ir=ir)
    if len(T) == 0: return C, None
    D = dq[T]; Rpp = _procrustes(D, dr[T]); Rpm = _procrustes(D * np.array([1.0, -1.0])[None, :, None], dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    R = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm]); TT = np.concatenate([T, T, T, T])
    t, s = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], R)
    ok = np.isfinite(t).all(1) & np.isfinite(s)
    cost = np.where(ok, _pair_cost(dq[TT], fq[TT], dr[TT], fr[TT], R, np.where(ok[:, None], t, 0.0), np.where(ok, s, 1.0)), np.inf).reshape(4, -1)
    fam_m = np.minimum(cost[2], cost[3]) < np.minimum(cost[0], cost[1])
    ok &= np.concatenate([~fam_m, ~fam_m, fam_m, fam_m])
    if not ok.any(): return C, None
    return C, (R[ok], (t[ok] - c) / Ls, s[ok] / Ls)      # poses in the reference frame


def counts(C, R, t, s, thr, chunk=256):
    from solver_legacy import _basis, _overlap
    Yr = _basis(C["dr"], C["fn"])
    return np.concatenate([(_overlap(R[i:i + chunk], t[i:i + chunk], s[i:i + chunk], C["dq"], C["fq"], Yr) > thr).sum(1)
                           for i in range(0, len(R), chunk)])


def wholemap(dQ, fQ, dR, fRn, R, t, s, thr, chunk=512):
    """number of query lines (all) whose best reference line (all, frame feet fRn) has overlap > thr under pose (R, t, s) (frame)."""
    v = dQ @ R.T; p = s * (fQ @ R.T) + t; p = p - v * (v * p).sum(1, keepdims=True)
    ir2 = 1.0 / (1.0 + (fRn * fRn).sum(1)); n2 = 1.0 + (p * p).sum(1)
    dRT, fRT = dR.T.astype(np.float32), fRn.T.astype(np.float32); hit = 0
    for i in range(0, len(v), chunk):
        vv, pp = v[i:i + chunk].astype(np.float32), p[i:i + chunk].astype(np.float32)
        A, B, Cc, D = vv @ dRT, vv @ fRT, pp @ dRT, pp @ fRT
        ov = A * A + B * B * ir2 + (Cc * Cc + (D + 1) ** 2 * ir2) / n2[i:i + chunk, None]
        hit += int((ov.max(1) > thr).sum())
    return hit


def one(job):
    p, K = job
    fo = f"{OUT}/k{K}/{p['cell']}__{p['pid']}.json"
    if os.path.exists(fo): return json.load(open(fo))
    from solver_legacy import _refit, _dir_foot, _ref_frame, _frame_feet, _basis
    from registration import solve_sim3 as solve_cpp
    from failure_v150 import unit, transform, pair_ok, extent
    q, r, sc, shp = p["fwd"]; kw = dict(p["kw"]); kw["topk"] = K; kw.setdefault("refit_iters", 1); kw.setdefault("rank_min", 1e-3); thr = kw["proj_thresh"]
    P = np.zeros(shp); P[r, q] = sc
    Pq, Pr = unit(p["Pq"]), unit(p["Pr"])
    o = np.argsort(-sc)[:K]
    _, pok = pair_ok(transform(Pq, p["s"], p["Rg"], p["t"])[q[o]], Pr[r[o]], 0.02 * extent(Pr))
    dQ, fQ = _dir_foot(np.asarray(p["Pq"], float)); dR, fR = _dir_foot(np.asarray(p["Pr"], float))
    c, Ls = _ref_frame(dR, fR); fRn = _frame_feet(dR, fR, c, Ls)
    err = lambda R_, s_: (float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R_).T @ p["Rg"]) - 1) / 2, -1, 1)))),
                          abs(float(s_) / p["s"] - 1) * 100)
    res = dict(cell=p["cell"], pid=p["pid"], K=K, n_correct=int(pok.sum()), seeds=[])
    for sd in range(SEEDS):
        C, H = hypotheses(p["Pq"], p["Pr"], P, K, kw["nsamp"], kw["rank_min"], sd)
        if H is None:
            res["seeds"].append(dict(ship=(180.0, 100.0), wm=(180.0, 100.0), any=False, top20=False, parity=True)); continue
        R, t, s = H
        n = counts(C, R, t, s, thr)
        b = int(np.argmax(n))
        Rs, ts, ss = _refit(C["dq"], C["fq"], C["dr"], C["fn"], _basis(C["dr"], C["fn"]), R[b], t[b], float(s[b]), thr, kw["refit_iters"])
        Rc, tc, sc_ = solve_cpp(p["Pq"], p["Pr"], P, seed=sd, **kw)
        par = bool(np.abs(np.asarray(Rc) - Rs).max() < 1e-6 and abs(float(sc_) / (ss * Ls) - 1) < 1e-6)
        E = np.array([err(R[i], s[i] * Ls) for i in range(len(R))])
        good = (E[:, 0] < 5) & (E[:, 1] < 10)
        top = np.argsort(-n, kind="stable")[:M]
        wm = np.array([wholemap(dQ, fQ, dR, fRn, R[i], t[i], s[i], thr) for i in top])
        w = top[np.lexsort((-n[top], -wm))[0]]
        Rw, tw, sw = _refit(C["dq"], C["fq"], C["dr"], C["fn"], _basis(C["dr"], C["fn"]), R[w], t[w], float(s[w]), thr, kw["refit_iters"])
        res["seeds"].append(dict(ship=err(Rs, ss * Ls), wm=err(Rw, sw * Ls), any=bool(good.any()), top20=bool(good[top].any()),
                                 parity=par, n_hyp=int(len(R)), n_good=int(good.sum()), wm_ship=int(wholemap(dQ, fQ, dR, fRn, R[b], t[b], s[b], thr)),
                                 wm_pick=int(wm.max())))
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary(ks):
    from scipy.stats import binomtest
    out = []
    for K in ks:
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/k{K}/*.json"))]
        if not rows: continue
        ok = lambda e: e[0] < 5 and e[1] < 10
        def med(r, key):
            S = sorted(r["seeds"], key=lambda x: x[key][0]); return S[len(S) // 2][key]
        par = sum(x["parity"] for r in rows for x in r["seeds"]); ns = sum(len(r["seeds"]) for r in rows)
        out.append(f"\n===== top-K = {K}   ({len(rows)} pairs, {SEEDS} seeds, median-rotation seed; numpy == C++ shipped on {par}/{ns} solves)")
        out.append(f"   {'cell':18s} {'n':>5s} | correct in top-K: mean  med  >=10  prec | shipped strict rot<5 | ORACLE any-hyp top20-hyp "
                   f"(majority of seeds) | whole-map rerank strict rot<5  vs shipped")
        for cell in ["ScanNet++", "spires_submap", "space_cad", "space_flash_same", "space_flash_cross", "ALL"]:
            rs = [r for r in rows if cell == "ALL" or r["cell"] == cell]
            if not rs: continue
            nc = np.array([r["n_correct"] for r in rs])
            sh = [ok(med(r, "ship")) for r in rs]; wm = [ok(med(r, "wm")) for r in rs]
            a = sum(x and not y for x, y in zip(wm, sh)); b = sum(y and not x for x, y in zip(wm, sh))
            maj = lambda key: sum(sum(x[key] for x in r["seeds"]) * 2 > len(r["seeds"]) for r in rs)
            out.append(f"   {cell:18s} {len(rs):5d} | {nc.mean():6.1f} {np.median(nc):4.0f} {np.mean(nc >= 10):5.0%} {nc.mean() / K:5.1%} | "
                       f"{sum(sh):6d} {sum(med(r, 'ship')[0] < 5 for r in rs):5d} | {maj('any'):7d} {maj('top20'):9d}          | "
                       f"{sum(wm):6d} {sum(med(r, 'wm')[0] < 5 for r in rs):5d}  +{a}/-{b} p {binomtest(a, a + b).pvalue if a + b else 1:.3f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--k", default="200"); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args(); ks = [int(x) for x in a.k.split(",")]
    if a.mode == "run":
        pairs = pickle.load(open(FWD, "rb"))
        if os.environ.get("ORACLE_CELLS"):                 # e.g. spires_submap (2026-12-12 outdoor debugging)
            pairs = [p for p in pairs if p["cell"] in os.environ["ORACLE_CELLS"].split(",")]
        for K in ks:
            jobs = [(p, K) for p in pairs]
            jobs.sort(key=lambda j: -len(j[0]["Pq"]) * len(j[0]["Pr"]))     # big pairs first
            with ProcessPoolExecutor(a.procs) as ex:
                for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
                    if i % 200 == 0: print(K, i, len(jobs), flush=True)
    summary(sorted(set([200, 300, 600, 1000] + ks)))
