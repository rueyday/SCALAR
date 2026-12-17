#!/usr/bin/env python3
"""Why does the closed-form L2 refit beat the latent G(2,4) refit? (Ruey 2026-12-11: "it doesn't make sense that L2 is better than us")
Hypothesis: the G(2,4) COST is fine (LM on it in the normalised frame ties L2), the latent ALTERNATION is under-converged in 3 steps.
Same setup as refit_ablation.py (winner + fixed inliers under the median-normalised score).  Per arm: pose errors AND the final
normalised G(2,4) cost on the inliers, sum (4 - 2 overlap) / n_inliers (the objective gn_g24 minimises), so arms are compared on
OUR objective too.
  lat_raw_K   K alternating steps in raw coordinates (K = 3 is shipped)       lat_norm_K   the same in the normalised frame
  gn_g24      LM on G(2,4), normalised (<= 10 iterations)  gn_g24_50 (<= 50)   l2_cf       closed-form L2 (normalised)
  l2_cf+g24   closed-form L2, then LM on G(2,4) (normalised)
    python refit_converge.py run [--procs P]     python refit_converge.py summary
"""
import argparse, glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
import refit_ablation as RA
OUT = f"{R0}/evaluation/refit_converge"
KS = (1, 3, 10)   # 30, 100 cut (Ruey 2026-12-11)
ARMS = [f"lat_raw_{k}" for k in KS] + [f"lat_norm_{k}" for k in KS] + ["gn_g24", "gn_g24_50", "l2_cf", "l2_cf+g24"]


def g24_cost(dq, fq, dr, qr, c, L, R, t, s):
    from solver_legacy import _transform
    v, p = _transform(dq, fq, R[None], np.asarray(t)[None], np.array([s], float))
    ov = ((np.swapaxes(RA.basis(v, RA.perp_foot(p - c, v) / L), -1, -2) @ RA.basis(dr, qr)) ** 2).sum((-2, -1))
    return float((4 - 2 * ov).mean())


def lat(dq, fq, dr, fr, R, t, s, k, frame, c, L):
    from solver_legacy import _alternation_step
    if frame:
        fr = RA.perp_foot(fr - c, dr) / L; R, t, s = RA.to_frame(R, t, s, c, L)
    for _ in range(k):
        st = _alternation_step(dq, fq, dr, fr, R, t, s, np.inf if frame else 1e3)
        if st is None: break
        R, t, s = st
    return RA.from_frame(R, t, float(s), c, L) if frame else (R, t, float(s))


def gn(dq, fq, dr, fr, c, L, R, t, s, iters):
    from solver_legacy import _transform
    qr = RA.perp_foot(fr - c, dr) / L
    Pr = RA.basis(dr, qr); Pr = Pr @ np.swapaxes(Pr, -1, -2)
    def res(Rh, th, sh):
        Y = RA.basis(*_transform(dq, fq, Rh, th, np.asarray(sh, float)))
        return (Y @ np.swapaxes(Y, -1, -2) - Pr[None]).reshape(len(Rh), -1)
    Rn, tn, sn = RA.to_frame(R, t, s, c, L)
    Rn, tn, sn = RA.lm(res, Rn, tn, sn, iters)
    return RA.from_frame(Rn, tn, sn, c, L)


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S, scoring_g24norm2 as N
    from solver_legacy import _transform
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        tg = np.asarray(np.load(fpath)["t_gt"], float).ravel()
        c, Ls = N.ref_lengths(fpath, cap); L = Ls["med"]; thr = RA.THR[cell]
        E = {a: [] for a in ARMS + ["start", "gt"]}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None: continue
            R, t, s = H; dq, fq, dr, fr = C
            qr = RA.perp_foot(fr - c, dr) / L; Yr = RA.basis(dr, qr)
            def ov(Rh, th, sh):
                v, p = _transform(dq, fq, Rh, th, sh)
                return ((np.swapaxes(RA.basis(v, RA.perp_foot(p - c, v) / L), -1, -2) @ Yr) ** 2).sum((-2, -1))
            cnt = np.concatenate([(ov(R[lo:lo + 512], t[lo:lo + 512], s[lo:lo + 512]) > thr).sum(1) for lo in range(0, len(R), 512)])
            b = int(np.argmax(cnt)); Rb, tb, sb = R[b], t[b], float(s[b])
            inl = ov(Rb[None], tb[None], np.array([sb]))[0] > thr
            if inl.sum() < 2: continue
            a_ = (dq[inl], fq[inl], dr[inl], fr[inl]); qi = qr[inl]
            out = {"start": (Rb, tb, sb), "gt": (d["Rg"], tg, d["sg"])}
            for k in KS:
                out[f"lat_raw_{k}"] = lat(*a_, Rb, tb, sb, k, False, c, L)
                out[f"lat_norm_{k}"] = lat(*a_, Rb, tb, sb, k, True, c, L)
            out["gn_g24"] = gn(*a_, c, L, Rb, tb, sb, 10); out["gn_g24_50"] = gn(*a_, c, L, Rb, tb, sb, 50)
            out["l2_cf"] = RA.refit("l2_cf", *a_, c, L, Rb, tb, sb)
            out["l2_cf+g24"] = gn(*a_, c, L, *out["l2_cf"], 10)
            for a, (Ra, ta, sa) in out.items():
                E[a].append([S.rot_err(np.asarray(Ra), d["Rg"]), abs(float(sa) / d["sg"] - 1) * 100,
                             float(np.linalg.norm(np.asarray(ta) - tg)) / d["ext"] * 100,
                             g24_cost(*a_[:3], qi, c, L, np.asarray(Ra), np.asarray(ta), float(sa)), int(inl.sum()), sd])
        for a, e in E.items():
            if e: e = np.array(e); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
        res["seeds"] = {a: E[a] for a in E}   # every seed, for cost comparisons on the SAME start
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    ok = lambda e: e[0] < 5 and e[1] < 10
    out = []
    for cell in ("scannetpp", "space", "spires", "ALL"):
        rows = []
        for cl in (("scannetpp", "space", "spires") if cell == "ALL" else (cell,)):
            rr = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/{cl}__*.json"))]
            if cl == "spires": rr = [r for r in rr if Q[r["pid"]] >= 0.05]
            rows += [r for r in rr if r["arms"]]
        if not rows: continue
        out.append(f"== {cell} n {len(rows)}   strict | rot<5 | med e_R e_s% e_t% (median seed) | G24 cost/inlier: median over ALL seeds, "
                   f"and share of seeds where the arm's cost < lat_raw_3's")
        for a in ["start", "gt"] + ARMS:
            e = np.array([r["arms"][a] for r in rows])
            cs = np.array([x[3] for r in rows for x in r["seeds"][a]])
            c3 = np.array([x[3] for r in rows for x in r["seeds"]["lat_raw_3"]])
            out.append(f"   {a:<11} {sum(ok(x) for x in e):5d} | {int((e[:, 0] < 5).sum()):5d} | {np.median(e[:, 0]):5.2f} {np.median(e[:, 1]):5.2f} "
                       f"{np.median(e[:, 2]):5.2f} | {np.median(cs):.5f}  lower {np.mean(cs < c3 - 1e-12):.2f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--subset", type=int, default=150)
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    import scoring_adaptive as A
    jobs = []
    for cell in ("spires", "space", "scannetpp"):
        dd, cap = A.CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        if cell == "scannetpp":   # a seeded subset of the refit_ablation ScanNet++ pairs
            keep = sorted(os.path.basename(f)[len("scannetpp__"):-5] for f in glob.glob(f"{R0}/evaluation/refit_ablation/pairs/scannetpp__*.json"))
            keep = set(np.random.default_rng(0).choice(keep, min(a.subset, len(keep)), replace=False))
            fs = [f for f in fs if os.path.basename(f)[:-4] in keep]
        jobs += [(f, cap, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 50 == 0: print(i, len(jobs), flush=True)
    summary()
