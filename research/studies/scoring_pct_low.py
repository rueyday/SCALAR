#!/usr/bin/env python3
"""LOW percentiles, NORMALISED score only (Ruey 2026-12-11: "try it, and try it on normalize only"); copy of scoring_pct.py.
Inlier threshold as a PERCENTILE of each solve's own residuals (Ruey 2026-12-11), no fixed threshold, no kappa.
Per solve: r = 4 - 2 * overlap for every (hypothesis, correspondence); tau = its p-th percentile; inlier = r < tau.
  pct_raw_p<p>    ours (raw G(2,4), feet from the origin, as shipped)
  pct_norm_p<p>   normalised feet: q / max|q| from the reference least-squares centre (kappa = 1, scoring_g24norm.py)
Everything else = scoring_ablation.py / scoring_adaptive.py (15% oracle, C2 hypotheses nsamp 3000, most inliers, refit 3
alternating G(2,4) steps on the arm's inliers, 11 seeds, median-rotation seed).
    python scoring_pct_low.py run [--cells ...] [--procs P]     python scoring_pct_low.py summary"""
import argparse, glob, json, os, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
import scoring_adaptive as A
OUT = f"{R0}/evaluation/scoring_pct_low"
PCT = (0.02, 0.05, 0.1, 0.25)
KINDS = ("norm",)
ARMS = [f"pct_{k}_p{p}" for k in KINDS for p in PCT]


def resid(C, R, t, s, c, Lmax):
    """(2, H, K) residual 4 - 2 overlap: raw and normalised (kappa 1)."""
    from lib.sim3_solver import _transform, _basis
    dq, fq, dr, fr = C
    v, p = _transform(dq, fq, R, t, s)
    raw = 4 - 2 * ((np.swapaxes(_basis(v, p), -1, -2) @ _basis(dr, fr)) ** 2).sum((-2, -1))
    pc = (p - c) - v * ((p - c) * v).sum(-1, keepdims=True)
    qr = (fr - c) - dr * ((fr - c) * dr).sum(-1, keepdims=True)
    nrm = 4 - 2 * ((np.swapaxes(_basis(v, pc / Lmax), -1, -2) @ _basis(dr, qr / Lmax)) ** 2).sum((-2, -1))
    return raw.astype(np.float32), nrm.astype(np.float32)


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from lib.sim3_solver import _alternation_step
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        c, Lmax = A.ref_frame(fpath, cap)
        E = {a: [] for a in ARMS}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C
            RR = [np.empty((len(R), len(dq)), np.float32) for _ in range(2)]
            for lo in range(0, len(R), 512):
                sl = slice(lo, lo + 512); a_, b_ = resid(C, R[sl], t[sl], s[sl], c, Lmax); RR[0][sl] = a_; RR[1][sl] = b_
            for ki, kind in ((1, "norm"),):
                taus = np.percentile(RR[ki], PCT)
                for p, tau in zip(PCT, taus):
                    a = f"pct_{kind}_p{p}"
                    b = int(np.argmax((RR[ki] < tau).sum(1))); Rb, tb, sb = R[b], t[b], float(s[b])
                    inl = resid(C, Rb[None], tb[None], np.array([sb]), c, Lmax)[ki][0] < tau
                    for _ in range(3):
                        st = _alternation_step(dq[inl], fq[inl], dr[inl], fr[inl], Rb, tb, sb, 1e3) if inl.sum() >= 2 else None
                        if st is None: break
                        Rb, tb, sb = st
                    E[a].append([S.rot_err(np.asarray(Rb), d["Rg"]), abs(float(sb) / d["sg"] - 1) * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    out = []
    for cell in ("spires", "space", "scannetpp"):
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/{cell}__*.json"))]
        if cell == "spires": rows = [r for r in rows if Q[r["pid"]] >= 0.05]
        if not rows: continue
        ours = {r["pid"]: r["arms"].get(A.OURS[cell]) for r in json.load(open(f"{R0}/evaluation/solver_c2/gate_tune/{cell}.json"))}
        out.append(f"== {cell} n {len(rows)}; ours fixed threshold ({A.OURS[cell]}) strict {sum(ok(ours[r['pid']]) for r in rows)}")
        for kind in KINDS:
            out.append(f"  {kind:4s} percentile " + "  ".join(f"p{p}: {sum(ok(r['arms'].get(f'pct_{kind}_p{p}')) for r in rows)}" for p in PCT))
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=10); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        dd, cap = A.CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        jobs += [(f, cap, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 100 == 0: print(i, len(jobs), flush=True)
    summary()
