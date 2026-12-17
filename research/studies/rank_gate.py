#!/usr/bin/env python3
"""[rank_gate.py with the SHIPPED definition (RANK_FROB): rk<x> = sigma_min / ||J||_F > x, via lib._rank_ratio; results in
evaluation/rank_gate_frob/]
[rank_gate.py, derived from scale_gate2.py] ONE solvability check per 2-line sample instead of the skew gate (Ruey 2026-12-11:
"parallel and coplanar both don't have enough rank, so maybe we just need that one check").  Two lines give 8 constraints for 7
DOF; the constraint Jacobian loses rank iff the lines are coplanar (parallel or intersecting) iff the reciprocal product
omega = d1.m2 + d2.m1 = 0.  Each check runs on BOTH maps, each in its own frame (centre c, median line distance L of that map,
as the solver's reference frame), so it is unit-free; samples are filtered, not refilled.
  base     the shipped skew gate |d1 x d2| > 0.3 on both maps
  om<x>    |omega| / L > x on both maps, skew gate OFF
  rk<x>    sigma_min / sigma_max of the 12 x 7 constraint Jacobian (d' = d + w x d, m' = (1+sig) m + tau x d + w x m) > x,
           both maps, skew gate OFF
Below: the scale_gate2 docstring.
Scale-degeneracy PRE-FILTER on the 2-line samples, in the REFERENCE FRAME, with the shipped solver (2026-12-11: reference-frame
G(2,4) scoring, L2 + 1 exact refit).  Ruey 2026-12-11: "it'd be cleaner and reduce compute if we can filter it in advance to make
sure we have enough to constrain the transformation".
A 2-line sample fixes the scale only if its lines do not (nearly) intersect (CLAUDE.md, the degeneracy).  The earlier study
(scale_gate.py, old scoring) had no unit-free threshold (metric cm / frame-dependent sigma) and refilled the budget.  Here both
gates are measured in the reference frame (feet perp(f - c) / L, c and L exactly as the solver computes them), so they are
unit-free, and samples are FILTERED, not refilled (the draw is registration.solve_sim3's: rng(seed).integers(0, k, (nsamp, 2))),
so a gate also saves compute.
  base     no extra gate (= registration.solve_sim3; checked per solve)
  h<x>     distance of the two reference lines (common perpendicular) / L >= x
  sg<x>    sigma_min of the reference (t, s) system [-[d_r]x | m_r] (6 x 4, reference frame) >= x
           (sigma_min <= h / sqrt(2 (1 + |meeting point|^2)): also weak when the pair sits far from the centre)
15% GT oracle (scoring_ablation.corr), cell thresholds ScanNet++ 1.97 / space 1.965 / Spires 1.987, nsamp 3000, skew 0.3,
refit 1, 11 seeds, median-rotation seed; kept = share of skew-passing samples kept; ms = C++ solve time.
    python scale_gate2.py run [--procs P] [--cells ...]      python scale_gate2.py summary"""
import argparse, glob, json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = f"{R0}/evaluation/rank_gate_frob" if os.environ.get("RANK_FROB") else f"{R0}/evaluation/rank_gate"
CELLS = {"scannetpp": ("pairs_crease_full", 3200, 1.97), "spires": ("spires_shipped", 4000, 1.987), "space": ("space_new", 4000, 1.965)}
OM = () if os.environ.get("RANK_FROB") else (1e-3, 0.01, 0.03, 0.1, 0.3)
RK = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03) if os.environ.get("RANK_FROB") else (1e-4, 1e-3, 0.01, 0.03, 0.1)
ARMS = ["base"] + [f"om{x:g}" for x in OM] + [f"rk{x:g}" for x in RK]
NSAMP, SEEDS = 3000, 11


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


def frame_lines(P):
    """unit directions and frame feet (perp(f - c) / L) of every line of a map, in that map's own frame."""
    from solver_legacy import _dir_foot, _ref_frame
    d, f = _dir_foot(np.asarray(P, float)); c, L = _ref_frame(d, f)
    f = f - c
    return d, (f - d * (f * d).sum(-1, keepdims=True)) / L


def checks(d, f, T):
    """|omega| and sigma_min / sigma_max of the constraint Jacobian for samples T (n, 2) of one map in its frame."""
    from solver_legacy import _skew
    m = np.cross(f, d)
    om = np.abs((d[T[:, 0]] * m[T[:, 1]]).sum(-1) + (d[T[:, 1]] * m[T[:, 0]]).sum(-1))
    D, M = d[T], m[T]                                                    # (n, 2, 3)
    Z = np.zeros(D.shape[:2] + (3, 1)); Z3 = np.zeros(D.shape[:2] + (3, 3))
    top = np.concatenate([-_skew(D), Z3, Z], -1)                           # d rows: w
    bot = np.concatenate([-_skew(M), -_skew(D), M[..., None]], -1)         # m rows: w, tau, sigma
    J = np.concatenate([top, bot], -2).reshape(len(T), 12, 7)
    if os.environ.get("RANK_FROB"):
        from solver_legacy import _rank_ratio
        return om, _rank_ratio(d, f, T)
    sv = np.linalg.svd(J, compute_uv=False)
    return om, sv[:, -1] / sv[:, 0]


def one(job):
    f, cell = job
    pid = os.path.basename(f)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from solver_legacy import _dir_foot, _ref_frame
    from lib import _sim3_solver_cpp as CPP
    import registration
    _, cap, thr = CELLS[cell]
    pid, ngt, d = S.corr(f, cap)
    res = dict(cell=os.path.basename(os.path.dirname(f)), group=cell, pid=pid, gt=ngt, arms={}, kept={}, ms={}, parity=0)
    if d is not None:
        P = np.ascontiguousarray(d["P"]); k = min(d["topk"], P.size)
        flat = np.sort(np.argpartition(P.ravel(), -k)[-k:]); ir, iq = np.divmod(flat, P.shape[1])
        Lq, Lr = d["p_q"][iq].astype(float), d["p_r"][ir].astype(float)
        dQ, fQ = frame_lines(d["p_q"]); dR, fR = frame_lines(d["p_r"])
        dq, fq_, dr, fr_ = dQ[iq], fQ[iq], dR[ir], fR[ir]
        E = {a: [] for a in ARMS}
        for sd in range(SEEDS):
            T = np.random.default_rng(sd).integers(0, k, (NSAMP, 2))
            sk = lambda dd: np.linalg.norm(np.cross(dd[T[:, 0]], dd[T[:, 1]]), axis=-1)
            diff = T[:, 0] != T[:, 1]
            base = diff & (sk(dq) > 0.3) & (sk(dr) > 0.3)
            oq, rq = checks(dq, fq_, T); orr, rr = checks(dr, fr_, T)
            for a in ARMS:
                if a == "base": keep = base
                elif a.startswith("om"): keep = diff & (oq > float(a[2:])) & (orr > float(a[2:]))
                else: keep = diff & (rq > float(a[2:])) & (rr > float(a[2:]))
                res["kept"].setdefault(a, []).append(float(keep.sum() / max(diff.sum(), 1)))
                if not keep.any(): E[a].append([180.0, 100.0]); res["ms"].setdefault(a, []).append(0.0); continue
                t0 = time.perf_counter()
                Rm, t, s = CPP.solve_sim3(d["p_q"], d["p_r"], P, topk=k, proj_thresh=thr, refit_iters=1, rank_min=0.0,
                                          samples=np.ascontiguousarray(T[keep]))
                res["ms"].setdefault(a, []).append((time.perf_counter() - t0) * 1e3)
                if a == "rk0.001" and os.environ.get("RANK_FROB"):   # = the shipped solver at rank_min 1e-3
                    Rr, _, sr = registration.solve_sim3(d["p_q"], d["p_r"], P, topk=k, nsamp=NSAMP, proj_thresh=thr, seed=sd)
                    res["parity"] += int(np.abs(Rr - Rm).max() < 1e-9 and abs(sr / s - 1) < 1e-9)
                E[a].append([rot_err(Rm, d["Rg"]), abs(float(s) / d["sg"] - 1) * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))]
    rows = [r for r in rows if r["arms"] and (r["group"] != "spires" or Q[r["pid"]] >= 0.05)]
    ok = lambda e: e[0] < 5 and e[1] < 10
    sfail = lambda e: e[0] < 5 and e[1] >= 10
    out = [f"parity rk0.001 vs registration.solve_sim3 (RANK_FROB): {sum(r['parity'] for r in rows)} / {SEEDS * len(rows)}"]
    for g in ("scannetpp", "spires", "space", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        if not rs: continue
        out.append(f"== {g} (n {len(rs)})   strict | rot<5 | scale-fail | vs base strict | samples kept (of distinct) | C++ ms (mean)")
        for a in ARMS:
            x = [ok(r["arms"]["base"]) for r in rs]; y = [ok(r["arms"][a]) for r in rs]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            out.append(f"  {a:7s} {sum(y):5d} | {sum(r['arms'][a][0] < 5 for r in rs):5d} | {sum(sfail(r['arms'][a]) for r in rs):4d} | "
                       f"+{up}/-{dn} p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f} | "
                       f"{np.mean([np.mean(r['kept'][a]) for r in rs]):.2f} | {np.mean([np.mean(r['ms'][a]) for r in rs]):.2f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        d = CELLS[cell][0]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*/*.npz"))
        jobs += [(f, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 200 == 0: print(i, len(jobs), flush=True)
    summary()
