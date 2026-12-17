#!/usr/bin/env python3
"""Hypothesis SCORING ablation on the 15% GT oracle: is G(2,4) whole-line scoring better than scoring direction and foot
point separately?  Same correspondences as research/studies/unified_ref/oracle15.py (GT after the cap + random wrong to
15%), same hypotheses as the shipped C2 solver (lib internals, nsamp 3000, skew 0.3, topk = all), same refit (3 alternating
G(2,4) steps on the inlier set); ONLY the inlier test changes, in the selection AND the refit set.
Under a hypothesis (R, t, s) the query line becomes (v, p) = (R dq, foot of s R fq + t); reference (dr, fr).
  g24_<thr>        ours: overlap > thr (1.984 = default, 1.9995 = Spires best)
  box_a<deg>_f<%>  angle(v, +-dr) < a  AND  |p - fr| < f% of the reference extent
  ell_a<deg>_f<%>  (|v - sg dr| / (2 sin(a/2)))^2 + (|p - fr| / f%)^2 < 1, sg = sign(v.dr) (sign fixed per match by the
                   hypothesis) -- the L2 direction residual with no sign ambiguity, one combined residual.  (Thresholding
                   |v - sg dr| alone = thresholding the angle, 2 sin(theta/2), so the separate L2 arm IS the box arm.)
Reference extent = bounding-box diagonal of the reference map's segment endpoints (metric reference: a fixed fraction).
11 seeds, median-rotation seed per pair and arm.  Per-pair JSON in OUT/pairs/ (a killed run resumes).
    python scoring_ablation.py run --procs 14      python scoring_ablation.py summary
"""
import argparse, glob, json, os, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = f"{R0}/evaluation/scoring_ablation"
CELLS = {"scannetpp": ("pairs_crease_full", 3200), "spires": ("spires_shipped", 4000), "space": ("space_new", 4000)}
ANG = (1, 2, 5, 10, 15, 20, 30); FOOT = (0.5, 1, 2, 5, 10, 20)   # widened 2026-12-11: the best box/ell sat on the a10 edge
ARMS = ["g24_1.984", "g24_1.9995"] + [f"{k}_a{a}_f{f}" for k in ("box", "ell") for a in ANG for f in FOOT]
INLIER, NSAMP, SEEDS = 0.15, 3000, 11


def corr(f, cap):
    """oracle15.one's correspondence set, exactly."""
    import grass_minimal as G
    pid = os.path.basename(f)[:-4]; g = np.load(f)
    Q, L = np.hstack([g['q1'], g['q2']]).astype(float), np.hstack([g['r1'], g['r2']]).astype(float)
    qi, ri = np.asarray(g['qi'], int), np.asarray(g['ri'], int)
    Pq, Pr = G.segments_to_plucker(Q[:, :3], Q[:, 3:6]), G.segments_to_plucker(L[:, :3], L[:, 3:6])
    kq, kr = G.cap_idx(len(Pq), f'{pid}|q', cap), G.cap_idx(len(Pr), f'{pid}|r', cap)
    mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq)); mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
    Gc = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int); Gc = Gc[(Gc >= 0).all(1)]
    if len(Gc) < 3: return pid, len(Gc), None
    rng = np.random.default_rng(zlib.crc32(f'{pid}|{cap}'.encode())); S, extra = set(map(tuple, Gc.tolist())), []
    while len(extra) < int(round(len(Gc) * (1 - INLIER) / INLIER)):
        a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
        if (a, b) not in S: extra.append((a, b)); S.add((a, b))
    C = np.r_[Gc, np.array(extra)]
    ur, iR = np.unique(C[:, 0], return_inverse=True); uq, iQ = np.unique(C[:, 1], return_inverse=True)
    P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
    ext = float(np.linalg.norm(np.r_[L[:, :3], L[:, 3:6]].max(0) - np.r_[L[:, :3], L[:, 3:6]].min(0)))
    return pid, len(Gc), dict(p_q=Pq[kq][uq], p_r=Pr[kr][ur], P=P, topk=len(C), Rg=np.asarray(g['R_gt']),
                              sg=float(g['s_gt']), ext=ext)


def hypotheses(p_q, p_r, prob, topk, seed):
    """solve_sim3's candidates and C2 hypotheses, verbatim (lib.sim3_solver)."""
    from solver_legacy import _dir_foot, _procrustes, _solve_ts, _pair_cost
    from solver_legacy import _observable
    k = min(topk, prob.size)
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:]); ir, iq = np.divmod(flat, prob.shape[1])
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq); dr, fr = _dir_foot(Lr); mq, mr = Lq[:, :3], Lr[:, :3]
    T = np.random.default_rng(seed).integers(0, k, (NSAMP, 2)); T = T[T[:, 0] != T[:, 1]]
    T = T[_observable(dq, T, 0.3) & _observable(dr, T, 0.3)]
    C = (dq, fq, dr, fr)
    if len(T) == 0: return C, None
    D = dq[T]; Rpp = _procrustes(D, dr[T]); Rpm = _procrustes(D * np.array([1.0, -1.0])[None, :, None], dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    R = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm]); TT = np.concatenate([T, T, T, T])
    t, s = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], R)
    ok = np.isfinite(t).all(1) & np.isfinite(s)
    cost = np.where(ok, _pair_cost(dq[TT], fq[TT], dr[TT], fr[TT], R, np.where(ok[:, None], t, 0.0),
                                   np.where(ok, s, 1.0)), np.inf).reshape(4, -1)
    fam_m = np.minimum(cost[2], cost[3]) < np.minimum(cost[0], cost[1])
    ok &= np.concatenate([~fam_m, ~fam_m, fam_m, fam_m])
    if not ok.any(): return C, None
    return C, (R[ok], t[ok], s[ok])


def residuals(C, R, t, s, ext):
    """(H, K) float32: overlap, angle (deg, sign-free), sign-aligned L2 dir residual, foot distance / extent."""
    from solver_legacy import _transform, _basis
    dq, fq, dr, fr = C
    v, p = _transform(dq, fq, R, t, s)                                         # (H, K, 3)
    Yr = _basis(dr, fr)
    ov = ((np.swapaxes(_basis(v, p), -1, -2) @ Yr) ** 2).sum((-2, -1))
    c = (v * dr).sum(-1)
    sgn = np.where(c < 0, -1.0, 1.0)
    l2 = np.linalg.norm(v - sgn[..., None] * dr, axis=-1)
    ang = np.degrees(np.arccos(np.clip(np.abs(c), 0, 1)))
    fd = np.linalg.norm(p - fr, axis=-1) / ext
    return [x.astype(np.float32) for x in (ov, ang, l2, fd)]


def masks(arm, ov, ang, l2, fd):
    k = arm.split("_")
    if k[0] == "g24": return ov > float(k[1])
    a, f = float(k[1][1:]), float(k[2][1:]) / 100
    if k[0] == "box": return (ang < a) & (fd < f)
    return (l2 / (2 * np.sin(np.radians(a) / 2))) ** 2 + (fd / f) ** 2 < 1


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def one(job):
    f, cap, cell = job
    pid = os.path.basename(f)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo):
        r = json.load(open(fo))
        if not r["arms"] or all(x in r["arms"] for x in ARMS): return r   # recompute pairs from an older, narrower grid
    from solver_legacy import _refit, _basis
    pid, ngt, d = corr(f, cap)
    res = dict(cell=os.path.basename(os.path.dirname(f)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        E = {a: [] for a in ARMS}
        for sd in range(SEEDS):
            C, H = hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C; Yr = _basis(dr, fr)
            cnt = {a: np.zeros(len(R), int) for a in ARMS}
            for lo in range(0, len(R), 512):                                    # chunked over hypotheses
                sl = slice(lo, lo + 512)
                rr = residuals(C, R[sl], t[sl], s[sl], d["ext"])
                for a in ARMS: cnt[a][sl] = masks(a, *rr).sum(1)
            for a in ARMS:
                b = int(np.argmax(cnt[a]))                                      # most inliers, first on ties
                Rb, tb, sb = R[b], t[b], float(s[b])
                inl = masks(a, *residuals(C, Rb[None], tb[None], np.array([sb]), d["ext"]))[0]
                # refit = shipped _refit with this arm's inlier set (3 alternating G(2,4) steps)
                from solver_legacy import _alternation_step
                for _ in range(3):
                    st = _alternation_step(dq[inl], fq[inl], dr[inl], fr[inl], Rb, tb, sb, 1e3) if inl.sum() >= 2 else None
                    if st is None: break
                    Rb, tb, sb = st
                E[a].append([rot_err(np.asarray(Rb), d["Rg"]), abs(float(sb) / d["sg"] - 1) * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))]
    rows = [r for r in rows if r["group"] != "spires" or Q[r["pid"]] >= 0.05]
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    r5 = lambda e: e is not None and e[0] < 5
    out = []
    for g in ("scannetpp", "spires", "space", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        if not rs: continue
        sc = {a: (sum(ok(r["arms"].get(a)) for r in rs), sum(r5(r["arms"].get(a)) for r in rs)) for a in ARMS}
        ref = max(("g24_1.984", "g24_1.9995"), key=lambda a: sc[a])
        out.append(f"== {g} (n {len(rs)}; GT>=3 {sum(bool(r['arms']) for r in rs)})")
        for kind in ("g24", "box", "ell"):
            best = max((a for a in ARMS if a.startswith(kind)), key=lambda a: sc[a])
            x = [ok(r["arms"].get(ref)) for r in rs]; y = [ok(r["arms"].get(best)) for r in rs]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            out.append(f"  best {kind:4s} {best:16s} strict {sc[best][0]:4d} rot<5 {sc[best][1]:4d}   vs {ref} +{up}/-{dn} "
                       f"p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f}")
        for kind in ("box", "ell"):
            out.append(f"  {kind} grid strict (rows angle deg {ANG}, cols foot % {FOOT}):")
            for a in ANG:
                out.append("    a%-3g " % a + " ".join(f"{sc[f'{kind}_a{a}_f{f}'][0]:5d}" for f in FOOT))
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary", "check"])
    ap.add_argument("--procs", type=int, default=14); ap.add_argument("--cells", default="scannetpp,spires,space")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        d, cap = CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*/*.npz"))
        jobs += [(f, cap, cell) for f in fs]
    if a.mode == "check":   # parity of the g24 arm with the shipped solver on a few pairs (vs evaluation/solver_c2/o15)
        jobs = [j for j in jobs if j[2] == "spires"][:12]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 100 == 0: print(i, len(jobs), flush=True)
    if a.mode != "check": summary()
