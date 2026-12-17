#!/usr/bin/env python3
"""EXACT latent alternation on G(2,4) (Ruey 2026-12-11: "the latent alternation has more clean property than Gauss-Newton on
G(2,4), can you see if you can match their performance?").
The shipped alternation approximates the reference DIRECTION vector [d_r; 0] by [u; 0] only (cost term 1 - (u.d_r)^2), dropping
the [z; 1] part of the query subspace span{[u; 0], [z; 1]} (u = R d_q, z = s R f_q + t): an upper bound on the G(2,4) cost.
Exact version: BOTH reference basis vectors e1 = [d_r; 0], e2 = [y; eta] (y = eta f_r, eta = 1/sqrt(1 + |f_r|^2), orthonormal)
get a latent point in the query subspace, a [u; 0] + g [z; 1], with the closed form
    g = (z_perp . w_perp + omega) / (|z_perp|^2 + 1),  a = u . (w - g z)     for target [w; omega]  (perp = orthogonal to u)
i.e. query-frame point x = (a / s) d_q + g f_q.  Block 2 = weighted similarity Procrustes over the 2L points
    min_{s,R,t} sum_k |w_k - s R x_k - g_k t|^2    (t = g-weighted centroids, Umeyama on the centred points).
min over the latents = sum (2 - overlap) exactly -> monotone descent on the true G(2,4) cost, GT an exact fixed point.
Same harness as refit_converge.py (winner + fixed inliers under the median-normalised score; 467 pairs).
    python refit_exact.py test      python refit_exact.py run [--procs P]      python refit_exact.py summary
"""
import argparse, glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
import refit_ablation as RA, refit_converge as RC
OUT = f"{R0}/evaluation/refit_exact"
KX = (1, 3, 5, 10, 20)
KL = (1, 3, 5, 10)   # closed-form L2 start, then the exact alternation (Ruey: "L2 initialise then Gauss-Newton is the best")
ARMS = ["lat_raw_3", "lat_norm_10"] + [f"latx_norm_{k}" for k in KX] + ["gn_g24", "l2_cf", "l2_cf+gn"] + [f"l2_cf+latx_{k}" for k in KL]


def exact_step(dq, fq, dr, fr, R, t, s):
    """one exact alternating step (single problem, L lines; fr = perpendicular reference feet in the working frame)."""
    eta = 1.0 / np.sqrt(1.0 + (fr * fr).sum(-1)); y = eta[:, None] * fr
    u = dq @ R.T; z = s * (fq @ R.T) + t
    perp = lambda a: a - u * (u * a).sum(-1, keepdims=True)
    zp = perp(z); den = (zp * zp).sum(-1) + 1.0
    X, W, G = [], [], []
    for w, om in ((dr, 0.0), (y, eta)):
        g = ((zp * perp(w)).sum(-1) + om) / den
        a = (u * (w - g[:, None] * z)).sum(-1)
        X.append(dq * (a / s)[:, None] + g[:, None] * fq); W.append(w); G.append(g)
    X, W, G = np.concatenate(X), np.concatenate(W), np.concatenate(G)
    H = (G * G).sum()
    if H < 1e-12: return None
    mux = (G[:, None] * X).sum(0) / H; muy = (G[:, None] * W).sum(0) / H
    xa = X - G[:, None] * mux; ya = W - G[:, None] * muy
    U, S, Vt = np.linalg.svd(ya.T @ xa)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    Rn = U @ D @ Vt; Sx = (xa * xa).sum()
    if Sx <= 0: return None
    sn = float(np.clip((S * np.diag(D)).sum() / Sx, 1e-3, 1e3)); tn = muy - sn * Rn @ mux
    if not (np.isfinite(Rn).all() and np.isfinite(tn).all()): return None
    return Rn, tn, sn


def latx(dq, fq, dr, fr, R, t, s, k, c, L):
    qr = RA.perp_foot(fr - c, dr) / L; R, t, s = RA.to_frame(R, t, s, c, L)
    for _ in range(k):
        st = exact_step(dq, fq, dr, qr, R, t, s)
        if st is None: break
        R, t, s = st
    return RA.from_frame(R, t, float(s), c, L)


def test():
    """cost identity, monotone descent and the GT fixed point on synthetic lines."""
    rng = np.random.default_rng(0); from scipy.spatial.transform import Rotation as Rot
    L = 60; dq = rng.normal(size=(L, 3)); dq /= np.linalg.norm(dq, axis=1, keepdims=True)
    fq = RA.perp_foot(rng.normal(size=(L, 3)) * 2, dq)
    Rg = Rot.random(random_state=1).as_matrix(); sg, tg = 1.7, np.array([0.3, -0.5, 0.8])
    dr = dq @ Rg.T; fr = RA.perp_foot(sg * fq @ Rg.T + tg, dr)
    c0, L0 = np.zeros(3), 1.0
    print("GT fixed point:", [np.abs(a - b).max() for a, b in zip(exact_step(dq, fq, dr, fr, Rg, tg, sg), (Rg, tg, sg))])
    dr2 = dr + 0.05 * rng.normal(size=dr.shape); dr2 /= np.linalg.norm(dr2, axis=1, keepdims=True)
    fr2 = RA.perp_foot(fr + 0.05 * rng.normal(size=fr.shape), dr2)
    R, t, s = Rot.from_rotvec([0.1, -0.05, 0.08]).as_matrix() @ Rg, tg + 0.2, sg * 1.15
    cs = []
    for _ in range(30):
        cs.append(RC.g24_cost(dq, fq, dr2, fr2, c0, L0, R, t, s)); R, t, s = exact_step(dq, fq, dr2, fr2, R, t, s)
    gn = RC.gn(dq, fq, dr2, fr2, c0, L0, Rot.from_rotvec([0.1, -0.05, 0.08]).as_matrix() @ Rg, tg + 0.2, sg * 1.15, 50)
    print("cost per step:", np.round(cs[:6], 6), "... step 30", round(cs[-1], 6), " monotone:", bool(np.all(np.diff(cs) <= 1e-12)))
    print("GN minimum:", round(RC.g24_cost(dq, fq, dr2, fr2, c0, L0, *gn), 6))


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
        E = {a: [] for a in ARMS}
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
            out = {"lat_raw_3": RC.lat(*a_, Rb, tb, sb, 3, False, c, L), "lat_norm_10": RC.lat(*a_, Rb, tb, sb, 10, True, c, L),
                   "gn_g24": RC.gn(*a_, c, L, Rb, tb, sb, 10), "l2_cf": RA.refit("l2_cf", *a_, c, L, Rb, tb, sb)}
            for k in KX: out[f"latx_norm_{k}"] = latx(*a_, Rb, tb, sb, k, c, L)
            out["l2_cf+gn"] = RC.gn(*a_, c, L, *out["l2_cf"], 10)
            for k in KL: out[f"l2_cf+latx_{k}"] = latx(*a_, *out["l2_cf"], k, c, L)
            for a, (Ra, ta, sa) in out.items():
                E[a].append([S.rot_err(np.asarray(Ra), d["Rg"]), abs(float(sa) / d["sg"] - 1) * 100,
                             float(np.linalg.norm(np.asarray(ta) - tg)) / d["ext"] * 100,
                             RC.g24_cost(*a_[:3], qi, c, L, np.asarray(Ra), np.asarray(ta), float(sa)), int(inl.sum()), sd])
        for a, e in E.items():
            if e: e = np.array(e); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
        res["seeds"] = E
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    ok = lambda e: e[0] < 5 and e[1] < 10
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))]
    rows = [r for r in rows if r["arms"] and (r["group"] != "spires" or Q[r["pid"]] >= 0.05)]
    out = [f"== ALL n {len(rows)}   strict | rot<5 | med e_R e_s% e_t% | G24 cost/inlier median over all seeds, share of seeds with cost <= gn_g24's + 1e-6 | vs gn_g24 strict"]
    for cell in ("scannetpp", "space", "spires", None):
        rr = [r for r in rows if cell is None or r["group"] == cell]
        if cell: out.append(f"-- {cell} n {len(rr)}")
        for a in ARMS:
            e = np.array([r["arms"][a] for r in rr]); cs = np.array([x[3] for r in rr for x in r["seeds"][a]])
            cg = np.array([x[3] for r in rr for x in r["seeds"]["gn_g24"]])
            w = sum(ok(r["arms"][a]) and not ok(r["arms"]["gn_g24"]) for r in rr); l = sum(ok(r["arms"]["gn_g24"]) and not ok(r["arms"][a]) for r in rr)
            out.append(f"   {a:<12} {sum(ok(x) for x in e):4d} | {int((e[:, 0] < 5).sum()):4d} | {np.median(e[:, 0]):5.2f} {np.median(e[:, 1]):5.2f} {np.median(e[:, 2]):5.2f}"
                       f" | {np.median(cs):.5f} {np.mean(cs <= cg + 1e-6):.2f} | +{w}/-{l} p {binomtest(w, w + l).pvalue if w + l else 1:.2f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["test", "run", "summary"]); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    if a.mode == "test": test(); sys.exit()
    if a.mode == "summary": summary(); sys.exit()
    import scoring_adaptive as A
    keep = {os.path.basename(f)[:-5] for f in glob.glob(f"{R0}/evaluation/refit_converge/pairs/*.json")}   # the same 500 pairs
    jobs = []
    for cell in ("spires", "space", "scannetpp"):
        dd, cap = A.CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        jobs += [(f, cap, cell) for f in fs if f"{cell}__{os.path.basename(f)[:-4]}" in keep]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 50 == 0: print(i, len(jobs), flush=True)
    summary()
