#!/usr/bin/env python3
"""REFIT ablation under the median-normalised G(2,4) scoring (Ruey 2026-12-11: "the only thing left to test is our latent refit,
a few other ideas to test against: pure L2 refit, Gauss-Newton along G(2,4) directly").
Fixed: 15% GT oracle correspondences, C2 hypotheses (nsamp 3000, skew 0.3), winner = most inliers with the normalised score
(feet from the reference least-squares centre c, divided by L = median |q| of the reference; kappa 1), per-cell threshold
(ScanNet++ 1.97, space 1.965, Spires 1.987); inlier set = the winner's inliers, collected ONCE. Only the refit differs:
  none        the winner as is
  lat_raw     3 closed-form alternating G(2,4) steps in raw coordinates (the shipped refit; sx_max 1e3)
  lat_norm    the same 3 steps in the normalised frame (reference feet (f - c) / L; sx_max off)
  l2_cf       closed-form L2: Kabsch on the sign-aligned inlier directions, then (t, s) least squares on the moments
              m_r = s R m_q + t x R d_q, in the normalised frame (the minimal solver's formulas on all inliers)
  l2_gn       Levenberg-Marquardt on the L2 residuals [R d_q - sg d_r ; foot_N(query) - foot_N(ref)], sg fixed by the winner
  gn_g24      Levenberg-Marquardt on the G(2,4) projection residuals vec(P_q - P_r) (sum = sum (4 - 2 overlap)), normalised frame
  gn_g24_raw  the same in raw coordinates
LM: 7 parameters (rotation increment, translation, log scale) in the normalised frame (raw for gn_g24_raw), central-difference
Jacobian, <= 10 iterations, Marquardt damping.  11 seeds, median-rotation seed per pair and arm.  Errors: rotation (deg), scale
(%), translation (% of the reference extent).  Per-pair JSON in OUT/pairs/ (a killed run resumes).
    python refit_ablation.py run [--cells ...] [--procs P]        python refit_ablation.py summary
"""
import argparse, glob, json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = os.environ.get("REFIT_OUT", f"{R0}/evaluation/refit_ablation")
THR = {"scannetpp": 1.97, "space": 1.965, "spires": 1.987}
ARMS = ("none", "lat_raw", "lat_norm", "l2_cf", "l2_gn", "gn_g24", "gn_g24_raw")


def rodrigues(w):
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    from solver_legacy import _skew
    K = _skew(w / np.where(th[..., 0] > 1e-12, th[..., 0], 1.0))
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def to_frame(R, t, s, c, L):       # raw pose (query raw -> reference raw) -> pose into the normalised reference frame
    return R, (t - c) / L, s / L


def from_frame(R, t, s, c, L):
    return R, t * L + c, s * L


def perp_foot(p, d):
    return p - d * (p * d).sum(-1, keepdims=True)


def basis(d, f):
    from solver_legacy import _basis
    return _basis(d, f)


def lm(res, R, t, s, iters=10):
    """minimise ||res(R, t, s)||^2 over x -> exp(w) R, t + tau, s e^sig; res takes stacked poses (H,...) -> (H, M)."""
    lam, eps = 1e-3, 1e-6
    def poses(X):
        return rodrigues(X[:, :3]) @ R[None], t[None] + X[:, 3:6], s * np.exp(X[:, 6])
    r0 = res(*poses(np.zeros((1, 7))))[0]; c0 = float(r0 @ r0)
    for _ in range(iters):
        X = np.zeros((14, 7)); X[np.arange(7), np.arange(7)] = eps; X[7 + np.arange(7), np.arange(7)] = -eps
        rr = res(*poses(X)); J = ((rr[:7] - rr[7:]) / (2 * eps)).T                       # (M, 7)
        A = J.T @ J; g = J.T @ r0
        for _ in range(8):
            try: dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError: lam *= 10; continue
            Rn, tn, sn = poses(dx[None]); r1 = res(Rn, tn, sn)[0]; c1 = float(r1 @ r1)
            if np.isfinite(c1) and c1 < c0: break
            lam *= 10
        else:
            break
        R, t, s = Rn[0], tn[0], float(sn[0]); conv = c0 - c1 < 1e-10 * max(c0, 1e-30)
        r0, c0, lam = r1, c1, max(lam / 3, 1e-9)
        if conv: break
    return R, t, float(s)


def refit(arm, dq, fq, dr, fr, c, L, R, t, s):
    from solver_legacy import _transform, _procrustes, _solve_ts
    from solver_legacy import _alternation_step
    qr = perp_foot(fr - c, dr) / L                            # reference feet in the normalised frame
    if arm == "none": return R, t, s
    if arm == "lat_raw":
        for _ in range(3):
            st = _alternation_step(dq, fq, dr, fr, R, t, s, 1e3)
            if st is None: break
            R, t, s = st
        return R, t, float(s)
    if arm == "lat_norm":
        Rn, tn, sn = to_frame(R, t, s, c, L)
        for _ in range(3):
            st = _alternation_step(dq, fq, dr, qr, Rn, tn, sn)
            if st is None: break
            Rn, tn, sn = st
        return from_frame(Rn, tn, float(sn), c, L)
    if arm == "l2_cf":
        sg = np.where((dq @ R.T * dr).sum(-1) < 0, -1.0, 1.0)[:, None]
        Rn = _procrustes((dq * sg)[None], dr[None])
        tn, sn = _solve_ts(dq[None], np.cross(fq, dq)[None], dr[None], np.cross(qr, dr)[None], Rn)
        if not (np.isfinite(tn).all() and np.isfinite(sn).all()): return R, t, s
        return from_frame(Rn[0], tn[0], float(sn[0]), c, L)
    if arm in ("l2_gn", "gn_g24", "gn_g24_raw"):
        if arm == "gn_g24_raw": cc, LL, ref_f = np.zeros(3), 1.0, fr
        else: cc, LL, ref_f = c, L, qr
        Rn, tn, sn = to_frame(R, t, s, cc, LL)
        if arm == "l2_gn":
            sg = np.where((dq @ R.T * dr).sum(-1) < 0, -1.0, 1.0)[None, :, None]
            def res(Rh, th, sh):
                v, p = _transform(dq, fq, Rh, th, np.asarray(sh, float))
                return np.concatenate([(v - sg * dr[None]).reshape(len(Rh), -1), (p - ref_f[None]).reshape(len(Rh), -1)], 1)
        else:
            Pr = basis(dr, ref_f); Pr = Pr @ np.swapaxes(Pr, -1, -2)
            def res(Rh, th, sh):
                Y = basis(*_transform(dq, fq, Rh, th, np.asarray(sh, float)))
                return (Y @ np.swapaxes(Y, -1, -2) - Pr[None]).reshape(len(Rh), -1)
        Rn, tn, sn = lm(res, Rn, tn, sn)
        return from_frame(Rn, tn, sn, cc, LL)
    raise ValueError(arm)


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S, scoring_g24norm2 as N
    from solver_legacy import _transform
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={}, ms={a: 0.0 for a in ARMS})
    if d is not None:
        tg = np.asarray(np.load(fpath)["t_gt"], float).ravel()
        c, Ls = N.ref_lengths(fpath, cap); L = Ls["med"]; thr = THR[cell]
        E = {a: [] for a in ARMS}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C
            qr = perp_foot(fr - c, dr) / L; Yr = basis(dr, qr)
            def ov(Rh, th, sh):
                v, p = _transform(dq, fq, Rh, th, sh)
                return ((np.swapaxes(basis(v, perp_foot(p - c, v) / L), -1, -2) @ Yr) ** 2).sum((-2, -1))
            cnt = np.concatenate([(ov(R[lo:lo + 512], t[lo:lo + 512], s[lo:lo + 512]) > thr).sum(1) for lo in range(0, len(R), 512)])
            b = int(np.argmax(cnt)); Rb, tb, sb = R[b], t[b], float(s[b])
            inl = ov(Rb[None], tb[None], np.array([sb]))[0] > thr
            for a in ARMS:
                t0 = time.perf_counter()
                if inl.sum() >= 2: Ra, ta, sa = refit(a, dq[inl], fq[inl], dr[inl], fr[inl], c, L, Rb, tb, sb)
                else: Ra, ta, sa = Rb, tb, sb
                res["ms"][a] += (time.perf_counter() - t0) * 1e3 / S.SEEDS
                E[a].append([S.rot_err(np.asarray(Ra), d["Rg"]), abs(float(sa) / d["sg"] - 1) * 100,
                             float(np.linalg.norm(np.asarray(ta) - tg)) / d["ext"] * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def sign_p(w, l):
    from scipy.stats import binomtest
    return binomtest(w, w + l).pvalue if w + l else 1.0


def summary():
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    ok = lambda e: e[0] < 5 and e[1] < 10
    out = []
    tot = {a: [0, 0] for a in ARMS}; allrows = []
    for cell in ("scannetpp", "space", "spires"):
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/{cell}__*.json"))]
        if cell == "spires": rows = [r for r in rows if Q[r["pid"]] >= 0.05]
        rows = [r for r in rows if r["arms"]]
        if not rows: continue
        allrows += rows
        out.append(f"== {cell} n {len(rows)} (thr {THR[cell]})   strict | rot<5 | vs lat_raw strict +/- p | med e_R e_s% e_t% on strict-by-all | ms/refit")
        both = [r for r in rows if all(ok(r["arms"][a]) for a in ARMS)]
        for a in ARMS:
            st = [ok(r["arms"][a]) for r in rows]; r5 = sum(r["arms"][a][0] < 5 for r in rows)
            w = sum(x and not ok(r["arms"]["lat_raw"]) for x, r in zip(st, rows)); l = sum(ok(r["arms"]["lat_raw"]) and not x for x, r in zip(st, rows))
            E = np.array([r["arms"][a] for r in both]) if both else np.full((1, 3), np.nan)
            out.append(f"   {a:<11} {sum(st):5d} | {r5:5d} | +{w:<3d}/-{l:<3d} p {sign_p(w, l):.3f} | {np.median(E[:, 0]):5.2f} {np.median(E[:, 1]):5.2f} {np.median(E[:, 2]):5.2f}"
                       f"  (n {len(both)}) | {np.median([r['ms'][a] for r in rows]):6.2f}")
            tot[a][0] += sum(st); tot[a][1] += r5
    out.append("== ALL n %d: " % len(allrows) + "  ".join(f"{a} {tot[a][0]}/{tot[a][1]}" for a in ARMS) + "   (strict/rot<5)")
    for a in ARMS:
        w = sum(ok(r["arms"][a]) and not ok(r["arms"]["lat_raw"]) for r in allrows); l = sum(ok(r["arms"]["lat_raw"]) and not ok(r["arms"][a]) for r in allrows)
        out.append(f"   ALL {a:<11} vs lat_raw strict +{w}/-{l} p {sign_p(w, l):.3f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    import scoring_adaptive as A
    jobs = []
    for cell in a.cells.split(","):
        dd, cap = A.CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        if cell == "scannetpp":   # the 448-pair subset of the scoring study (evaluation/scoring_g24norm2_rms/)
            keep = {os.path.basename(f)[len("scannetpp__"):-5] for f in glob.glob(f"{R0}/evaluation/scoring_g24norm2_rms/pairs/scannetpp__*.json")}
            fs = [f for f in fs if os.path.basename(f)[:-4] in keep]
        jobs += [(f, cap, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 50 == 0: print(i, len(jobs), flush=True)
    summary()
