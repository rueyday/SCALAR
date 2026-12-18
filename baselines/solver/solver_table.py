#!/usr/bin/env python3
"""Reproduce the solver table of baselines/solver/README.md: Sim(3) estimation from 5%-inlier GT correspondences, 600 per pair.

Rows (cumulative): Naive RANSAC -> + s > 0 -> + G(2,4) inliers -> + G(2,4) GN | Ours, and Ours + certify.
  Naive RANSAC      baselines/solver/naive (C++): per 2-line sample the 4 sign hypotheses (our 2-line solve), 6D Plücker L2
                    inliers (sign-blind), L2 refit; no s > 0 test; each map in its normalised frame (mean foot, unit RMS radius)
  + s > 0           the same, hypotheses (and refit) with s <= 0 dropped
  + G(2,4) inliers  the shipped solver (registration.solve_sim3, C++) with refit_iters 0 = L2 refit only
  + G(2,4) GN       the same + 2 rounds of (re-collect the inliers, Levenberg-Marquardt / Gauss-Newton on the G(2,4) cost; numpy)
  Ours              the shipped solver (L2 refit + 2 rounds of (re-collect the inliers, one exact G(2,4) step))
  Ours + certify    Ours with the certificate sigma_min of the Sim(3) Jacobian over the inliers >= CERT_MIN (pose unchanged);
                    strict = share of the certified pairs that are strict (share certified in brackets)
Every row gets the SAME 3000 samples per seed: the solver's skew-pair draw (lib _samples, seed = 0..10).
Thresholds per cell, best strict on these pairs (an upper bound, the same rule for every row): L2 rows on L2_GRID (the
Naive RANSAC row shares + s > 0's), G(2,4) rows on G24_GRID; CERT_MIN per cell = the largest (0.05 grid) rejecting at most 1%
of the strict poses.  strict = e_R < 5 deg, e_s < 10%, e_t < 5% of the reference bounding-box diagonal; per pair the
median-rotation seed of 11; errors median / mean over pairs (each capped at 180 deg / 100% before averaging).  Time: C++, one
process on one core, median of 3 solves per pair (GN: our C++ without the exact step + the numpy GN step).

Data (parent repo, git-ignored evaluation/): evaluation/unified_ref/{pairs_crease_full, spires_shipped, space_new}/*.npz
(settled cells; Spires gated at query quality 0.05 from test_data/query_map_quality.json).  Build both C++ modules first
(baselines/solver/README.md), then
    python baselines/solver/solver_table.py run [--procs 12]     # cache + accuracy sweeps (resumable)
    taskset -c 3 python baselines/solver/solver_table.py time      # one core, nothing else running
    python baselines/solver/solver_table.py table                  # -> evaluation/solver_table/table.md
"""
import argparse, glob, json, os, sys, time, zlib
import numpy as np

R0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f"{R0}/third_party/ScalePluckerNet", f"{R0}/data_prep/common", f"{R0}/baselines/solver/naive"]
from lib import sim3_solver as L                       # noqa: E402
from registration import solve_sim3                    # noqa: E402  (C++ when built: one module per process)
from line_prep import segments_to_plucker              # noqa: E402

OUT = f"{R0}/evaluation/solver_table"
CELLS = {"scannetpp": ("pairs_crease_full", 3200), "spires": ("spires_shipped", 4000), "space": ("space_new", 4000)}
NAME = {"scannetpp": "ScanNet++", "spires": "Spires", "space": "Space"}
INLIER, K600, NSAMP, SEEDS, TSEEDS = 0.05, 600, 3000, 11, 3
L2_GRID = (0.02, 0.05, 0.08, 0.1, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26,
           0.27, 0.28, 0.29, 0.3, 0.31, 0.33, 0.35, 0.4, 0.45, 0.5)
G24_GRID = (1.92, 1.93, 1.94, 1.95, 1.96, 1.965, 1.97, 1.975, 1.98, 1.985, 1.99)
_NV = None


def naive_mod():
    global _NV
    if _NV is None:
        import _naive_ransac_cpp as M; _NV = M  # noqa: E401
    return _NV


# ---------------------------------------------------------------------------------------------------- correspondence sets
def cap_idx(n, key, cap):
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def build_pair(f, cap):
    """All GT correspondences of the capped maps + random wrong ones to 5% inliers, then a random 600 at the same GT share
    (30 correct; pairs with fewer candidates keep all).  -> dict or None (< 3 GT)."""
    pid = os.path.basename(f)[:-4]; g = np.load(f)
    Q, Rf = np.hstack([g['q1'], g['q2']]).astype(float), np.hstack([g['r1'], g['r2']]).astype(float)
    qi, ri = np.asarray(g['qi'], int), np.asarray(g['ri'], int)
    Pq, Pr = segments_to_plucker(Q[:, :3], Q[:, 3:6]), segments_to_plucker(Rf[:, :3], Rf[:, 3:6])
    kq, kr = cap_idx(len(Pq), f'{pid}|q', cap), cap_idx(len(Pr), f'{pid}|r', cap)
    mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq)); mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
    Gc = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int); Gc = Gc[(Gc >= 0).all(1)]
    if len(Gc) < 3: return None
    rng = np.random.default_rng(zlib.crc32(f'{pid}|{cap}'.encode())); S, extra = set(map(tuple, Gc.tolist())), []
    while len(extra) < int(round(len(Gc) * (1 - INLIER) / INLIER)):
        a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
        if (a, b) not in S: extra.append((a, b)); S.add((a, b))
    C = np.r_[Gc, np.array(extra)]; ng = len(Gc); sel = np.arange(len(C))
    if len(C) > K600:
        rng = np.random.default_rng(zlib.crc32(f"{pid}|k{K600}".encode())); kg = int(round(K600 * INLIER))
        sel = np.r_[rng.choice(ng, kg, replace=False), ng + rng.choice(len(C) - ng, K600 - kg, replace=False)]
    C = C[sel]
    ur, iR = np.unique(C[:, 0], return_inverse=True); uq, iQ = np.unique(C[:, 1], return_inverse=True)
    E = np.vstack([Rf[:, :3], Rf[:, 3:6]])
    return dict(p_q=Pq[kq][uq], p_r=Pr[kr][ur], cand=np.stack([iR, iQ], 1), gt=sel < ng, R_gt=np.asarray(g['R_gt'], float),
                s_gt=float(g['s_gt']), t_gt=np.asarray(g['t_gt'], float).ravel(), diag=float(np.linalg.norm(E.max(0) - E.min(0))))


def pairs():
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    out = []
    for g, (dd, _) in CELLS.items():
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        out += [(f, g) for f in fs if g != "spires" or Q.get(os.path.basename(f)[:-4], 0) >= 0.05]
    return out


def load(f, g):
    """The cached correspondence set (evaluation/solver_table/cache/<cell>__<pair>.npz; built on first use)."""
    fc = f"{OUT}/cache/{g}__{os.path.basename(f)[:-4]}.npz"
    if not os.path.exists(fc):
        d = build_pair(f, CELLS[g][1]) or {"empty": np.zeros(0)}
        os.makedirs(os.path.dirname(fc), exist_ok=True); tmp = f"{fc}.{os.getpid()}.npz"; np.savez(tmp, **d); os.replace(tmp, fc)
    c = np.load(fc)
    if "cand" not in c: return None
    d = {k: c[k] for k in c.files}
    d["P"] = np.zeros((len(d["p_r"]), len(d["p_q"]))); d["P"][d["cand"][:, 0], d["cand"][:, 1]] = 1.0
    d["k"] = len(d["cand"])
    return d


# ---------------------------------------------------------------------------------------------------- per-pair geometry
def candidates(d):
    """The solver's view of the candidates (sorted flat index, as solve_sim3 picks the top-k): lines, each map's frame, and the
    seed-s skew samples (the solver's own draw: every row gets the same samples)."""
    k = d["k"]; ir, iq = np.divmod(np.sort(np.argpartition(d["P"].ravel(), -k)[-k:]), d["P"].shape[1])
    Lq, Lr = d["p_q"][iq].astype(float), d["p_r"][ir].astype(float)
    dq, fq = L._dir_foot(Lq); dr, fr = L._dir_foot(Lr)
    cq, Lsq = L._frame(*L._dir_foot(np.asarray(d["p_q"], float))); c, Ls = L._frame(*L._dir_foot(np.asarray(d["p_r"], float)))
    fqf, frf = L._frame_feet(dq, fq, cq, Lsq), L._frame_feet(dr, fr, c, Ls)
    return dict(Lq=Lq, Lr=Lr, dq=dq, fq=fq, dr=dr, fr=frf, c=c, Ls=Ls,
                T=[L._samples(dq, fqf, dr, frf, k, NSAMP, sd) for sd in range(SEEDS)])


def naive_frame(Lc, Lfull):
    """Naive's map frame: centre = mean foot point, scale = RMS foot radius; candidate lines -> [m; d] in it."""
    def unit(Lx):
        n = np.linalg.norm(Lx[:, 3:], axis=1, keepdims=True); return Lx[:, :3] / n, Lx[:, 3:] / n
    m, dd = unit(np.asarray(Lfull, float)); f = np.cross(dd, m); cc = f.mean(0)
    D = float(np.sqrt(((f - cc) ** 2).sum(1).mean())) + 1e-12
    m, dd = unit(Lc)
    return np.hstack([(m - np.cross(cc, dd)) / D, dd]), cc, D


def naive_poses(d, C, seed, thrs, spos):
    """Naive RANSAC (C++) on the seed's samples -> {thr: (R, t, s) in the original frames or None}, ms."""
    Lq, cq, Dq = naive_frame(C["Lq"], d["p_q"]); Lr, cr, Dr = naive_frame(C["Lr"], d["p_r"])
    t0 = time.perf_counter(); P = naive_mod().solve(Lq, Lr, C["T"][seed], list(thrs), spos); ms = (time.perf_counter() - t0) * 1e3
    out = {}
    for th, p in zip(thrs, P):
        if p is None: out[th] = None; continue
        R, t, s = p; sf = s * Dr / Dq
        out[th] = (R, cr + Dr * np.asarray(t) - sf * R @ cq, sf)
    return out, ms


def ours(d, C, seed, thr, refit_iters):
    """The shipped solver (C++ via registration.solve_sim3, its default skew samples = C["T"][seed]) -> (R, t, s), ms."""
    t0 = time.perf_counter()
    R, t, s = solve_sim3(d["p_q"], d["p_r"], d["P"], topk=d["k"], nsamp=NSAMP, proj_thresh=thr, seed=seed, refit_iters=refit_iters)
    return (np.asarray(R), np.asarray(t), float(s)), (time.perf_counter() - t0) * 1e3


def inliers_ref(C, pose, thr):
    """The pose's inliers in the reference frame (as the solver counts them)."""
    R, t, s = pose
    return L._inliers(R, (np.asarray(t) - C["c"]) / C["Ls"], s / C["Ls"], C["dq"], C["fq"], C["dr"], C["fr"], thr)


def gn(C, pose, thr, rounds=2):
    """The GN row's refinement of the L2-refit pose, structured as ours: `rounds` x (re-collect the inliers under the current
    pose, Levenberg-Marquardt / Gauss-Newton on the G(2,4) cost sum ||Yq Yq^T - Yr Yr^T||^2 = sum (4 - 2 overlap) over them,
    reference frame, numerical Jacobian, <= 10 iterations) -> pose, ms."""
    R, t, s = pose; Rn, tn, sn = R, (np.asarray(t) - C["c"]) / C["Ls"], s / C["Ls"]
    t0 = time.perf_counter()
    for _ in range(rounds):
        inl = L._inliers(Rn, tn, sn, C["dq"], C["fq"], C["dr"], C["fr"], thr)
        if inl.sum() < 2: break
        Rn, tn, sn = _lm(C["dq"][inl], C["fq"][inl], C["dr"][inl], C["fr"][inl], Rn, tn, sn)
    return (Rn, tn * C["Ls"] + C["c"], sn * C["Ls"]), (time.perf_counter() - t0) * 1e3


def _lm(dq, fq, dr, fr, Rn, tn, sn):
    """LM on the G(2,4) cost over fixed lines (reference frame)."""

    def basis(d_, p):
        y = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1); y /= np.linalg.norm(y, axis=-1, keepdims=True)
        return np.stack([np.concatenate([d_, np.zeros(d_.shape[:-1] + (1,))], -1), y], -1)
    Yr = basis(dr, fr); Pr = Yr @ np.swapaxes(Yr, -1, -2)

    def res(Rh, th, sh):
        v = dq @ np.swapaxes(Rh, 1, 2); p = sh[:, None, None] * (fq @ np.swapaxes(Rh, 1, 2)) + th[:, None, :]
        Y = basis(v, p - v * (v * p).sum(-1, keepdims=True))
        return (Y @ np.swapaxes(Y, -1, -2) - Pr[None]).reshape(len(Rh), -1)

    def rod(w):
        th = np.linalg.norm(w, axis=-1, keepdims=True)[..., None]; k = w / np.maximum(th[..., 0], 1e-300)
        Kx = np.zeros(w.shape[:-1] + (3, 3)); Kx[..., 0, 1], Kx[..., 0, 2], Kx[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
        Kx = Kx - np.swapaxes(Kx, -1, -2)
        return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    lam, eps = 1e-3, 1e-6
    poses = lambda X: (rod(X[:, :3]) @ Rn[None], tn[None] + X[:, 3:6], sn * np.exp(X[:, 6]))
    r0 = res(*poses(np.zeros((1, 7))))[0]; c0 = float(r0 @ r0)
    for _ in range(10):
        X = np.zeros((14, 7)); X[np.arange(7), np.arange(7)] = eps; X[7 + np.arange(7), np.arange(7)] = -eps
        rr = res(*poses(X)); J = ((rr[:7] - rr[7:]) / (2 * eps)).T; A = J.T @ J; gv = J.T @ r0
        for _ in range(8):
            try: dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -gv)
            except np.linalg.LinAlgError: lam *= 10; continue
            Rc, tc, sc = poses(dx[None]); r1 = res(Rc, tc, sc)[0]; c1 = float(r1 @ r1)
            if np.isfinite(c1) and c1 < c0: break
            lam *= 10
        else:
            break
        Rn, tn, sn = Rc[0], tc[0], float(sc[0]); conv = c0 - c1 < 1e-10 * max(c0, 1e-30); r0, c0, lam = r1, c1, max(lam / 3, 1e-9)
        if conv: break
    return Rn, tn, sn


def err(pose, d):
    if pose is None: return [180.0, 100.0, 100.0]
    R, t, s = pose
    eR = float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R).T @ d["R_gt"]) - 1) / 2, -1, 1))))
    return [eR, abs(s / float(d["s_gt"]) - 1) * 100, float(np.linalg.norm(np.asarray(t) - d["t_gt"])) / float(d["diag"]) * 100]


ok = lambda e: e[0] < 5 and e[1] < 10 and e[2] < 5
med = lambda E: (lambda a: a[np.argsort(a[:, 0], kind="stable")[len(a) // 2]].tolist())(np.array(E))


# ---------------------------------------------------------------------------------------------------- accuracy sweeps
def run_one(job):
    f, g = job; fo = f"{OUT}/pairs/{g}__{os.path.basename(f)[:-4]}.json"
    if os.path.exists(fo): return
    d = load(f, g); res = dict(group=g, arms={})
    if d is not None:
        C = candidates(d)
        A = {k: {} for k in ("nos", "spos", "g24", "gn", "ours", "sigma")}
        for name, spos in (("nos", False), ("spos", True)):
            E = {th: [] for th in L2_GRID}
            for sd in range(SEEDS):
                for th, p in naive_poses(d, C, sd, L2_GRID, spos)[0].items(): E[th].append(err(p, d))
            A[name] = {f"{th:g}": med(E[th]) for th in L2_GRID}
        for th in G24_GRID:
            Eg, En, Eo, Sg = [], [], [], []
            for sd in range(SEEDS):
                p0 = ours(d, C, sd, th, 0)[0]; Eg.append(err(p0, d)); En.append(err(gn(C, p0, th)[0], d))
                p1 = ours(d, C, sd, th, 2)[0]; inl = inliers_ref(C, p1, th)
                Eo.append(err(p1, d) + [float(L._certificate(C["dr"][inl], C["fr"][inl]))])
            key = f"{th:g}"; A["g24"][key] = med(Eg); A["gn"][key] = med(En)
            e = med(Eo); A["ours"][key] = e[:3]; A["sigma"][key] = e[3]
        res["arms"] = A
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))


def results():
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))}


def picks(Rs):
    """Best threshold per cell for each row (most strict on these pairs; the first of the grid on ties) + CERT_MIN (rule B)."""
    out = {}
    for row, grid in (("spos", L2_GRID), ("g24", G24_GRID), ("gn", G24_GRID), ("ours", G24_GRID)):
        out[row] = {g: max((f"{x:g}" for x in grid), key=lambda x: sum(ok(r["arms"][row][x]) for r in Rs.values()
                                                                          if r["arms"] and r["group"] == g)) for g in NAME}
    out["nos"] = dict(out["spos"])
    out["cert"] = {}
    for g in NAME:
        rs = [r for r in Rs.values() if r["arms"] and r["group"] == g]; th = out["ours"][g]
        sig = np.array([r["arms"]["sigma"][th] for r in rs]); st = np.array([ok(r["arms"]["ours"][th]) for r in rs])
        out["cert"][g] = float(max(c for c in np.round(np.arange(0, 5.001, 0.05), 2) if (st & (sig < c)).sum() <= 0.01 * st.sum()))
    return out


# ---------------------------------------------------------------------------------------------------- timing
def time_all():
    Rs = results(); pk = picks(Rs); T = {k: {} for k in ("nos", "spos", "g24", "gn", "ours", "cert")}
    for f, g in pairs():
        key = f"{g}__{os.path.basename(f)[:-4]}"
        if key not in Rs or not Rs[key]["arms"]: continue
        d = load(f, g); C = candidates(d)
        for row, spos in (("nos", False), ("spos", True)):
            th = float(pk[row][g]); naive_poses(d, C, 0, (th,), spos)
            T[row][key] = float(np.median([naive_poses(d, C, sd, (th,), spos)[1] for sd in range(TSEEDS)]))
        for row, ri in (("g24", 0), ("ours", 2)):
            th = float(pk[row][g]); ours(d, C, 0, th, ri)
            T[row][key] = float(np.median([ours(d, C, sd, th, ri)[1] for sd in range(TSEEDS)]))
        th = float(pk["gn"][g]); ms = []
        for sd in range(TSEEDS):
            p0, m0 = ours(d, C, sd, th, 0); ms.append(m0 + gn(C, p0, th)[1])
        T["gn"][key] = float(np.median(ms))
        th = float(pk["ours"][g]); ms = []
        for sd in range(TSEEDS):
            t0 = time.perf_counter()
            solve_sim3(d["p_q"], d["p_r"], d["P"], topk=d["k"], nsamp=NSAMP, proj_thresh=th, seed=sd, refit_iters=2, certify=True)
            ms.append((time.perf_counter() - t0) * 1e3)
        T["cert"][key] = float(np.median(ms))
    json.dump(dict(picks=pk, ms=T), open(f"{OUT}/time.json", "w"))


# ---------------------------------------------------------------------------------------------------- the table
def table():
    from scipy.stats import binomtest
    Rs = {k: r for k, r in results().items() if r["arms"]}; tm = json.load(open(f"{OUT}/time.json")); pk = tm["picks"]; tm = tm["ms"]
    rows = [("Naive RANSAC", "nos"), ("+ s > 0", "spos"), ("+ G(2,4) inliers", "g24"), ("+ G(2,4) GN", "gn"), ("Ours", "ours")]
    get = lambda row, k: Rs[k]["arms"][row][pk[row][Rs[k]["group"]]]
    cells = tuple(NAME); keys = sorted(Rs)
    f2 = lambda e, c: f"{np.median(e[:, c]):.2f} / {np.minimum(e[:, c], 180.0 if c == 0 else 100.0).mean():.1f}"
    H = ["<table>", "<thead>", "<tr><th rowspan=\"2\">Method</th>" + "".join(
        f"<th colspan=\"5\">{NAME[g]} ({sum(Rs[k]['group'] == g for k in keys)} pairs)</th>" for g in cells) + "</tr>",
         "<tr>" + "<th>strict (%)</th><th>e<sub>R</sub> (°)</th><th>e<sub>t</sub> (% diag)</th><th>e<sub>s</sub> (%)</th><th>ms</th>" * 3
         + "</tr>", "</thead>", "<tbody>"]
    for nm, row in rows + [("Ours + certify", "cert")]:
        tds = []
        for g in cells:
            ks = [k for k in keys if Rs[k]["group"] == g]
            if row == "cert":
                th = pk["ours"][g]; kc = [k for k in ks if Rs[k]["arms"]["sigma"][th] >= pk["cert"][g]]
                e = np.array([Rs[k]["arms"]["ours"][th] for k in kc])
                tds += [f"{100 * np.mean([ok(x) for x in e]):.1f} ({100 * len(kc) / len(ks):.0f}% cert.)", f2(e, 0), f2(e, 2), f2(e, 1),
                        f"{np.median([tm['cert'][k] for k in kc]):.1f}"]
                continue
            e = np.array([get(row, k) for k in ks])
            tds += [f"{100 * np.mean([ok(x) for x in e]):.1f}", f2(e, 0), f2(e, 2), f2(e, 1), f"{np.median([tm[row][k] for k in ks]):.1f}"]
        H.append(f"<tr><td>{nm}</td>" + "".join(f"<td>{x}</td>" for x in tds) + "</tr>")
    H += ["</tbody>", "</table>"]

    def sign(a, b):
        up, dn = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        return f"+{up} / -{dn}, p {binomtest(up, up + dn).pvalue if up + dn else 1:.2g}"
    P = []
    for g in cells + ("ALL",):
        ks = [k for k in keys if g == "ALL" or Rs[k]["group"] == g]
        V = [[ok(get(row, k)) for k in ks] for _, row in rows]
        P.append(f"| {NAME.get(g, 'All')} | " + " | ".join(f"{100 * np.mean(v):.1f}" + ("" if i == 0 else f" ({sign(v, V[i - 1])})")
                                                            for i, v in enumerate(V)) + " |")
    th = lambda row: ", ".join(f"{NAME[g]} {pk[row][g]}" for g in cells)
    txt = ("Thresholds per cell (best strict on these pairs, the same rule for every row): L2 " + th("spos") + "; G(2,4) inliers "
           + th("g24") + "; G(2,4) GN " + th("gn") + "; Ours " + th("ours") + "; CERT_MIN " + th("cert") + ".\n\n" + "\n".join(H)
           + "\n\nPaired strict (%; in brackets vs the row above: pairs solved only by that row / only by the row above, sign test)\n\n"
           + "| cell | " + " | ".join(nm for nm, _ in rows) + " |\n|" + "---|" * (len(rows) + 1) + "\n" + "\n".join(P) + "\n")
    os.makedirs(OUT, exist_ok=True); open(f"{OUT}/table.md", "w").write(txt); print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "time", "table"]); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "run":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.procs) as ex: list(ex.map(run_one, pairs(), chunksize=2))
    elif a.mode == "time": time_all()
    else: table()
