"""Grassmannian-aligned minimal solves vs the shipped closed form, on GT-oracle correspondences (Ruey 2026-11-21).

    OMP_NUM_THREADS=1 python research/studies/grass_minimal.py [--cells ...] [--seeds 11] [--procs 8] [--inlier 0.10]
    -> evaluation/grass_minimal/in10/<cell>/<pid>.json (per pair, resumable) + summary.json

Correspondences: the pair's stored GT (qi, ri on the raw segments), both maps capped exactly as the evaluator
(uniform draw, crc32("<pid>|q"/"<pid>|r"), ScanNet++ 3200, others 4000), GT surviving the cap + uniformly random wrong
pairs to `--inlier` share, all scored 1, topk = the whole set (as research/studies/oracle_cap.py).  Pairs with < 3 GT
after the cap count as failures.

Arms (same samples / seeds; the shipped algorithm is untouched, this is a scratch copy of its steps):
  A   shipped: closed-form minimal (Kabsch + flip, (t,s) LS) -> most G(2,4) inliers -> refit 3 alternating steps
  A0  A without the final refit
  B   every minimal hypothesis polished by `--alt` alternating steps on ITS OWN 2 lines (G(2,4) projection cost),
      then most inliers -> refit
  C   B without the final refit
A must reproduce registration.solve_sim3 (C++) -> parity flag per solve.
Diagnostic: samples whose two correspondences are both GT -> rotation / scale error of the closed-form pose and of the
polished pose (better of the two flip variants), with the sample's skew min(|d1 x d2|) over both maps.
"""
import argparse, glob, json, os, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f"{R}/third_party/ScalePluckerNet"
sys.path.insert(0, SPN)
sys.path.insert(0, f"{R}/data_prep/common")
from line_prep import segments_to_plucker  # noqa: E402
from lib.sim3_solver import (_dir_foot, _basis, _procrustes, _solve_ts, _observable, _best_hypothesis,  # noqa: E402
                             _refit)
from registration import solve_sim3 as solve_cpp  # noqa: E402

CELLS = {"ScanNet++": ("evaluation/pairs_gt/scannetpp_render_q3200", None, 3200),
         "spires_submap": ("test_data/spires/pairs_q3200/spires_submap", None, 4000),
         "space_cad": ("test_data/space/pairs_best_cap4000_all/cad", "test_data/space/pairs_best_cap4000/cad", 4000),
         "space_flash_same": ("test_data/space/pairs_best_cap4000_all/flash_same",
                              "test_data/space/pairs_best_cap4000/flash_same", 4000),
         "space_flash_cross": ("test_data/space/pairs_best_cap4000_all/flash_cross",
                               "test_data/space/pairs_best_cap4000/flash_cross", 4000)}
CFG = dict(nsamp=3000, proj_thresh=1.984, skew_min=0.3, refit_iters=3, sx_max=1e3)
ARMS = ["A", "A0", "B", "C"]


def cap_idx(n, key, cap):
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def rot_err(Ra, Rb):
    c = (np.einsum('...ij,ij->...', Ra, Rb) - 1) / 2       # trace(Ra^T Rb)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def alt_step_batch(dq, fq, dr, fr, R, t, s, sx_max):
    """_alternation_step (lib/sim3_solver.py) batched over hypotheses: dq.. (N, L, 3), R (N,3,3), t (N,3), s (N,).
    Returns (R, t, s, ok); rows with ok False are left unchanged by the caller."""
    eta = 1.0 / np.sqrt(1.0 + (fr * fr).sum(-1))                       # (N, L)
    y = eta[..., None] * fr
    u = np.einsum('nij,nlj->nli', R, dq)
    q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]
    dot = lambda a, b: (a * b).sum(-1)
    perp = lambda a: a - u * dot(u, a)[..., None]
    lam = dot(u, dr) / s[:, None]
    pq = perp(q)
    gam = (dot(pq, perp(y)) + eta) / (dot(pq, pq) + 1.0)
    alp = dot(u, y - gam[..., None] * q) / s[:, None]
    x_dir = dq * lam[..., None]
    x_aff = dq * alp[..., None] + gam[..., None] * fq
    H = (gam * gam).sum(-1)                                             # (N,)
    Hs = np.where(H < 1e-12, 1.0, H)
    mux = (gam[..., None] * x_aff).sum(1) / Hs[:, None]
    muy = (gam[..., None] * y).sum(1) / Hs[:, None]
    xa = x_aff - gam[..., None] * mux[:, None]
    ya = y - gam[..., None] * muy[:, None]
    M = np.einsum('nli,nlj->nij', dr, x_dir) + np.einsum('nli,nlj->nij', ya, xa)
    U, S, Vt = np.linalg.svd(M)
    det = np.linalg.det(U @ Vt)
    D = np.tile(np.eye(3), (len(U), 1, 1)); D[:, 2, 2] = det
    Rn = U @ D @ Vt
    Sx = (x_dir ** 2).sum((1, 2)) + (xa ** 2).sum((1, 2))
    L = dq.shape[1]
    sn = np.clip((S[:, 0] + S[:, 1] + det * S[:, 2]) / np.where(Sx > 0, Sx, 1.0), 1e-3, 1e3)
    tn = muy - sn[:, None] * np.einsum('nij,nj->ni', Rn, mux)
    ok = (H >= 1e-12) & (Sx / L <= sx_max) & np.isfinite(Rn).all((1, 2)) & np.isfinite(tn).all(1) & np.isfinite(sn)
    return Rn, tn, sn, ok


def solve_arms(p_q, p_r, prob, gtmask, seed, n_alt):
    """The shipped solve_sim3 steps (numpy reference, verbatim order) with the four arms; + GT-sample diagnostic."""
    k = int((prob > 0).sum())          # the correspondence set (topk = the whole set)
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
    R0 = _procrustes(dq[T], dr[T])
    a = dr[T[:, 0]]
    Rh = np.concatenate([R0, (2 * a[:, :, None] * a[:, None, :] - np.eye(3)) @ R0])
    TT = np.concatenate([T, T])
    th, sh = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], Rh)
    ok = np.isfinite(th).all(1) & np.isfinite(sh)
    Rh, th, sh, TT = Rh[ok], th[ok], sh[ok], TT[ok]
    if len(Rh) == 0:
        return {a: ident for a in ARMS}, None
    Yr = _basis(dr, fr)
    # polished copies: n_alt steps on each hypothesis's own 2 lines; a failed step freezes that hypothesis
    Rb, tb, sb = Rh.copy(), th.copy(), sh.copy()
    live = np.ones(len(Rb), bool)
    for _ in range(n_alt):
        idx = np.flatnonzero(live)
        if len(idx) == 0:
            break
        Tl = TT[idx]
        Rn, tn, sn, okk = alt_step_batch(dq[Tl], fq[Tl], dr[Tl], fr[Tl], Rb[idx], tb[idx], sb[idx], CFG["sx_max"])
        good = idx[okk]
        Rb[good], tb[good], sb[good] = Rn[okk], tn[okk], sn[okk]
        live[idx[~okk]] = False
    out = {}
    for arm_pair, (RR, tt, ss) in (("A", (Rh, th, sh)), ("B", (Rb, tb, sb))):
        b = _best_hypothesis(RR, tt, ss, dq, fq, Yr, CFG["proj_thresh"])
        out[{"A": "A0", "B": "C"}[arm_pair]] = (RR[b], tt[b], float(ss[b]))
        out[arm_pair] = _refit(dq, fq, dr, fr, Yr, RR[b], tt[b], float(ss[b]), CFG["proj_thresh"],
                               CFG["refit_iters"], CFG["sx_max"])
    # diagnostic rows: GT samples (both correspondences GT), hypothesis index h and h + nT are the two flip variants
    nT = len(TT) // 2
    gsel = np.flatnonzero(isgt[TT[:nT, 0]] & isgt[TT[:nT, 1]])
    diag = None
    if len(gsel):
        sk = np.minimum(np.linalg.norm(np.cross(dq[TT[gsel, 0]], dq[TT[gsel, 1]]), axis=-1),
                        np.linalg.norm(np.cross(dr[TT[gsel, 0]], dr[TT[gsel, 1]]), axis=-1))
        # coverage check (measurement only): all four sign patterns = Kabsch on (d1, d2) and (d1, -d2), each with its
        # 180-deg flip about the reference lines' common normal; best of the four
        Tg = TT[gsel]
        nrm = np.cross(dr[Tg[:, 0]], dr[Tg[:, 1]]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        Fn = 2 * nrm[:, :, None] * nrm[:, None, :] - np.eye(3)
        Rpp = _procrustes(dq[Tg], dr[Tg])
        Rpm = _procrustes(dq[Tg] * np.array([1.0, -1.0])[None, :, None], dr[Tg])
        full = [Rpp, Fn @ Rpp, Rpm, Fn @ Rpm]
        diag = dict(idx=gsel, other=gsel + nT, skew=sk, Rh=Rh, sh=sh, Rb=Rb, sb=sb, full=full)
    return out, diag


def one(task):
    cell, f, uf, cap, seeds, inlier, n_alt, outdir = task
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
            out, diag = solve_arms(p_q, p_r, P, Gm, sd, n_alt)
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
                for tag, RR, ss in (("closed", diag["Rh"], diag["sh"]), ("grass", diag["Rb"], diag["sb"])):
                    e1, e2 = rot_err(RR[i], Rg), rot_err(RR[o], Rg)
                    pick = np.where(e1 <= e2, i, o)
                    diag[tag] = (np.minimum(e1, e2), np.abs(ss[pick] / s_gt - 1) * 100)
                rot_full = np.min([rot_err(Rf, Rg) for Rf in diag["full"]], 0)
                res["diag"].append(dict(seed=sd, skew=diag["skew"].round(4).tolist(), rot_full=rot_full.round(4).tolist(),
                                        rot_closed=diag["closed"][0].round(4).tolist(),
                                        rot_grass=diag["grass"][0].round(4).tolist(),
                                        sc_closed=diag["closed"][1].round(3).tolist(),
                                        sc_grass=diag["grass"][1].round(3).tolist()))
        for a in ARMS:
            A = np.array(E[a])
            res["arms"][a] = A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]].tolist()   # median-rotation seed
            res["arms"][a + "_seeds"] = A.round(4).tolist()
        res["ms"] = float(np.median(tm) * 1e3)
        res["n_corr"] = int(len(C))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(res, open(dst, "w"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--seeds", type=int, default=11)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--inlier", type=float, default=0.10)
    ap.add_argument("--alt", type=int, default=3, help="alternating steps per minimal hypothesis (arms B, C)")
    ap.add_argument("--limit", type=int, default=0, help="first N pairs per cell (smoke test)")
    a = ap.parse_args()
    outdir = f"{R}/evaluation/grass_minimal/in{round(a.inlier * 100)}_alt{a.alt}"
    tasks = []
    for cell in a.cells.split(","):
        d, ud, cap = CELLS[cell]
        fs = sorted(glob.glob(f"{R}/{d}/*.npz"))
        keep = [f for f in fs if bool(np.load(f if ud is None else f"{R}/{ud}/{os.path.basename(f)}")["usable"])]
        if a.limit:
            keep = keep[:a.limit]
        tasks += [(cell, f, ud, cap, a.seeds, a.inlier, a.alt, outdir) for f in keep]
    tasks.sort(key=lambda x: -os.path.getsize(x[1]))       # big pairs first: better load balance
    rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for k, r in enumerate(ex.map(one, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(tasks)}", flush=True)
    summarize(rows, outdir)


def summarize(rows, outdir):
    out = {}
    print(f"parity A vs C++: {sum(sum(r['parity']) for r in rows)}/{sum(len(r['parity']) for r in rows)} solves")
    for cell in list(dict.fromkeys(r["cell"] for r in rows)) + ["ALL"]:
        rs = [r for r in rows if cell in ("ALL", r["cell"])]
        line = {"n": len(rs), "gt<3": sum(r["gt"] < 3 for r in rs)}
        for a in ARMS:
            E = np.array([r["arms"].get(a, [180.0, 1e9]) for r in rs])
            line[a] = dict(strict=int(((E[:, 0] < 5) & (E[:, 1] < 10)).sum()), rot5=int((E[:, 0] < 5).sum()),
                           rot10=int((E[:, 0] < 10).sum()), medR=float(np.median(E[:, 0])),
                           flips=int((E[:, 0] > 150).sum()))
        # paired sign tests on the per-pair median seed (strict)
        def st(a, b):
            Ea = np.array([r["arms"].get(a, [180.0, 1e9]) for r in rs]); Eb = np.array([r["arms"].get(b, [180.0, 1e9]) for r in rs])
            sa = (Ea[:, 0] < 5) & (Ea[:, 1] < 10); sb = (Eb[:, 0] < 5) & (Eb[:, 1] < 10)
            return [int((sa & ~sb).sum()), int((sb & ~sa).sum())]
        line["B_vs_A"], line["C_vs_A0"], line["C_vs_A"] = st("B", "A"), st("C", "A0"), st("C", "A")
        dg = [d for r in rs for d in r["diag"]]
        if dg:
            cat = lambda k: np.concatenate([d[k] for d in dg])
            sk, rc, rg, rf, scc, scg = cat("skew"), cat("rot_closed"), cat("rot_grass"), cat("rot_full"), cat("sc_closed"), cat("sc_grass")
            def stats(m):
                b = m & (rc < 20)                                    # closed form already in the right basin
                return dict(n=int(m.sum()), closed_lt5=float((rc[m] < 5).mean()), grass_lt5=float((rg[m] < 5).mean()),
                            full4_lt5=float((rf[m] < 5).mean()), closed_lt10=float((rc[m] < 10).mean()),
                            grass_lt10=float((rg[m] < 10).mean()), full4_lt10=float((rf[m] < 10).mean()),
                            basin_n=int(b.sum()),
                            basin_rot_closed=float(np.median(rc[b])) if b.any() else None,
                            basin_rot_grass=float(np.median(rg[b])) if b.any() else None,
                            basin_sc_closed=float(np.median(scc[b])) if b.any() else None,
                            basin_sc_grass=float(np.median(scg[b])) if b.any() else None,
                            basin_grass_better=float((rg[b] < rc[b]).mean()) if b.any() else None)
            bins = [0.3, 0.5, 0.7, 0.9, 1.01]
            line["diag"] = dict(all=stats(np.ones(len(sk), bool)),
                                by_skew=[dict(lo=bins[i], hi=bins[i + 1], **stats((sk >= bins[i]) & (sk < bins[i + 1])))
                                         for i in range(4)])
        line["ms_med"] = float(np.median([r["ms"] for r in rs if r["ms"]])) if any(r["ms"] for r in rs) else None
        out[cell] = line
        print(f"== {cell} n={line['n']} (gt<3: {line['gt<3']})  " + "  ".join(
            f"{a}: strict {line[a]['strict']} rot<5 {line[a]['rot5']} rot<10 {line[a]['rot10']} medR {line[a]['medR']:.2f} flips {line[a]['flips']}"
            for a in ARMS))
        print(f"   strict wins/losses B vs A {line['B_vs_A']}  C vs A0 {line['C_vs_A0']}  C vs A {line['C_vs_A']}  | ms/solve (4 arms, numpy) {line['ms_med']}")
        if "diag" in line:
            def fmt(d):
                f = lambda x: "-" if x is None else f"{x:.2f}"
                return (f"n {d['n']}: <5deg closed {d['closed_lt5']:.0%} grass {d['grass_lt5']:.0%} all-4-signs {d['full4_lt5']:.0%} | "
                        f"<10 {d['closed_lt10']:.0%}/{d['grass_lt10']:.0%}/{d['full4_lt10']:.0%} | in basin (n {d['basin_n']}) rot "
                        f"{f(d['basin_rot_closed'])} -> {f(d['basin_rot_grass'])} deg, scale {f(d['basin_sc_closed'])} -> "
                        f"{f(d['basin_sc_grass'])} %, grass better {f(d['basin_grass_better'])}")
            print("   GT samples " + fmt(line["diag"]["all"]))
            for b in line["diag"]["by_skew"]:
                if b["n"]:
                    print(f"     skew [{b['lo']},{b['hi']}) " + fmt(b))
    json.dump(out, open(f"{outdir}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
