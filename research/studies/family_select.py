"""Sign-family selection for the 2-line minimal solve (Ruey 2026-12-10: "see if there's some way to select the family to get
matching performance" of the shipped 4-sign solver with 2 candidates per sample).  Scratch harness; the shipped solver is
untouched (arm `ship` must reproduce registration.solve_sim3 = C++ -> parity flag).

Per 2-line sample: family P = Kabsch on (d1, d2) -> (d1', d2'), family M = Kabsch on (d1, -d2); each + its 180-deg twin about
the reference common normal.  P is exact iff sign(d1.d2) = sign(d1'.d2'); both are exact at 90 deg.
Arms (all: (t,s) LS -> most G(2,4) inliers -> refit 3 alternating steps; default solver params):
  ship   P + M, each + 3 polish steps (= shipped)                      4 hyp / sample
  F4     P + M, no polish                                              4
  F2     sign-free + twin: P if (d1.d2)(d1'.d2') >= 0 else M            2
  A10/A20/A30   F2, but BOTH families when min(|d1.d2|, |d1'.d2'|) < 0.10 / 0.20 / 0.30   2-4
  C2     family with the lower 2-line G(2,4) cost (min over its twins)   2
Sources: `oracle` = stored GT correspondences (after the evaluator's cap) + random wrong ones to 10%, all scored 1, topk = all
(as grass_minimal.py); `real` = v124 top-1000 forward cache, topk 300.  Settled evaluation set incl. map gates.

  python research/studies/family_select.py fwd                       # GPU: v124 forward cache + oracle correspondences
  OMP_NUM_THREADS=1 python research/studies/family_select.py solve --procs 16 [--seeds 11]
  python research/studies/family_select.py summary
-> evaluation/family_select/
"""
import argparse, glob, json, os, pickle, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor

R0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f"{R0}/third_party/ScalePluckerNet", f"{R0}/baselines", f"{R0}/data_prep/common"]
from lib.sim3_solver import (_dir_foot, _basis, _procrustes, _solve_ts, _observable, _best_hypothesis, _refit,  # noqa
                             _alternation_step_batch, _overlap)
OUT = f"{R0}/evaluation/family_select"
CKPT = f"{R0}/third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth@~/spn-f8/lib/model.py"
CFG = dict(nsamp=3000, proj_thresh=1.984, skew_min=0.3, refit_iters=3, sx_max=1e3)
ARMS = ["ship", "F4", "F2", "A10", "A20", "A30", "C2"]
INLIER = 0.10


def pair_file(p):
    import eval_matchers_real as E
    if p["cell"] == "ScanNet++":
        return f"{R0}/{E.SCANNET_PAIRS}/{p['pid']}.npz"
    if p["cell"].startswith("spires"):
        return f"{R0}/{E.SPIRES_PAIRS}/{p['cell']}/{p['pid']}.npz"
    return f"{R0}/test_data/space/pairs_best_cap4000_all/{p['cell'][6:]}/{p['pid']}.npz"


def cap_idx(n, key, cap):
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def fwd():
    import eval_matchers_real as E
    pairs = [p for p in E.load_pairs() if E._map_ok(p, E.MAP_GATE)]
    os.makedirs(OUT, exist_ok=True)
    items = []
    for p in pairs:
        g = np.load(pair_file(p))
        assert np.allclose(np.hstack([g["q1"], g["q2"]]), p["M"]) and np.allclose(np.hstack([g["r1"], g["r2"]]), p["L"])
        cap = E.cell_cap(p["cell"])
        kq, kr = cap_idx(len(p["M"]), f"{p['pid']}|q", cap), cap_idx(len(p["L"]), f"{p['pid']}|r", cap)
        mq = -np.ones(len(p["M"]), int); mq[kq] = np.arange(len(kq))
        mr = -np.ones(len(p["L"]), int); mr[kr] = np.arange(len(kr))
        qi, ri = np.asarray(g["qi"], int), np.asarray(g["ri"], int)
        G = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int)
        G = G[(G >= 0).all(1)]
        assert len(kq) == len(p["Pq"]) and len(kr) == len(p["Pr"])
        items.append(dict(cell=p["cell"], pid=p["pid"], Pq=p["Pq"].astype(np.float32), Pr=p["Pr"].astype(np.float32),
                          Rg=p["Rg"], s=p["s"], G=G))
    print(len(items), "pairs", flush=True)
    C = E.forward_all(CKPT, pairs)
    for it in items:
        it["fwd"] = C[(it["cell"], it["pid"])]
    pickle.dump(items, open(f"{OUT}/items.pkl", "wb"))
    print("wrote", f"{OUT}/items.pkl", flush=True)


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def solve_arms(p_q, p_r, prob, topk, seed):
    k = min(topk, int((prob > 0).sum()))
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:])
    ir, iq = np.divmod(flat, prob.shape[1])
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq); dr, fr = _dir_foot(Lr)
    mq, mr = Lq[:, :3], Lr[:, :3]
    T = np.random.default_rng(seed).integers(0, k, (CFG["nsamp"], 2))
    T = T[T[:, 0] != T[:, 1]]
    T = T[_observable(dq, T, CFG["skew_min"]) & _observable(dr, T, CFG["skew_min"])]
    ident = (np.eye(3), np.zeros(3), 1.0)
    if len(T) == 0:
        return {a: ident for a in ARMS}, {a: 0 for a in ARMS}
    N = len(T)
    D = dq[T]
    Rpp = _procrustes(D, dr[T]); Rpm = _procrustes(D * np.array([1.0, -1.0])[None, :, None], dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    Rall = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm])           # block order = shipped
    TT = np.concatenate([T, T, T, T])
    fam = np.repeat([0, 0, 1, 1], N)                                 # 0 = P, 1 = M
    smp = np.tile(np.arange(N), 4)
    t, s = _solve_ts(dq[TT], mq[TT], dr[TT], mr[TT], Rall)
    ok = np.isfinite(t).all(1) & np.isfinite(s)
    # per-sample family choices
    cq = (dq[T[:, 0]] * dq[T[:, 1]]).sum(-1); cr = (dr[T[:, 0]] * dr[T[:, 1]]).sum(-1)
    sf = np.where(cq * cr >= 0, 0, 1)                                 # sign-free family
    amin = np.minimum(np.abs(cq), np.abs(cr))
    # 2-line G(2,4) cost per hypothesis
    cost = np.full(4 * N, np.inf)
    Yq_d, Yq_f = dq[TT], fq[TT]
    for lo in range(0, 4 * N, 4096):
        sl = slice(lo, min(lo + 4096, 4 * N))
        i = np.arange(sl.start, sl.stop)
        if not ok[i].any():
            continue
        ii = i[ok[i]]
        Yr2 = _basis(dr[TT[ii]], fr[TT[ii]])                         # (h, 2, 4, 2)
        Rt = np.swapaxes(Rall[ii], 1, 2)
        dd = dq[TT[ii]] @ Rt
        pp = s[ii, None, None] * (fq[TT[ii]] @ Rt) + t[ii, None, :]
        pp = pp - dd * (dd * pp).sum(-1, keepdims=True)
        Yq = _basis(dd, pp)
        cost[ii] = (4 - 2 * ((np.swapaxes(Yq, -1, -2) @ Yr2) ** 2).sum((-2, -1))).sum(-1)
    cfam = np.where(np.minimum(cost[:N], cost[N:2 * N]) <= np.minimum(cost[2 * N:3 * N], cost[3 * N:]), 0, 1)
    keep = {"F4": np.ones(4 * N, bool), "F2": fam == sf[smp], "C2": fam == cfam[smp]}
    for tau, a in ((0.1, "A10"), (0.2, "A20"), (0.3, "A30")):
        keep[a] = (fam == sf[smp]) | (amin[smp] < tau)
    keep["ship"] = keep["F4"]
    Yr = _basis(dr, fr)
    out, nh = {}, {}
    for a in ARMS:
        m = keep[a] & ok
        Ra, ta, sa, Ta = Rall[m].copy(), t[m].copy(), s[m].copy(), TT[m]
        nh[a] = int(m.sum())
        if len(Ra) == 0:
            out[a] = ident; continue
        if a == "ship":
            live = np.ones(len(Ra), bool)
            for _ in range(3):
                i = np.flatnonzero(live)
                if len(i) == 0:
                    break
                Rn, tn, sn, good = _alternation_step_batch(dq[Ta[i]], fq[Ta[i]], dr[Ta[i]], fr[Ta[i]], Ra[i], ta[i], sa[i],
                                                           CFG["sx_max"])
                Ra[i[good]], ta[i[good]], sa[i[good]] = Rn[good], tn[good], sn[good]
                live[i[~good]] = False
        b = _best_hypothesis(Ra, ta, sa, dq, fq, Yr, CFG["proj_thresh"])
        out[a] = _refit(dq, fq, dr, fr, Yr, Ra[b], ta[b], float(sa[b]), CFG["proj_thresh"], CFG["refit_iters"], CFG["sx_max"])
    return out, nh


def one(task):
    it, seeds = task
    dst = f"{OUT}/pairs/{it['cell']}/{it['pid']}.json"
    if os.path.exists(dst):
        return json.load(open(dst))
    from registration import solve_sim3 as solve_cpp
    p_q, p_r = it["Pq"].astype(float), it["Pr"].astype(float)
    res = dict(cell=it["cell"], pid=it["pid"], gt=int(len(it["G"])))
    srcs = {}
    # oracle correspondences
    G = it["G"]
    if len(G) >= 3:
        rng = np.random.default_rng(zlib.crc32(f"{it['pid']}|oracle".encode()))
        S, extra = set(map(tuple, G.tolist())), []
        n_wrong = int(round(len(G) * (1 - INLIER) / INLIER))
        while len(extra) < n_wrong:
            a, b = int(rng.integers(len(p_r))), int(rng.integers(len(p_q)))
            if (a, b) not in S:
                extra.append((a, b)); S.add((a, b))
        Cc = np.r_[G, np.array(extra, int).reshape(-1, 2)]
        ur, iR = np.unique(Cc[:, 0], return_inverse=True); uq, iQ = np.unique(Cc[:, 1], return_inverse=True)
        P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
        srcs["oracle"] = (p_q[uq], p_r[ur], P, len(Cc))
    q, r, sc, shp = it["fwd"]
    P = np.zeros(shp); P[r, q] = sc
    srcs["real"] = (p_q, p_r, P, 300)
    for src, (a_q, a_r, P, topk) in srcs.items():
        E = {a: [] for a in ARMS}; NH = {a: [] for a in ARMS}; par = []
        for sd in range(seeds):
            out, nh = solve_arms(a_q, a_r, P, topk, sd)
            for a in ARMS:
                Rm, tm, sm = out[a]
                E[a].append([rot_err(np.asarray(Rm), it["Rg"]), abs(float(sm) / it["s"] - 1) * 100]); NH[a].append(nh[a])
            Rc, tc, scc = solve_cpp(a_q, a_r, P, topk=topk, seed=sd, nsamp=CFG["nsamp"], proj_thresh=CFG["proj_thresh"],
                                    skew_min=CFG["skew_min"], refit_iters=CFG["refit_iters"], sx_max=CFG["sx_max"])
            Rs, _, ss = out["ship"]
            par.append(bool(np.abs(np.asarray(Rc) - Rs).max() < 1e-5 and abs(float(scc) - ss) < 1e-5 * ss))
        res[src] = dict(parity=par, nh={a: float(np.mean(NH[a])) for a in ARMS},
                        arms={a: np.round(E[a], 4).tolist() for a in ARMS})
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(res, open(dst, "w"))
    return res


def solve(procs, seeds):
    items = pickle.load(open(f"{OUT}/items.pkl", "rb"))
    items.sort(key=lambda it: -len(it["G"]))   # big first
    done = 0
    with ProcessPoolExecutor(procs) as ex:
        for _ in ex.map(one, [(it, seeds) for it in items], chunksize=1):
            done += 1
            if done % 50 == 0:
                print(f"[{time.strftime('%T')}] {done}/{len(items)}", flush=True)
    summary()


def summary():
    from scipy.stats import binomtest
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*/*.json"))]
    groups = {"ScanNet++": lambda c: c == "ScanNet++", "Spires": lambda c: c.startswith("spires"),
              "space": lambda c: c.startswith("space"), "ALL": lambda c: True}
    L = []
    for src in ("oracle", "real"):
        L.append(f"######## {src}  ({'GT + wrong to 10%, topk all' if src == 'oracle' else 'v124 top-300'}; default solver params; "
                 f"median-rotation seed per pair)")
        par = [x for r in rows if src in r for x in r[src]["parity"]]
        L.append(f"parity ship vs C++: {sum(par)}/{len(par)}")
        for gname, gf in groups.items():
            rs = [r for r in rows if gf(r["cell"])]
            n_all = len(rs)
            def med(r, a):
                if src not in r:
                    return (180.0, 1e9)
                A = np.array(r[src]["arms"][a]); return A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]]
            L.append(f"== {gname} (n {n_all})")
            ok = {a: np.array([(lambda e: e[0] < 5 and e[1] < 10)(med(r, a)) for r in rs], bool) for a in ARMS}
            r5 = {a: np.array([med(r, a)[0] < 5 for r in rs], bool) for a in ARMS}
            for a in ARMS:
                nh = np.mean([r[src]["nh"][a] for r in rs if src in r]) if any(src in r for r in rs) else 0
                w, l = int((ok[a] & ~ok["ship"]).sum()), int((~ok[a] & ok["ship"]).sum())
                p = binomtest(w, w + l).pvalue if w + l else 1.0
                L.append(f"  {a:5s} strict {ok[a].sum():5d}  rot<5 {r5[a].sum():5d}  hyp/solve {nh:8.0f}   vs ship +{w}/-{l} p {p:.2f}")
    txt = "\n".join(L)
    open(f"{OUT}/summary.txt", "w").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fwd", "solve", "summary"])
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=11)
    a = ap.parse_args()
    if a.mode == "fwd":
        fwd()
    elif a.mode == "solve":
        solve(a.procs, a.seeds)
    else:
        summary()
