#!/usr/bin/env python3
"""OUR G(2,4) score on NORMALISED feet (Ruey 2026-12-11: "normalize the foot and use an adaptive threshold").
Each line is embedded as span{[d; 0], [q / (kappa L); 1]}, q = its foot point from the REFERENCE map's least-squares centre c,
L = max_j |q_j| over the reference map (the encoder's |q|/max), for the transformed query line and the reference line alike;
inlier = overlap > thr.  kappa sets the position / direction balance (smaller = position weighs more).
Everything else = scoring_adaptive.py / scoring_ablation.py (15% oracle correspondences, C2 hypotheses nsamp 3000, most
inliers, refit 3 alternating G(2,4) steps -- unnormalised, as the shipped refit -- on the arm's inliers, 11 seeds).
    python scoring_g24norm.py run [--cells ...] [--procs P]     python scoring_g24norm.py summary"""
import argparse, glob, json, os, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
import scoring_adaptive as A
OUT = f"{R0}/evaluation/scoring_g24norm"
KAPPA = (0.1, 0.3, 1.0); THR = (1.9, 1.95, 1.97, 1.98, 1.984, 1.99, 1.995, 1.998, 1.999)
ARMS = [f"g24n_k{k}_t{t}" for k in KAPPA for t in THR]


def overlaps(C, R, t, s, c, Lmax):
    """(len(KAPPA), H, K) overlap on normalised feet."""
    from lib.sim3_solver import _transform, _basis
    dq, fq, dr, fr = C
    v, p = _transform(dq, fq, R, t, s)
    pc = (p - c) - v * ((p - c) * v).sum(-1, keepdims=True)
    qr = (fr - c) - dr * ((fr - c) * dr).sum(-1, keepdims=True)
    out = []
    for k in KAPPA:
        Yr = _basis(dr, qr / (k * Lmax)); Yq = _basis(v, pc / (k * Lmax))
        out.append(((np.swapaxes(Yq, -1, -2) @ Yr) ** 2).sum((-2, -1)).astype(np.float32))
    return out


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from lib.sim3_solver import _alternation_step
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        c, Lmax = A.ref_frame(fpath, cap); res["Lmax"] = Lmax
        E = {a: [] for a in ARMS}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C
            cnt = {a: np.zeros(len(R), int) for a in ARMS}
            for lo in range(0, len(R), 512):
                sl = slice(lo, lo + 512); ov = overlaps(C, R[sl], t[sl], s[sl], c, Lmax)
                for i, k in enumerate(KAPPA):
                    for th in THR: cnt[f"g24n_k{k}_t{th}"][sl] = (ov[i] > th).sum(1)
            for a in ARMS:
                k = float(a.split("_")[1][1:]); th = float(a.split("_")[2][1:]); i = KAPPA.index(k)
                b = int(np.argmax(cnt[a])); Rb, tb, sb = R[b], t[b], float(s[b])
                inl = overlaps(C, Rb[None], tb[None], np.array([sb]), c, Lmax)[i][0] > th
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
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    r5 = lambda e: e is not None and e[0] < 5
    out = []; tot = {}
    for cell in ("spires", "space", "scannetpp"):
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/{cell}__*.json"))]
        if cell == "spires": rows = [r for r in rows if Q[r["pid"]] >= 0.05]
        if not rows: continue
        ours = {r["pid"]: r["arms"].get(A.OURS[cell]) for r in json.load(open(f"{R0}/evaluation/solver_c2/gate_tune/{cell}.json"))}
        adp = {}
        for f in glob.glob(f"{A.OUT}/pairs/{cell}__*.json"):
            r = json.load(open(f)); adp[r["pid"]] = r["arms"]
        for r in rows:
            r["arms"]["ours"] = ours[r["pid"]]
            for a in ("box_a10_f5", "ell_a10_f5"): r["arms"][a] = adp.get(r["pid"], {}).get(a, "missing")
        half = {r["pid"]: zlib.crc32(A.group(cell, r["pid"]).encode()) % 2 for r in rows}
        tune = [r for r in rows if half[r["pid"]] == 0]; test = [r for r in rows if half[r["pid"]] == 1]
        sc = lambda S_, a: (sum(ok(r["arms"].get(a)) for r in S_ if r["arms"].get(a) != "missing"),
                            sum(r5(r["arms"].get(a)) for r in S_ if r["arms"].get(a) != "missing"))
        pick = max(ARMS, key=lambda a: sc(tune, a)); best = max(ARMS, key=lambda a: sc(rows, a))
        x = [ok(r["arms"]["ours"]) for r in test]; y = [ok(r["arms"].get(pick)) for r in test]
        up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
        out.append(f"== {cell} n {len(rows)}; ours ({A.OURS[cell]}) all {sc(rows, 'ours')}; adaptive box/ell a10_f5 all "
                   f"{sc(rows, 'box_a10_f5')} / {sc(rows, 'ell_a10_f5')}")
        out.append(f"  normalised G24 held-out pick {pick} test {sc(test, pick)} vs ours {sc(test, 'ours')} +{up}/-{dn} "
                   f"p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f} | best on all (optimistic) {best} {sc(rows, best)}")
        out.append(f"  strict grid, all pairs (rows kappa, cols thr {THR}):")
        for k in KAPPA:
            out.append(f"    k{k:<4}" + " ".join(f"{sc(rows, f'g24n_k{k}_t{t}')[0]:5d}" for t in THR))
        for a in ARMS + ["ours"]: t_ = tot.setdefault(a, [0, 0]); t_[0] += sc(rows, a)[0]; t_[1] += sc(rows, a)[1]
    if tot:
        b = max(ARMS, key=lambda a: tot[a])
        out.append(f"== ONE setting for all cells done: ours {tot['ours']}  best normalised G24 {b} {tot[b]}")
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
