#!/usr/bin/env python3
"""Normalised G(2,4) with kappa = 1, fine per-cell threshold grid, and the normalising LENGTH as the only choice
(Ruey 2026-12-11: "let's see if we can make k=1 match them with per threshold").
Line embedding span{[d; 0], [q / L; 1]}, q = foot from the reference least-squares centre (query line transformed), with
  L = max |q_j|   (the encoder's normaliser)   |   rms |q_j|   |   median |q_j|   over the reference map.
Everything else = scoring_g24norm.py (15% oracle, C2 hypotheses nsamp 3000, most inliers, refit 3 G(2,4) steps on the inliers,
11 seeds).     python scoring_g24norm2.py run [--cells ...] [--procs P]     python scoring_g24norm2.py summary"""
import argparse, glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
import scoring_adaptive as A
OUT = os.environ.get("G24N_OUT", f"{R0}/evaluation/scoring_g24norm2")
LEN = tuple(os.environ.get("G24N_LEN", "max,rms,med").split(","))   # 2026-12-11: ScanNet++ run with rms only
THR = (1.95, 1.96, 1.965, 1.97, 1.975, 1.98, 1.984, 1.987, 1.99, 1.992, 1.994, 1.995, 1.996, 1.997, 1.998)
ARMS = [f"n_{l}_t{t}" for l in LEN for t in THR]


def ref_lengths(fpath, cap):
    import grass_minimal as G
    from lib.sim3_solver import _dir_foot
    pid = os.path.basename(fpath)[:-4]; g = np.load(fpath)
    L = np.hstack([g['r1'], g['r2']]).astype(float)
    Pr = G.segments_to_plucker(L[:, :3], L[:, 3:6])[G.cap_idx(len(L), f'{pid}|r', cap)]
    d, fo = _dir_foot(Pr); c = A.ls_centre(d, fo)
    q = np.linalg.norm((fo - c) - d * ((fo - c) * d).sum(-1, keepdims=True), axis=-1)
    return c, {"max": float(q.max()), "rms": float(np.sqrt((q * q).mean())), "med": float(np.median(q))}


def overlaps(C, R, t, s, c, Ls):
    from lib.sim3_solver import _transform, _basis
    dq, fq, dr, fr = C
    v, p = _transform(dq, fq, R, t, s)
    pc = (p - c) - v * ((p - c) * v).sum(-1, keepdims=True)
    qr = (fr - c) - dr * ((fr - c) * dr).sum(-1, keepdims=True)
    return [((np.swapaxes(_basis(v, pc / Ls[l]), -1, -2) @ _basis(dr, qr / Ls[l])) ** 2).sum((-2, -1)).astype(np.float32) for l in LEN]


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from lib.sim3_solver import _alternation_step
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        c, Ls = ref_lengths(fpath, cap); res["L"] = Ls
        E = {a: [] for a in ARMS}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C
            cnt = {a: np.zeros(len(R), int) for a in ARMS}
            for lo in range(0, len(R), 512):
                sl = slice(lo, lo + 512); ov = overlaps(C, R[sl], t[sl], s[sl], c, Ls)
                for i, l in enumerate(LEN):
                    for th in THR: cnt[f"n_{l}_t{th}"][sl] = (ov[i] > th).sum(1)
            for a in ARMS:
                l, th = a.split("_")[1], float(a.split("_")[2][1:]); i = LEN.index(l)
                b = int(np.argmax(cnt[a])); Rb, tb, sb = R[b], t[b], float(s[b])
                inl = overlaps(C, Rb[None], tb[None], np.array([sb]), c, Ls)[i][0] > th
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
        ks = {r["pid"] for r in rows}
        ours = {r["pid"]: r["arms"].get(A.OURS[cell]) for r in json.load(open(f"{R0}/evaluation/solver_c2/gate_tune/{cell}.json"))}
        adp = {}
        for f in glob.glob(f"{A.OUT}/pairs/{cell}__*.json"):
            r = json.load(open(f))
            if r["pid"] in ks: adp[r["pid"]] = r["arms"]
        cov = [k for k in ks if k in adp]
        af = lambda a: sum(ok(adp[k].get(a)) for k in cov)
        bb = max((a for a in next(iter(adp.values()))), key=af) if adp else None
        out.append(f"== {cell} n {len(rows)}: ours {sum(ok(ours[r['pid']]) for r in rows)}"
                   + (f" | angle+foot on {len(cov)} of them: a10_f5 {af('box_a10_f5')} a10_f10 {af('box_a10_f10')} best {bb} {af(bb)}"
                      f"  (ours on those {sum(ok(ours[k]) for k in cov)}; normalised on those: see 'cov' row)" if adp else ""))
        out.append("   thr      " + " ".join(f"{t:>6}" for t in THR))
        for l in LEN:
            out.append(f"   L={l:<4} all " + " ".join(f"{sum(ok(r['arms'].get(f'n_{l}_t{t}')) for r in rows):6d}" for t in THR))
            if adp and len(cov) < len(rows):
                out.append(f"   L={l:<4} cov " + " ".join(f"{sum(ok(r['arms'].get(f'n_{l}_t{t}')) for r in rows if r['pid'] in adp):6d}" for t in THR))
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        dd, cap = A.CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        n = int(os.environ.get("G24N_SUBSET", "0"))   # 2026-12-11: fixed random subset (seed 0) to prove the point faster
        if n and n < len(fs): fs = [fs[i] for i in sorted(np.random.default_rng(0).choice(len(fs), n, replace=False))]
        jobs += [(f, cap, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 100 == 0: print(i, len(jobs), flush=True)
    summary()
