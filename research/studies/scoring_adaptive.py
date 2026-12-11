#!/usr/bin/env python3
"""ADAPTIVE direction + foot inlier tests vs ours (G(2,4) overlap), 15% GT oracle (Ruey 2026-12-11).
Foot points are taken from the reference map's least-squares centre c (the point closest to all its lines, as the encoder),
and the foot tolerance is a % of L = max_j |q_j|, the largest centred foot point of the reference map (the encoder's |q|/max).
Under a hypothesis the query line becomes (v, p); its centred foot p_c = foot of (p - c) about direction v; reference q_r.
  box_a<deg>_f<%>   angle(v, +-dr) < a  AND  |p_c - q_r| < f% * L
  ell_a<deg>_f<%>   (|v - sg dr| / (2 sin(a/2)))^2 + (|p_c - q_r| / (f% L))^2 < 1, sg = sign(v.dr)
Everything else = research/studies/scoring_ablation.py: same correspondences, C2 hypotheses (nsamp 3000), selection by most
inliers, refit 3 alternating G(2,4) steps on the arm's inlier set, 11 seeds, median-rotation seed.  Ours = the shipped solver's
result at the cell's threshold (evaluation/solver_c2/gate_tune/<cell>.json, the same protocol; parity checked there).
    python scoring_adaptive.py run [--cells ...] [--procs P]     python scoring_adaptive.py summary"""
import argparse, glob, json, os, re, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = f"{R0}/evaluation/scoring_adaptive"
CELLS = {"scannetpp": ("pairs_crease_full", 3200), "spires": ("spires_shipped", 4000), "space": ("space_new", 4000)}
OURS = {"scannetpp": "k0.3_p1.984", "space": "k0.3_p1.984", "spires": "k0.3_p1.9995"}
ANG = (2, 5, 10, 20, 30); FOOT = (0.25, 0.5, 1, 2, 5, 10)
ARMS = [f"{k}_a{a}_f{f}" for k in ("box", "ell") for a in ANG for f in FOOT]


def ls_centre(d, f):
    """point closest to all lines (d unit, f any point on the line): sum (I - d d^T) (c - f) = 0."""
    P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    return np.linalg.lstsq(P.sum(0), np.einsum('nij,nj->i', P, f), rcond=None)[0]


def ref_frame(f, cap):
    import grass_minimal as G
    from lib.sim3_solver import _dir_foot
    pid = os.path.basename(f)[:-4]; g = np.load(f)
    L = np.hstack([g['r1'], g['r2']]).astype(float)
    Pr = G.segments_to_plucker(L[:, :3], L[:, 3:6])[G.cap_idx(len(L), f'{pid}|r', cap)]
    d, fo = _dir_foot(Pr)
    c = ls_centre(d, fo)
    q = (fo - c) - d * ((fo - c) * d).sum(-1, keepdims=True)
    return c, float(np.linalg.norm(q, axis=-1).max())


def residuals(C, R, t, s, c, Lmax):
    from lib.sim3_solver import _transform
    dq, fq, dr, fr = C
    v, p = _transform(dq, fq, R, t, s)
    pc = (p - c) - v * ((p - c) * v).sum(-1, keepdims=True)
    qr = (fr - c) - dr * ((fr - c) * dr).sum(-1, keepdims=True)
    cs = (v * dr).sum(-1)
    ang = np.degrees(np.arccos(np.clip(np.abs(cs), 0, 1)))
    l2 = np.sqrt(np.maximum(2 - 2 * np.abs(cs), 0))                       # |v - sg dr|, sg = sign(v.dr)
    fd = np.linalg.norm(pc - qr, axis=-1) / Lmax
    return [x.astype(np.float32) for x in (ang, l2, fd)]


def masks(arm, ang, l2, fd):
    k = arm.split("_"); a, f = float(k[1][1:]), float(k[2][1:]) / 100
    if k[0] == "box": return (ang < a) & (fd < f)
    return (l2 / (2 * np.sin(np.radians(a) / 2))) ** 2 + (fd / f) ** 2 < 1


def one(job):
    fpath, cap, cell = job
    pid = os.path.basename(fpath)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from lib.sim3_solver import _alternation_step
    pid, ngt, d = S.corr(fpath, cap)
    res = dict(cell=os.path.basename(os.path.dirname(fpath)), group=cell, pid=pid, gt=ngt, arms={})
    if d is not None:
        c, Lmax = ref_frame(fpath, cap); res["Lmax"] = Lmax
        E = {a: [] for a in ARMS}
        for sd in range(S.SEEDS):
            C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], sd)
            if H is None:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            R, t, s = H; dq, fq, dr, fr = C
            cnt = {a: np.zeros(len(R), int) for a in ARMS}
            for lo in range(0, len(R), 512):
                sl = slice(lo, lo + 512); rr = residuals(C, R[sl], t[sl], s[sl], c, Lmax)
                for a in ARMS: cnt[a][sl] = masks(a, *rr).sum(1)
            for a in ARMS:
                b = int(np.argmax(cnt[a])); Rb, tb, sb = R[b], t[b], float(s[b])
                inl = masks(a, *residuals(C, Rb[None], tb[None], np.array([sb]), c, Lmax))[0]
                for _ in range(3):
                    st = _alternation_step(dq[inl], fq[inl], dr[inl], fr[inl], Rb, tb, sb, 1e3) if inl.sum() >= 2 else None
                    if st is None: break
                    Rb, tb, sb = st
                E[a].append([S.rot_err(np.asarray(Rb), d["Rg"]), abs(float(sb) / d["sg"] - 1) * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def group(cell, pid):
    if cell == "scannetpp": return pid[:10]
    if cell == "space": return pid.split("__")[0]
    return re.sub(r"^\d{4}-\d{2}-\d{2}-|-\d+$", "", pid.split("__")[0])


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
        ours = {r["pid"]: r["arms"].get(OURS[cell]) for r in json.load(open(f"{R0}/evaluation/solver_c2/gate_tune/{cell}.json"))}
        for r in rows: r["arms"]["ours"] = ours[r["pid"]]
        half = {r["pid"]: zlib.crc32(group(cell, r["pid"]).encode()) % 2 for r in rows}
        tune = [r for r in rows if half[r["pid"]] == 0]; test = [r for r in rows if half[r["pid"]] == 1]
        sc = lambda S_, a: (sum(ok(r["arms"].get(a)) for r in S_), sum(r5(r["arms"].get(a)) for r in S_))
        out.append(f"== {cell} n {len(rows)} (tune {len(tune)} / test {len(test)}); ours ({OURS[cell]}) all {sc(rows, 'ours')} test {sc(test, 'ours')}")
        for kind in ("box", "ell"):
            arms = [a for a in ARMS if a.startswith(kind)]
            pick = max(arms, key=lambda a: sc(tune, a)); best = max(arms, key=lambda a: sc(rows, a))
            x = [ok(r["arms"]["ours"]) for r in test]; y = [ok(r["arms"].get(pick)) for r in test]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            out.append(f"  {kind}: held-out pick {pick:14s} test {sc(test, pick)} vs ours {sc(test, 'ours')}  +{up}/-{dn} "
                       f"p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f}  | best on all (optimistic) {best} {sc(rows, best)}")
            out.append(f"    strict grid, all pairs (rows angle {ANG}, cols foot % of max|q| {FOOT}):")
            for an in ANG:
                out.append(f"      a{an:<3}" + " ".join(f"{sc(rows, f'{kind}_a{an}_f{f}')[0]:5d}" for f in FOOT))
        for a in ARMS + ["ours"]: t = tot.setdefault(a, [0, 0]); t[0] += sc(rows, a)[0]; t[1] += sc(rows, a)[1]
    if tot:
        out.append("== ONE setting for all cells (sum over the cells done): ours " + str(tot["ours"]))
        for kind in ("box", "ell"):
            b = max((a for a in ARMS if a.startswith(kind)), key=lambda a: tot[a]); out.append(f"  best single {kind}: {b} {tot[b]}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        d, cap = CELLS[cell]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*/*.npz"))
        jobs += [(f, cap, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 100 == 0: print(i, len(jobs), flush=True)
    summary()
