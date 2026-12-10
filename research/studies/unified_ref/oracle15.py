#!/usr/bin/env python3
"""15%-GT oracle on any pair directory (research/studies/spires_ref/oracle_variant.py = evaluation/oracle_diag/cell15.py
protocol): GT correspondences after the evaluator's cap + random wrong ones to 15% inliers, shipped solver (C++), 11 seeds,
median-rotation seed; configs = the default threshold 1.984 (nsamp 3000) and the oracle-best 1.9995 (nsamp 16000).
    python oracle15.py DIR [--cap 4000] [--procs 6]          (DIR holds *.npz, or cell subdirs of them)
Writes DIR/oracle15.json and prints per-cell GT median, pairs >= 3 GT, strict / rot<5 for both configs.
"""
import argparse, glob, json, os, sys, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f'{R}/research/studies'); sys.path.insert(0, f'{R}/third_party/ScalePluckerNet')
INLIER = 0.15
CFGS = {'p1984': dict(proj_thresh=1.984, nsamp=3000), 'p19995': dict(proj_thresh=1.9995, nsamp=16000)}


def one(t):
    f, cap = t
    import grass_minimal as G
    from registration import solve_sim3
    pid = os.path.basename(f)[:-4]; g = np.load(f)
    Q, L = np.hstack([g['q1'], g['q2']]).astype(float), np.hstack([g['r1'], g['r2']]).astype(float)
    qi, ri = np.asarray(g['qi'], int), np.asarray(g['ri'], int)
    Pq, Pr = G.segments_to_plucker(Q[:, :3], Q[:, 3:6]), G.segments_to_plucker(L[:, :3], L[:, 3:6])
    kq, kr = G.cap_idx(len(Pq), f'{pid}|q', cap), G.cap_idx(len(Pr), f'{pid}|r', cap)
    mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq)); mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
    Gc = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int); Gc = Gc[(Gc >= 0).all(1)]
    res = dict(cell=os.path.basename(os.path.dirname(f)), pid=pid, gt=int(len(Gc)), nr=int(len(L)), arms={})
    if len(Gc) >= 3:
        rng = np.random.default_rng(zlib.crc32(f'{pid}|{cap}'.encode())); S, extra = set(map(tuple, Gc.tolist())), []
        while len(extra) < int(round(len(Gc) * (1 - INLIER) / INLIER)):
            a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
            if (a, b) not in S: extra.append((a, b)); S.add((a, b))
        C = np.r_[Gc, np.array(extra)]
        ur, iR = np.unique(C[:, 0], return_inverse=True); uq, iQ = np.unique(C[:, 1], return_inverse=True)
        P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
        Rg, sg = np.asarray(g['R_gt']), float(g['s_gt'])
        for k, c in CFGS.items():
            E = []
            for sd in range(11):
                Re, _, se = solve_sim3(Pq[kq][uq], Pr[kr][ur], P, topk=len(C), seed=sd, skew_min=0.3, **c)
                E.append([float(G.rot_err(np.asarray(Re), Rg)), abs(float(se) / sg - 1) * 100])
            E = np.array(E); res['arms'][k] = E[np.argsort(E[:, 0], kind='stable')[len(E) // 2]].tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir'); ap.add_argument('--cap', type=int, default=4000); ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    fs = sorted(glob.glob(f'{a.dir}/*.npz')) or sorted(glob.glob(f'{a.dir}/*/*.npz'))
    with ProcessPoolExecutor(a.procs) as ex:
        rows = list(ex.map(one, [(f, a.cap) for f in fs], chunksize=1))
    json.dump(rows, open(f'{a.dir}/oracle15.json', 'w'))
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    for cell in sorted({r['cell'] for r in rows}):
        rs = [r for r in rows if r['cell'] == cell]; gt = np.array([r['gt'] for r in rs])
        line = f'{a.dir.rstrip("/").split("/")[-1]:24s} {cell:14s} n {len(rs):4d} GT med {np.median(gt):5.0f} >=3 {np.sum(gt >= 3):4d}'
        for k in CFGS:
            line += f' | {k} strict {sum(ok(r["arms"].get(k)) for r in rs):4d} rot<5 {sum(bool(r["arms"].get(k)) and r["arms"][k][0] < 5 for r in rs):4d}'
        print(line)


if __name__ == '__main__':
    main()
