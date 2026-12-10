"""15%-GT oracle on a Spires variant cell (same protocol as evaluation/oracle_diag/cell15.py): shipped solver (C++), topk = all
oracle correspondences, cap 4000 as the evaluator, 11 seeds, median-rotation seed. Configs: the Spires preset threshold (1.995)
and the oracle-best (1.9995, nsamp 16000)."""
import sys, glob, os, json, zlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
R = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R}/research/studies"); sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
import grass_minimal as G
from registration import solve_sim3
INLIER, CAP = 0.15, 4000
CFGS = {"p1995": dict(proj_thresh=1.995, nsamp=3000), "p19995": dict(proj_thresh=1.9995, nsamp=16000)}

def one(f):
    pid = os.path.basename(f)[:-4]; g = np.load(f)
    Q, L = np.hstack([g["q1"], g["q2"]]).astype(float), np.hstack([g["r1"], g["r2"]]).astype(float)
    qi, ri = np.asarray(g["qi"], int), np.asarray(g["ri"], int)
    Pq, Pr = G.segments_to_plucker(Q[:, :3], Q[:, 3:6]), G.segments_to_plucker(L[:, :3], L[:, 3:6])
    kq, kr = G.cap_idx(len(Pq), f"{pid}|q", CAP), G.cap_idx(len(Pr), f"{pid}|r", CAP)
    mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq)); mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
    Gc = np.unique(np.stack([mr[ri], mq[qi]], 1), axis=0) if len(qi) else np.zeros((0, 2), int); Gc = Gc[(Gc >= 0).all(1)]
    res = dict(pid=pid, gt=int(len(Gc)), nr=int(len(L)), arms={})
    if len(Gc) >= 3:
        rng = np.random.default_rng(zlib.crc32(f"{pid}|{CAP}".encode())); S, extra = set(map(tuple, Gc.tolist())), []
        while len(extra) < int(round(len(Gc) * (1 - INLIER) / INLIER)):
            a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
            if (a, b) not in S: extra.append((a, b)); S.add((a, b))
        C = np.r_[Gc, np.array(extra)]
        ur, iR = np.unique(C[:, 0], return_inverse=True); uq, iQ = np.unique(C[:, 1], return_inverse=True)
        P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
        Rg, sg = np.asarray(g["R_gt"]), float(g["s_gt"])
        for k, c in CFGS.items():
            E = []
            for sd in range(11):
                Re, _, se = solve_sim3(Pq[kq][uq], Pr[kr][ur], P, topk=len(C), seed=sd, skew_min=0.3, **c)
                E.append([float(G.rot_err(np.asarray(Re), Rg)), abs(float(se) / sg - 1) * 100])
            E = np.array(E); res["arms"][k] = E[np.argsort(E[:, 0], kind="stable")[len(E) // 2]].tolist()
    return res

if __name__ == "__main__":
    d = sys.argv[1] if os.path.isabs(sys.argv[1]) else f"{R}/{sys.argv[1]}"
    fs = sorted(glob.glob(f"{d}/spires_submap/*.npz"))
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as ex:
        rows = list(ex.map(one, fs, chunksize=1))
    json.dump(rows, open(f"{d}/oracle15.json", "w"))
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    gt = np.array([r["gt"] for r in rows])
    line = f"{os.path.basename(d):24s} GT med {np.median(gt):5.0f}  >=3 {np.sum(gt >= 3):2d}  >=30 {np.sum(gt >= 30):2d}"
    for k in CFGS:
        line += f" | {k} strict {sum(ok(r['arms'].get(k)) for r in rows):2d} rot<5 {sum(bool(r['arms'].get(k)) and r['arms'][k][0] < 5 for r in rows):2d}"
    print(line)
    open(f"{R}/research/studies/spires_ref/results.txt", "a").write(line + "\n")
