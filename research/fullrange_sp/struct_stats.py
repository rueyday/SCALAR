#!/usr/bin/env python3
"""Line-cloud STRUCTURE statistics from infinite lines only (Plücker [m; d], no endpoints), so Semantic3D (PlueckerNet's
data, infinite lines) can be compared with the real cells and the synthetic generators on one yardstick.  Every
statistic is Sim(3)-invariant and computed per cloud (reference and query separately), after the 4000 cap.

    python research/fullrange_sp/struct_stats.py collect --out evaluation/struct_stats.pkl [--n_syn 300]
    python research/fullrange_sp/struct_stats.py report evaluation/struct_stats.pkl

Per cloud: n; manh = share of lines within 10 deg of the 3 dominant directions; ax1 = share on the most populated
direction; perp3 = the 3 dominant directions' mean |cos| (0 = mutually orthogonal); rep = median number of other
lines within 5 deg AND foot-point distance < 5% of the cloud extent (parallel repetition: facade grids, bundles);
iso = foot-point spread, smallest / largest singular value (flat vs volumetric); near = median foot distance to the
nearest line, / extent (density).  Per pair: labels, share of each cloud's lines that have a label, labels per
labelled reference line (many-to-many fan-out).
"""
import argparse, glob, os, pickle, sys, zlib
import multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f"{R}/third_party/ScalePluckerNet"
sys.path[:0] = [f"{R}/data_prep/common"]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def cap_idx(n, key, cap=4000):
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def cloud(P):
    m, d = P[:, :3], unit(P[:, 3:])
    f = np.cross(d, m)                                          # foot points (sign-invariant)
    c = np.median(f, 0); ext = np.percentile(np.linalg.norm(f - c, axis=1), 90) + 1e-12
    sel = np.random.default_rng(0).choice(len(d), min(len(d), 1500), replace=False)
    ds = d[sel]; M = np.abs(ds @ ds.T) > np.cos(np.radians(10)); left = np.ones(len(ds), bool); A, cnt = [], []
    for _ in range(3):
        cc = (M & left[None]).sum(1) * left; k = int(np.argmax(cc)); A.append(ds[k]); cnt.append(cc[k]); left &= ~M[k]
    A = np.array(A)
    on = np.abs(d @ A.T) > np.cos(np.radians(10))
    T = cKDTree(f / ext)
    nb = T.query_ball_point(f[sel] / ext, 0.05)
    rep = [int((np.abs(d[j] @ d[i]) > np.cos(np.radians(5))).sum() - 1) for i, j in zip(sel, nb)]
    sv = np.linalg.svd(f - f.mean(0), compute_uv=False)
    dn, _ = T.query(f / ext, 2)
    return dict(n=len(P), manh=float(on.any(1).mean()), ax1=float(on[:, 0].mean()),
                perp3=float(np.mean([abs(A[0] @ A[1]), abs(A[0] @ A[2]), abs(A[1] @ A[2])])),
                rep=float(np.median(rep)), iso=float(sv[2] / max(sv[0], 1e-12)), near=float(np.median(dn[:, 1])))


def pair_stats(src, pid, P1, P2, m):
    """P1 reference, P2 query (Plücker, any frame), m (2, K) [ref; query] label indices."""
    o = dict(src=src, pid=pid, labels=int(m.shape[1]),
             r_in=len(np.unique(m[0])) / len(P1), q_in=len(np.unique(m[1])) / len(P2),
             fan=float(m.shape[1] / max(len(np.unique(m[0])), 1)))
    for k, v in cloud(P1).items():
        o[f"r_{k}"] = v
    for k, v in cloud(P2).items():
        o[f"q_{k}"] = v
    return o


def _real(task):
    from line_prep import segments_to_plucker
    src, f = task
    g = np.load(f)
    if not bool(g["usable"]) or len(g["q1"]) < 20:
        return None
    pid = os.path.basename(f)[:-4]
    iq, ir = cap_idx(len(g["q1"]), f"{pid}|q"), cap_idx(len(g["r1"]), f"{pid}|r")
    mq = -np.ones(len(g["q1"]), int); mq[iq] = np.arange(len(iq))
    mr = -np.ones(len(g["r1"]), int); mr[ir] = np.arange(len(ir))
    a, b = mr[g["ri"]], mq[g["qi"]]; k = (a >= 0) & (b >= 0)
    P2 = segments_to_plucker(g["q1"][iq].astype(float), g["q2"][iq].astype(float))
    P1 = segments_to_plucker(g["r1"][ir].astype(float), g["r2"][ir].astype(float))
    return pair_stats(src, pid, P1, P2, np.stack([a[k], b[k]]))


def _syn(task):
    gen, seed = task
    sys.path.insert(0, SPN)
    import synthetic_gen as M
    np.random.seed(seed)
    pair, ok = M.GENERATORS[gen]["pair"], M.GENERATORS[gen]["ok"]
    while True:
        try:
            pr, _ = pair()
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        if ok(pr):
            break
    return pair_stats(gen, str(seed), pr["plucker1"].astype(float), pr["plucker2"].astype(float), np.asarray(pr["matches"]))


def _sem3d(i):
    d = _sem3d.D
    return pair_stats(_sem3d.name, str(i), d["plucker1"][i].astype(float), d["plucker2"][i].astype(float),
                      d["matches"][i].astype(int))


def collect(a):
    rows = []
    for split in ("semantic3D_train", "semantic3D_valid"):
        D = {k: pickle.load(open(f"{R}/third_party/PlueckerNet/dataset/{split}/{k}.pkl", "rb"), encoding="latin1")
             for k in ("matches", "plucker1", "plucker2")}
        idx = [i for i in range(len(D["plucker1"])) if 20 <= len(D["plucker1"][i]) <= 4000 and len(D["plucker2"][i]) >= 20]
        idx = idx[:a.n_sem]
        _sem3d.D, _sem3d.name = D, split.replace("semantic3D_", "sem3d_")
        with mp.get_context("fork").Pool(a.procs) as p:
            rows += [r for r in p.imap_unordered(_sem3d, idx, chunksize=8)]
        print(split, len(idx), flush=True)
    cells = {"ScanNet++": f"{R}/evaluation/pairs_gt/scannetpp_render", "space_cad": f"{R}/test_data/space/pairs_best_cap4000_all/cad",
             "space_flash": f"{R}/test_data/space/pairs_best_cap4000_all/flash_same",
             "spires_submap": f"{R}/test_data/spires/pairs_v1m_q30/spires_submap"}
    for extra in a.extra:                                         # name=dir (e.g. a new Spires reference arm)
        n, d = extra.split("=", 1); cells[n] = d
    tasks = [(c, f) for c, d in cells.items() for f in sorted(glob.glob(f"{d}/*.npz"))]
    with mp.get_context("spawn").Pool(a.procs) as p:
        rows += [r for r in p.imap_unordered(_real, tasks, chunksize=4) if r is not None]
    print("real", flush=True)
    tasks = [(g, 5000 + i) for g in a.gens for i in range(a.n_syn)]
    with mp.get_context("spawn").Pool(a.procs) as p:
        rows += list(p.imap_unordered(_syn, tasks, chunksize=4))
    pickle.dump(rows, open(a.out, "wb"))
    print(len(rows), "rows ->", a.out)


def report(files):
    import pandas as pd
    d = pd.concat([pd.DataFrame(pickle.load(open(f, "rb"))) for f in files])
    pd.set_option("display.width", 250)
    cols = ["labels", "r_in", "q_in", "fan", "r_n", "q_n", "r_manh", "q_manh", "r_ax1", "r_perp3", "r_rep", "q_rep",
            "r_iso", "q_iso", "r_near", "q_near"]
    for q in (10, 50, 90):
        print(f"\n-- p{q}")
        print(d.groupby("src")[cols].quantile(q / 100).round(3).to_string())
    print("\nn per source:", d.groupby("src").size().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default=f"{R}/evaluation/struct_stats.pkl")
    ap.add_argument("--gens", nargs="*", default=["fsp8", "fsp10"])
    ap.add_argument("--n_syn", type=int, default=300)
    ap.add_argument("--n_sem", type=int, default=400)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else report(a.files)


if __name__ == "__main__":
    main()
