"""Spires q3200 cell with a different reference LINE SOURCE (Ruey 2026-11-22: "segmenting lines different from reference could
be a way to improve solvable pairs"). Same 84 units, query maps, GT Sim(3), perp and usable flags as test_data/spires/pairs_q3200;
the reference = <source> whole-walk lines -> the shipped corridor rule (build_pairs_tube.py: segment midpoints within R m (XY) of
the unit's own GT trajectory, R the largest of 15,12,10,8,6,5,4 leaving <= --budget lines) -> qi/ri recomputed with gt_corr.

    python research/studies/spires_ref/build_variant.py --source ref_v1m --out test_data/spires/variants/v1m
Sources: a dir of <walk>__tls.npz (`lines`), or a dir of <site>.npz site caches (pr6k32 cells), cropped to the walk area."""
import argparse, glob, os, re, sys, json
import numpy as np
from scipy.spatial import cKDTree
from multiprocessing import Pool
R = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R}/data_prep/common")
from space_common import gt_corr, apply
SP = f"{R}/test_data/spires"
RADII = (15, 12, 10, 8, 6, 5, 4)
SELECT = os.environ.get("SELECT", "radius")   # reference selection under the budget: radius | length
site_of = lambda w: re.sub(r"-\d+$", "", re.sub(r"^\d{4}-\d{2}-\d{2}-", "", w))

def source_lines(src, walk):
    d = src if os.path.isabs(src) else f"{SP}/{src}"
    f = f"{d}/{walk}__tls.npz"
    if os.path.exists(f):
        return np.load(f)["lines"].astype(float)
    f = f"{d}/{site_of(walk)}.npz"
    L = np.load(f)["lines"].astype(float)
    T = np.loadtxt(f"{SP}/seq/{walk}/gt_tum.txt")[:, 1:4]
    lo, hi = T.min(0) - 30, T.max(0) + 30                           # pipeline.walk_area
    mid = (L[:, :3] + L[:, 3:6]) / 2
    return L[np.all((mid > lo) & (mid < hi), axis=1)]

def build(task):
    f, src, out, budget = task
    pid = os.path.basename(f)[:-4]; walk = pid.split("__")[0]
    g = dict(np.load(f, allow_pickle=True))
    L = source_lines(src, walk)
    T = np.loadtxt(f"{SP}/seq/{pid}/gt_tum.txt")[:, 1:3]
    d = cKDTree(T).query(((L[:, :2] + L[:, 3:5]) / 2))[0]
    if SELECT == "radius":                                        # shipped: shrink the corridor until <= budget
        for rad in RADII:
            keep = d < rad
            if keep.sum() <= budget:
                break
    else:                                                         # "length": 15 m corridor, the `budget` longest segments
        rad = float(os.environ.get("CORR_R", RADII[0]))       # corridor half-width (m) for the length rule
        keep = d < rad
        if keep.sum() > budget:
            ln = np.linalg.norm(L[:, 3:6] - L[:, :3], axis=1)
            idx = np.flatnonzero(keep)
            keep = np.zeros(len(L), bool); keep[idx[np.argsort(-ln[idx], kind="stable")[:budget]]] = True
    Lc = L[keep]
    Q = np.hstack([g["q1"], g["q2"]]).astype(float)
    Qt = apply(Q, float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3))
    qi, ri = [], []
    for i in range(0, len(Qt), 256):
        a, b = gt_corr(Qt[i:i + 256], Lc, perp=float(g["perp"]))
        qi.append(a + i); ri.append(b)
    qi = np.concatenate(qi).astype(int) if qi else np.zeros(0, int); ri = np.concatenate(ri).astype(int) if ri else np.zeros(0, int)
    g.update(r1=Lc[:, :3].astype(g["r1"].dtype), r2=Lc[:, 3:6].astype(g["r2"].dtype), qi=qi, ri=ri, tube_r=rad)
    os.makedirs(f"{out}/spires_submap", exist_ok=True)
    np.savez_compressed(f"{out}/spires_submap/{pid}.npz", **g)
    return dict(pid=pid, n_src=int(len(L)), n_ref=int(len(Lc)), r=rad, gt=int(len(qi)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=3200); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else f"{R}/{a.out}"
    fs = sorted(glob.glob(f"{SP}/pairs_q3200/spires_submap/*.npz"))
    with Pool(a.procs) as p:
        rows = p.map(build, [(f, a.source, out, a.budget) for f in fs])
    json.dump(rows, open(f"{out}/build.json", "w"), indent=0)
    gt = np.array([r["gt"] for r in rows])
    print(f"{a.source}: pairs {len(rows)}, ref lines median {np.median([r['n_ref'] for r in rows]):.0f}, GT median {np.median(gt):.0f}, "
          f">=3 GT {np.sum(gt >= 3)}, >=10 {np.sum(gt >= 10)}, >=30 {np.sum(gt >= 30)}")
