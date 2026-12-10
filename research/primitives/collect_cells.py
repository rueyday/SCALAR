"""Collect every real cell into one analysis cache (query in the REFERENCE frame).

    python research/primitives/collect_cells.py [--scannet_n 200]

-> evaluation/primitive_stats/cells.pkl : list of dicts
   {cell, pid, Q (n,6 query lines mapped by GT into the reference frame, metric),
    L (m,6 reference lines), qi, ri (GT correspondences, gt_corr 10 deg / perp / 0.3),
    s_gt, perp}
Both sides capped to the 1500 longest lines (the benchmark convention).

Cells:
  scannetpp          SPLP mono -> Faro mesh creases (top-500 list, first --scannet_n scenes),
                     GT = rotation-aware keyframe alignment, perp 0.15 (as the benchmark)
  spires_submap, spires_full   test_data/spires/pairs{_best,}/ (TLS LiDAR reference; depth cells removed)
  space_cad, space_flash   test_data/space/pairs_best/{cad,flash_same}/
Only map-screen-passing pairs are kept (usable flag for spires/space; for ScanNet++
alignment must succeed and >= 12 GT corr, the benchmark inclusion rule).
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import align_to_gt, apply, gt_corr, read_db  # noqa: E402


def longest(X, cap=1500):
    return X if len(X) <= cap else X[np.argsort(-np.linalg.norm(X[:, 3:6] - X[:, :3], axis=1))[:cap]]


def from_npz(cell, f):
    g = np.load(f)
    if not bool(g["usable"]):
        return None
    Qr = np.hstack([g["q1"], g["q2"]]).astype(float)
    L = np.hstack([g["r1"], g["r2"]]).astype(float)
    s, Rm, t = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3)
    return dict(cell=cell, pid=os.path.basename(f)[:-4], Q=apply(Qr, s, Rm, t), L=L,
                qi=g["qi"], ri=g["ri"], s_gt=s, perp=float(g["perp"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scannet_n", type=int, default=200)
    a = ap.parse_args()
    out = []
    # ScanNet++
    scenes = [l.strip() for l in open(f"{R}/evaluation/real_train/test_scenes_top500.txt") if l.strip()]
    n_ok = 0
    for sc in scenes:
        if n_ok >= a.scannet_n:
            break
        db = f"{R}/evaluation/mono_maps/SPLP/scannetpp/{sc}.db"
        rf = f"{R}/evaluation/lidar_maps_scannetpp/{sc}__crease.npz"
        gt = f"/mnt/crucial/scannetpp_seq/{sc}/gt_tum.txt"
        if not (os.path.exists(db) and os.path.exists(rf) and os.path.exists(gt)):
            continue
        P, ts, C, Rwc = read_db(db, with_rot=True)
        if len(P) < 20:
            continue
        al = align_to_gt(ts, C, gt, Rwc=Rwc)
        if al is None:
            continue
        Q = apply(longest(P), *al[:3])
        L = longest(np.load(rf)["lines"].astype(float))
        if len(L) < 8:
            continue
        qi, ri = gt_corr(Q, L, perp=0.15)
        if len(qi) < 12:
            continue
        out.append(dict(cell="scannetpp", pid=sc, Q=Q, L=L, qi=qi, ri=ri, s_gt=al[0], perp=0.15))
        n_ok += 1
    print("scannetpp", n_ok, flush=True)
    # Spires: per-cell recommended set (by usable count): slam for full, best for submap
    for cell, root in (("spires_full", "pairs"), ("spires_submap", "pairs_best")):   # depth cells removed
        rows = [r for f in sorted(glob.glob(f"{R}/test_data/spires/{root}/{cell}/*.npz")) if (r := from_npz(cell, f))]
        out += rows
        print(cell, len(rows), flush=True)
    for cell, sub in (("space_cad", "cad"), ("space_flash", "flash_same")):
        rows = [r for f in sorted(glob.glob(f"{R}/test_data/space/pairs_best/{sub}/*.npz")) if (r := from_npz(cell, f))]
        out += rows
        print(cell, len(rows), flush=True)
    os.makedirs(f"{R}/evaluation/primitive_stats", exist_ok=True)
    pickle.dump(out, open(f"{R}/evaluation/primitive_stats/cells.pkl", "wb"))
    print("total", len(out))


if __name__ == "__main__":
    main()
