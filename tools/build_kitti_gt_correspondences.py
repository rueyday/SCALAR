#!/usr/bin/env python3
"""
build_kitti_gt_correspondences.py
=================================
KITTI analog of build_gt_correspondences.py: precompute ground-truth line
correspondences between a camera-line query map and the LiDAR-edge
reference map by applying the GT Sim(3) (Umeyama alignment of the query
keyframes onto KITTI GT poses; the LiDAR reference already lives in the
GT frame).

Criterion is endpoint-free (direction angle + perpendicular distance of
the query midpoint to the infinite reference line), same as 7-Scenes but
with an outdoor-scaled distance gate (default 0.5 m; the 7-Scenes 0.15 m
count is also reported for reference).

Per pair saves test_data/kitti/gt_corr/<seq>_<query>.npz:
    q1, q2, r1, r2, s_gt, R_gt, t_gt, corr (K,2), ang_deg, perp_m
plus gt_corr/index.txt with counts at both gates.

Usage: python tools/build_kitti_gt_correspondences.py \
           [--seqs 06,07] [--query camlines] [--ref lidarv2]
           [--ang 15] [--perp 0.5] [--len-percentile 40]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_real_noise import load_segments, read_db  # noqa: E402
from build_gt_correspondences import gt_correspondences  # noqa: E402
from eval_kitti_registration import gt_alignment_kitti  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "test_data", "kitti")
OUT = os.path.join(BASE, "gt_corr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="06,07")
    ap.add_argument("--query", default="camlines",
                    help="query db suffix; falls back to rgbgt")
    ap.add_argument("--ref", default="lidarv2")
    ap.add_argument("--ang", type=float, default=15.0)
    ap.add_argument("--perp", type=float, default=0.5)
    ap.add_argument("--len-percentile", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    lines = [f"# KITTI GT correspondences: angle<{args.ang} deg, "
             f"perp<{args.perp} m (endpoint-free), len_pct "
             f"{args.len_percentile}; n_corr_tight = count at 0.15 m",
             "# pair  n_corr  n_corr_tight  n_query_matched  n_query  n_ref"]
    for seq in args.seqs.split(","):
        qsuf = args.query
        qpath = os.path.join(BASE, f"{seq}_{qsuf}.db")
        if not os.path.exists(qpath):
            qsuf = "rgbgt"
            qpath = os.path.join(BASE, f"{seq}_{qsuf}.db")
        rpath = os.path.join(BASE, "lidar_lines", f"{seq}_{args.ref}.db")
        if not os.path.exists(qpath) or not os.path.exists(rpath):
            print(f"{seq}: missing data"); continue
        qdb = read_db(qpath)
        al, err = gt_alignment_kitti(qdb, seq, max_rmse=15.0)
        if al is None:
            print(f"{seq}: GT alignment failed ({err})"); continue
        s, R, t = al[0], al[1], np.asarray(al[2]).reshape(3)
        q1, q2 = load_segments(qdb, len_percentile=args.len_percentile)
        r1, r2 = load_segments(read_db(rpath),
                               len_percentile=args.len_percentile)
        corr, ang, perp = gt_correspondences(
            q1, q2, r1, r2, s, R, t, args.ang, args.perp)
        n_tight = int((perp < 0.15).sum())
        nq_matched = len(np.unique(corr[:, 0])) if len(corr) else 0
        np.savez_compressed(
            os.path.join(OUT, f"{seq}_{qsuf}.npz"),
            q1=q1.astype(np.float32), q2=q2.astype(np.float32),
            r1=r1.astype(np.float32), r2=r2.astype(np.float32),
            s_gt=s, R_gt=R, t_gt=t,
            corr=corr, ang_deg=ang.astype(np.float32),
            perp_m=perp.astype(np.float32))
        lines.append(f"{seq}/{qsuf}  {len(corr)}  {n_tight}  "
                     f"{nq_matched}  {len(q1)}  {len(r1)}")
        print(lines[-1], flush=True)

    with open(os.path.join(OUT, "index.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {OUT}/index.txt")


if __name__ == "__main__":
    main()
