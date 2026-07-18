#!/usr/bin/env python3
"""
build_gt_correspondences.py
===========================
Precompute ground-truth line correspondences for every benchmark pair by
applying the GT Sim(3) and gating on ENDPOINT-FREE criteria (direction
angle + perpendicular distance to the infinite reference line — segment
length never enters, since cross-modal fragments of the same physical edge
have different extents).

Per pair, saves a self-contained npz to test_data/7scenes/gt_corr/:
    q1, q2, r1, r2       endpoints of the len_percentile-40 filtered maps
                         (for visualization only; correspondences are
                         endpoint-free)
    s_gt, R_gt, t_gt     GT Sim(3) (mono -> ref)
    corr                 (K, 2) int array: [query_idx, ref_idx] of all GT
                         inlier pairs within the gate (many-to-many —
                         fragmentation preserved)
    ang_deg, perp_m      per-correspondence residuals

Also writes gt_corr/index.txt with per-pair counts, used as the benchmark
inclusion gate: pairs with fewer than MIN_GT_CORR ground-truth
correspondences are excluded as badly constructed (the maps do not share
enough structure for registration to be well-posed).

Usage: python tools/build_gt_correspondences.py [--ang 15] [--perp 0.15]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_real_noise import load_segments, read_db  # noqa: E402
from eval_registration_gt import compose_gt, gt_alignment  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "test_data", "7scenes")
OUT = os.path.join(BASE, "gt_corr")
SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen",
          "stairs"]


def gt_correspondences(q1, q2, r1, r2, s, R, t, ang_deg, perp_m):
    """All (i, j) pairs whose GT-transformed query line agrees with ref
    line j in direction (< ang_deg) and perpendicular midpoint-to-
    infinite-line distance (< perp_m). Endpoint-free."""
    a1 = (s * (R @ q1.T)).T + t
    a2 = (s * (R @ q2.T)).T + t
    qd = a2 - a1
    qd /= np.linalg.norm(qd, axis=1, keepdims=True) + 1e-12
    qm = (a1 + a2) / 2
    rd = r2 - r1
    rd /= np.linalg.norm(rd, axis=1, keepdims=True) + 1e-12
    cos = np.abs(qd @ rd.T)                                # (Nq, Nr)
    ok_ang = cos > np.cos(np.deg2rad(ang_deg))
    # perpendicular distance of query midpoint to each ref INFINITE line
    v = qm[:, None, :] - r1[None, :, :]                    # (Nq, Nr, 3)
    perp = np.linalg.norm(np.cross(v, rd[None, :, :]), axis=-1)
    ok = ok_ang & (perp < perp_m)
    i, j = np.where(ok)
    ang = np.degrees(np.arccos(np.clip(cos[i, j], 0, 1)))
    return np.stack([i, j], 1).astype(np.int32), ang, perp[i, j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ang", type=float, default=15.0)
    ap.add_argument("--perp", type=float, default=0.15)
    ap.add_argument("--len-percentile", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    lines = [f"# GT correspondences: angle<{args.ang} deg, "
             f"perp<{args.perp} m (endpoint-free), len_pct "
             f"{args.len_percentile}",
             "# pair  n_corr  n_query_matched  n_query  n_ref"]
    for scene in SCENES:
        sd = os.path.join(BASE, scene)
        rdbs = sorted(glob.glob(os.path.join(sd, "*_rgbd.db")))
        if not rdbs:
            continue
        rgbd_db = read_db(rdbs[0])
        rseq = os.path.basename(rdbs[0]).replace("_rgbd.db", "")
        rgbd_al, _ = gt_alignment(
            rgbd_db, os.path.join(sd, rseq, "gt_tum.txt"), 0.3)
        if rgbd_al is None:
            continue
        r1, r2 = load_segments(rgbd_db,
                               len_percentile=args.len_percentile)
        for mp in sorted(glob.glob(os.path.join(sd, "*_mono.db"))):
            seq = os.path.basename(mp).replace("_mono.db", "")
            mdb = read_db(mp)
            mal, _ = gt_alignment(
                mdb, os.path.join(sd, seq, "gt_tum.txt"), 0.3)
            if mal is None:
                continue
            s, R, t = compose_gt(mal, rgbd_al)
            t = np.asarray(t).reshape(3)
            q1, q2 = load_segments(mdb,
                                   len_percentile=args.len_percentile)
            corr, ang, perp = gt_correspondences(
                q1, q2, r1, r2, s, R, t, args.ang, args.perp)
            nq_matched = len(np.unique(corr[:, 0]))
            np.savez_compressed(
                os.path.join(OUT, f"{scene}_{seq}.npz"),
                q1=q1.astype(np.float32), q2=q2.astype(np.float32),
                r1=r1.astype(np.float32), r2=r2.astype(np.float32),
                s_gt=s, R_gt=R, t_gt=t,
                corr=corr, ang_deg=ang.astype(np.float32),
                perp_m=perp.astype(np.float32))
            lines.append(f"{scene}/{seq}  {len(corr)}  {nq_matched}  "
                         f"{len(q1)}  {len(r1)}")
            print(lines[-1], flush=True)

    with open(os.path.join(OUT, "index.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {OUT}/index.txt")


if __name__ == "__main__":
    main()
