#!/usr/bin/env python3
"""
export_kitti_gt_depth.py
========================
Project Velodyne scans into cam2 to produce TUM-format ground-truth depth
PNGs for a KITTI odometry sequence, so third_party/Structure-PLP-SLAM can run in RGBD
mode on a camera+GT-depth query.

Sparse LiDAR depth (~5% of pixels) is densified with a small iterative
min-filter (nearest-surface fill) so keypoint/line depth reads succeed.

Output (into an existing TUM-style shadow dir with rgb/ + rgb.txt):
  <seq_dir>/depth/<timestamp>.png   uint16, depth_m * 1000
  <seq_dir>/depth.txt

Usage:
  python tools/export_kitti_gt_depth.py --kitti_seq 07 \
      --seq test_data/kitti/tum07
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

KITTI_ROOT = Path("/mnt/crucial/kitti")


def load_calib(seq):
    calib = {}
    with open(KITTI_ROOT / "sequences" / seq / "calib.txt") as f:
        for line in f:
            k, v = line.split(":", 1)
            calib[k.strip()] = np.fromstring(v, sep=" ")
    P2 = calib["P2"].reshape(3, 4)
    Tr = np.eye(4)
    Tr[:3] = calib["Tr"].reshape(3, 4)
    return P2, Tr


def densify(depth, iters=3, k=5):
    """Fill zero pixels with the nearest (minimum) valid depth in a small
    neighbourhood; original measurements are never overwritten."""
    kernel = np.ones((k, k), np.uint8)
    filled = depth.copy()
    for _ in range(iters):
        big = np.where(filled > 0, filled, np.float32(1e9))
        er = cv2.erode(big, kernel)
        filled = np.where(filled > 0, filled,
                          np.where(er < 1e8, er, 0.0)).astype(np.float32)
    return filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti_seq", required=True)
    ap.add_argument("--seq", required=True,
                    help="TUM-style shadow dir with rgb.txt")
    ap.add_argument("--shape", default="370x1226")
    args = ap.parse_args()

    H, W = (int(x) for x in args.shape.split("x"))
    P2, Tr = load_calib(args.kitti_seq)
    velo_dir = KITTI_ROOT / "sequences" / args.kitti_seq / "velodyne"
    seq_dir = Path(args.seq)
    depth_dir = seq_dir / "depth"
    depth_dir.mkdir(exist_ok=True)

    entries = []
    with open(seq_dir / "rgb.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            entries.append(line.split()[0])

    lines_out = ["# ts filename"]
    for i, ts in enumerate(entries):
        pts = np.fromfile(velo_dir / f"{i:06d}.bin",
                          dtype=np.float32).reshape(-1, 4)
        pts = pts[pts[:, 0] > 1.0]                 # in front of the sensor
        X = (Tr @ np.concatenate([pts[:, :3], np.ones((len(pts), 1))],
                                 axis=1).T)        # (4, N) cam0 frame
        z = X[2]
        ok = z > 0.5
        uvw = P2 @ X[:, ok]
        u = np.round(uvw[0] / uvw[2]).astype(int)
        v = np.round(uvw[1] / uvw[2]).astype(int)
        z = z[ok]
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z = u[inb], v[inb], z[inb]
        depth = np.zeros((H, W), np.float32)
        order = np.argsort(-z)                     # nearest point wins
        depth[v[order], u[order]] = z[order]
        depth = densify(depth)
        png = (np.clip(depth, 0, 65.5) * 1000).astype(np.uint16)
        name = f"depth/{ts}.png"
        cv2.imwrite(str(seq_dir / name), png)
        lines_out.append(f"{ts} {name}")
        if i % 200 == 0:
            print(f"{i}/{len(entries)}  valid px "
                  f"{(depth > 0).mean() * 100:.1f}%", flush=True)

    (seq_dir / "depth.txt").write_text("\n".join(lines_out) + "\n")
    print(f"done: {len(entries)} depth frames -> {depth_dir}")


if __name__ == "__main__":
    main()
