#!/usr/bin/env python3
"""
build_kitti_camline_map.py
==========================
High-quality camera line map for KITTI: LSD 2D segments lifted to 3D with
per-frame depth at the SLAM keyframe poses, accumulated in the map frame,
and collinear-merged. Replaces the SLAM's triangulated line landmarks
(metre-level position noise) with depth-accurate lines — same input data
(camera images + the depth channel the query SLAM already used), denser
and far more precise, which is what cross-modal verification needs.

Output: test_data/kitti/<seq>_camlines.db (same msgpack schema; keyframes
copied from the SLAM db so trajectory-based GT alignment still works).

Usage:
  python tools/build_kitti_camline_map.py --seq 06
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import msgpack
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_kitti_mesh import merge_colinear  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "test_data" / "kitti"

K = np.array([[707.0912, 0.0, 601.8873],
              [0.0, 707.0912, 183.1104],
              [0.0, 0.0, 1.0]])
MIN_LEN_PX = 40        # 2D length gate
DEPTH_SAMPLES = 12     # samples along the segment for robust depth
MIN_VALID = 6
MAX_DEPTH = 35.0       # m — beyond this, depth (and LiDAR overlap) is thin
KF_STRIDE = 2
MIN_LEN_3D = 0.5       # m


def quat_to_R(q):
    """OpenVSLAM msgpack rot_cw quaternion [x, y, z, w] -> R."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    args = ap.parse_args()

    slam_db = BASE / f"{args.seq}_rgbgt.db"
    tum_dir = BASE / f"tum{args.seq}"
    with open(slam_db, "rb") as f:
        d = msgpack.unpack(f, raw=False, strict_map_key=False)

    # timestamp -> image/depth paths
    ts2img = {}
    for line in open(tum_dir / "rgb.txt"):
        if line.startswith("#") or not line.strip():
            continue
        ts, name = line.split()
        ts2img[round(float(ts), 6)] = name

    lsd = cv2.createLineSegmentDetector()
    Kinv = np.linalg.inv(K)
    segs = []
    kfs = sorted(d["keyframes"].values(), key=lambda k: k["ts"])
    for kf in kfs[::KF_STRIDE]:
        ts = round(kf["ts"], 6)
        if ts not in ts2img:
            continue
        img = cv2.imread(str(tum_dir / ts2img[ts]), cv2.IMREAD_GRAYSCALE)
        dep = cv2.imread(str(tum_dir / f"depth/{ts:.6f}.png"),
                         cv2.IMREAD_UNCHANGED)
        if img is None or dep is None:
            continue
        dep = dep.astype(np.float32) / 1000.0
        R_cw = quat_to_R(kf["rot_cw"])
        t_cw = np.asarray(kf["trans_cw"], float)
        R_wc, t_wc = R_cw.T, -R_cw.T @ t_cw

        lines = lsd.detect(img)[0]
        if lines is None:
            continue
        H, W = img.shape
        for (x1, y1, x2, y2) in lines[:, 0]:
            if np.hypot(x2 - x1, y2 - y1) < MIN_LEN_PX:
                continue
            ts_lin = np.linspace(0, 1, DEPTH_SAMPLES)
            us = np.clip(x1 + ts_lin * (x2 - x1), 0, W - 1)
            vs = np.clip(y1 + ts_lin * (y2 - y1), 0, H - 1)
            zs = dep[vs.astype(int), us.astype(int)]
            ok = (zs > 0.5) & (zs < MAX_DEPTH)
            if ok.sum() < MIN_VALID:
                continue
            # robust linear fit of z along the segment (lines are straight
            # in 3D -> 1/z is affine in image position for central proj.;
            # fit z directly with MAD rejection, adequate at these spans)
            t_ok, z_ok = ts_lin[ok], zs[ok]
            A = np.stack([t_ok, np.ones_like(t_ok)], 1)
            for _ in range(2):
                coef, *_ = np.linalg.lstsq(A, z_ok, rcond=None)
                res = np.abs(A @ coef - z_ok)
                mad = np.median(res) + 1e-6
                keep = res < 3 * mad
                if keep.sum() < MIN_VALID:
                    break
                A, t_ok, z_ok = A[keep], t_ok[keep], z_ok[keep]
            if len(z_ok) < MIN_VALID:
                continue
            z1, z2 = coef[1], coef[0] + coef[1]
            if not (0.5 < z1 < MAX_DEPTH and 0.5 < z2 < MAX_DEPTH):
                continue
            p1 = Kinv @ np.array([x1, y1, 1.0]) * z1
            p2 = Kinv @ np.array([x2, y2, 1.0]) * z2
            w1 = R_wc @ p1 + t_wc
            w2 = R_wc @ p2 + t_wc
            if np.linalg.norm(w2 - w1) < MIN_LEN_3D:
                continue
            segs.append(np.stack([w1, w2]))

    print(f"{len(segs)} raw lifted segments from {len(kfs[::KF_STRIDE])} KFs")
    segs = merge_colinear(segs)
    print(f"{len(segs)} after collinear merge")

    landmarks = {}
    for i, seg in enumerate(segs):
        landmarks[str(i)] = {
            "pos_w": [float(x) for x in np.asarray(seg).ravel()],
            "n_fnd": 20, "n_vis": 20, "1st_keyfrm": 0, "ref_keyfrm": 0,
        }
    out = BASE / f"{args.seq}_camlines.db"
    with open(out, "wb") as f:
        msgpack.pack({"landmarks_line": landmarks,
                      "keyframes": d["keyframes"],   # keep for GT alignment
                      "landmarks": {}}, f)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
