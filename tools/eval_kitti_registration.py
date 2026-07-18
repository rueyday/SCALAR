#!/usr/bin/env python3
"""
eval_kitti_registration.py
==========================
LiDAR -> monocular registration on KITTI odometry with GT SIM(3) errors.

Reference: test_data/kitti/lidar_lines/<seq>_lidar.db — LOAM-edge lines
extracted directly from Velodyne scans, accumulated in the GT (cam0 world)
frame, i.e. the reference IS metric and lives in the GT frame.
Query:     test_data/kitti/<seq>_mono.db — monocular third_party/Structure-PLP-SLAM map.

GT mono->lidar SIM(3) is therefore the mono map's own Umeyama SIM(3)
alignment onto the KITTI GT poses (matched via times.txt). Metrics match
tools/eval_registration_gt.py: e_s (%), e_R (deg), e_t (m).

Usage:
  python tools/eval_kitti_registration.py --checkpoint <ckpt> \
      --seqs 07 --solver modes
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPN = os.path.join(ROOT, "third_party/ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_real_noise import load_keyframes, load_segments, read_db, umeyama_sim3
from eval_registration_gt import (load_network, register, rot_err_deg,
                                  segments_to_plucker)

KITTI_ROOT = "/mnt/crucial/kitti"
BASE = os.path.join(ROOT, "test_data", "kitti")


def load_kitti_gt(seq):
    """GT camera positions (N,3) + per-frame times (N,) for a sequence."""
    poses = np.loadtxt(os.path.join(KITTI_ROOT, "poses", f"{seq}.txt"))
    times = np.loadtxt(os.path.join(KITTI_ROOT, "sequences", seq, "times.txt"))
    pos = poses[:, [3, 7, 11]]
    return times, pos


def gt_alignment_kitti(db, seq, max_rmse):
    """Umeyama SIM(3) of mono keyframe centres onto KITTI GT positions."""
    kf_ts, kf_c = load_keyframes(db)
    if len(kf_ts) < 8:
        return None, f"only {len(kf_ts)} keyframes"
    times, pos = load_kitti_gt(seq)
    idx = np.searchsorted(times, kf_ts).clip(0, len(times) - 1)
    idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(times[idx_lo] - kf_ts)
                    < np.abs(times[idx] - kf_ts), idx_lo, idx)
    ok = np.abs(times[pick] - kf_ts) < 0.05
    if ok.sum() < 8:
        return None, f"only {ok.sum()} timestamp matches"
    s, R, t = umeyama_sim3(kf_c[ok], pos[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    rmse = float(np.sqrt(((aligned - pos[pick][ok]) ** 2).sum(1).mean()))
    if rmse > max_rmse:
        return None, f"align RMSE {rmse:.2f} m"
    return (s, R, t, rmse, kf_c[ok]), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seqs", default="07")
    ap.add_argument("--ref_suffix", default="lidar",
                    help="reference db: lidar_lines/<seq>_<suffix>.db")
    ap.add_argument("--query_suffix", default="rgbgt",
                    help="query db suffix: <seq>_<suffix>.db")
    ap.add_argument("--solver", choices=["ransac", "modes", "twostage"],
                    default="modes")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--n_iter", type=int, default=2000)
    ap.add_argument("--n_runs", type=int, default=10)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--len-percentile", type=int, default=0,
                    help="LiDAR lines are already length-filtered; default off")
    ap.add_argument("--max_query", type=int, default=400)
    ap.add_argument("--prescales", default="1,0.3333")
    ap.add_argument("--v3_order", action="store_true")
    ap.add_argument("--max-align-rmse", type=float, default=15.0,
                    help="mono KITTI drifts far more than indoor; loose gate,"
                         " reported per sequence")
    ap.add_argument("--prenorm_radius", type=float, default=2.5,
                    help="pre-scale both clouds so the reference median "
                         "radius equals this (metres). Street-scale maps "
                         "saturate the G(2,4) position term and dwarf the "
                         "segment-verification taus, which are calibrated "
                         "on room-scale scenes; solving in normalized "
                         "coordinates restores both. 0 = off")
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() \
        else torch.device("cpu")
    model = load_network(args.checkpoint, device)

    rows = []
    for seq in args.seqs.split(","):
        label = f"kitti/{seq}"
        lidar_db = os.path.join(BASE, "lidar_lines", f"{seq}_{args.ref_suffix}.db")
        mono_db_path = os.path.join(BASE, f"{seq}_{args.query_suffix}.db")
        if not (os.path.exists(lidar_db) and os.path.exists(mono_db_path)):
            print(f"{label:<12} SKIP missing db")
            continue
        r1, r2 = load_segments(read_db(lidar_db), min_nfnd=0,
                               len_percentile=args.len_percentile)
        p_metric = segments_to_plucker(r1, r2)

        mono_db = read_db(mono_db_path)
        mono_al, why = gt_alignment_kitti(mono_db, seq, args.max_align_rmse)
        if mono_al is None:
            print(f"{label:<12} SKIP {why}")
            continue
        s_gt, R_gt, t_gt = mono_al[:3]
        q1, q2 = load_segments(mono_db,
                               len_percentile=max(args.len_percentile, 40))
        if len(q1) < 10:
            print(f"{label:<12} SKIP only {len(q1)} mono lines")
            continue
        p_mono = segments_to_plucker(q1, q2)
        if args.max_query and p_mono.shape[0] > args.max_query:
            keep = np.random.default_rng(1).choice(
                p_mono.shape[0], args.max_query, replace=False)
            p_mono = p_mono[keep]
            q1, q2 = q1[keep], q2[keep]

        print(f"{label}: ref {p_metric.shape[0]} lidar lines, "
              f"qry {p_mono.shape[0]} mono lines, "
              f"mono traj RMSE {mono_al[3]:.2f} m, s_gt={s_gt:.3f}")

        # scene pre-normalization: X -> alpha X on BOTH clouds leaves s and R
        # unchanged and scales t by alpha; solve normalized, report original.
        alpha = 1.0
        if args.prenorm_radius > 0:
            mid = (r1 + r2) / 2
            rad = float(np.median(np.linalg.norm(
                mid - np.median(mid, axis=0), axis=1)))
            alpha = args.prenorm_radius / (rad + 1e-9)
            print(f"{label}: prenorm alpha={alpha:.4f} "
                  f"(ref median radius {rad:.1f} m)")
        r1n, r2n, q1n, q2n = r1 * alpha, r2 * alpha, q1 * alpha, q2 * alpha
        p_metric_n = segments_to_plucker(r1n, r2n)
        p_mono_n = segments_to_plucker(q1n, q2n)

        s, R, t, ic, k = register(p_mono_n, p_metric_n, model, device, args,
                                  q_ends=(q1n, q2n), r_ends=(r1n, r2n))
        if s is None or ic < 3:
            print(f"{label:<12} FAILED ic={max(ic, 0)}/{k}")
            rows.append((label, None))
            continue
        t = np.asarray(t).reshape(3) / alpha
        se = abs(s - s_gt) / s_gt * 100
        re = rot_err_deg(R, R_gt)
        te = float(np.linalg.norm(t - np.asarray(t_gt).reshape(3)))
        rows.append((label, dict(se=se, re=re, te=te)))
        print(f"{label:<12} s={s:8.3f} (gt {s_gt:7.3f})  s_err={se:6.1f}%  "
              f"rot_err={re:7.2f}°  t_err={te:7.3f}m  ic={ic:>3}/{k}")

    good = [r for _, r in rows if r is not None]
    if good:
        print(f"\nSUMMARY ({len(good)}/{len(rows)}): "
              f"med e_s={np.median([g['se'] for g in good]):.1f}%  "
              f"med e_R={np.median([g['re'] for g in good]):.2f}°  "
              f"med e_t={np.median([g['te'] for g in good]):.2f}m  "
              f"success(<10%,<5°)="
              f"{sum(g['se'] < 10 and g['re'] < 5 for g in good)}/{len(rows)}")


if __name__ == "__main__":
    main()
