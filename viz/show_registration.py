"""
show_registration.py
====================
Register every mono sequence of a scene onto its RGBD map (same protocol as
tools/eval_registration_gt.py), print estimated-vs-GT SIM(3), and show each
result in an interactive Open3D window:

    light blue = scene MESH line map (context only; drawn in the RGBD frame)
    gray       = RGBD reference line map (metric; the registration target)
    red        = mono map BEFORE registration (raw SLAM frame)
    green      = mono map AFTER registration (solver SIM3 applied)

Close a window to advance to the next sequence.
Tip: Ctrl + '+' thickens the lines in the Open3D window.

Usage:
    python viz/show_registration.py --scenes chess
    python viz/show_registration.py --scenes chess,fire --checkpoint <ckpt>
"""

import argparse
import glob
import os
import sys

import numpy as np
import open3d as o3d
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from analyze_real_noise import load_segments, read_db
from eval_registration_gt import (compose_gt, gt_alignment, load_network,
                                  register, rot_err_deg, segments_to_plucker)

BASE = os.path.join(ROOT, "test_data", "7scenes")
DEFAULT_CKPT = os.path.join(ROOT, "third_party/ScalePluckerNet", "output",
                            "synthetic", "synthetic-v3",
                            "best_val_checkpoint.pth")


def lineset(p1, p2, color):
    ls = o3d.geometry.LineSet()
    pts = np.concatenate([p1, p2], axis=0)
    ls.points = o3d.utility.Vector3dVector(pts)
    n = len(p1)
    ls.lines = o3d.utility.Vector2iVector(
        np.stack([np.arange(n), np.arange(n) + n], axis=1))
    ls.colors = o3d.utility.Vector3dVector(np.tile(color, (n, 1)))
    return ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--scenes", default="chess")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--n_iter", type=int, default=2000)
    ap.add_argument("--n_runs", type=int, default=10)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--len-percentile", type=int, default=40)
    ap.add_argument("--max_query", type=int, default=400)
    ap.add_argument("--prescales", default="1,0.3333")
    ap.add_argument("--v3_order", action="store_true")
    ap.add_argument("--no_pre", action="store_true",
                    help="hide the red pre-registration cloud")
    ap.add_argument("--no_mesh", action="store_true",
                    help="hide the light-blue mesh context cloud")
    ap.add_argument("--seqs", default=None,
                    help="comma-separated mono sequence names to include "
                         "(default: all mono sequences in the scene)")
    ap.add_argument("--ref", choices=["rgbd", "mesh"], default="rgbd",
                    help="registration target: the scene's RGBD SLAM map, "
                         "or the (near-perfect) scene mesh line map")
    ap.add_argument("--show_matches", action="store_true",
                    help="draw connecting lines between the RANSAC "
                         "correspondence set (green=inlier, orange=outlier "
                         "candidate) between the two REGISTERED clouds")
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = load_network(args.checkpoint, device)

    for scene in args.scenes.split(","):
        scene_dir = os.path.join(BASE, scene)
        mesh_ctx = None

        if args.ref == "mesh":
            mesh_path = os.path.join(BASE, "mesh", f"{scene}_mesh.db")
            if not os.path.exists(mesh_path):
                print(f"[skip] {scene}: no mesh db")
                continue
            r1_all, r2_all = load_segments(read_db(mesh_path), min_nfnd=0)
            r1, r2 = load_segments(read_db(mesh_path), min_nfnd=0,
                                   len_percentile=args.len_percentile)
            p_metric = segments_to_plucker(r1, r2)
            rgbd_al = None
        else:
            rgbd_dbs = sorted(glob.glob(os.path.join(scene_dir, "*_rgbd.db")))
            if not rgbd_dbs:
                print(f"[skip] {scene}: no rgbd db")
                continue
            rgbd_db = read_db(rgbd_dbs[0])
            rgbd_seq = os.path.basename(rgbd_dbs[0]).replace("_rgbd.db", "")
            rgbd_al, _ = gt_alignment(
                rgbd_db, os.path.join(scene_dir, rgbd_seq, "gt_tum.txt"), 0.30)
            r1, r2 = load_segments(rgbd_db, len_percentile=args.len_percentile)
            p_metric = segments_to_plucker(r1, r2)
            # unfiltered RGBD lines for DISPLAY (the filter is for registration)
            r1_all, r2_all = load_segments(rgbd_db, len_percentile=0)

            # scene mesh as context, moved into the RGBD map's frame:
            # rgbd_al maps rgbd -> GT, the mesh lives in GT, so apply the inverse.
            mesh_path = os.path.join(BASE, "mesh", f"{scene}_mesh.db")
            if not args.no_mesh and rgbd_al is not None and os.path.exists(mesh_path):
                m1, m2 = load_segments(read_db(mesh_path), min_nfnd=0)
                sa, Ra, ta = rgbd_al[:3]
                inv = lambda p: (Ra.T @ (p - ta).T).T / sa
                mesh_ctx = (inv(m1), inv(m2))

        wanted_seqs = set(args.seqs.split(",")) if args.seqs else None
        for mono_path in sorted(glob.glob(os.path.join(scene_dir, "*_mono.db"))):
            seq = os.path.basename(mono_path).replace("_mono.db", "")
            if wanted_seqs is not None and seq not in wanted_seqs:
                continue
            label = f"{scene}/{seq}"
            mono_db = read_db(mono_path)
            q1, q2 = load_segments(mono_db, len_percentile=args.len_percentile)
            if len(q1) < 10:
                print(f"{label}: too few lines, skipped")
                continue
            p_mono = segments_to_plucker(q1, q2)
            if args.max_query and p_mono.shape[0] > args.max_query:
                keep = np.random.default_rng(1).choice(
                    p_mono.shape[0], args.max_query, replace=False)
                p_mono = p_mono[keep]
                q1, q2 = q1[keep], q2[keep]   # keep indices aligned with p_mono

            reg_out = register(p_mono, p_metric, model, device, args,
                              return_matches=args.show_matches)
            if args.show_matches:
                s, R, t, ic, k, i_qry, i_ref, mask = reg_out
            else:
                s, R, t, ic, k = reg_out
            if s is None:
                print(f"{label}: RANSAC failed")
                continue

            # GT comparison when the trajectory aligns
            gt_txt = ""
            mono_al, why = gt_alignment(
                mono_db, os.path.join(scene_dir, seq, "gt_tum.txt"), 0.30)
            if mono_al is not None:
                if args.ref == "mesh":
                    s_gt, R_gt, t_gt = mono_al[:3]   # mesh lives in GT frame
                elif rgbd_al is not None:
                    s_gt, R_gt, t_gt = compose_gt(mono_al, rgbd_al)
                else:
                    s_gt = None
                if s_gt is not None:
                    gt_txt = (f"  |  GT s={s_gt:.3f}  "
                              f"s_err={abs(s - s_gt) / s_gt * 100:.1f}%  "
                              f"rot_err={rot_err_deg(R, R_gt):.1f}°")
            print(f"{label}: s={s:.3f}  ic={ic}/{k}{gt_txt}")

            a1 = (s * (R @ q1.T)).T + t
            a2 = (s * (R @ q2.T)).T + t
            ref_color = [0.60, 0.78, 0.95] if args.ref == "mesh" else [0.35, 0.35, 0.35]
            ref_name = "mesh" if args.ref == "mesh" else "RGBD"
            geoms = []
            if mesh_ctx is not None:
                geoms.append(lineset(*mesh_ctx, [0.60, 0.78, 0.95]))
            geoms += [lineset(r1_all, r2_all, ref_color),
                      lineset(a1, a2, [0.0, 0.75, 0.1])]
            if not args.no_pre:
                geoms.append(lineset(q1, q2, [0.85, 0.1, 0.1]))

            match_txt = ""
            if args.show_matches:
                q_mid = (a1[i_qry] + a2[i_qry]) / 2       # registered query midpoints
                r_mid = (r1[i_ref] + r2[i_ref]) / 2       # reference midpoints (native frame)
                mask = np.asarray(mask, dtype=bool)
                n_in = int(mask.sum())
                if n_in > 0:
                    geoms.append(lineset(q_mid[mask], r_mid[mask], [1.0, 0.85, 0.0]))
                n_show_out = min(60, int((~mask).sum()))   # a few outlier candidates for contrast
                if n_show_out > 0:
                    out_idx = np.where(~mask)[0][:n_show_out]
                    geoms.append(lineset(q_mid[out_idx], r_mid[out_idx], [1.0, 0.3, 0.9]))
                match_txt = f"  yellow={n_in} inlier matches  magenta={n_show_out} outlier candidates"

            o3d.visualization.draw_geometries(
                geoms,
                window_name=(f"{label}  s={s:.3f}{gt_txt}   "
                             f"{'blue' if args.ref=='mesh' else 'gray'}={ref_name}  "
                             f"green=mono registered  red=mono raw{match_txt}"),
                width=1600, height=1000)


if __name__ == "__main__":
    main()
