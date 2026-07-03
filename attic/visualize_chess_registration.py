#!/usr/bin/env python3
"""
Visualize chess registration using saved correspondences + new Grassmannian RANSAC.

One Open3D window per sequence.  Each window shows 3 line clouds side by side:
  Left   (yellow) — Mono original (arbitrary scale/pose)
  Centre (blue)   — Metric RGB-D reference
  Right  (red)    — Mono after SIM(3) alignment

Usage:
  python visualize_chess_registration.py
  python visualize_chess_registration.py --seq seq03
  python visualize_chess_registration.py --n_iter 5000 --threshold 0.2
"""

import os, sys, glob, argparse, multiprocessing as mp
import numpy as np
import msgpack
import open3d as o3d

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, 'ScalePluckerNet')
sys.path.insert(0, SPN)

from lib.ransac_grassmannian import ransac_sim3

CORR_DIR  = os.path.join(ROOT, 'output', 'chess_correspondences')
DATA_ROOT = os.path.join(ROOT, 'test_data', '7scenes', 'chess')
RGBD_DB   = os.path.join(DATA_ROOT, 'seq01_rgbd.db')


# ── DB helpers (mirrors view_line_cloud.py) ───────────────────────────────────

def load_db(path):
    with open(path, 'rb') as f:
        return msgpack.unpack(f, raw=False)


def extract_lineset(db_data, color, min_length=0.02):
    """Return open3d LineSet of 3D line segments from SLAM map."""
    pts, segs = [], []
    for lm in db_data.get('landmarks_line', {}).values():
        pw = lm.get('pos_w') or lm.get('pos')
        if pw is None or len(pw) < 6:
            continue
        sp, ep = np.array(pw[:3]), np.array(pw[3:6])
        if np.linalg.norm(ep - sp) < min_length:
            continue
        i = len(pts)
        pts.append(sp); pts.append(ep)
        segs.append([i, i + 1])
    if not segs:
        return None
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts, np.float64))
    ls.lines  = o3d.utility.Vector2iVector(np.array(segs, np.int32))
    ls.paint_uniform_color(color)
    return ls


def apply_sim3(ls, s, R, t):
    """Return a new LineSet with all points transformed by SIM(3)."""
    pts = np.asarray(ls.points)
    pts_tf = (s * (R @ pts.T)).T + t.flatten()
    ls_tf = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts_tf),
        lines=ls.lines,
    )
    ls_tf.colors = ls.colors
    return ls_tf


def offset_lineset(ls, offset):
    """Shift all points by a 3-vector offset (for side-by-side layout)."""
    pts = np.asarray(ls.points) + offset
    ls2 = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=ls.lines,
    )
    ls2.colors = ls.colors
    return ls2


def lineset_extent(ls):
    pts = np.asarray(ls.points)
    return pts.max(axis=0) - pts.min(axis=0)   # (3,)


# ── Per-sequence worker ────────────────────────────────────────────────────────

def _show_window(args_dict):
    seq       = args_dict['seq']
    mono_db   = args_dict['mono_db']
    metric_db = args_dict['metric_db']
    corr_path = args_dict['corr_path']
    n_iter    = args_dict['n_iter']
    threshold = args_dict['threshold']

    # --- run RANSAC with saved correspondences --------------------------------
    data = np.load(corr_path, allow_pickle=True)
    pl1  = data['mono_plucker'][data['match_idx_mono']].T     # (6, K)
    pl2  = data['metric_plucker'][data['match_idx_metric']].T

    R, t, s, mask, ic = ransac_sim3(
        pl1, pl2, n_iter=n_iter, inlier_threshold=threshold,
        rotation_solver='procrustes',
    )
    status = f's={s:.3f}  ic={ic}' if s is not None and s > 0 else 'FAILED'
    print(f'  {seq}: {status}')

    # --- load 3D line clouds from .db files -----------------------------------
    db_mono   = load_db(mono_db)
    db_metric = load_db(metric_db)

    ls_mono   = extract_lineset(db_mono,   color=[1.0, 0.85, 0.0])   # yellow
    ls_metric = extract_lineset(db_metric, color=[0.15, 0.45, 1.0])  # blue
    if ls_mono is None or ls_metric is None:
        print(f'  {seq}: empty line cloud, skipping'); return

    # --- align mono into metric frame ----------------------------------------
    metric_pts = np.asarray(ls_metric.points)
    if s is not None and s > 0:
        ls_aligned = apply_sim3(ls_mono, s, R, t)
        ls_aligned.paint_uniform_color([1.0, 0.35, 0.1])   # orange-red
    else:
        ls_aligned = apply_sim3(ls_mono, 1.0, np.eye(3), metric_pts.mean(axis=0))
        ls_aligned.paint_uniform_color([0.4, 0.4, 0.4])    # grey = failed

    # --- build Open3D window -------------------------------------------------
    geoms = [ls_metric, ls_aligned]
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3))

    title = f'Chess {seq}  |  {status}  |  blue=metric  orange=mono aligned'
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1600, height=700)
    for g in geoms:
        vis.add_geometry(g)
    ro = vis.get_render_option()
    ro.line_width  = 2.5
    ro.background_color = np.array([0.05, 0.05, 0.05])
    vis.run()
    vis.destroy_window()


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seq',       default=None, help='Single sequence, e.g. seq03')
    p.add_argument('--n_iter',    type=int,   default=2000)
    p.add_argument('--threshold', type=float, default=0.3)
    return p.parse_args()


def main():
    args  = parse_args()
    files = sorted(glob.glob(os.path.join(CORR_DIR, '*.npz')))
    if args.seq:
        files = [f for f in files if args.seq in f]
    if not files:
        print(f'No correspondence files found in {CORR_DIR}'); return

    jobs = []
    for corr_path in files:
        seq      = os.path.basename(corr_path).replace('_correspondences.npz', '')
        mono_db  = os.path.join(DATA_ROOT, f'{seq}_mono.db')
        if not os.path.exists(mono_db):
            print(f'Missing {mono_db}, skipping'); continue
        jobs.append(dict(
            seq=seq, mono_db=mono_db, metric_db=RGBD_DB,
            corr_path=corr_path, n_iter=args.n_iter, threshold=args.threshold,
        ))

    print(f'Running RANSAC + opening {len(jobs)} window(s)...')
    procs = []
    for job in jobs:
        p = mp.Process(target=_show_window, args=(job,))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


if __name__ == '__main__':
    mp.set_start_method('spawn')
    main()
