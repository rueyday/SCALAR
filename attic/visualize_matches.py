#!/usr/bin/env python3
"""
visualize_matches.py
====================
Show an interactive Open3D window per Replica scene with:

  Blue        — full RGB-D metric map (reference)
  Green       — mono segment after SIM(3) registration
  Yellow      — inlier correspondence residuals
                (line from matched metric-map midpoint
                 to the registered mono-map midpoint)
  Gray thin   — all top-K network correspondences (before RANSAC)

One window per scene; close each to advance to the next.

Usage:
  DISPLAY=:1 python visualize_matches.py [options]

  --checkpoint PATH    ScalePluckerNet checkpoint (default: v2)
  --topk N             Top-K correspondences from network  (default 200)
  --n_iter N           RANSAC iterations per run           (default 5000)
  --n_runs N           RANSAC random restarts              (default 30)
  --threshold T        G24 inlier threshold (rad)          (default 0.30)
  --scene SCENE        Run only one scene
  --seg N              Which mono segment to test (1-4, default best)
"""

import argparse, os, sys
import numpy as np
import torch
import msgpack
import open3d as o3d

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, "ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)

from lib.ransac_grassmannian import ransac_sim3
from lib.utils import load_model
from easydict import EasyDict as edict

DEFAULT_CKPT = os.path.join(
    SPN, "output", "synthetic", "synthetic-scratch-v2", "best_val_checkpoint.pth"
)
TEST_DATA = os.path.join(ROOT, "test_data", "replica")

REPLICA_SCENES = ["office0", "office1", "office2", "office3", "office4",
                  "room0",   "room1",   "room2"]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_plucker(db_path, min_nfnd=3, len_percentile=40):
    """Load line landmarks with quality filtering.

    min_nfnd        : drop lines tracked in fewer than this many frames
    len_percentile  : drop lines shorter than this percentile of 3D lengths
                      (scale-invariant — keeps the longest (100-p)% per map)
    """
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    raw = []
    for lm in data.get("landmarks_line", {}).values():
        if lm.get("n_fnd", 0) < min_nfnd:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1, p2 = np.array(pw[:3], np.float32), np.array(pw[3:6], np.float32)
        diff = p2 - p1
        ln = float(np.linalg.norm(diff))
        if ln < 0.01:
            continue
        raw.append((ln, p1, p2))

    if not raw:
        return np.zeros((0, 6), np.float32), np.zeros((0, 3), np.float32), data

    lengths = np.array([r[0] for r in raw])
    thresh = float(np.percentile(lengths, len_percentile))
    pool, midpoints = [], []
    for ln, p1, p2 in raw:
        if ln < thresh:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]))
        midpoints.append((p1 + p2) * 0.5)
    return np.array(pool, np.float32), np.array(midpoints, np.float32), data


def load_lineset(db_data, color):
    pts, lines = [], []
    for lm in db_data.get("landmarks_line", {}).values():
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        sp, ep = np.array(pw[:3]), np.array(pw[3:6])
        if np.linalg.norm(ep - sp) < 0.01:
            continue
        i = len(pts)
        pts.append(sp); pts.append(ep)
        lines.append([i, i + 1])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts))
    ls.lines  = o3d.utility.Vector2iVector(np.array(lines))
    ls.paint_uniform_color(color)
    return ls, np.array(pts)


def plucker_midpoints(pl):
    """Closest point to origin on each line: d × m, shape (K, 3)."""
    d = pl[3:].T   # (K, 3)
    m = pl[:3].T   # (K, 3)
    return np.cross(d, m)   # (K, 3)


def apply_sim3(pts, s, R, t):
    return (s * (R @ pts.T)).T + t.flatten()


# ── Visualization ─────────────────────────────────────────────────────────────

def make_match_lines(midpts_metric, midpts_mono_reg, mask, inlier_color, outlier_color):
    """
    Build two LineSets:
      inlier_ls   : metric midpt → registered mono midpt  for inliers  (yellow)
      outlier_ls  : same for outliers / all network predictions        (gray)
    """
    def _ls(pts_a, pts_b, color):
        if len(pts_a) == 0:
            return None
        pts = np.concatenate([pts_a, pts_b], axis=0)
        n = len(pts_a)
        lines = [[i, i + n] for i in range(n)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(pts)
        ls.lines  = o3d.utility.Vector2iVector(lines)
        ls.paint_uniform_color(color)
        return ls

    inlier_ls  = _ls(midpts_metric[mask],  midpts_mono_reg[mask],  inlier_color)
    outlier_ls = _ls(midpts_metric[~mask], midpts_mono_reg[~mask], outlier_color)
    return inlier_ls, outlier_ls


def run_scene(scene, metric_db, mono_db, model, device, args):
    p_metric, mid_metric, db_metric = load_plucker(metric_db, len_percentile=args.len_percentile)
    p_mono,   mid_mono,   db_mono   = load_plucker(mono_db,   len_percentile=args.len_percentile)
    print(f"\n  metric: {len(p_metric)} lines   mono: {len(p_mono)} lines")

    def _norm(p):
        s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
        n = p.copy(); n[:, :3] /= s; return n

    t1 = torch.from_numpy(_norm(p_mono)[None]).to(device)
    t2 = torch.from_numpy(_norm(p_metric)[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)

    k = min(args.topk, p_mono.shape[0] * p_metric.shape[0])
    _, topk_flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
    idx1 = (topk_flat // prob.size(-1))[0].cpu().numpy()
    idx2 = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
    pl1 = p_mono[idx1].T
    pl2 = p_metric[idx2].T
    print(f"  Top-{k} correspondences")

    if args.save_corr:
        seg_label = os.path.basename(mono_db).replace(".db", "")
        out = os.path.join(args.save_corr, f"{scene}_{seg_label}_corr.npz")
        np.savez(out,
                 pl1=pl1, pl2=pl2,
                 idx1=idx1, idx2=idx2,
                 prob=prob[0].cpu().numpy(),
                 p_mono=p_mono, p_metric=p_metric)
        print(f"  Saved correspondences → {out}")

    # RANSAC — run multiple times with different seeds and take the best
    # RANSAC always returns s=1.0 / ic=0 on failure (never None), so we
    # detect failure by checking best_ic after all runs.
    best_ic, best_s, best_R, best_t, best_mask = -1, 1.0, np.eye(3), np.zeros(3), np.zeros(k, bool)
    best_run = -1
    for run_i in range(args.n_runs):
        R, t, s, mask, ic = ransac_sim3(
            pl1, pl2,
            n_iter=args.n_iter,
            inlier_threshold=args.threshold,
            seed=run_i,
        )
        if ic > best_ic and s > 0:
            best_ic, best_s, best_R, best_t, best_mask = ic, s, R, t, mask
            best_run = run_i

    if best_ic < 3:
        print(f"  RANSAC FAILED (best inliers = {best_ic})")
        return

    maxed = best_run >= args.n_runs - 3   # best found in last 3 runs → likely still improving
    print(f"  Scale={best_s:.4f}  Inliers={best_ic}/{k}  "
          f"(best@run {best_run+1}/{args.n_runs}"
          f"{' *** MAXED OUT — increase --n_runs ***' if maxed else ''})")

    # Midpoints of each matched pair (in world coords)
    # mono midpoints transformed into metric frame
    mono_mids  = plucker_midpoints(pl1)                               # (K, 3)
    mono_mids_reg = apply_sim3(mono_mids, best_s, best_R, best_t)    # (K, 3)
    metric_mids = plucker_midpoints(pl2)                              # (K, 3)

    # Residual lengths for inliers
    inlier_res = np.linalg.norm(
        mono_mids_reg[best_mask] - metric_mids[best_mask], axis=1)
    print(f"  Inlier residuals: "
          f"mean={inlier_res.mean():.3f}m  "
          f"median={np.median(inlier_res):.3f}m  "
          f"max={inlier_res.max():.3f}m")

    if args.no_viz:
        return

    # ── Build geometry ────────────────────────────────────────────────────────
    # Metric map — blue
    ls_metric, pts_metric = load_lineset(db_metric, [0.15, 0.45, 1.0])

    # Mono map after registration — green
    ls_mono_raw, pts_mono = load_lineset(db_mono, [0.1, 0.85, 0.3])
    pts_mono_reg = apply_sim3(pts_mono, best_s, best_R, best_t)
    ls_mono_reg = o3d.geometry.LineSet()
    ls_mono_reg.points = o3d.utility.Vector3dVector(pts_mono_reg)
    ls_mono_reg.lines  = ls_mono_raw.lines
    ls_mono_reg.paint_uniform_color([0.1, 0.85, 0.3])

    # Inlier match lines — yellow; outlier network lines — dim gray
    inlier_ls, outlier_ls = make_match_lines(
        metric_mids, mono_mids_reg, best_mask,
        inlier_color=[1.0, 0.9, 0.0],
        outlier_color=[0.45, 0.45, 0.45],
    )

    geoms = [ls_metric, ls_mono_reg]
    if not args.no_matches:
        if inlier_ls:  geoms.append(inlier_ls)
        if outlier_ls: geoms.append(outlier_ls)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3))

    seg_label = os.path.basename(mono_db).replace(".db", "")
    title = (f"{scene}  {seg_label}  "
             f"scale={best_s:.3f}  inliers={best_ic}  "
             f"res_med={np.median(inlier_res)*100:.1f}cm")
    print(f"  Opening: {title}")
    o3d.visualization.draw_geometries(
        geoms, window_name=title, width=1400, height=800,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--topk",      type=int,   default=200)
    ap.add_argument("--n_iter",    type=int,   default=5000)
    ap.add_argument("--n_runs",    type=int,   default=30)
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--scene",       default=None, help="Run only this scene")
    ap.add_argument("--seg",         type=int,   default=None,
                    help="Which mono segment (1-4). Default: try all, use best")
    ap.add_argument("--no-matches",  action="store_true",
                    help="Hide match lines; show only metric (blue) and registered mono (green)")
    ap.add_argument("--save-corr", default=None, metavar="DIR",
                    help="Save correspondence .npz files to this directory (created if needed)")
    ap.add_argument("--no-viz", action="store_true",
                    help="Skip Open3D window (useful with --save-corr on headless machines)")
    ap.add_argument("--len-percentile", type=int, default=40, metavar="P",
                    help="Drop lines shorter than the P-th percentile (0 = no filter, default 40)")
    args = ap.parse_args()

    if args.save_corr:
        os.makedirs(args.save_corr, exist_ok=True)

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    print(f"Checkpoint: {args.checkpoint}")
    state = torch.load(args.checkpoint, weights_only=False, map_location=device)
    print(f"  epoch={state.get('epoch','?')}  "
          f"best_val={state.get('best_val', float('nan')):.2f}%")

    cfg = edict(dict(
        model='KNNContextNormNet', net_depth=12, net_nchannel=128,
        GNN_layers=['self', 'cross'] * 6, net_gcnorm=True, net_batchnorm=True,
        net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
        in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
        gpu_inds=0, use_gpu=torch.cuda.is_available(),
    ))
    Model = load_model('PluckerNetKnn')
    model = Model(cfg).to(device)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    scenes = [args.scene] if args.scene else REPLICA_SCENES

    for scene in scenes:
        scene_dir = os.path.join(TEST_DATA, scene)
        metric_db = os.path.join(scene_dir, "full_rgbd.db")
        if not os.path.exists(metric_db):
            print(f"\n[skip] {scene}: no full_rgbd.db")
            continue

        # Choose which segments to show
        if args.seg is not None:
            seg_dbs = [os.path.join(scene_dir, f"seg{args.seg:02d}_mono.db")]
        else:
            seg_dbs = sorted(
                os.path.join(scene_dir, f)
                for f in os.listdir(scene_dir)
                if f.startswith("seg") and f.endswith("_mono.db")
            )

        for mono_db in seg_dbs:
            if not os.path.exists(mono_db):
                print(f"  [skip] {mono_db} not found")
                continue
            seg = os.path.basename(mono_db)
            print(f"\n{'='*60}")
            print(f"  {scene} / {seg}")
            print(f"{'='*60}")
            run_scene(scene, metric_db, mono_db, model, device, args)


if __name__ == "__main__":
    main()
