#!/usr/bin/env python3
"""
Chess seq01 RGBD (metric) ↔ seq02 mono — full registration pipeline.
Open3D window shows:
  Blue   — seq01 RGBD metric map
  Green  — seq02 mono after SIM(3) alignment
  Yellow — inlier correspondence residuals
  Gray   — outlier / all top-K network matches
"""
import os, sys
import numpy as np
import msgpack
import torch
import open3d as o3d
from easydict import EasyDict as edict

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, "ScalePluckerNet")
sys.path.insert(0, SPN)

from lib.utils import load_model
from lib.ransac_grassmannian import ransac_sim3

CKPT  = os.path.join(SPN, "output", "joint", "synthetic-v5", "best_val_checkpoint.pth")
SEQ01 = os.path.join(ROOT, "test_data", "7scenes", "chess", "seq01_rgbd.db")
SEQ02 = os.path.join(ROOT, "test_data", "7scenes", "chess", "seq02_mono.db")
TOPK      = 300
N_ITER    = 400
N_RUNS    = 5
THRESHOLD = 0.1   # radians (~5.7°)


def load_map(db_path, len_percentile=40, min_nfnd=3):
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    raw = []
    for lm in data.get("landmarks_line", {}).values():
        if lm.get("n_fnd", 0) < min_nfnd:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1 = np.array(pw[:3], np.float64)
        p2 = np.array(pw[3:6], np.float64)
        ln = np.linalg.norm(p2 - p1)
        if ln < 0.01:
            continue
        raw.append((ln, p1, p2))
    if not raw:
        return np.zeros((0, 6), np.float32), np.zeros((0, 6), np.float64), None

    lengths = np.array([r[0] for r in raw])
    thresh  = np.percentile(lengths, len_percentile)

    pool, endpts, all_pts, all_segs = [], [], [], []
    for ln, p1, p2 in raw:
        if ln < thresh:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]).astype(np.float32))
        endpts.append(np.concatenate([p1, p2]))
        i = len(all_pts)
        all_pts += [p1, p2]
        all_segs.append([i, i + 1])

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(all_pts))
    ls.lines  = o3d.utility.Vector2iVector(np.array(all_segs))
    return np.array(pool, np.float32), np.array(endpts, np.float64), ls


def norm_plucker(p):
    s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
    n = p.copy(); n[:, :3] /= s
    return n


def midpoint(p):
    """Plücker foot-of-perpendicular: d × m"""
    return np.cross(p[:, 3:], p[:, :3])   # (N, 3)


def apply_sim3_pts(pts, s, R, t):
    return (s * (R @ pts.T)).T + t


def make_lineset_from_pts(pts_a, pts_b, color, alpha_scale=1.0):
    """pts_a, pts_b: (K, 3) endpoints — draws one segment per row."""
    combined = np.vstack([pts_a, pts_b])
    k = len(pts_a)
    segs = [[i, i + k] for i in range(k)]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(combined)
    ls.lines  = o3d.utility.Vector2iVector(segs)
    ls.paint_uniform_color(color)
    return ls


def main():
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    print("Loading model …")
    state = torch.load(CKPT, weights_only=False, map_location=device)
    print(f"  epoch={state.get('epoch','?')}  best_val={state.get('best_val',0):.2f}%")

    cfg = edict(dict(
        model='KNNContextNormNet', net_depth=12, net_nchannel=128,
        GNN_layers=['self', 'cross'] * 6, net_gcnorm=True, net_batchnorm=True,
        net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
        in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
        gpu_inds=0, use_gpu=torch.cuda.is_available(),
    ))
    model = load_model('PluckerNetKnn')(cfg).to(device)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    p_metric, ep_metric, ls_metric = load_map(SEQ01)
    p_mono,   ep_mono,   ls_mono   = load_map(SEQ02)
    print(f"seq01 metric: {len(p_metric)} lines")
    print(f"seq02 mono:   {len(p_mono)} lines")

    # ── Network matching ──────────────────────────────────────────────────────
    t1 = torch.from_numpy(norm_plucker(p_mono)[None]).to(device)
    t2 = torch.from_numpy(norm_plucker(p_metric)[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)

    k = min(TOPK, p_mono.shape[0] * p_metric.shape[0])
    _, topk_flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
    idx_mono   = (topk_flat // prob.size(-1))[0].cpu().numpy()
    idx_metric = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
    pl1 = p_mono[idx_mono].T        # (6, k)
    pl2 = p_metric[idx_metric].T    # (6, k)
    print(f"Top-{k} correspondences selected")

    # ── RANSAC ────────────────────────────────────────────────────────────────
    best_ic, best_s, best_R, best_t, best_mask = -1, 1.0, np.eye(3), np.zeros(3), None
    for run in range(N_RUNS):
        R, t, s, mask, ic = ransac_sim3(pl1, pl2, n_iter=N_ITER,
                                         inlier_threshold=THRESHOLD, seed=run)
        if ic > best_ic and s > 0:
            best_ic, best_s, best_R, best_t, best_mask = ic, s, R, t, mask
    print(f"\nRANSAC:  scale={best_s:.4f}  inliers={best_ic}/{k}")

    # ── Build registered mono geometry ────────────────────────────────────────
    pts_mono_all = np.asarray(ls_mono.points)
    pts_reg = apply_sim3_pts(pts_mono_all, best_s, best_R, best_t)
    ls_mono_reg = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts_reg),
        lines=ls_mono.lines,
    )
    ls_mono_reg.paint_uniform_color([0.10, 0.85, 0.30])  # green

    # ── Correspondence residual lines ─────────────────────────────────────────
    mid_metric = midpoint(p_metric[idx_metric])           # (k, 3)
    mid_mono_reg = apply_sim3_pts(
        midpoint(p_mono[idx_mono]), best_s, best_R, best_t)   # (k, 3)

    inlier_res = np.linalg.norm(mid_mono_reg[best_mask] - mid_metric[best_mask], axis=1)
    print(f"Inlier residuals: mean={inlier_res.mean():.3f}m  "
          f"median={np.median(inlier_res):.3f}m  max={inlier_res.max():.3f}m")

    ls_inliers  = make_lineset_from_pts(mid_metric[best_mask],
                                         mid_mono_reg[best_mask],
                                         [1.0, 0.85, 0.0])   # yellow
    ls_outliers = make_lineset_from_pts(mid_metric[~best_mask],
                                         mid_mono_reg[~best_mask],
                                         [0.4, 0.4, 0.45])   # gray

    ls_metric.paint_uniform_color([0.15, 0.45, 1.0])   # blue

    title = (f"Chess  seq01 RGBD (blue)  seq02 mono aligned (green)  "
             f"scale={best_s:.3f}  inliers={best_ic}/{k}  "
             f"med_res={np.median(inlier_res)*100:.1f}cm")
    print(f"\nOpening window …")
    o3d.visualization.draw_geometries(
        [ls_metric, ls_mono_reg,
         o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)],
        window_name=title, width=1400, height=800,
    )


if __name__ == "__main__":
    main()
