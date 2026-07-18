"""
visualize_registration_single.py
=================================
Register seq02 mono → seq01 RGB-D using third_party/ScalePluckerNet, then show all three
in a single interactive Open3D window:

  Blue   — seq01 RGB-D (reference, fixed)
  Red    — seq02 mono  (pre-registration, centred at origin)
  Green  — seq02 mono  (post-registration, after estimated SIM3)

Usage:
  DISPLAY=:1 python visualize_registration_single.py [--topk 200]
"""

import argparse, os, sys
import numpy as np
import torch
import msgpack
import open3d as o3d
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPN  = os.path.join(ROOT, "third_party/ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)

from lib.sim3_solver import ransac_sim3
from lib.utils import load_model
from easydict import EasyDict as edict
from config import get_config

DEFAULT_CKPT = os.path.join(
    SPN, "output", "synthetic", "synthetic-v3", "best_val_checkpoint.pth"
)
DB_METRIC = os.path.join(ROOT, "seq01_metric.db")
DB_MONO   = os.path.join(ROOT, "third_party/Structure-PLP-SLAM", "seq02_map.db")


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_plucker(db_path):
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    pool = []
    for lm in data.get("landmarks_line", {}).values():
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1, p2 = np.array(pw[:3], np.float32), np.array(pw[3:6], np.float32)
        diff = p2 - p1
        ln = float(np.linalg.norm(diff))
        if ln < 0.01:
            continue
        d = diff / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]))
    return np.array(pool, np.float32), data


def load_lineset(db_data, color):
    """Build an Open3D LineSet from raw msgpack DB data."""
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


def load_trajectory(db_data, color):
    cam_pos, ts = [], []
    for kf in db_data.get("keyframes", {}).values():
        t_cw = np.array(kf["trans_cw"])
        R_cw = Rotation.from_quat(np.array(kf["rot_cw"])).as_matrix()
        cam_pos.append(-R_cw.T @ t_cw)
        ts.append(kf["ts"])
    if len(cam_pos) < 2:
        return None
    cam_pos = np.array(cam_pos)[np.argsort(ts)]
    traj = o3d.geometry.LineSet()
    traj.points = o3d.utility.Vector3dVector(cam_pos)
    traj.lines  = o3d.utility.Vector2iVector(
        [[i, i + 1] for i in range(len(cam_pos) - 1)])
    traj.paint_uniform_color([c * 0.6 for c in color])
    return traj


def apply_sim3_to_lineset(ls_pts_raw, s, R, t):
    """Return a new array of points after applying SIM3: p' = s*R*p + t."""
    pts = np.array(ls_pts_raw)
    return (s * (R @ pts.T)).T + t.flatten()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--db_metric",  default=DB_METRIC, help="RGB-D metric map .db")
    ap.add_argument("--db_mono",    default=DB_MONO,   help="Monocular map .db")
    ap.add_argument("--gt_scale",   type=float, default=None, help="GT scale (optional)")
    ap.add_argument("--title",      default="", help="Window title prefix")
    ap.add_argument("--topk",            type=int,   default=200)
    ap.add_argument("--n_iter",          type=int,   default=2000)
    ap.add_argument("--n_runs",          type=int,   default=20)
    ap.add_argument("--threshold",       type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    # ── Load maps ─────────────────────────────────────────────────────────────
    p_metric, db_metric = load_plucker(args.db_metric)
    p_mono,   db_mono   = load_plucker(args.db_mono)
    print(f"seq01 metric: {len(p_metric)} lines")
    print(f"seq02 mono:   {len(p_mono)} lines")

    # ── Network ───────────────────────────────────────────────────────────────
    print(f"Checkpoint: {os.path.basename(os.path.dirname(args.checkpoint))}")
    cfg = edict(dict(
        model='KNNContextNormNet', net_depth=12, net_nchannel=128,
        GNN_layers=['self', 'cross'] * 6, net_gcnorm=True, net_batchnorm=True,
        net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
        in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
        gpu_inds=0, use_gpu=torch.cuda.is_available(),
    ))
    Model = load_model('PluckerNetKnn')
    model = Model(cfg).to(device)
    state = torch.load(args.checkpoint, weights_only=False, map_location=device)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()

    # Normalise both clouds by the query (mono) moment std — matches training
    # (same convention as tools/eval_all_scenes.py).
    std2 = float(p_mono[:, :3].std()) + 1e-6
    def _norm_moments(p):
        n = p.copy(); n[:, :3] /= std2
        return n

    t1 = torch.from_numpy(_norm_moments(p_mono)[None]).to(device)
    t2 = torch.from_numpy(_norm_moments(p_metric)[None]).to(device)
    with torch.no_grad():
        prob_matrix, _, _ = model(t1, t2)

    k = min(args.topk, p_mono.shape[0] * p_metric.shape[0])
    _, topk_flat = torch.topk(prob_matrix.flatten(start_dim=-2), k=k, dim=-1)
    idx1 = (topk_flat // prob_matrix.size(-1))[0].cpu().numpy()
    idx2 = (topk_flat  %  prob_matrix.size(-1))[0].cpu().numpy()
    pl1 = p_mono[idx1].T
    pl2 = p_metric[idx2].T
    print(f"Top-{k} correspondences")

    # ── RANSAC SIM3 ───────────────────────────────────────────────────────────
    best_ic, best_s, best_R, best_t = -1, None, None, None
    for run_i in range(args.n_runs):
        R, t, s, _mask, ic = ransac_sim3(pl1, pl2,
                                          n_iter=args.n_iter,
                                          inlier_threshold=args.threshold,
                                          seed=run_i)
        if ic > best_ic and s > 0:
            best_ic, best_s, best_R, best_t = ic, s, R, t

    GT_S = args.gt_scale
    err = None
    if best_s is not None:
        if GT_S is not None:
            err = abs(best_s - GT_S) / GT_S * 100
            print(f"\nScale: {best_s:.4f}  (GT {GT_S}, err {err:.1f}%)")
        else:
            print(f"\nScale: {best_s:.4f}")
        print(f"Inliers: {best_ic}")
    else:
        print("RANSAC failed — showing pre-registration only")

    # ── Build geometry ────────────────────────────────────────────────────────
    # seq01 reference — blue
    ls01, pts01 = load_lineset(db_metric, [0.15, 0.45, 1.0])
    tr01 = load_trajectory(db_metric, [0.15, 0.45, 1.0])

    # seq02 pre-registration — red, centred at its own centroid
    ls02_pre, pts02 = load_lineset(db_mono, [1.0, 0.25, 0.1])
    tr02_pre = load_trajectory(db_mono, [1.0, 0.25, 0.1])

    # Centre seq02 near seq01's centroid so pre-reg is visible alongside
    centre01 = pts01.mean(axis=0) if len(pts01) else np.zeros(3)
    centre02 = pts02.mean(axis=0) if len(pts02) else np.zeros(3)
    offset = centre01 - centre02 + np.array([0, 0, -1.0])  # offset in Z so they don't overlap
    pts02_shifted = pts02 + offset

    ls02_pre.points = o3d.utility.Vector3dVector(pts02_shifted)

    geoms = [ls01, ls02_pre]
    if tr01: geoms.append(tr01)
    if tr02_pre: geoms.append(tr02_pre)

    # seq02 post-registration — green, after SIM3
    if best_s is not None:
        pts02_post = apply_sim3_to_lineset(pts02, best_s, best_R, best_t)
        ls02_post = o3d.geometry.LineSet()
        ls02_post.points = o3d.utility.Vector3dVector(pts02_post)
        ls02_post.lines  = ls02_pre.lines  # same connectivity, original indexing
        ls02_post.paint_uniform_color([0.1, 0.85, 0.3])
        geoms.append(ls02_post)

        # Post-reg trajectory
        cam_pos_post, ts = [], []
        for kf in db_mono.get("keyframes", {}).values():
            t_cw = np.array(kf["trans_cw"])
            R_cw = Rotation.from_quat(np.array(kf["rot_cw"])).as_matrix()
            p = -R_cw.T @ t_cw
            cam_pos_post.append(best_s * (best_R @ p) + best_t.flatten())
            ts.append(kf["ts"])
        cam_pos_post = np.array(cam_pos_post)[np.argsort(ts)]
        tr02_post = o3d.geometry.LineSet()
        tr02_post.points = o3d.utility.Vector3dVector(cam_pos_post)
        tr02_post.lines  = o3d.utility.Vector2iVector(
            [[i, i + 1] for i in range(len(cam_pos_post) - 1)])
        tr02_post.paint_uniform_color([0.05, 0.5, 0.15])
        geoms.append(tr02_post)

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    geoms.append(frame)

    print("\nOpening window...")
    print("  Blue   = seq01 RGB-D reference")
    print("  Red    = seq02 mono (pre-registration)")
    print("  Green  = seq02 mono (post-registration)")
    prefix = f"{args.title}  " if args.title else ""
    if best_s is not None:
        scale_str = f"scale={best_s:.3f}"
        if err is not None:
            scale_str += f" ({err:.1f}% err)"
        win_title = f"{prefix}Registration  {scale_str}  inliers={best_ic}"
    else:
        win_title = f"{prefix}Registration  FAILED"
    o3d.visualization.draw_geometries(
        geoms,
        window_name=win_title,
        width=1400, height=800,
    )


if __name__ == "__main__":
    main()
