"""
visualize_7scenes_registration.py
==================================
For each 7-Scenes scene: register mono map → RGB-D map, then show the aligned
line clouds in an interactive Open3D window (one scene at a time).

Usage:
    python visualize_7scenes_registration.py
    python visualize_7scenes_registration.py --scenes chess fire
    python visualize_7scenes_registration.py --checkpoint path/to/ckpt.pth
"""

import os, sys, glob, argparse
import numpy as np
import torch
import msgpack
import open3d as o3d
from easydict import EasyDict as edict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPN  = os.path.join(ROOT, "third_party/ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)
from lib.sim3_solver import ransac_sim3
from lib.utils import load_model

DEFAULT_CKPT = os.path.join(
    SPN, "output", "7scenes_kitti", "7scenes_kitti_v4", "best_val_checkpoint.pth"
)
ALL_SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint",  default=DEFAULT_CKPT)
ap.add_argument("--scenes",      nargs="+", default=ALL_SCENES)
ap.add_argument("--n_runs",      type=int,   default=30)
ap.add_argument("--n_iter",      type=int,   default=10000)
ap.add_argument("--threshold",   type=float, default=0.1)
ap.add_argument("--topk",        type=int,   default=200)
args = ap.parse_args()

BASE = os.path.join(ROOT, "test_data", "7scenes")


# ── helpers ──────────────────────────────────────────────────────────────────

def load_plucker(db_path, min_nfnd=3):
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    pool = []
    for lm in data.get("landmarks_line", {}).values():
        if lm.get("n_fnd", 0) < min_nfnd:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1 = np.array(pw[:3], np.float32)
        p2 = np.array(pw[3:6], np.float32)
        diff = p2 - p1
        ln = float(np.linalg.norm(diff))
        if ln < 0.01:
            continue
        d = diff / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append((np.concatenate([m, d]), p1, p2))
    if not pool:
        return np.zeros((0, 6), np.float32), np.zeros((0, 3)), np.zeros((0, 3))
    pl  = np.array([x[0] for x in pool], np.float32)
    ep1 = np.array([x[1] for x in pool], np.float32)
    ep2 = np.array([x[2] for x in pool], np.float32)
    return pl, ep1, ep2


def plucker_to_lineset(ep1, ep2, color):
    pts   = np.vstack([ep1, ep2])
    n     = len(ep1)
    lines = np.column_stack([np.arange(n), np.arange(n, 2 * n)])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector(np.tile(color, (n, 1)))
    return ls


def apply_sim3(ep1, ep2, s, R, t):
    ep1_out = (s * (R @ ep1.T)).T + t
    ep2_out = (s * (R @ ep2.T)).T + t
    return ep1_out, ep2_out


# ── network ───────────────────────────────────────────────────────────────────

device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
state  = torch.load(args.checkpoint, weights_only=False, map_location=device)
print(f"Checkpoint: epoch={state.get('epoch','?')}  best_val={state.get('best_val',0):.2f}%")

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


# ── per-scene registration + visualization ────────────────────────────────────

for scene in args.scenes:
    sdir       = os.path.join(BASE, scene)
    rgbd_paths = sorted(glob.glob(os.path.join(sdir, "*_rgbd.db")))
    mono_paths = sorted(glob.glob(os.path.join(sdir, "*_mono.db")))
    if not rgbd_paths or not mono_paths:
        print(f"\n[{scene}] MISSING DATA — skipping"); continue

    rgbd_path = rgbd_paths[0]
    mono_path = mono_paths[0]
    print(f"\n{'='*60}")
    print(f"[{scene}]  ref={os.path.basename(rgbd_path)}  qry={os.path.basename(mono_path)}")

    pl_metric, ep1_metric, ep2_metric = load_plucker(rgbd_path)
    pl_mono,   ep1_mono,   ep2_mono   = load_plucker(mono_path)

    if pl_metric.shape[0] == 0 or pl_mono.shape[0] == 0:
        print(f"  EMPTY clouds — skipping"); continue

    print(f"  metric={pl_metric.shape[0]} lines   mono={pl_mono.shape[0]} lines")

    # Normalize both by mono (query) moment std — matches v4 training
    std2 = float(pl_mono[:, :3].std()) + 1e-6
    pm = pl_mono.copy();   pm[:, :3] /= std2
    pr = pl_metric.copy(); pr[:, :3] /= std2

    t1 = torch.from_numpy(pm[None]).to(device)
    t2 = torch.from_numpy(pr[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)

    k = min(args.topk, pl_mono.shape[0] * pl_metric.shape[0])
    _, topk_flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
    idx1 = (topk_flat // prob.size(-1))[0].cpu().numpy()
    idx2 = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
    pl1 = pl_mono[idx1].T
    pl2 = pl_metric[idx2].T

    best_ic, best_s, best_R, best_t = -1, None, None, None
    for run_i in range(args.n_runs):
        R, t, s, _, ic = ransac_sim3(pl1, pl2,
                                      n_iter=args.n_iter,
                                      inlier_threshold=args.threshold,
                                      seed=run_i)
        if ic > best_ic and s is not None and s > 0:
            best_ic, best_s, best_R, best_t = ic, s, R, t.flatten()

    if best_s is None or best_ic < 3:
        print(f"  RANSAC FAILED — showing unaligned clouds")
        best_s, best_R, best_t = 1.0, np.eye(3), np.zeros(3)
        status = "FAILED"
    else:
        status = "OK"
    print(f"  scale={best_s:.4f}  inliers={best_ic}/{k}  [{status}]")

    ep1_aligned, ep2_aligned = apply_sim3(ep1_mono, ep2_mono, best_s, best_R, best_t)

    ls_metric  = plucker_to_lineset(ep1_metric, ep2_metric, [0.2, 0.6, 1.0])    # blue  = RGB-D ref
    ls_aligned = plucker_to_lineset(ep1_aligned, ep2_aligned, [1.0, 0.4, 0.1])  # orange = mono aligned

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)

    title = f"{scene}  scale={best_s:.4f}  ic={best_ic}/{k}  [{status}]  — blue=RGBD  orange=mono"
    print(f"  Opening viewer — close window to advance to next scene")
    o3d.visualization.draw_geometries(
        [ls_metric, ls_aligned, frame],
        window_name=title,
        width=1280, height=720,
    )

print("\nAll scenes done.")
