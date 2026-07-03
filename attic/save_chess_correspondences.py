#!/usr/bin/env python3
"""
save_chess_correspondences.py
==============================
Run ScalePluckerNet registration on all Chess mono sequences and save
correspondence data for each to output/chess_correspondences/.

Saved per sequence (e.g. seq02_correspondences.npz):
  metric_plucker  (N,6)  — metric map Plücker lines [m|d]
  mono_plucker    (M,6)  — mono map Plücker lines
  metric_pts      (N,6)  — metric line endpoints  [sp|ep]
  mono_pts        (M,6)  — mono line endpoints
  match_idx_mono  (K,)   — top-K mono line indices
  match_idx_metric(K,)   — top-K metric line indices
  inlier_mask     (K,)   — bool mask of RANSAC inliers
  s               scalar — estimated scale
  R               (3,3)  — estimated rotation
  t               (3,)   — estimated translation
  ic              int    — inlier count
  status          str    — "OK" or "FAILED"
"""

import os, sys, glob
import numpy as np
import torch
import msgpack
from easydict import EasyDict as edict
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, "ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)

from lib.ransac_grassmannian import ransac_sim3
from lib.utils import load_model

CKPT   = os.path.join(ROOT, "output", "joint", "synthetic-v6", "best_val_checkpoint.pth")
BASE   = os.path.join(ROOT, "test_data", "7scenes", "chess")
OUTDIR = os.path.join(ROOT, "output", "chess_correspondences")
os.makedirs(OUTDIR, exist_ok=True)

TOPK      = 200
N_ITER    = 10000
N_RUNS    = 30
THRESHOLD = 0.1


def load_plucker_and_pts(db_path):
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    plucker, pts = [], []
    for lm in data.get("landmarks_line", {}).values():
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1, p2 = np.array(pw[:3], np.float32), np.array(pw[3:6], np.float32)
        ln = float(np.linalg.norm(p2 - p1))
        if ln < 0.01:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        plucker.append(np.concatenate([m, d]))
        pts.append(np.concatenate([p1, p2]))
    return np.array(plucker, np.float32), np.array(pts, np.float32)


def main():
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    print(f"Loading checkpoint: {CKPT}")
    state = torch.load(CKPT, weights_only=False, map_location=device)
    print(f"  epoch={state.get('epoch','?')}  best_val={state.get('best_val', float('nan')):.2f}%\n")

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

    metric_db = os.path.join(BASE, "seq01_rgbd.db")
    p_metric, pts_metric = load_plucker_and_pts(metric_db)
    print(f"Metric map (seq01_rgbd): {len(p_metric)} lines\n")

    mono_dbs = sorted(glob.glob(os.path.join(BASE, "*_mono.db")))
    for mono_db in mono_dbs:
        seq = os.path.basename(mono_db).replace("_mono.db", "")
        p_mono, pts_mono = load_plucker_and_pts(mono_db)
        print(f"[{seq}] {len(p_mono)} mono lines")

        # Network matching
        def _norm(p):
            s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
            n = p.copy(); n[:, :3] /= s
            return n

        t1 = torch.from_numpy(_norm(p_mono)[None]).to(device)
        t2 = torch.from_numpy(_norm(p_metric)[None]).to(device)
        with torch.no_grad():
            prob, _, _ = model(t1, t2)

        k = min(TOPK, p_mono.shape[0] * p_metric.shape[0])
        _, topk_flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
        idx_mono   = (topk_flat // prob.size(-1))[0].cpu().numpy()
        idx_metric = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
        pl1 = p_mono[idx_mono].T
        pl2 = p_metric[idx_metric].T

        # RANSAC
        best_ic, best_s, best_R, best_t, best_mask = -1, None, None, None, None
        for run_i in range(N_RUNS):
            R, t, s, mask, ic = ransac_sim3(pl1, pl2, n_iter=N_ITER,
                                             inlier_threshold=THRESHOLD,
                                             seed=run_i)
            if ic > best_ic and s is not None and s > 0:
                best_ic, best_s, best_R, best_t, best_mask = ic, s, R, t, mask

        if best_s is None:
            status = "FAILED"
            best_s = float("nan")
            best_R = np.eye(3, dtype=np.float32)
            best_t = np.zeros(3, dtype=np.float32)
            best_mask = np.zeros(k, dtype=bool)
            best_ic = 0
            print(f"  → FAILED")
        else:
            status = "OK"
            print(f"  → OK  ic={best_ic}  s={best_s:.3f}  inliers={best_mask.sum()}/{k}")

        out_path = os.path.join(OUTDIR, f"{seq}_correspondences.npz")
        np.savez(out_path,
            metric_plucker  = p_metric,
            mono_plucker    = p_mono,
            metric_pts      = pts_metric,
            mono_pts        = pts_mono,
            match_idx_mono  = idx_mono,
            match_idx_metric= idx_metric,
            inlier_mask     = best_mask,
            s               = np.float32(best_s),
            R               = best_R.astype(np.float32),
            t               = best_t.flatten().astype(np.float32),
            ic              = np.int32(best_ic),
            status          = np.array(status),
        )
        print(f"  Saved → {out_path}\n")

    print("Done.")


if __name__ == "__main__":
    main()
