#!/usr/bin/env python3
"""
eval_all_scenes.py
==================
Run registration on every Replica segment and every 7-Scenes mono sequence.
Prints a summary table and lists bad sequences.

Bad = RANSAC FAILED  OR  inliers < 10  OR  median residual > 0.5m
"""

import os, sys, glob
import numpy as np
import torch
import msgpack
from easydict import EasyDict as edict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPN  = os.path.join(ROOT, "third_party/ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)

from lib.sim3_solver import ransac_sim3
from lib.utils import load_model

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--checkpoint", default=os.path.join(SPN, "output", "synthetic", "synthetic-v3", "best_val_checkpoint.pth"))
_ap.add_argument("--dataset",    default="all", choices=["all", "replica", "7scenes"])
_ap.add_argument("--threshold",  type=float, default=0.1)
_ap.add_argument("--n_iter",     type=int,   default=10000)
_ap.add_argument("--n_runs",     type=int,   default=30)
_ap.add_argument("--topk",       type=int,   default=200)
_ap.add_argument("--len-percentile", type=int, default=0)
_ap.add_argument("--scenes", default=None,
                 help="Comma-separated scene names to include (default: all)")
_ARGS = _ap.parse_args()
_SCENES = set(_ARGS.scenes.split(",")) if _ARGS.scenes else None

CKPT      = _ARGS.checkpoint
THRESHOLD = _ARGS.threshold
N_ITER    = _ARGS.n_iter
N_RUNS    = _ARGS.n_runs
TOPK      = _ARGS.topk
LEN_PCT   = _ARGS.len_percentile

BAD_INLIER_THR = 10
BAD_RESID_THR  = 0.5   # metres


# ── Data loading ──────────────────────────────────────────────────────────────

def load_plucker(db_path, min_nfnd=3, len_percentile=0):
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
        return np.zeros((0, 6), np.float32)
    lengths = np.array([r[0] for r in raw])
    thresh = float(np.percentile(lengths, len_percentile)) if len_percentile > 0 else 0.0
    pool = []
    for ln, p1, p2 in raw:
        if ln < thresh:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]))
    return np.array(pool, np.float32)


def run_registration(p_metric, p_mono, model, device):
    if p_metric.shape[0] == 0 or p_mono.shape[0] == 0:
        return None

    # Normalise both clouds by the query (mono) moment std — matches training.
    std2 = float(p_mono[:, :3].std()) + 1e-6
    def _norm(p):
        n = p.copy(); n[:, :3] /= std2; return n

    t1 = torch.from_numpy(_norm(p_mono)[None]).to(device)
    t2 = torch.from_numpy(_norm(p_metric)[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)

    k = min(TOPK, p_mono.shape[0] * p_metric.shape[0])
    _, topk_flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
    idx1 = (topk_flat // prob.size(-1))[0].cpu().numpy()
    idx2 = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
    pl1 = p_mono[idx1].T
    pl2 = p_metric[idx2].T

    best_ic, best_s, best_R, best_t, best_mask = -1, 1.0, np.eye(3), np.zeros(3), np.zeros(k, bool)
    for run_i in range(N_RUNS):
        R, t, s, mask, ic = ransac_sim3(
            pl1, pl2,
            n_iter=N_ITER,
            inlier_threshold=THRESHOLD,
            seed=run_i,
        )
        if ic > best_ic and s > 0:
            best_ic, best_s, best_R, best_t, best_mask = ic, s, R, t, mask

    if best_ic < 3:
        return dict(status="FAILED", ic=0, median=None, scale=None, k=k)

    # midpoint residuals
    def _mid(pl): return np.cross(pl[3:].T, pl[:3].T)
    mono_mids = _mid(pl1)
    mono_mids_reg = (best_s * (best_R @ mono_mids.T)).T + best_t
    metric_mids = _mid(pl2)
    res = np.linalg.norm(mono_mids_reg[best_mask] - metric_mids[best_mask], axis=1)
    med = float(np.median(res))

    bad = best_ic < BAD_INLIER_THR or med > BAD_RESID_THR
    return dict(status="BAD" if bad else "OK",
                ic=best_ic, median=med, scale=best_s, k=k)


# ── Scene discovery ───────────────────────────────────────────────────────────

def replica_jobs():
    base = os.path.join(ROOT, "test_data", "replica")
    scenes = ["office0","office1","office2","office3","office4","room0","room1","room2"]
    for scene in scenes:
        if _SCENES is not None and scene not in _SCENES:
            continue
        metric_db = os.path.join(base, scene, "full_rgbd.db")
        if not os.path.exists(metric_db):
            continue
        for mono_db in sorted(glob.glob(os.path.join(base, scene, "seg??_mono.db"))):
            label = f"replica/{scene}/{os.path.basename(mono_db).replace('_mono.db','')}"
            yield label, metric_db, mono_db


def scenes7_jobs():
    base = os.path.join(ROOT, "test_data", "7scenes")
    for scene_dir in sorted(glob.glob(os.path.join(base, "*"))):
        if not os.path.isdir(scene_dir):
            continue
        scene = os.path.basename(scene_dir)
        if _SCENES is not None and scene not in _SCENES:
            continue
        rgbd_dbs = glob.glob(os.path.join(scene_dir, "*_rgbd.db"))
        if not rgbd_dbs:
            continue
        metric_db = rgbd_dbs[0]
        for mono_db in sorted(glob.glob(os.path.join(scene_dir, "*_mono.db"))):
            seq = os.path.basename(mono_db).replace("_mono.db", "")
            label = f"7scenes/{scene}/{seq}"
            yield label, metric_db, mono_db


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    print(f"Checkpoint: {CKPT}")
    state = torch.load(CKPT, weights_only=False, map_location=device)
    print(f"  epoch={state.get('epoch','?')}  best_val={state.get('best_val',float('nan')):.2f}%\n")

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

    all_jobs = []
    if _ARGS.dataset in ("all", "replica"):
        all_jobs += list(replica_jobs())
    if _ARGS.dataset in ("all", "7scenes"):
        all_jobs += list(scenes7_jobs())
    print(f"Total jobs: {len(all_jobs)}\n")

    results = []
    for i, (label, metric_db, mono_db) in enumerate(all_jobs):
        p_metric = load_plucker(metric_db, len_percentile=LEN_PCT)
        p_mono   = load_plucker(mono_db,   len_percentile=LEN_PCT)
        r = run_registration(p_metric, p_mono, model, device)
        if r is None:
            r = dict(status="NO_LINES", ic=0, median=None, scale=None, k=0)
        results.append((label, r))
        status = r["status"]
        ic     = r["ic"]
        med    = f"{r['median']*100:.1f}cm" if r["median"] is not None else "—"
        sc     = f"{r['scale']:.3f}" if r["scale"] is not None else "—"
        marker = " ✗" if status != "OK" else ""
        print(f"[{i+1:3d}/{len(all_jobs)}] {label:<40} {status:<8} ic={ic:>3}/{r['k']}  med={med:<8} s={sc}{marker}")

    # Summary
    bad = [(l, r) for l, r in results if r["status"] != "OK"]
    print(f"\n{'='*70}")
    print(f"BAD / FAILED sequences ({len(bad)} / {len(results)}):")
    print(f"{'='*70}")
    for label, r in bad:
        ic  = r["ic"]
        med = f"{r['median']*100:.1f}cm" if r["median"] is not None else "—"
        sc  = f"{r['scale']:.3f}" if r["scale"] is not None else "—"
        print(f"  {label:<45} {r['status']:<8} ic={ic}  med={med}  s={sc}")


if __name__ == "__main__":
    main()
