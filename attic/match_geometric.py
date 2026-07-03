#!/usr/bin/env python3
"""
match_geometric.py
==================
Geometric baseline for cross-modal line registration.

Replaces ScalePluckerNet with brute-force G(2,4) nearest-neighbour matching:
for each mono line find the K closest metric lines by geodesic distance on the
affine Grassmannian, then feed the top-K pairs into the existing SIM(3) RANSAC.

Diagnosing ScalePluckerNet vs RANSAC:
  - If this succeeds where visualize_matches.py fails  → network correspondence is the problem
  - If this also fails                                  → RANSAC / scene difficulty is the problem

Usage:
  python match_geometric.py --scene office0
  python match_geometric.py --scene office0 --seg seg01_mono.db --topk 300 --n_runs 50
"""

import argparse, os, sys
import numpy as np
import msgpack

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, "ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)

from sim3.ransac_grassmannian import ransac_sim3

TEST_DATA = os.path.join(ROOT, "test_data", "replica")
REPLICA_SCENES = ["office0","office1","office2","office3","office4",
                  "room0","room1","room2"]


# ── Plücker loading (mirrors visualize_matches.py) ────────────────────────────

def load_plucker(db_path, min_nfnd=3, len_percentile=40):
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
    thresh  = float(np.percentile(lengths, len_percentile))
    pool = []
    for ln, p1, p2 in raw:
        if ln < thresh:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]))
    return np.array(pool, np.float32)   # (N, 6)


def norm_moments(p):
    """Normalise moment magnitude — same as visualize_matches._norm."""
    s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
    n = p.copy(); n[:, :3] /= s
    return n


# ── G(2,4) embedding and all-pairs distance ───────────────────────────────────

def plucker_to_g24_basis(L):
    """
    L: (6, N)  Plücker [m; d]
    Returns Q: (N, 4, 2)  orthonormal G(2,4) basis
    """
    m, d = L[:3], L[3:]
    d = d / (np.linalg.norm(d, axis=0, keepdims=True) + 1e-12)
    p0   = np.cross(m.T, d.T).T                          # (3, N)
    N    = L.shape[1]
    col0 = np.vstack([p0, np.ones((1, N))])              # (4, N)
    col1 = np.vstack([d,  np.zeros((1, N))])             # (4, N)
    col0 = col0 / (np.linalg.norm(col0, axis=0, keepdims=True) + 1e-12)
    proj = np.sum(col1 * col0, axis=0, keepdims=True)
    col1 = col1 - proj * col0
    col1 = col1 / (np.linalg.norm(col1, axis=0, keepdims=True) + 1e-12)
    return np.stack([col0.T, col1.T], axis=2)            # (N, 4, 2)


def g24_distance_matrix(L_src, L_tgt):
    """
    All-pairs G(2,4) geodesic distance.

    L_src: (6, N)   mono lines
    L_tgt: (6, M)   metric lines
    Returns D: (N, M)  distances in radians ∈ [0, π/√2]
    """
    Q_src = plucker_to_g24_basis(L_src)   # (N, 4, 2)
    Q_tgt = plucker_to_g24_basis(L_tgt)   # (M, 4, 2)
    # M_all[n, m] = Q_src[n].T @ Q_tgt[m]  →  (N, M, 2, 2)
    M_all = np.einsum('nab,mab->nmba', Q_src, Q_tgt)    # contract the 4-dim? No...
    # Correct: Q_src[n] shape (4,2), Q_src[n].T shape (2,4)
    # M[n,m] = Q_src[n].T @ Q_tgt[m] = einsum over 4-dim a: Q_src[n,a,b]*Q_tgt[m,a,c]
    M_all = np.einsum('nab,mac->nmbc', Q_src, Q_tgt)    # (N, M, 2, 2)
    NM    = M_all.shape[0] * M_all.shape[1]
    _, sigma, _ = np.linalg.svd(M_all.reshape(NM, 2, 2), full_matrices=False)
    sigma = np.clip(sigma, 0.0, 1.0)
    theta = np.arccos(sigma)
    dist  = np.sqrt(np.sum(theta ** 2, axis=-1))
    return dist.reshape(Q_src.shape[0], Q_tgt.shape[0])  # (N, M)


# ── Nearest-neighbour matching ────────────────────────────────────────────────

def nn_match(L_mono, L_metric, topk):
    """
    For each mono line find topk nearest metric lines by G24 distance.
    Returns pl1 (6, K), pl2 (6, K) — Plücker pairs ready for RANSAC.
    """
    D = g24_distance_matrix(L_mono, L_metric)    # (N_mono, N_metric)
    # Flatten and take global top-K smallest distances
    flat_idx = np.argsort(D.ravel())[:topk]
    N_metric = L_metric.shape[1]
    idx1 = flat_idx // N_metric                  # mono indices
    idx2 = flat_idx  % N_metric                  # metric indices
    return L_mono[:, idx1], L_metric[:, idx2], idx1, idx2, D


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pair(scene, metric_db, mono_db, args):
    p_metric = load_plucker(metric_db)
    p_mono   = load_plucker(mono_db)
    print(f"  metric: {len(p_metric)} lines   mono: {len(p_mono)} lines")

    if len(p_metric) == 0 or len(p_mono) == 0:
        print("  SKIP — empty map")
        return

    # Normalise moments (same as network input normalisation)
    pn_mono   = norm_moments(p_mono)
    pn_metric = norm_moments(p_metric)

    L_mono   = pn_mono.T        # (6, N)
    L_metric = pn_metric.T      # (6, M)

    k = min(args.topk, len(p_mono) * len(p_metric))
    print(f"  Computing {len(p_mono)}×{len(p_metric)} G24 distance matrix…")
    pl1, pl2, idx1, idx2, D = nn_match(L_mono, L_metric, k)
    print(f"  Top-{k} NN correspondences  "
          f"(dist range [{D.min():.3f}, {D.max():.3f}])")

    # RANSAC
    best_ic, best_s, best_R, best_t, best_mask = -1, 1.0, np.eye(3), np.zeros(3), None
    for run_i in range(args.n_runs):
        R, t, s, mask, ic = ransac_sim3(
            pl1, pl2,
            n_iter=args.n_iter,
            inlier_threshold=args.threshold,
            lo_dir_threshold=0.15,
            seed=run_i,
        )
        if ic > best_ic and s > 0:
            best_ic, best_s, best_R, best_t, best_mask = ic, s, R, t, mask

    if best_ic < 3:
        print(f"  RANSAC FAILED (best_ic={best_ic})")
        return

    print(f"  Scale={best_s:.4f}  Inliers={best_ic}/{k}")

    # Save result npz alongside debug_corr if requested
    if args.save_corr:
        os.makedirs(args.save_corr, exist_ok=True)
        seg_label = os.path.basename(mono_db).replace(".db", "")
        out = os.path.join(args.save_corr, f"{scene}_{seg_label}_geom_corr.npz")
        np.savez(out, pl1=pl1, pl2=pl2, idx1=idx1, idx2=idx2,
                 D=D, mask=best_mask, s=best_s, R=best_R, t=best_t)
        print(f"  Saved → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene",     default=None, help="Single scene (default: all)")
    ap.add_argument("--seg",       default=None, help="Single mono .db filename")
    ap.add_argument("--topk",      type=int,   default=200)
    ap.add_argument("--n_iter",    type=int,   default=5000)
    ap.add_argument("--n_runs",    type=int,   default=30)
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--save-corr", default=None, metavar="DIR")
    args = ap.parse_args()

    scenes = [args.scene] if args.scene else REPLICA_SCENES

    for scene in scenes:
        scene_dir = os.path.join(TEST_DATA, scene)
        metric_db = os.path.join(scene_dir, "full_rgbd.db")
        if not os.path.exists(metric_db):
            print(f"\n[skip] {scene}: no full_rgbd.db")
            continue

        if args.seg:
            seg_dbs = [os.path.join(scene_dir, args.seg)]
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
            print(f"  {scene} / {seg}  [geometric NN baseline]")
            print(f"{'='*60}")
            run_pair(scene, metric_db, mono_db, args)


if __name__ == "__main__":
    main()
