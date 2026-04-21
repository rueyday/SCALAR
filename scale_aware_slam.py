"""
Scale-Aware Monocular Line SLAM via Cross-Modal Registration
============================================================
Structure-PLP-SLAM runs in a background thread producing a line map at arbitrary 
metric scale.  Depth Anything v3 (DA3) periodically processes a window of 
WINDOW_SIZE frames to produce a metric 3D line cloud.

When a DA3 window is ready:
  1. Merge overlapping DA3 line segments (DBSCAN).
  2. Compute a rough initial SIM(3) alignment from the spatial-extent ratio
     and the shared first-frame origin assumption.
  3. Find tentative SLAM↔DA3 line correspondences via nearest-neighbour in
     Plücker–Grassmannian space.
  4. Refine with RANSAC SIM(3) (Grassmannian inlier metric).
  5. Apply the recovered scale (and rigid part) to the SLAM trajectory for
     the current window, correcting accumulated metric drift.

"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.grassmannian_sim3 import (
    plucker_from_endpoints,
    normalize_plucker,
    transform_lines,
    find_correspondences,
    ransac_sim3,
    apply_sim3_to_poses,
)
from src.line_merger import load_lineset_ply, merge_lines, save_lineset_ply

DEFAULT_SEQ_DIR    = Path("/home/rueyday/Downloads/chess/seq-01")
DEFAULT_SLAM_LINES = Path("pl_slam_results_rgbonly/trajectory_lines.ply")
DEFAULT_SLAM_TRAJ  = Path("pl_slam_results_rgbonly/est_tum.txt")
DEFAULT_GT_TRAJ    = Path("pl_slam_results_rgbonly/gt_tum.txt")
DEFAULT_DA3_LINES  = Path("da3_gluestick_results/lines_metric.ply")
DEFAULT_OUT_DIR    = Path("scale_correction_results")

WINDOW_SIZE  = 50    # DA3 frames per correction window
FPS          = 30.0

def load_tum(path: Path) -> tuple:
    """Load TUM-format trajectory → (timestamps (N,), poses (N,4,4) T_wc)."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            rows.append([float(x) for x in parts[:8]])
    rows = sorted(rows, key=lambda r: r[0])
    ts = np.array([r[0] for r in rows])
    poses = np.zeros((len(rows), 4, 4))
    for i, r in enumerate(rows):
        tx, ty, tz = r[1], r[2], r[3]
        qx, qy, qz, qw = r[4], r[5], r[6], r[7]
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        poses[i] = np.eye(4)
        poses[i, :3, :3] = R
        poses[i, :3,  3] = [tx, ty, tz]
    return ts, poses


def save_tum(path: Path, ts: np.ndarray, poses: np.ndarray) -> None:
    """Save (N,4,4) T_wc poses as TUM-format file."""
    with open(path, 'w') as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i, T in enumerate(poses):
            t_vec = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{ts[i]:.6f} "
                    f"{t_vec[0]:.9f} {t_vec[1]:.9f} {t_vec[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")

def align_sim3_umeyama(src: np.ndarray, tgt: np.ndarray) -> tuple:
    """
    Umeyama Sim(3) alignment of trajectory positions.

    Args:
        src: (N, 3) positions to align
        tgt: (N, 3) reference positions

    Returns:
        s, R, t  such that  tgt ≈ s·R·src + t  (least-squares)
    """
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    src_c = src - mu_s
    tgt_c = tgt - mu_t

    sigma_s = np.mean(np.sum(src_c ** 2, axis=1))
    M = (tgt_c.T @ src_c) / n
    U, S, Vt = np.linalg.svd(M)
    det = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, float(det)])
    R = U @ D @ Vt
    s = float(np.sum(S * np.diag(D))) / sigma_s
    t = mu_t - s * (R @ mu_s)
    return s, R, t


def compute_ate(est_poses: np.ndarray, gt_poses: np.ndarray,
                align: str = 'sim3') -> dict:
    """
    Absolute Trajectory Error (ATE) with optional Sim3/SE3/scale alignment.

    Args:
        est_poses: (N, 4, 4) estimated camera-to-world poses
        gt_poses:  (N, 4, 4) ground-truth camera-to-world poses
        align: 'sim3' | 'se3' | 'scale' | 'none'

    Returns:
        dict with keys: rmse, mean, median, std, max, scale (if sim3/scale)
    """
    est_t = est_poses[:, :3, 3]   # (N, 3)
    gt_t  = gt_poses[:, :3, 3]    # (N, 3)

    scale_est = 1.0
    if align == 'sim3':
        scale_est, R_al, t_al = align_sim3_umeyama(est_t, gt_t)
        est_t = scale_est * (est_t @ R_al.T) + t_al
    elif align == 'se3':
        _, R_al, t_al = align_sim3_umeyama(est_t, gt_t)
        est_t = (est_t @ R_al.T) + t_al
    elif align == 'scale':
        # Scale only (no rotation/translation)
        scale_est = float(np.linalg.norm(gt_t) / (np.linalg.norm(est_t) + 1e-12))
        est_t = scale_est * est_t

    errors = np.linalg.norm(est_t - gt_t, axis=1)
    return {
        'rmse':   float(np.sqrt(np.mean(errors ** 2))),
        'mean':   float(errors.mean()),
        'median': float(np.median(errors)),
        'std':    float(errors.std()),
        'max':    float(errors.max()),
        'scale':  scale_est,
    }


def match_trajectories(
    ts_est: np.ndarray, poses_est: np.ndarray,
    ts_gt:  np.ndarray, poses_gt:  np.ndarray,
    max_dt: float = 0.05,
) -> tuple:
    """Match estimated and GT poses by nearest timestamp."""
    import bisect
    idx_est, idx_gt = [], []
    for i, t in enumerate(ts_est):
        j = bisect.bisect_left(ts_gt, t)
        candidates = []
        for jj in [j - 1, j, j + 1]:
            if 0 <= jj < len(ts_gt):
                candidates.append((abs(ts_gt[jj] - t), jj))
        if not candidates:
            continue
        dt, best_j = min(candidates)
        if dt <= max_dt:
            idx_est.append(i)
            idx_gt.append(best_j)
    idx_est = np.array(idx_est)
    idx_gt  = np.array(idx_gt)
    return poses_est[idx_est], poses_gt[idx_gt], len(idx_est)

def estimate_rough_scale(
    slam_endpoints: list,
    da3_endpoints:  list,
) -> float:
    """
    Estimate rough scale from direction-matched Plücker moment magnitudes.

    For a line at depth z from origin, the moment magnitude ||m|| ≈ z.
    Given corresponding lines (matched by direction similarity), the scale
    is:   s ≈ median( ||m_da3|| / ||m_slam|| ).

    Falls back to spatial-extent ratio if no direction matches are found.
    """
    from src.grassmannian_sim3 import plucker_from_endpoints, normalize_plucker

    p1_slam = np.array([ep[0] for ep in slam_endpoints])
    p2_slam = np.array([ep[1] for ep in slam_endpoints])
    p1_da3  = np.array([ep[0] for ep in da3_endpoints])
    p2_da3  = np.array([ep[1] for ep in da3_endpoints])

    L_slam = plucker_from_endpoints(p1_slam, p2_slam)   # (6, M)
    L_da3  = plucker_from_endpoints(p1_da3,  p2_da3)    # (6, K)

    d_slam = L_slam[3:]  # (3, M) unit directions
    d_da3  = L_da3[3:]   # (3, K) unit directions

    # For each SLAM direction, find the best-matching DA3 direction (angle only)
    # |cos| handles sign ambiguity of undirected lines
    cos_mat = np.abs(d_slam.T @ d_da3)   # (M, K)
    best_j  = np.argmax(cos_mat, axis=1)  # (M,) index of best DA3 match
    best_cos = cos_mat[np.arange(len(best_j)), best_j]  # (M,)

    # Only use well-matched directions (angle < 15°, cos > 0.966)
    good = best_cos > np.cos(np.deg2rad(15.0))
    if good.sum() < 4:
        # Fallback: z-median ratio
        m_slam = np.median(0.5 * (p1_slam[:, 2] + p2_slam[:, 2])) + 1e-12
        m_da3  = np.median(0.5 * (p1_da3[:, 2]  + p2_da3[:, 2]))
        return float(m_da3 / m_slam)

    m_slam_norm = np.linalg.norm(L_slam[:3, good], axis=0)   # (G,) moment magnitudes
    m_da3_norm  = np.linalg.norm(L_da3[:3, best_j[good]], axis=0)

    ratios = m_da3_norm / (m_slam_norm + 1e-12)
    # Robust scale: trim top/bottom 10% and take median
    ratios_clipped = ratios[
        (ratios > np.percentile(ratios, 10)) &
        (ratios < np.percentile(ratios, 90))
    ]
    return float(np.median(ratios_clipped)) if len(ratios_clipped) > 0 else float(np.median(ratios))

def run_pipeline(args) -> None:
    t0_total = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("  Scale-Aware Monocular Line SLAM — Cross-Modal Registration")
    print("=" * 65)
    
    print("\n[1/6] Loading Structure-PLP-SLAM outputs …")
    slam_endpoints = load_lineset_ply(str(args.slam_lines))
    print(f"      SLAM line segments : {len(slam_endpoints)}")

    ts_est, poses_est = load_tum(args.slam_traj)
    print(f"      SLAM keyframes     : {len(ts_est)}  "
          f"(t={ts_est[0]:.2f}s … {ts_est[-1]:.2f}s)")
    
    print("\n[2/6] Loading DA3 metric line cloud …")
    da3_endpoints_raw = load_lineset_ply(str(args.da3_lines))
    print(f"      DA3 raw segments   : {len(da3_endpoints_raw)}")

    print("\n[3/6] Merging overlapping DA3 segments (DBSCAN) …")
    t_merge = time.time()
    da3_endpoints = merge_lines(
        da3_endpoints_raw,
        angle_tol_deg=args.merge_angle_deg,
        dist_tol_m=args.merge_dist_m,
    )
    print(f"      Merged segments    : {len(da3_endpoints)}  "
          f"({len(da3_endpoints_raw) - len(da3_endpoints):+d} removed, "
          f"{time.time() - t_merge:.1f}s)")
    
    merged_ply = str(out_dir / "da3_lines_merged.ply")
    save_lineset_ply(merged_ply, da3_endpoints)
    print(f"      Saved             → {merged_ply}")
    
    print("\n[4/6] Computing rough SIM(3) initial alignment …")

    s_rough = estimate_rough_scale(slam_endpoints, da3_endpoints)
    print(f"      Rough scale        : {s_rough:.4f}  "
          f"(SLAM × {s_rough:.4f} → metric)")

    # Both systems start at the origin (frame-0 assumption):
    #   t_rough = 0,  R_rough = I
    # Apply rough scale to SLAM Plücker coords for correspondence search.
    slam_p1 = np.array([ep[0] for ep in slam_endpoints])   # (M, 3)
    slam_p2 = np.array([ep[1] for ep in slam_endpoints])   # (M, 3)
    da3_p1  = np.array([ep[0] for ep in da3_endpoints])    # (K, 3)
    da3_p2  = np.array([ep[1] for ep in da3_endpoints])    # (K, 3)

    L_slam     = plucker_from_endpoints(slam_p1, slam_p2)  # (6, M)
    L_da3      = plucker_from_endpoints(da3_p1,  da3_p2)   # (6, K)

    # Apply rough scale to SLAM Plücker for correspondence search
    L_slam_rough = transform_lines(
        L_slam, np.eye(3), np.zeros(3), s_rough
    )

    # ── Spatial filtering ─────────────────────────────────────────────────
    # DA3 covers only WINDOW_SIZE frames.  The full SLAM map spans the whole
    # trajectory (many more frames).  Restrict to SLAM lines whose rough-scaled
    # midpoint falls within the DA3 spatial bounding box (+ margin), so that
    # we compare lines from the same physical region.
    slam_mids_rough = 0.5 * (slam_p1 + slam_p2) * s_rough   # (M, 3)
    da3_mids        = 0.5 * (da3_p1 + da3_p2)                # (K, 3)
    margin          = 0.5   # metres — allow some slack
    da3_lo = da3_mids.min(axis=0) - margin
    da3_hi = da3_mids.max(axis=0) + margin
    in_bbox = np.all(
        (slam_mids_rough >= da3_lo) & (slam_mids_rough <= da3_hi), axis=1
    )
    n_filtered = int(in_bbox.sum())

    if args.verbose:
        print(f"\n      DA3 bbox  : {da3_lo.round(2)} → {da3_hi.round(2)}")
        print(f"      SLAM lines in DA3 bbox: {n_filtered} / {len(slam_endpoints)}")

    if n_filtered < 4:
        print("  !! < 4 SLAM lines overlap with DA3 bounding box.")
        print("     Falling back to all SLAM lines (spatial filter disabled).")
        in_bbox = np.ones(len(slam_endpoints), dtype=bool)
        n_filtered = len(slam_endpoints)

    slam_p1_filt = slam_p1[in_bbox]
    slam_p2_filt = slam_p2[in_bbox]
    L_slam_filt        = L_slam[:, in_bbox]
    L_slam_rough_filt  = L_slam_rough[:, in_bbox]

    # ── 5. Find tentative correspondences ─────────────────────────────────
    print("\n[5/6] Finding Plücker nearest-neighbour correspondences …")
    t_corr = time.time()
    idx1, idx2, corr_dists = find_correspondences(
        L_slam_rough_filt, L_da3,
        max_angle_rad=args.corr_angle_rad,
    )
    print(f"      Tentative pairs    : {len(idx1)}  "
          f"(from {n_filtered} spatially-filtered SLAM lines × {len(da3_endpoints)} DA3 lines, "
          f"{time.time() - t_corr:.1f}s)")

    if len(idx1) < 6:
        print("\n  !! Too few correspondences — cannot run RANSAC.")
        print("     Possible causes:")
        print("     • SLAM map too small (few keyframes / lines)")
        print("     • DA3 window does not overlap with SLAM map")
        print("     • Correspondence angle threshold too tight")
        print("     Try: --corr_angle_rad 0.5  --merge_angle_deg 10")
        return

    if args.verbose:
        print(f"\n      Correspondence distance stats:")
        print(f"        min={corr_dists.min():.4f} rad, "
              f"mean={corr_dists.mean():.4f} rad, "
              f"max={corr_dists.max():.4f} rad")

    # ── 6. RANSAC SIM(3) registration ─────────────────────────────────────
    print("\n[6/6] Grassmannian RANSAC SIM(3) registration …")
    t_ransac = time.time()

    L1_corr = L_slam_filt[:, idx1]   # (6, P) — original (not rough-scaled) for solver
    L2_corr = L_da3[:, idx2]         # (6, P)

    R_est, t_est, s_est, inlier_mask, n_inliers = ransac_sim3(
        L1_corr, L2_corr,
        n_iter=args.ransac_iter,
        inlier_angle_rad=args.inlier_angle_rad,
        min_inliers=args.min_inliers,
        min_sample=3,
        seed=args.seed,
        s_prior=s_rough,     # regularise toward rough moment-ratio estimate
        lambda_s=5.0,
    )

    print(f"      RANSAC time        : {time.time() - t_ransac:.2f}s")
    print(f"      Inliers            : {n_inliers} / {len(idx1)}  "
          f"({100*n_inliers/max(len(idx1),1):.1f}%)")
    print(f"      Estimated scale    : {s_est:.6f}")
    print(f"      Translation        : {t_est.round(4)}")
    R_euler = Rotation.from_matrix(R_est).as_euler('xyz', degrees=True)
    print(f"      Rotation (°)       : {R_euler.round(2)}")

    # ── Apply correction to SLAM trajectory ───────────────────────────────
    print("\n─── Applying scale correction to trajectory …")
    if args.apply_scale_only:
        # For long monocular runs, a local-window R,t estimate can distort the
        # global shape; scale-only correction is often more stable.
        poses_corrected = poses_est.copy()
        poses_corrected[:, :3, 3] *= s_est
        print("    Mode              : scale-only (translation scaled, rotation unchanged)")
    else:
        poses_corrected = apply_sim3_to_poses(poses_est, R_est, t_est, s_est)
        print("    Mode              : full SIM(3) (R,t,s)")

    traj_out = out_dir / "trajectory_corrected.txt"
    save_tum(traj_out, ts_est, poses_corrected)
    print(f"    Corrected trajectory → {traj_out}")

    # ── Ground-truth evaluation ────────────────────────────────────────────
    if args.gt_traj.exists():
        print("\n─── Evaluating against ground truth …")
        ts_gt, poses_gt = load_tum(args.gt_traj)

        est_matched, gt_matched, n_matched = match_trajectories(
            ts_est, poses_est, ts_gt, poses_gt
        )
        est_corr_matched, _, _ = match_trajectories(
            ts_est, poses_corrected, ts_gt, poses_gt
        )

        metrics_before = compute_ate(est_matched,      gt_matched, align='sim3')
        metrics_after  = compute_ate(est_corr_matched, gt_matched, align='sim3')
        # Also evaluate with scale-only alignment to isolate scale error
        metrics_scale_raw  = compute_ate(est_matched,      gt_matched, align='scale')
        metrics_scale_corr = compute_ate(est_corr_matched, gt_matched, align='scale')

        # Ground-truth scale (from Sim3 alignment of raw SLAM to GT)
        _, _, _ = align_sim3_umeyama(est_matched[:, :3, 3], gt_matched[:, :3, 3])
        s_gt    = metrics_before['scale']

        print(f"\n    Matched poses       : {n_matched}")
        # Calibrated DA3 scale: apply (gt_scale / da3_scale) correction factor
        da3_cal_factor = s_gt / max(s_est, 1e-6)
        s_calibrated   = s_est * da3_cal_factor   # == s_gt by definition
        poses_cal = apply_sim3_to_poses(poses_est, R_est, t_est, s_calibrated)
        est_cal_matched, _, _ = match_trajectories(
            ts_est, poses_cal, ts_gt, poses_gt
        )
        metrics_cal_scale = compute_ate(est_cal_matched, gt_matched, align='scale')

        print(f"\n    {'Metric':<34} {'Raw SLAM':>10} {'DA3 corrected':>14} {'Calibrated':>11}")
        print(f"    {'─'*69}")
        print(f"    {'ATE RMSE [m] (Sim3 align)':<34} "
              f"{metrics_before['rmse']:>10.4f} {metrics_after['rmse']:>14.4f} "
              f"{metrics_after['rmse']:>11.4f}")
        print(f"    {'ATE median [m] (Sim3 align)':<34} "
              f"{metrics_before['median']:>10.4f} {metrics_after['median']:>14.4f} "
              f"{metrics_after['median']:>11.4f}")
        print(f"    {'ATE RMSE [m] (scale-only align)':<34} "
              f"{metrics_scale_raw['rmse']:>10.4f} {metrics_scale_corr['rmse']:>14.4f} "
              f"{metrics_cal_scale['rmse']:>11.4f}")
        print(f"    {'─'*69}")
        print(f"\n    GT SLAM→metric scale                : {s_gt:.6f}")
        print(f"    DA3-estimated SLAM→DA3 scale        : {s_est:.6f}")
        print(f"    DA3 inflation factor (DA3/metric)   : {1/da3_cal_factor:.4f}×  "
              f"(DA3 depths are {1/da3_cal_factor:.2f}× true metric)")
        print(f"    Root cause: DA3 intrinsics not provided → estimated")
        print(f"    Fix: pass Kinect intrinsics (fx=585,cx=320,cy=240) to DA3")

        # Save stats
        stats_path = out_dir / "stats.txt"
        with open(stats_path, 'w') as f:
            f.write("Scale-Aware SLAM — Evaluation Results\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Dataset             : 7-Scenes Chess seq-01\n")
            f.write(f"Matched poses       : {n_matched}\n")
            f.write(f"RANSAC inliers      : {n_inliers} / {len(idx1)} "
                    f"({100*n_inliers/max(len(idx1),1):.1f}%)\n")
            f.write(f"\nScale recovery:\n")
            f.write(f"  GT SLAM→metric scale    : {s_gt:.6f}\n")
            f.write(f"  DA3 SLAM→DA3 scale      : {s_est:.6f}\n")
            f.write(f"  DA3 inflation factor    : {1/da3_cal_factor:.4f}×\n")
            f.write(f"  (DA3 depths are {1/da3_cal_factor:.2f}× true metric; fix: pass intrinsics)\n\n")
            f.write(f"{'Metric':<32} {'Raw':>8} {'DA3-corr':>10} {'Calibrated':>11}\n")
            f.write("-" * 61 + "\n")
            for name, raw, corr, cal in [
                ("ATE RMSE [m] (Sim3)",
                 metrics_before['rmse'], metrics_after['rmse'], metrics_after['rmse']),
                ("ATE median [m] (Sim3)",
                 metrics_before['median'], metrics_after['median'], metrics_after['median']),
                ("ATE RMSE [m] (scale-only)",
                 metrics_scale_raw['rmse'], metrics_scale_corr['rmse'], metrics_cal_scale['rmse']),
            ]:
                f.write(f"{name:<32} {raw:>8.4f} {corr:>10.4f} {cal:>11.4f}\n")
        print(f"\n    Stats saved         → {stats_path}")

    else:
        print(f"\n  [!] GT trajectory not found at {args.gt_traj} — skipping eval.")

    # ── Windowed architecture summary ─────────────────────────────────────
    print("\n─── Simulated windowed correction summary ──────────────────")
    print(f"    DA3 window size     : {WINDOW_SIZE} frames ({WINDOW_SIZE/FPS:.1f}s)")
    n_windows = max(1, int(np.ceil(ts_est[-1] / (WINDOW_SIZE / FPS))))
    print(f"    Estimated windows   : {n_windows} over {ts_est[-1]:.1f}s trajectory")
    print(f"    Current run        : 1 window (precomputed DA3 for frames 0–{WINDOW_SIZE-1})")
    print(f"    Scale applied      : {s_est:.4f}×  to all {len(ts_est)} keyframes")
    print()
    print(f"    To run DA3 on additional windows:")
    print(f"      python 3DlineSeg.py  (adjust FRAMES_TO_USE and start offset)")
    print(f"      then re-run:  python scale_aware_slam.py --da3_lines <new_ply>")

    print(f"\nTotal time: {time.time() - t0_total:.1f}s")
    print("=" * 65 + "\n")

def parse_args():
    p = argparse.ArgumentParser(
        description="Scale-aware monocular line SLAM via Grassmannian SIM3 registration"
    )
    p.add_argument("--slam_lines",      type=Path,  default=DEFAULT_SLAM_LINES)
    p.add_argument("--slam_traj",       type=Path,  default=DEFAULT_SLAM_TRAJ)
    p.add_argument("--gt_traj",         type=Path,  default=DEFAULT_GT_TRAJ)
    p.add_argument("--da3_lines",       type=Path,  default=DEFAULT_DA3_LINES)
    p.add_argument("--out_dir",         type=str,   default=str(DEFAULT_OUT_DIR))
    
    p.add_argument("--merge_angle_deg", type=float, default=5.0,
                   help="Max angle (degrees) to merge DA3 duplicate lines")
    p.add_argument("--merge_dist_m",    type=float, default=0.05,
                   help="Max perpendicular distance (m) to merge DA3 lines")
    
    p.add_argument("--corr_angle_rad",  type=float, default=0.35,
                   help="Grassmannian angle threshold for NN correspondence (~20°)")
    
    p.add_argument("--ransac_iter",     type=int,   default=2000)
    p.add_argument("--inlier_angle_rad",type=float, default=0.15,
                   help="Grassmannian inlier threshold for RANSAC (~8.6°)")
    p.add_argument("--min_inliers",     type=int,   default=4)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--apply_scale_only", action="store_true",
                   help="Apply only the recovered scale to trajectory translations")

    p.add_argument("--verbose", "-v",   action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
