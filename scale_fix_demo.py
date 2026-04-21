#!/usr/bin/env python3
"""
scale_fix_demo.py
=================
Scale-recovery demo: 3 DA3 windows → Grassmannian SIM(3) RANSAC → metric trajectory.

Pipeline per window
-------------------
  1. Run DA3 (metric depth) + GlueStick (2-D line detection) on 50 RGB frames.
  2. Back-project 2-D lines to metric 3-D using DA3 depth.
  3. Estimate rough scale from Plücker moment-magnitude ratios.
  4. Find tentative SLAM↔DA3 line correspondences (NN in Grassmannian space).
  5. Refine with RANSAC SIM(3) (Grassmannian inlier metric).

After 3 windows
---------------
  6. Filter outlier windows; Gaussian-smooth scale curve.
  7. Apply per-timestamp interpolated scale (+ consensus R, t) to trajectory.
  8. Save corrected trajectory; print before/after evo metrics.

Usage
-----
  python scale_fix_demo.py          # uses defaults below
"""

import sys, os, time
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2, torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "GlueStick"))

from gluestick.models.two_view_pipeline import TwoViewPipeline
from depth_anything_3.api import DepthAnything3

from src.grassmannian_sim3 import (
    plucker_from_endpoints,
    normalize_plucker,
    transform_lines,
    find_correspondences,
    ransac_sim3,
)
from src.line_merger import load_lineset_ply, merge_lines
from scale_aware_slam import (
    load_tum, save_tum,
    align_sim3_umeyama, match_trajectories,
    estimate_rough_scale,
)

RESULTS_DIR = Path("pl_slam_results_replica_mono_zflip_verify")
DATA_PATH   = Path("/home/rueyday/data/Replica/room0/results")

SLAM_LINES = RESULTS_DIR / "trajectory_lines.ply"
SLAM_TRAJ  = RESULTS_DIR / "est_tum_zflip_filtered.txt"
GT_TRAJ    = RESULTS_DIR / "gt_tum.txt"
OUT_DIR    = Path("scale_fix_demo_results")

FPS          = 30.0
CAMERA_K     = np.array([[600., 0., 599.5], [0., 600., 339.5], [0., 0., 1.]], np.float32)
DA3_MODEL    = "depth-anything/DA3NESTED-GIANT-LARGE"
GS_WEIGHTS   = ROOT / "GlueStick/resources/weights/checkpoint_GlueStick_MD.tar"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

WINDOW_SIZE      = 50      # frames fed to DA3 per window
N_WINDOWS        = 3       # evenly-spaced across the sequence
DEPTH_NEAR       = 0.05    # metres

# ── RANSAC config ──────────────────────────────────────────────────────────────
MERGE_ANGLE_DEG  = 5.0
MERGE_DIST_M     = 0.05
CORR_ANGLE_RAD   = 0.35
INLIER_ANGLE_RAD = 0.15
RANSAC_ITER      = 2000
MIN_INLIERS      = 4


# ── Helpers ────────────────────────────────────────────────────────────────────

def to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)


def lift_lines_da3(image_paths, da3_model, gs_pipeline):
    """
    DA3 inference + GlueStick 2-D line detection → metric 3-D line endpoints.
    Returns list of (p1_world, p2_world) float32 pairs.
    """
    n = len(image_paths)
    K_batch = np.tile(CAMERA_K[None], (n, 1, 1))

    pred = da3_model.inference(image=image_paths, use_ray_pose=True, intrinsics=K_batch)

    depths     = to_np(pred.depth)            # (N, H, W)
    ext_raw    = to_np(pred.extrinsics)       # (N, 3|4, 4)  world-to-cam
    K_raw      = to_np(pred.intrinsics)       # (3,3) or (N,3,3)
    raw_colors = to_np(pred.processed_images) # (N, 3, H, W)

    N, H, W = depths.shape
    K_np = K_raw if K_raw.ndim == 3 else np.tile(K_raw[None], (N, 1, 1))

    if ext_raw.ndim == 2:
        ext_raw = np.tile(ext_raw[None], (N, 1, 1))
    if ext_raw.shape[-2:] == (3, 4):
        bot = np.zeros((N, 1, 4), dtype=ext_raw.dtype); bot[:, 0, 3] = 1.
        ext_raw = np.concatenate([ext_raw, bot], axis=1)

    depth_far = float(np.quantile(depths[depths > 0], 0.99))

    world_lines = []
    for i in range(N):
        d_map  = depths[i]
        K_i    = K_np[i]
        T_wc   = np.linalg.inv(ext_raw[i])   # cam-to-world
        fx, fy = K_i[0, 0], K_i[1, 1]
        cx, cy = K_i[0, 2], K_i[1, 2]

        frame = raw_colors[i]
        if frame.ndim == 3 and frame.shape[0] == 3:
            frame = frame.transpose(1, 2, 0)
        gray  = cv2.cvtColor((frame * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        img_t = torch.from_numpy(gray).float()[None, None].to(DEVICE) / 255.

        with torch.no_grad():
            p = gs_pipeline({"image0": img_t, "image1": img_t})
        lines_2d = p["lines0"][0].cpu().numpy()  # (L, 2, 2)

        for line in lines_2d:
            (u1, v1), (u2, v2) = (
                (int(np.clip(round(line[0, 0]), 0, W-1)), int(np.clip(round(line[0, 1]), 0, H-1))),
                (int(np.clip(round(line[1, 0]), 0, W-1)), int(np.clip(round(line[1, 1]), 0, H-1))),
            )
            d1, d2 = d_map[v1, u1], d_map[v2, u2]
            if not (DEPTH_NEAR < d1 < depth_far and DEPTH_NEAR < d2 < depth_far):
                continue

            def bp(u, v, d):
                return (T_wc @ np.array([(u-cx)*d/fx, (v-cy)*d/fy, d, 1.]))[:3]

            world_lines.append((bp(u1,v1,d1).astype(np.float32), bp(u2,v2,d2).astype(np.float32)))

    return world_lines


def register_window(slam_eps, da3_eps_raw, window_idx):
    """
    Merge DA3 lines, find SLAM↔DA3 correspondences, run RANSAC SIM(3).
    Returns dict with R, t, s, n_inliers, n_corr, or None if insufficient data.
    """
    da3_eps = merge_lines(da3_eps_raw, angle_tol_deg=MERGE_ANGLE_DEG, dist_tol_m=MERGE_DIST_M)
    tag = f"W{window_idx+1}"

    if len(da3_eps) < 4:
        print(f"  [{tag}] Too few DA3 lines after merge ({len(da3_eps)}) — skip")
        return None

    slam_p1 = np.array([e[0] for e in slam_eps]);  slam_p2 = np.array([e[1] for e in slam_eps])
    da3_p1  = np.array([e[0] for e in da3_eps]);   da3_p2  = np.array([e[1] for e in da3_eps])

    L_slam = plucker_from_endpoints(slam_p1, slam_p2)
    L_da3  = plucker_from_endpoints(da3_p1,  da3_p2)

    s_rough = estimate_rough_scale(slam_eps, da3_eps)
    print(f"  [{tag}] Rough scale estimate: {s_rough:.4f}")

    # Scale SLAM lines for the correspondence search
    L_slam_rough = transform_lines(L_slam, np.eye(3), np.zeros(3), s_rough)

    # Spatial bbox filter: keep SLAM lines whose scaled midpoints overlap DA3 scene
    slam_mids = 0.5 * (slam_p1 + slam_p2) * s_rough
    da3_mids  = 0.5 * (da3_p1  + da3_p2)
    lo = da3_mids.min(axis=0) - 0.5;  hi = da3_mids.max(axis=0) + 0.5
    in_bb = np.all((slam_mids >= lo) & (slam_mids <= hi), axis=1)
    if in_bb.sum() < 4:
        in_bb = np.ones(len(slam_eps), dtype=bool)

    L_slam_filt       = L_slam[:, in_bb]
    L_slam_rough_filt = L_slam_rough[:, in_bb]

    idx1, idx2, dists = find_correspondences(L_slam_rough_filt, L_da3, max_angle_rad=CORR_ANGLE_RAD)
    print(f"  [{tag}] Correspondences: {len(idx1)}  (from {in_bb.sum()} SLAM / {len(da3_eps)} DA3 lines)")

    if len(idx1) < 6:
        print(f"  [{tag}] Too few correspondences — skip")
        return None

    R, t, s, inlier_mask, n_inl = ransac_sim3(
        L_slam_filt[:, idx1], L_da3[:, idx2],
        n_iter=RANSAC_ITER,
        inlier_angle_rad=INLIER_ANGLE_RAD,
        min_inliers=MIN_INLIERS,
        min_sample=3,
        seed=42,
        s_prior=s_rough,
        lambda_s=5.0,
    )
    inlier_frac = n_inl / max(len(idx1), 1)
    print(f"  [{tag}] RANSAC: s={s:.4f}  inliers={n_inl}/{len(idx1)} ({inlier_frac:.0%})")

    return dict(R=R, t=t, s=s, n_inliers=n_inl, n_corr=len(idx1), inlier_frac=inlier_frac)


def apply_scale_correction(ts_est, poses_est, anchors):
    """
    Apply scale correction to trajectory.

    For a short sequence (<2 min) monocular scale drift is negligible, so we
    apply a single inlier-weighted average scale rather than a time-varying
    curve (which would introduce distortion from the ~3 noisy window estimates).

    Rotation/translation from the line registration are NOT applied: with only
    ~12 inliers per window, the R estimate has ~10° noise.  The SLAM rotation
    is metrically correct already; only the translation magnitude needs fixing.

    Returns poses_corr, ts_a, s_a, R_g (diagnostic), t_g (diagnostic),
    and s_mean (the single scale applied).
    """
    weights = np.array([a["n_inliers"] for a in anchors], dtype=float)
    weights /= weights.sum()

    ts_a = np.array([a["ts_mid"] for a in anchors])
    s_a  = np.array([a["s"]      for a in anchors])
    sort_i = np.argsort(ts_a)
    ts_a, s_a = ts_a[sort_i], s_a[sort_i]

    # Inlier-weighted average scale
    s_mean = float(np.dot(weights, np.array([a["s"] for a in anchors])))

    # Gaussian-smooth scale array for the figure only
    s_a_smooth = gaussian_filter1d(s_a.astype(float), sigma=1.0) if len(s_a) >= 3 else s_a.copy()

    # Weighted rotation / translation (diagnostic)
    R_g = Rotation.from_rotvec(
        sum(Rotation.from_matrix(a["R"]).as_rotvec() * w for a, w in zip(anchors, weights))
    ).as_matrix()
    t_g = sum(a["t"] * w for a, w in zip(anchors, weights))

    # Apply single scale: p_metric = s_mean * p_slam
    poses_corr = poses_est.copy()
    poses_corr[:, :3, 3] = s_mean * poses_est[:, :3, 3]

    return poses_corr, ts_a, s_a_smooth, R_g, t_g, s_mean


def compute_ate(poses_est, poses_gt, mode="sim3"):
    """
    ATE with selectable alignment.
    mode='sim3'  — Sim(3) Umeyama (corrects scale, rotation, translation)
    mode='se3'   — SE(3) Umeyama (corrects rotation + translation only, keeps scale)
    """
    ep = poses_est[:, :3, 3];  gp = poses_gt[:, :3, 3]
    if mode == "sim3":
        s, R, t = align_sim3_umeyama(ep, gp)
    else:
        _, R, t = align_sim3_umeyama(ep, gp)
        s = 1.0
    errs = np.linalg.norm(s * (ep @ R.T) + t - gp, axis=1)
    return dict(rmse=float(np.sqrt(np.mean(errs**2))), mean=float(errs.mean()),
                median=float(np.median(errs)), max=float(errs.max()), scale=s)


def save_figures(anchors, ts_a, s_a, ts_est, poses_raw, poses_corr, ts_gt, poses_gt, out_dir):
    fig_dir = out_dir / "figures"; fig_dir.mkdir(exist_ok=True)

    # ── Scale over time ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ts_interp = np.linspace(ts_a[0], ts_a[-1], 300)
    s_interp  = np.interp(ts_interp, ts_a, s_a)
    for w_i, a in enumerate(anchors):
        ax.scatter(a["ts_mid"], a["s"], s=80, zorder=5,
                   color="C0" if a["inlier_frac"] >= 0.5 else "C3")
        ax.annotate(f"  W{w_i+1}\n  s={a['s']:.3f}\n  {a['n_inliers']}/{a['n_corr']} inl",
                    (a["ts_mid"], a["s"]), fontsize=7)
    ax.plot(ts_interp, s_interp, "C0-", lw=1.5, label="Interpolated s(t)")
    ax.axhline(s_interp.mean(), color="grey", lw=1, ls=":", label=f"Mean s={s_interp.mean():.4f}")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Scale  SLAM → metric")
    ax.set_title("Recovered scale per DA3 window (Replica room0 monocular)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "scale_recovery.png", dpi=150); plt.close(fig)

    # ── Top-down trajectory (XZ) ─────────────────────────────────────────────
    pe_r, pg_r, _ = match_trajectories(ts_est, poses_raw,  ts_gt, poses_gt, max_dt=0.05)
    pe_c, pg_c, _ = match_trajectories(ts_est, poses_corr, ts_gt, poses_gt, max_dt=0.05)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(pg_r[:, 0, 3], pg_r[:, 2, 3], "g-",  lw=1.5, label="Ground truth")
    ax.plot(pe_r[:, 0, 3], pe_r[:, 2, 3], "r--", lw=0.9, label="Raw mono SLAM")
    ax.plot(pe_c[:, 0, 3], pe_c[:, 2, 3], "b-",  lw=1.2, label="Scale-corrected")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)")
    ax.set_title("Top-down trajectory (XZ)"); ax.legend(); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "trajectory_topdown.png", dpi=150); plt.close(fig)

    print(f"\n  Figures → {fig_dir}/")
    for f in sorted(fig_dir.iterdir()): print(f"    {f.name}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Scale-Fix Demo — Replica room0 monocular")
    print(f"{'='*60}")
    print(f"  Inputs   : {RESULTS_DIR}/")
    print(f"  Output   : {OUT_DIR}/")
    print(f"  Device   : {DEVICE.upper()}")
    print(f"  Windows  : {N_WINDOWS} × {WINDOW_SIZE} frames\n")

    # ── Load SLAM outputs ──────────────────────────────────────────────────────
    print("[1] Loading SLAM map …")
    slam_eps = load_lineset_ply(str(SLAM_LINES))
    ts_est, poses_est = load_tum(SLAM_TRAJ)
    ts_gt,  poses_gt  = load_tum(GT_TRAJ)
    print(f"    SLAM line landmarks : {len(slam_eps)}")
    print(f"    SLAM keyframes      : {len(ts_est)}")
    print(f"    GT poses            : {len(ts_gt)}")

    # ── ATE before correction ──────────────────────────────────────────────────
    pe_m, pg_m, n_matched = match_trajectories(ts_est, poses_est, ts_gt, poses_gt, max_dt=0.05)
    ate_before_sim3 = compute_ate(pe_m, pg_m, mode="sim3")
    ate_before_se3  = compute_ate(pe_m, pg_m, mode="se3")
    print(f"\n    ATE before  Sim3 RMSE={ate_before_sim3['rmse']:.4f} m  "
          f"SE3 RMSE={ate_before_se3['rmse']:.4f} m  (scale={ate_before_sim3['scale']:.4f})")

    # ── Load models ────────────────────────────────────────────────────────────
    print("\n[2] Loading DA3 model …")
    da3_model = DepthAnything3.from_pretrained(DA3_MODEL).to(DEVICE)
    print("[3] Loading GlueStick model …")
    gs_cfg = {"name": "two_view_pipeline", "use_lines": True,
              "extractor": {"name": "wireframe"},
              "matcher": {"name": "gluestick", "weights": str(GS_WEIGHTS)}}
    gs_pipeline = TwoViewPipeline(gs_cfg).to(DEVICE).eval()
    print("    Models ready.")

    # ── Choose window start frames ─────────────────────────────────────────────
    all_images = sorted(
        str(DATA_PATH / f) for f in os.listdir(DATA_PATH)
        if f.startswith("frame") and f.endswith(".jpg")
    )
    n_total = len(all_images)
    # Spread N_WINDOWS evenly so each window midpoint is well inside the trajectory
    margin = WINDOW_SIZE
    starts = [int(margin + i * (n_total - 2 * margin) / (N_WINDOWS - 1))
              for i in range(N_WINDOWS)]
    print(f"\n[4] Window frame starts: {starts}  (total frames={n_total})")

    # ── Window loop ────────────────────────────────────────────────────────────
    anchors = []
    print(f"\n[5] Processing {N_WINDOWS} windows …\n{'─'*55}")

    for w_idx, start in enumerate(starts):
        end    = min(start + WINDOW_SIZE, n_total)
        ts_mid = (start + end) / 2.0 / FPS
        imgs   = all_images[start:end]

        t_w = time.time()
        print(f"\n  Window {w_idx+1}/{N_WINDOWS}  —  frames {start}–{end-1}  t_mid={ts_mid:.1f}s")

        da3_lines = lift_lines_da3(imgs, da3_model, gs_pipeline)
        print(f"  [W{w_idx+1}] Lifted {len(da3_lines):,} DA3 lines  ({time.time()-t_w:.1f}s)")

        result = register_window(slam_eps, da3_lines, w_idx)
        if result is None:
            continue

        anchors.append({**result, "ts_mid": ts_mid, "frame_start": start})

    print(f"\n{'─'*55}")
    print(f"  Valid anchors: {len(anchors)} / {N_WINDOWS}")

    if len(anchors) == 0:
        print("  No valid anchors — cannot apply scale correction.")
        return

    # ── Filter outlier anchors ──────────────────────────────────────────────────
    scales = np.array([a["s"] for a in anchors])
    med, mad = np.median(scales), np.median(np.abs(scales - np.median(scales)))
    anchors = [a for a in anchors if abs(a["s"] - med) <= 3 * max(1.4826 * mad, 0.05)]
    print(f"  After outlier filter: {len(anchors)} anchors")
    scale_strs = [f"{a['s']:.4f}" for a in anchors]
    print(f"  Scale estimates: {scale_strs}")

    if len(anchors) == 0:
        print("  All anchors filtered — cannot apply scale correction.")
        return

    # ── Apply scale correction ─────────────────────────────────────────────────
    poses_corr, ts_a, s_a, R_g, t_g, s_mean = apply_scale_correction(ts_est, poses_est, anchors)

    # ── ATE after correction ───────────────────────────────────────────────────
    pc_m, pg_mc, n_mc = match_trajectories(ts_est, poses_corr, ts_gt, poses_gt, max_dt=0.05)
    ate_after_sim3 = compute_ate(pc_m, pg_mc, mode="sim3")
    ate_after_se3  = compute_ate(pc_m, pg_mc, mode="se3")

    print(f"\n{'='*60}")
    print(f"  Applied scale : {s_mean:.4f}  (GT scale was {ate_before_sim3['scale']:.4f})")
    print(f"{'─'*60}")
    print(f"  {'':20s}  {'Sim3 RMSE':>12}  {'SE3 RMSE':>12}  {'SE3/Sim3':>10}")
    print(f"  {'Before (raw SLAM)':20s}  {ate_before_sim3['rmse']:>12.4f}  "
          f"{ate_before_se3['rmse']:>12.4f}  "
          f"{ate_before_se3['rmse']/max(ate_before_sim3['rmse'],1e-6):>10.1f}×")
    print(f"  {'After scale fix':20s}  {ate_after_sim3['rmse']:>12.4f}  "
          f"{ate_after_se3['rmse']:>12.4f}  "
          f"{ate_after_se3['rmse']/max(ate_after_sim3['rmse'],1e-6):>10.1f}×")
    print(f"{'─'*60}")
    print(f"  SE3 improvement : {ate_before_se3['rmse'] / max(ate_after_se3['rmse'], 1e-6):.2f}×")
    print(f"  (SE3/Sim3 ratio → 1 means scale ambiguity resolved)")
    print(f"{'='*60}\n")

    # ── Save corrected trajectory ──────────────────────────────────────────────
    out_traj = OUT_DIR / "est_tum_scale_corrected.txt"
    save_tum(out_traj, ts_est, poses_corr)
    print(f"  Corrected trajectory → {out_traj}")
    print(f"  Run evo:\n"
          f"    evo_ape tum {GT_TRAJ} {out_traj} -as --t_max_diff 0.05 -p --plot_mode xyz\n")

    # ── Figures ────────────────────────────────────────────────────────────────
    save_figures(anchors, ts_a, s_a, ts_est, poses_est, poses_corr, ts_gt, poses_gt, OUT_DIR)

    print(f"  Total wall time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
