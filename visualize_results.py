#!/usr/bin/env python3
"""
visualize_results.py

Visualize SLAM results in a single Open3D window:
  · Map point cloud   (white dots)
  · 3-D line segments (cyan)            — PL-SLAM only
  · Estimated trajectory (red)          — SE3-aligned to ground truth
  · Ground truth trajectory (green)

Supports PL-SLAM RGBD, PL-SLAM RGB-only, and ORB-SLAM3 RGBD results.

Usage
─────
  # Default: PL-SLAM RGBD results for seq-01
  python visualize_results.py

  # Choose a different source
  python visualize_results.py --source plslam-rgb
  python visualize_results.py --source orbslam3

  # Different sequence ground truth
  python visualize_results.py --seq seq-03

  # Colour trajectory by per-pose APE error (red=good … purple=bad)
  python visualize_results.py --color-by-error

  # Show all three sources overlaid
  python visualize_results.py --source plslam-rgbd --overlay-orbslam3
"""

import argparse
import sys
import numpy as np
from pathlib import Path

REPO       = Path(__file__).parent.resolve()
CHESS_ROOT = Path("/home/rueyday/Downloads/chess")

# ── Result directories ────────────────────────────────────────────────────────
SOURCES = {
    "plslam-rgbd": {
        "dir":        REPO / "pl_slam_results",
        "est_tum":    "est_tum.txt",
        "points_ply": "trajectory_points.ply",
        "lines_ply":  "trajectory_lines.ply",
        "label":      "PL-SLAM RGBD",
    },
    "plslam-rgb": {
        "dir":        REPO / "pl_slam_results_rgbonly",
        "est_tum":    "est_tum.txt",        # may not exist yet
        "traj_txt":   "trajectory.txt",     # fallback raw format
        "points_ply": "trajectory_points.ply",
        "lines_ply":  "trajectory_lines.ply",
        "label":      "PL-SLAM RGB-only",
    },
    "orbslam3": {
        "dir":        REPO / "orbslam3_results" / "chess",
        "est_tum":    "est_tum.txt",
        "points_ply": "map_pointcloud.ply",  # dense coloured reconstruction
        "label":      "ORB-SLAM3 RGBD",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Trajectory I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse TUM trajectory file → (timestamps (N,), positions (N,3)).
    Handles both:
      timestamp tx ty tz qx qy qz qw   ← standard TUM
      frame_idx tx ty tz qx qy qz qw   ← PL-SLAM raw (no "kf" prefix lines)
    """
    timestamps, positions = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("kf"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            timestamps.append(float(parts[0]))
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(timestamps), np.array(positions)


def load_plslam_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse PL-SLAM trajectory.txt raw format (frame_idx tx ty tz qx qy qz qw)."""
    return load_tum(path)   # same parser handles it


# ─────────────────────────────────────────────────────────────────────────────
# SE3 alignment (Procrustes / Horn's method — closed form)
# ─────────────────────────────────────────────────────────────────────────────

def align_se3(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Compute the SE3 transform T (4×4) that maps src → dst:
        dst ≈ R @ src + t

    Uses Procrustes / SVD (no scale correction).
    src, dst : (N, 3) matched point pairs (same ordering / timestamps).
    Returns T (4×4).
    """
    assert src.shape == dst.shape and src.ndim == 2

    mu_src = src.mean(0)
    mu_dst = dst.mean(0)

    S_src = src - mu_src
    S_dst = dst - mu_dst

    H = S_src.T @ S_dst          # 3×3
    U, _, Vt = np.linalg.svd(H)

    # Correct reflection
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T           # 3×3

    t = mu_dst - R @ mu_src      # 3

    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


def apply_transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4×4 SE3 transform to (N,3) points."""
    R, t = T[:3, :3], T[:3, 3]
    return (R @ pts.T).T + t


def match_by_timestamp(
    ts_est: np.ndarray, pos_est: np.ndarray,
    ts_gt:  np.ndarray, pos_gt:  np.ndarray,
    max_diff: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Associate estimated and GT poses by nearest timestamp.
    Returns matched (pos_est_matched, pos_gt_matched).
    """
    matched_est, matched_gt = [], []
    for i, ts in enumerate(ts_est):
        j = np.argmin(np.abs(ts_gt - ts))
        if np.abs(ts_gt[j] - ts) <= max_diff:
            matched_est.append(pos_est[i])
            matched_gt.append(pos_gt[j])
    return np.array(matched_est), np.array(matched_gt)


# ─────────────────────────────────────────────────────────────────────────────
# Error colourmap  (viridis: blue=small … yellow=large)
# ─────────────────────────────────────────────────────────────────────────────

def error_colormap(errors: np.ndarray) -> np.ndarray:
    """Map per-pose APE errors → RGB colours using a viridis-like ramp."""
    try:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap("plasma")
    except ImportError:
        # Fallback: manual blue→red ramp
        def cmap(x):
            return np.stack([x, np.zeros_like(x), 1 - x], axis=-1)

    e_norm = errors / (errors.max() + 1e-9)
    rgba = np.array([cmap(float(v)) for v in e_norm])
    return rgba[:, :3]   # drop alpha


# ─────────────────────────────────────────────────────────────────────────────
# Geometry builders
# ─────────────────────────────────────────────────────────────────────────────

def make_trajectory_lineset(o3d, positions: np.ndarray,
                             colour: list, per_segment_colours: np.ndarray = None,
                             max_gap: float = 1.0):
    """
    Build an Open3D LineSet from a sequence of 3-D positions.
    Segments whose endpoint distance exceeds max_gap (metres) are skipped
    to avoid drawing lines across tracking-loss events.  The default 1.0 m
    threshold separates the genuine 1.4 m SLAM re-init jumps from the
    largest legitimate camera motion step (~0.7 m between keyframes).
    """
    n = len(positions)
    segs, seg_colors = [], []
    for i in range(n - 1):
        if np.linalg.norm(positions[i + 1] - positions[i]) > max_gap:
            continue          # tracking-loss gap — don't connect
        segs.append([i, i + 1])
        if per_segment_colours is not None:
            seg_colors.append(per_segment_colours[i])
        else:
            seg_colors.append(colour)

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(positions)
    ls.lines  = o3d.utility.Vector2iVector(segs)
    ls.colors = o3d.utility.Vector3dVector(seg_colors)
    return ls


def make_pose_markers(o3d, positions: np.ndarray,
                       colour: list, radius: float = 0.01):
    """Small spheres at every N-th pose to mark keyframes."""
    meshes = []
    step = max(1, len(positions) // 40)   # show ≤ 40 markers
    for pos in positions[::step]:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        s.translate(pos)
        s.paint_uniform_color(colour)
        s.compute_vertex_normals()
        meshes.append(s)
    return meshes


# ─────────────────────────────────────────────────────────────────────────────
# Main visualisation
# ─────────────────────────────────────────────────────────────────────────────

def run_visualization(source_key: str, seq_dir: Path,
                      color_by_error: bool, overlay_orbslam3: bool):
    try:
        import open3d as o3d
    except ImportError:
        sys.exit("open3d not installed — pip install open3d")

    src = SOURCES[source_key]
    src_dir: Path = src["dir"]
    label: str    = src["label"]

    if not src_dir.exists():
        sys.exit(f"Results directory not found: {src_dir}\n"
                 f"Run the corresponding pipeline script first.")

    geometries = []
    legend_lines = []

    # ── Ground truth trajectory ───────────────────────────────────────────
    gt_tum = src_dir / "gt_tum.txt"
    if not gt_tum.exists():
        gt_tum = REPO / "pl_slam_results" / "gt_tum.txt"   # shared fallback

    if gt_tum.exists():
        ts_gt, pos_gt = load_tum(gt_tum)
        gt_ls = make_trajectory_lineset(o3d, pos_gt, [0.1, 0.9, 0.1])
        geometries.append(gt_ls)
        geometries.extend(make_pose_markers(o3d, pos_gt, [0.0, 0.7, 0.0]))
        legend_lines.append("  green  — ground truth")
        print(f"  GT trajectory    : {len(pos_gt):,} poses  ({gt_tum.name})")
    else:
        ts_gt, pos_gt = None, None
        print("  WARNING: no gt_tum.txt found — GT trajectory not shown")

    # ── Estimated trajectory ──────────────────────────────────────────────
    est_tum_path = src_dir / src["est_tum"]

    # Fallback for plslam-rgb which may not have est_tum.txt yet
    if not est_tum_path.exists() and "traj_txt" in src:
        est_tum_path = src_dir / src["traj_txt"]

    if not est_tum_path.exists():
        print(f"  WARNING: estimated trajectory not found: {est_tum_path}")
        ts_est, pos_est = None, None
    else:
        ts_est, pos_est = load_tum(est_tum_path)
        print(f"  Estimated traj   : {len(pos_est):,} poses  ({est_tum_path.name})")

    # ── SE3 alignment: estimated → GT frame ──────────────────────────────
    T_align = np.eye(4)   # identity (fallback)
    ape_errors = None

    if pos_est is not None and pos_gt is not None:
        m_est, m_gt = match_by_timestamp(ts_est, pos_est, ts_gt, pos_gt,
                                          max_diff=1.0)
        if len(m_est) >= 3:
            T_align = align_se3(m_est, m_gt)
            print(f"  SE3 alignment    : {len(m_est):,} matched pairs")
            # Residual RMSE after alignment
            aligned = apply_transform(T_align, m_est)
            errs = np.linalg.norm(aligned - m_gt, axis=1)
            ape_errors = np.linalg.norm(
                apply_transform(T_align, pos_est) - pos_gt[:len(pos_est)], axis=1
            ) if len(pos_est) == len(pos_gt) else errs
            print(f"  APE RMSE (approx): {errs.mean():.4f} m  "
                  f"max={errs.max():.4f} m  median={np.median(errs):.4f} m")
        else:
            print(f"  WARNING: only {len(m_est)} matched pairs — skipping alignment")

    # ── Pose comparison table ─────────────────────────────────────────────
    if pos_est is not None and pos_gt is not None:
        import bisect
        ts_gt_list = ts_gt.tolist()
        print(f"\n{'─'*74}")
        print(f"  {'Timestamp':>10}  {'EST x':>8} {'EST y':>8} {'EST z':>8}"
              f"   {'GT x':>8} {'GT y':>8} {'GT z':>8}   {'Δ':>7}")
        print(f"{'─'*74}")
        step = max(1, len(ts_est) // 12)
        for i in range(0, len(ts_est), step):
            ts_e = ts_est[i]
            ep   = pos_est[i]
            j    = bisect.bisect_left(ts_gt_list, ts_e)
            j    = max(0, min(j, len(ts_gt_list) - 1))
            gp   = pos_gt[j]
            diff = np.linalg.norm(ep - gp)
            print(f"  {ts_e:10.3f}  {ep[0]:+8.4f} {ep[1]:+8.4f} {ep[2]:+8.4f}"
                  f"   {gp[0]:+8.4f} {gp[1]:+8.4f} {gp[2]:+8.4f}   {diff:7.4f}")
        print(f"{'─'*74}")
        print(f"  Note: EST is in SLAM world frame; GT is in dataset frame.")
        print(f"  After SE3 alignment the two frames will be matched.\n")

    if pos_est is not None:
        pos_est_aligned = apply_transform(T_align, pos_est)

        if color_by_error and ape_errors is not None:
            # Compute per-segment error (average of two endpoints)
            errs_seg = (ape_errors[:-1] + ape_errors[1:]) / 2
            seg_colors = error_colormap(errs_seg)
            est_ls = make_trajectory_lineset(o3d, pos_est_aligned,
                                              [1, 0, 0], seg_colors)
            legend_lines.append("  plasma — estimated (coloured by APE error)")
        else:
            est_ls = make_trajectory_lineset(o3d, pos_est_aligned, [1.0, 0.15, 0.15])
            legend_lines.append("  red    — estimated trajectory (SE3-aligned)")

        geometries.append(est_ls)
        geometries.extend(make_pose_markers(o3d, pos_est_aligned, [0.9, 0.1, 0.1]))

    # ── Map point cloud ───────────────────────────────────────────────────
    points_ply = src_dir / src["points_ply"]
    if points_ply.exists():
        pcd = o3d.io.read_point_cloud(str(points_ply))
        if not pcd.has_colors():
            pcd.paint_uniform_color([0.85, 0.85, 0.85])
        # Apply same alignment transform to the point cloud
        pcd.transform(T_align)
        geometries.append(pcd)
        legend_lines.append(f"  white  — map points ({len(pcd.points):,})")
        print(f"  Map points       : {len(pcd.points):,}  ({points_ply.name})")
    else:
        print(f"  Map points       : not found ({points_ply.name})")

    # ── 3-D line segments (PL-SLAM) ───────────────────────────────────────
    lines_ply_key = "lines_ply"
    if lines_ply_key in src:
        lines_ply = src_dir / src[lines_ply_key]
        if lines_ply.exists():
            line_set = o3d.io.read_line_set(str(lines_ply))
            n_segs = np.asarray(line_set.lines).shape[0]
            line_set.colors = o3d.utility.Vector3dVector(
                np.tile([0.0, 0.85, 0.85], (n_segs, 1))
            )
            line_set.transform(T_align)
            geometries.append(line_set)
            legend_lines.append(f"  cyan   — 3-D line segments ({n_segs:,})")
            print(f"  Line segments    : {n_segs:,}  ({lines_ply.name})")

    # ── ORB-SLAM3 overlay (optional) ──────────────────────────────────────
    if overlay_orbslam3:
        orb_src   = SOURCES["orbslam3"]
        orb_dir   = orb_src["dir"]
        orb_tum   = orb_dir / "est_tum.txt"
        orb_cloud = orb_dir / "map_pointcloud.ply"

        if orb_tum.exists():
            ts_orb, pos_orb = load_tum(orb_tum)
            if pos_gt is not None:
                m_o, m_g = match_by_timestamp(ts_orb, pos_orb, ts_gt, pos_gt, 1.0)
                if len(m_o) >= 3:
                    T_orb = align_se3(m_o, m_g)
                    pos_orb = apply_transform(T_orb, pos_orb)
            orb_ls = make_trajectory_lineset(o3d, pos_orb, [1.0, 0.6, 0.0])
            geometries.append(orb_ls)
            legend_lines.append(f"  orange — ORB-SLAM3 RGBD trajectory")
            print(f"  ORB-SLAM3 traj   : {len(pos_orb):,} poses (overlaid, orange)")
        else:
            print(f"  ORB-SLAM3 traj   : not found (run run_orbslam_chess.py first)")

        if orb_cloud.exists():
            orb_pcd = o3d.io.read_point_cloud(str(orb_cloud))
            if pos_gt is not None and len(m_o) >= 3:
                orb_pcd.transform(T_orb)
            geometries.append(orb_pcd)
            print(f"  ORB-SLAM3 cloud  : {len(orb_pcd.points):,} pts (overlaid)")

    # ── Coordinate frame at world origin ──────────────────────────────────
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    )

    # ── Print legend ──────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Legend [{label}]:")
    for l in legend_lines:
        print(l)
    print(f"{'─'*50}")
    print("Controls: drag=rotate  scroll=zoom  Q/Esc=quit\n")

    title = f"SLAM Viewer | {label} | chess/{seq_dir.name}"
    o3d.visualization.draw_geometries(
        geometries, window_name=title, width=1280, height=720
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize SLAM map + estimated vs GT trajectory in Open3D.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
sources:
  plslam-rgbd   PL-SLAM with metric stereo from depth    (pl_slam_results/)
  plslam-rgb    PL-SLAM with synthetic stereo from RGB   (pl_slam_results_rgbonly/)
  orbslam3      ORB-SLAM3 RGB-D with dense reconstruction (orbslam3_results/chess/)

examples:
  python visualize_results.py
  python visualize_results.py --source plslam-rgb
  python visualize_results.py --source orbslam3
  python visualize_results.py --color-by-error
  python visualize_results.py --source plslam-rgbd --overlay-orbslam3
        """,
    )
    parser.add_argument(
        "--source", choices=list(SOURCES), default="plslam-rgbd",
        help="Which SLAM result to visualize (default: plslam-rgbd)",
    )
    parser.add_argument(
        "--seq", default="seq-01",
        help="Sequence name under chess root (used to locate ground truth)",
    )
    parser.add_argument(
        "--color-by-error", action="store_true",
        help="Colour estimated trajectory segments by per-pose APE error",
    )
    parser.add_argument(
        "--overlay-orbslam3", action="store_true",
        help="Overlay ORB-SLAM3 trajectory/cloud on top of the selected source",
    )
    parser.add_argument(
        "--chess-root", type=Path, default=CHESS_ROOT,
        help=f"Chess dataset root (default: {CHESS_ROOT})",
    )
    args = parser.parse_args()

    seq_dir = args.chess_root / args.seq

    print(f"\n{'═'*50}")
    print(f"SLAM Visualizer")
    print(f"  source   : {SOURCES[args.source]['label']}")
    print(f"  sequence : {seq_dir}")
    print(f"{'═'*50}\n")

    run_visualization(
        source_key      = args.source,
        seq_dir         = seq_dir,
        color_by_error  = args.color_by_error,
        overlay_orbslam3= args.overlay_orbslam3,
    )


if __name__ == "__main__":
    main()
