#!/usr/bin/env python3
"""
run_plslam_chess.py

Run PL-SLAM on the 7-Scenes chess dataset in RGB or RGBD mode,
then visualize the resulting 3D line cloud and trajectory.

Usage:
    python run_plslam_chess.py --mode rgbd --seq seq-01
    python run_plslam_chess.py --mode rgb  --seq seq-03
    python run_plslam_chess.py --mode rgbd --seq seq-01 --frames 200 --no-eval
    python run_plslam_chess.py --mode rgb  --seq seq-01 --chess-root /data/chess
"""

import argparse
import os
import sys
import subprocess
import numpy as np
from pathlib import Path

# ── Repo-relative paths ───────────────────────────────────────────────────────
REPO        = Path(__file__).parent.resolve()
BINARY      = REPO / "Thirdparty/pl-slam/build/plslam_dataset_no_mrpt"
CONFIG      = REPO / "Thirdparty/pl-slam/config/config_chess.yaml"
STEREO_RGBD = REPO / "create_stereo_from_rgbd"
STEREO_RGB  = REPO / "create_stereo_from_rgb"

# ── Camera / stereo constants (Kinect v1 / 7-Scenes) ─────────────────────────
FX           = 525.0
BASELINE_M   = 0.1           # metres  — RGBD mode (physically meaningful)
DISPARITY_PX = 20            # pixels  — RGB-only mode (arbitrary)
BASELINE_RGB = DISPARITY_PX / FX   # ≈ 0.038095 m, so fx·B stays consistent


# ─────────────────────────────────────────────────────────────────────────────
# Dataset preparation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dataset_params(mode: str, img_r_subdir: str) -> str:
    bl = BASELINE_M if mode == "rgbd" else BASELINE_RGB
    return (
        f"cam0:\n"
        f"  cam_bl: {bl:.6f}\n"
        f"  cam_width: 640\n"
        f"  cam_height: 480\n"
        f"  cam_model: Pinhole\n"
        f"  cam_fx: {FX}\n"
        f"  cam_fy: {FX}\n"
        f"  cam_cx: 319.5\n"
        f"  cam_cy: 239.5\n"
        f"  cam_d0: 0.0\n"
        f"  cam_d1: 0.0\n"
        f"  cam_d2: 0.0\n"
        f"  cam_d3: 0.0\n"
        f"  rx: 0.0\n"
        f"  ry: 0.0\n"
        f"  rz: 0.0\n"
        f"  tx: 0.0\n"
        f"  ty: 0.0\n"
        f"  tz: 0.0\n"
        f"images_subfolder_l: image_l/\n"
        f"images_subfolder_r: {img_r_subdir}/\n"
    )


def prepare_image_l(seq_dir: Path):
    """Create image_l/ with 000000.png … symlinks pointing to frame-*.color.png."""
    image_l = seq_dir / "image_l"
    existing = list(image_l.glob("*.png")) if image_l.exists() else []
    if existing:
        print(f"  image_l/ already populated ({len(existing)} images) — skipping.")
        return
    image_l.mkdir(exist_ok=True)
    frames = sorted(seq_dir.glob("frame-??????.color.png"))
    if not frames:
        raise FileNotFoundError(f"No frame-*.color.png found in {seq_dir}")
    for i, src in enumerate(frames):
        dst = image_l / f"{i:06d}.png"
        if not dst.exists():
            dst.symlink_to(src.resolve())
    print(f"  image_l/ created: {len(frames)} symlinks.")


def prepare_image_r(seq_dir: Path, mode: str, img_r_subdir: str):
    """Synthesise the right stereo image sequence if it does not already exist."""
    image_r = seq_dir / img_r_subdir
    existing = list(image_r.glob("*.png")) if image_r.exists() else []
    if existing:
        print(f"  {img_r_subdir}/ already populated ({len(existing)} images) — skipping.")
        return
    image_r.mkdir(exist_ok=True)

    if mode == "rgbd":
        if not STEREO_RGBD.exists():
            raise FileNotFoundError(f"Missing binary: {STEREO_RGBD}")
        cmd = [str(STEREO_RGBD), str(seq_dir), str(image_r),
               str(BASELINE_M), str(FX)]
        desc = f"create_stereo_from_rgbd (baseline={BASELINE_M}m)"
    else:
        if not STEREO_RGB.exists():
            raise FileNotFoundError(f"Missing binary: {STEREO_RGB}")
        cmd = [str(STEREO_RGB), str(seq_dir), str(image_r), str(DISPARITY_PX)]
        desc = f"create_stereo_from_rgb (disparity={DISPARITY_PX}px)"

    print(f"  Running {desc} …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("  STDERR:", result.stderr[:500])
        raise RuntimeError(f"Stereo synthesis exited with code {result.returncode}")
    n = len(list(image_r.glob("*.png")))
    print(f"  {img_r_subdir}/ created: {n} images.")


def prepare_dataset_params(seq_dir: Path, mode: str, img_r_subdir: str):
    """Write dataset_params.yaml into seq_dir tuned for the requested mode."""
    params_file = seq_dir / "dataset_params.yaml"
    content = _dataset_params(mode, img_r_subdir)
    action = "Updating" if params_file.exists() else "Writing"
    print(f"  {action} dataset_params.yaml (cam_bl={'0.1' if mode=='rgbd' else f'{BASELINE_RGB:.6f}'} m) …")
    params_file.write_text(content)


# ─────────────────────────────────────────────────────────────────────────────
# PL-SLAM runner
# ─────────────────────────────────────────────────────────────────────────────

def run_plslam(seq_dir: Path, out_dir: Path, n_frames: int) -> Path:
    if not BINARY.exists():
        raise FileNotFoundError(f"PL-SLAM binary not found: {BINARY}")
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_file = out_dir / "trajectory.txt"
    log_file  = out_dir / "run_log.txt"

    cmd = [
        str(BINARY), str(seq_dir),
        "-c", str(CONFIG),
        "-p", str(traj_file),
        "-n", str(n_frames),
        "-o", "0",
        "-s", "1",
    ]
    print(f"\n{'─'*60}")
    print("$ " + " ".join(cmd))
    print(f"{'─'*60}\n")

    with open(log_file, "w") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"PL-SLAM exited with code {proc.returncode}")

    print(f"\nLog saved → {log_file}")
    return traj_file


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_plslam_trajectory(traj_file: Path):
    """Parse trajectory.txt → list of (frame_idx, translation_xyz, quat_xyzw)."""
    poses = []
    with open(traj_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("kf"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            frame_idx = int(parts[0])
            t = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            q = np.array([float(parts[4]), float(parts[5]),
                          float(parts[6]), float(parts[7])])
            poses.append((frame_idx, t, q))
    return poses


def write_tum(poses, output_file: Path, fps: float = 30.0):
    """Write poses to TUM format: timestamp tx ty tz qx qy qz qw"""
    with open(output_file, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for frame_idx, t, q in poses:
            ts = frame_idx / fps
            f.write(
                f"{ts:.6f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
            )
    print(f"  Wrote {len(poses)} poses → {output_file.name}")


def load_gt_tum(seq_dir: Path):
    """Load 7-Scenes ground truth poses → list of (frame_idx, t, q)."""
    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        raise ImportError("scipy is required for ground truth loading: pip install scipy")

    pose_files = sorted(seq_dir.glob("frame-??????.pose.txt"))
    if not pose_files:
        raise FileNotFoundError(f"No frame-*.pose.txt in {seq_dir}")

    poses = []
    for pf in pose_files:
        frame_idx = int(pf.stem.split("-")[1].split(".")[0])
        M = np.loadtxt(pf)
        if M.shape != (4, 4):
            continue
        t = M[:3, 3]
        q = Rotation.from_matrix(M[:3, :3]).as_quat()  # (qx,qy,qz,qw)
        poses.append((frame_idx, t, q))
    return poses


# ─────────────────────────────────────────────────────────────────────────────
# evo evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_evo(gt_tum: Path, est_tum: Path, out_dir: Path,
            suffix: str, correct_scale: bool):
    plot_file = out_dir / f"ape_plot{suffix}.pdf"
    zip_file  = out_dir / f"ape_results{suffix}.zip"
    cmd = [
        "evo_ape", "tum",
        str(gt_tum), str(est_tum),
        "--align",
        f"--save_plot={plot_file}",
        f"--save_results={zip_file}",
    ]
    if correct_scale:
        cmd.append("--correct_scale")

    tag = suffix.strip("_").upper()
    print(f"  Running evo_ape ({tag}) …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    for line in result.stdout.split("\n"):
        if any(k in line.lower() for k in ("rmse", "mean", "median", "max", "min", "sse")):
            print(f"    [{tag}] {line.strip()}")
    if result.returncode != 0:
        print(f"  WARNING: evo_ape returned {result.returncode}")
        if result.stderr:
            print("  STDERR:", result.stderr[:300])


# ─────────────────────────────────────────────────────────────────────────────
# Open3D visualization
# ─────────────────────────────────────────────────────────────────────────────

def visualize(out_dir: Path, mode: str, seq_name: str):
    try:
        import open3d as o3d
    except ImportError:
        print("open3d not installed — skipping visualization (pip install open3d)")
        return

    geometries = []

    # ── 3D line cloud (cyan) ──────────────────────────────────────────────
    lines_ply = out_dir / "trajectory_lines.ply"
    if lines_ply.exists():
        line_set = o3d.io.read_line_set(str(lines_ply))
        n = np.asarray(line_set.lines).shape[0]
        line_set.colors = o3d.utility.Vector3dVector(
            np.tile([0.0, 0.85, 0.85], (n, 1))
        )
        geometries.append(line_set)
        print(f"  Lines : {n:,} segments  ({lines_ply.name})")
    else:
        print(f"  WARNING: {lines_ply.name} not found — no line cloud")

    # ── Map point cloud (yellow) ──────────────────────────────────────────
    points_ply = out_dir / "trajectory_points.ply"
    if points_ply.exists():
        pts = o3d.io.read_point_cloud(str(points_ply))
        pts.paint_uniform_color([0.9, 0.85, 0.1])
        geometries.append(pts)
        print(f"  Points: {len(pts.points):,} map points  ({points_ply.name})")

    # ── Trajectory path (red) ─────────────────────────────────────────────
    traj_file = out_dir / "trajectory.txt"
    if traj_file.exists():
        poses = load_plslam_trajectory(traj_file)
        if len(poses) >= 2:
            positions = np.array([t for _, t, _ in poses])
            n = len(positions)
            traj_ls = o3d.geometry.LineSet()
            traj_ls.points = o3d.utility.Vector3dVector(positions)
            traj_ls.lines  = o3d.utility.Vector2iVector(
                [[i, i + 1] for i in range(n - 1)]
            )
            traj_ls.colors = o3d.utility.Vector3dVector(
                np.tile([1.0, 0.15, 0.15], (n - 1, 1))
            )
            geometries.append(traj_ls)
            print(f"  Traj  : {n:,} poses  ({traj_file.name})")

    # ── Coordinate frame at origin ────────────────────────────────────────
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    )

    if len(geometries) == 1:   # only the coordinate frame
        print("  Nothing to display.")
        return

    title = (
        f"PL-SLAM | chess/{seq_name} | {mode.upper()} | "
        "cyan=lines  yellow=points  red=trajectory"
    )
    print(f"\nOpening Open3D viewer …")
    print("  Drag → rotate   Scroll → zoom   Q/Esc → quit\n")
    o3d.visualization.draw_geometries(
        geometries, window_name=title, width=1280, height=720
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run PL-SLAM on 7-Scenes chess dataset and visualize results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python run_plslam_chess.py --mode rgbd --seq seq-01
  python run_plslam_chess.py --mode rgb  --seq seq-03
  python run_plslam_chess.py --mode rgbd --seq seq-01 --frames 300 --no-eval
  python run_plslam_chess.py --mode rgb  --seq seq-01 --no-viz
        """,
    )
    parser.add_argument(
        "--mode", choices=["rgb", "rgbd"], required=True,
        help=(
            "rgb  = synthetic stereo from RGB only (monocular scale, arbitrary baseline)\n"
            "rgbd = metric stereo from depth maps  (0.1 m baseline)"
        ),
    )
    parser.add_argument(
        "--seq", default="seq-01",
        help="Sequence sub-directory inside --chess-root (default: seq-01)",
    )
    parser.add_argument(
        "--frames", type=int, default=0,
        help="Number of frames to process (0 = all, default: 0)",
    )
    parser.add_argument(
        "--no-viz", action="store_true",
        help="Skip Open3D visualisation after the run",
    )
    parser.add_argument(
        "--no-eval", action="store_true",
        help="Skip evo_ape trajectory evaluation",
    )
    parser.add_argument(
        "--chess-root", type=Path,
        default=Path("/home/rueyday/Downloads/chess"),
        help="Path to the chess dataset root directory",
    )
    args = parser.parse_args()

    mode     = args.mode
    seq_dir  = args.chess_root / args.seq

    # For RGB mode, use a separate right-image directory so it does not
    # overwrite the RGBD-synthesised image_r/ if both modes are run on the
    # same sequence.
    img_r_subdir = "image_r" if mode == "rgbd" else "image_r_rgb"

    out_dir  = REPO / ("pl_slam_results" if mode == "rgbd"
                       else "pl_slam_results_rgbonly")

    # ── Sanity checks ─────────────────────────────────────────────────────
    if not seq_dir.exists():
        sys.exit(f"ERROR: sequence not found: {seq_dir}")
    frames = sorted(seq_dir.glob("frame-??????.color.png"))
    if not frames:
        sys.exit(f"ERROR: no frame-*.color.png files in {seq_dir}")

    print(f"\n{'═'*60}")
    print("PL-SLAM  |  7-Scenes chess")
    print(f"  mode    : {mode.upper()}")
    print(f"  sequence: {seq_dir}")
    print(f"  frames  : {len(frames)} available"
          + (f", processing first {args.frames}" if args.frames else ", all"))
    print(f"  output  : {out_dir}")
    print(f"{'═'*60}\n")

    # ── [1] Prepare dataset ───────────────────────────────────────────────
    print("[1/4] Preparing dataset …")
    prepare_image_l(seq_dir)
    prepare_image_r(seq_dir, mode, img_r_subdir)
    prepare_dataset_params(seq_dir, mode, img_r_subdir)

    # ── [2] Run PL-SLAM ───────────────────────────────────────────────────
    print("\n[2/4] Running PL-SLAM …")
    traj_file = run_plslam(seq_dir, out_dir, n_frames=args.frames)

    # ── [3] TUM conversion + evo evaluation ──────────────────────────────
    print("\n[3/4] Converting trajectory & evaluating …")
    poses = load_plslam_trajectory(traj_file)
    if not poses:
        print("  WARNING: no poses parsed from trajectory — skipping TUM export")
    else:
        est_tum = out_dir / "est_tum.txt"
        write_tum(poses, est_tum)

        gt_tum = out_dir / "gt_tum.txt"
        try:
            gt_poses = load_gt_tum(seq_dir)
            write_tum(gt_poses, gt_tum)
        except Exception as exc:
            print(f"  WARNING: could not load ground truth ({exc})")
            gt_tum = None

        if not args.no_eval and gt_tum and gt_tum.exists():
            run_evo(gt_tum, est_tum, out_dir, "_se3", correct_scale=False)
            if mode == "rgb":
                # RGB-only has arbitrary scale → also run Sim3 alignment
                run_evo(gt_tum, est_tum, out_dir, "_sim3", correct_scale=True)
        elif args.no_eval:
            print("  Skipped (--no-eval).")

    # ── [4] Visualise ─────────────────────────────────────────────────────
    print("\n[4/4] Visualising …")
    if args.no_viz:
        print("  Skipped (--no-viz).")
    else:
        visualize(out_dir, mode, args.seq)

    print(f"\nAll done.  Results → {out_dir}\n")


if __name__ == "__main__":
    main()
