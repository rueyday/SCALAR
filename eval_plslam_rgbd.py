#!/usr/bin/env python3
"""Evaluate PL-SLAM RGBD trajectory against 7-Scenes ground truth using evo."""

import os
import sys
import glob
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation

REPO = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(REPO, "pl_slam_results")
GT_TUM = os.path.join(RESULTS_DIR, "gt_tum.txt")
EST_TUM = os.path.join(RESULTS_DIR, "est_tum.txt")
TRAJECTORY = os.path.join(RESULTS_DIR, "trajectory_full.txt")
DATASET_DIR = "/home/rueyday/Downloads/chess/seq-01"


def load_gt_poses(dataset_dir):
    """Load 7-Scenes ground truth poses and convert to TUM format."""
    pose_files = sorted(glob.glob(os.path.join(dataset_dir, "frame-??????.pose.txt")))
    poses = []
    for pf in pose_files:
        # Extract frame index from filename
        basename = os.path.basename(pf)
        frame_idx = int(basename.split("-")[1].split(".")[0])

        # Read 4x4 camera-to-world matrix
        M = np.loadtxt(pf)
        if M.shape != (4, 4):
            print(f"WARNING: unexpected shape {M.shape} for {pf}")
            continue

        # Extract translation (last column, first 3 rows)
        t = M[:3, 3]
        tx, ty, tz = t[0], t[1], t[2]

        # Extract rotation and convert to quaternion (qx, qy, qz, qw)
        R = M[:3, :3]
        q = Rotation.from_matrix(R).as_quat()  # returns (qx, qy, qz, qw)
        qx, qy, qz, qw = q[0], q[1], q[2], q[3]

        # Timestamp = frame_index / 30.0 (30 fps)
        timestamp = frame_idx / 30.0

        poses.append((timestamp, tx, ty, tz, qx, qy, qz, qw))

    return poses


def load_est_poses(trajectory_file):
    """Load PL-SLAM trajectory and convert to TUM format."""
    poses = []
    with open(trajectory_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("kf"):
                continue
            parts = line.split()
            if len(parts) < 8:
                print(f"WARNING: short line: {line}")
                continue
            frame_idx = int(parts[0])
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            timestamp = frame_idx / 30.0
            poses.append((timestamp, tx, ty, tz, qx, qy, qz, qw))
    return poses


def write_tum(poses, output_file):
    """Write poses to TUM format file."""
    with open(output_file, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for p in poses:
            f.write(f"{p[0]:.6f} {p[1]:.9f} {p[2]:.9f} {p[3]:.9f} {p[4]:.9f} {p[5]:.9f} {p[6]:.9f} {p[7]:.9f}\n")
    print(f"Written {len(poses)} poses to {output_file}")


def run_evo(gt_file, est_file, results_dir, suffix="", correct_scale=False):
    """Run evo_ape and return the result."""
    plot_file = os.path.join(results_dir, f"ape_plot{suffix}.pdf")
    zip_file = os.path.join(results_dir, f"ape_results{suffix}.zip")

    cmd = [
        "evo_ape", "tum",
        gt_file, est_file,
        "--align",
        "--plot",
        f"--save_plot={plot_file}",
        f"--save_results={zip_file}",
    ]
    if correct_scale:
        cmd.append("--correct_scale")

    print(f"\nRunning: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:", result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    return result


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Step 1: Load and write ground truth
    print("Loading ground truth poses from 7-Scenes...")
    gt_poses = load_gt_poses(DATASET_DIR)
    print(f"Loaded {len(gt_poses)} ground truth poses")
    write_tum(gt_poses, GT_TUM)

    # Step 2: Load and write estimated trajectory
    print(f"\nLoading estimated trajectory from {TRAJECTORY}...")
    est_poses = load_est_poses(TRAJECTORY)
    print(f"Loaded {len(est_poses)} estimated poses")
    write_tum(est_poses, EST_TUM)

    # Step 3: Run evo_ape without scale correction (SE3 alignment)
    print("\n--- Running evo_ape with SE3 alignment (no scale correction) ---")
    r1 = run_evo(GT_TUM, EST_TUM, RESULTS_DIR, suffix="_se3", correct_scale=False)

    # Step 4: Run evo_ape with scale correction (Sim3 alignment)
    print("\n--- Running evo_ape with Sim3 alignment (with scale correction) ---")
    r2 = run_evo(GT_TUM, EST_TUM, RESULTS_DIR, suffix="_sim3", correct_scale=True)

    print("\n=== SUMMARY ===")
    print("SE3 result:", r1.returncode)
    print("Sim3 result:", r2.returncode)

    if r1.returncode == 0:
        # Extract RMSE from stdout
        for line in r1.stdout.split("\n"):
            if "rmse" in line.lower() or "mean" in line.lower() or "median" in line.lower():
                print(f"  SE3  | {line.strip()}")
    if r2.returncode == 0:
        for line in r2.stdout.split("\n"):
            if "rmse" in line.lower() or "mean" in line.lower() or "median" in line.lower():
                print(f"  Sim3 | {line.strip()}")


if __name__ == "__main__":
    main()
