#!/usr/bin/env python3
"""
Convert incremental odometry (frame-to-frame) to absolute trajectory

The output from RGBD_odom is relative transformations. This script
accumulates them into an absolute trajectory for comparison with ground truth.

Usage:
    python accumulate_odometry.py office0_delta.txt office0_absolute.txt --fps 30
"""

import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
import argparse


def load_relative_poses(filename):
    """Load relative poses from TUM format (no timestamps)."""
    poses = []
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 7:
                tx, ty, tz = map(float, parts[0:3])
                qx, qy, qz, qw = map(float, parts[3:7])
                poses.append([tx, ty, tz, qx, qy, qz, qw])
    return np.array(poses)


def accumulate_trajectory(relative_poses, start_pose=None):
    """
    Accumulate relative poses into absolute trajectory.
    
    Args:
        relative_poses: Nx7 array [tx, ty, tz, qx, qy, qz, qw] (frame i to i+1)
        start_pose: Initial pose (4x4 matrix), default is identity
        
    Returns:
        absolute_poses: (N+1)x7 array of absolute poses
    """
    if start_pose is None:
        start_pose = np.eye(4)
    
    n_frames = len(relative_poses) + 1
    absolute_poses = []
    
    # Current pose
    T_current = start_pose.copy()
    
    # Add initial pose
    t = T_current[:3, 3]
    R = T_current[:3, :3]
    q = R_scipy.from_matrix(R).as_quat()
    absolute_poses.append([t[0], t[1], t[2], q[0], q[1], q[2], q[3]])
    
    # Accumulate each relative transformation
    for i, rel_pose in enumerate(relative_poses):
        # Extract relative transformation
        t_rel = rel_pose[0:3]
        q_rel = rel_pose[3:7]
        R_rel = R_scipy.from_quat(q_rel).as_matrix()
        
        T_rel = np.eye(4)
        T_rel[:3, :3] = R_rel
        T_rel[:3, 3] = t_rel
        
        # Accumulate: T_new = T_current * T_rel
        T_current = T_current @ T_rel
        
        # Extract and save
        t = T_current[:3, 3]
        R = T_current[:3, :3]
        q = R_scipy.from_matrix(R).as_quat()
        absolute_poses.append([t[0], t[1], t[2], q[0], q[1], q[2], q[3]])
    
    return np.array(absolute_poses)


def save_tum_trajectory(filename, poses, fps=30.0, start_time=0.0):
    """
    Save trajectory in TUM format with timestamps.
    
    Args:
        filename: Output file
        poses: Nx7 array [tx, ty, tz, qx, qy, qz, qw]
        fps: Frame rate for timestamps
        start_time: Starting timestamp
    """
    dt = 1.0 / fps
    
    with open(filename, 'w') as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i, pose in enumerate(poses):
            timestamp = start_time + i * dt
            f.write(f"{timestamp:.6f} {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} "
                   f"{pose[3]:.6f} {pose[4]:.6f} {pose[5]:.6f} {pose[6]:.6f}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Accumulate frame-to-frame odometry into absolute trajectory'
    )
    parser.add_argument('input_file', help='Input file with relative poses')
    parser.add_argument('output_file', help='Output file with absolute trajectory')
    parser.add_argument('--fps', type=float, default=30.0, help='Frame rate for timestamps')
    parser.add_argument('--start_time', type=float, default=0.0, help='Starting timestamp')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ACCUMULATE ODOMETRY TO ABSOLUTE TRAJECTORY")
    print("=" * 60)
    
    # Load relative poses
    print(f"\nLoading relative poses from: {args.input_file}")
    try:
        relative_poses = load_relative_poses(args.input_file)
        print(f"✓ Loaded {len(relative_poses)} relative transformations")
    except Exception as e:
        print(f"✗ Error: {e}")
        return 1
    
    if args.verbose:
        print(f"\nFirst few relative poses:")
        for i in range(min(5, len(relative_poses))):
            t = relative_poses[i, :3]
            print(f"  Frame {i}→{i+1}: t=[{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}]")
    
    # Accumulate
    print(f"\nAccumulating poses...")
    absolute_poses = accumulate_trajectory(relative_poses)
    print(f"✓ Generated {len(absolute_poses)} absolute poses")
    
    # Compute statistics
    positions = absolute_poses[:, :3]
    total_distance = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    bbox_min = np.min(positions, axis=0)
    bbox_max = np.max(positions, axis=0)
    bbox_size = bbox_max - bbox_min
    
    print(f"\nTrajectory statistics:")
    print(f"  Total distance:  {total_distance:.3f} m")
    print(f"  Bounding box:    [{bbox_size[0]:.3f} x {bbox_size[1]:.3f} x {bbox_size[2]:.3f}] m")
    print(f"  Start position:  [{positions[0,0]:.3f}, {positions[0,1]:.3f}, {positions[0,2]:.3f}]")
    print(f"  End position:    [{positions[-1,0]:.3f}, {positions[-1,1]:.3f}, {positions[-1,2]:.3f}]")
    
    # Save
    print(f"\nSaving absolute trajectory to: {args.output_file}")
    save_tum_trajectory(args.output_file, absolute_poses, args.fps, args.start_time)
    print(f"✓ Done!")
    
    # Usage suggestions
    print(f"\n" + "=" * 60)
    print("USAGE WITH EVO")
    print("=" * 60)
    print(f"\nYou can now compare with ground truth:")
    print(f"  evo_ape tum groundtruth.txt {args.output_file} --plot")
    print(f"\nOr with alignment:")
    print(f"  evo_ape tum groundtruth.txt {args.output_file} -a --plot")
    print(f"\nOr rotation-only:")
    print(f"  evo_ape tum groundtruth.txt {args.output_file} -r angle_deg --plot")


if __name__ == "__main__":
    main()