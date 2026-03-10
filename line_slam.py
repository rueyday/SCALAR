#!/usr/bin/env python3
"""
ORB-SLAM3 Monocular runner for the 7-Scenes chess dataset.

Dataset structure expected:
  <data_path>/
    frame-000000.color.png
    frame-000001.color.png
    ...

Dependencies:
  pip install orbslam3          # Python bindings for ORB-SLAM3
  pip install opencv-python numpy

Usage:
  python run_orbslam3_chess.py

Before running, set the three paths at the top of this file:
  - data_path      : folder containing frame-XXXXXX.color.png files
  - vocab_path     : ORBvoc.txt (or ORBvoc.bin) from ORB-SLAM3/Vocabulary/
  - settings_path  : path to the camera YAML (chess_mono.yaml shipped alongside this script)
"""

import sys
import os
import glob
import time

import cv2
import numpy as np

# ── User configuration ────────────────────────────────────────────────────────
data_path     = "/home/rueyday/Downloads/chess/seq-01"
vocab_path    = "/home/rueyday/ORB_SLAM3/Vocabulary/ORBvoc.txt"   # ← update this
settings_path = "setting.yaml"                    # ← update this (use the YAML shipped alongside)
# ─────────────────────────────────────────────────────────────────────────────

def load_image_paths(folder: str) -> list[str]:
    """Return sorted list of colour frame paths from a 7-Scenes sequence folder."""
    pattern = os.path.join(folder, "frame-*.color.png")
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"[ERROR] No colour frames found in: {folder}\n"
                 f"        Expected files matching: {pattern}")
    return paths


def build_timestamps(n_frames: int, fps: float = 30.0) -> list[float]:
    """Generate synthetic timestamps at a fixed frame-rate."""
    return [i / fps for i in range(n_frames)]


def run():
    # ── Validate paths ────────────────────────────────────────────────────────
    for label, path in [("data_path", data_path),
                        ("vocab_path", vocab_path),
                        ("settings_path", settings_path)]:
        if not os.path.exists(path):
            sys.exit(f"[ERROR] {label} not found: {path}")

    # ── Import ORB-SLAM3 Python bindings ─────────────────────────────────────
    try:
        import orbslam3
    except ImportError:
        sys.exit("[ERROR] orbslam3 Python package not found.\n"
                 "        Install with: pip install orbslam3\n"
                 "        Or build from source: https://github.com/indiesaudi/orbslam3-python")

    # ── Load dataset ─────────────────────────────────────────────────────────
    image_paths = load_image_paths(data_path)
    timestamps  = build_timestamps(len(image_paths))
    n           = len(image_paths)
    print(f"[INFO] Found {n} frames in {data_path}")

    # ── Initialise ORB-SLAM3 (Monocular, no visualiser by default) ────────────
    slam = orbslam3.System(vocab_path, settings_path, orbslam3.Sensor.MONOCULAR)
    slam.set_use_viewer(True)   # set False to disable the Pangolin viewer
    slam.initialize()
    print("[INFO] ORB-SLAM3 initialised")

    # ── Main tracking loop ───────────────────────────────────────────────────
    poses = []          # list of 4×4 numpy arrays (camera-to-world)
    t_total_start = time.time()

    for idx, (img_path, ts) in enumerate(zip(image_paths, timestamps)):
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read frame {idx}: {img_path}")
            continue

        t_frame_start = time.time()
        pose = slam.process_image_mono(img, ts)   # returns 4×4 ndarray or None
        t_frame_end   = time.time()

        if pose is not None:
            poses.append(pose)

        # Progress every 50 frames
        if idx % 50 == 0:
            elapsed   = t_frame_end - t_frame_start
            fps_now   = 1.0 / elapsed if elapsed > 0 else 0
            n_tracked = len(poses)
            print(f"  Frame {idx:5d}/{n}  |  tracking fps: {fps_now:5.1f}  |  "
                  f"poses saved: {n_tracked}")

    total_time = time.time() - t_total_start
    print(f"\n[INFO] Finished {n} frames in {total_time:.1f}s  "
          f"(avg {n/total_time:.1f} fps)")

    # ── Save trajectory ──────────────────────────────────────────────────────
    out_dir = os.path.dirname(os.path.abspath(__file__))
    tum_path = os.path.join(out_dir, "trajectory_TUM.txt")
    slam.save_trajectory_tum(tum_path)
    print(f"[INFO] TUM trajectory saved → {tum_path}")

    kf_path = os.path.join(out_dir, "trajectory_keyframes.txt")
    slam.save_key_frame_trajectory_tum(kf_path)
    print(f"[INFO] Keyframe trajectory saved → {kf_path}")

    # ── Shutdown ─────────────────────────────────────────────────────────────
    slam.shutdown()
    print("[INFO] ORB-SLAM3 shut down cleanly")

    # ── Quick summary ────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  Sequence  : {data_path}")
    print(f"  Frames    : {n}")
    print(f"  Poses     : {len(poses)}  ({100*len(poses)/n:.1f}% tracked)")
    print(f"  Trajectory: {tum_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    run()