#!/usr/bin/env python3
"""
prepare_7scenes.py
──────────────────
Convert a 7-Scenes sequence (chess or any other) into the TUM RGB-D
association format expected by ORB-SLAM3's RGB-D example:

    <timestamp> <rgb_path> <timestamp> <depth_path>

Usage
-----
    python3 prepare_7scenes.py \
        --seq_dir  /dataset/chess/seq-01 \
        --out_dir  /dataset/chess/seq-01  \
        --out_file associations.txt

7-Scenes directory layout (after extraction)
---------------------------------------------
    seq-01/
        frame-000000.color.png   (640×480 RGB)
        frame-000000.depth.png   (640×480 uint16, mm)
        frame-000001.color.png
        frame-000001.depth.png
        ...
        (optionally) frame-XXXXXX.pose.txt

ORB-SLAM3 RGB-D executable
---------------------------
    ./Examples/RGB-D/rgbd_tum \
        Vocabulary/ORBvoc.txt \
        <settings.yaml> \
        <path_to_sequence> \
        <associations.txt>

The <path_to_sequence> must contain the rgb/ and depth/ sub-folders
(or the paths listed in associations.txt can be relative to it).
This script creates those sub-folders (symlinks or copies) automatically.
"""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Convert 7-Scenes → ORB-SLAM3 association file")
    p.add_argument("--seq_dir",  required=True,
                   help="Path to the 7-Scenes sequence folder (e.g. chess/seq-01)")
    p.add_argument("--out_dir",  default=None,
                   help="Where to write the reorganised dataset tree (default: seq_dir/orbslam3)")
    p.add_argument("--out_file", default="associations.txt",
                   help="Name of the output association file (default: associations.txt)")
    p.add_argument("--copy",     action="store_true",
                   help="Copy images instead of symlinking (slower but self-contained)")
    return p.parse_args()


def main():
    args = parse_args()
    seq_dir = Path(args.seq_dir).resolve()
    out_dir  = Path(args.out_dir).resolve() if args.out_dir else seq_dir / "orbslam3"

    if not seq_dir.exists():
        sys.exit(f"[ERROR] seq_dir does not exist: {seq_dir}")

    # ── find all frame indices ───────────────────────────────────────────────
    color_files = sorted(seq_dir.glob("frame-*.color.png"))
    if not color_files:
        sys.exit(f"[ERROR] No 'frame-XXXXXX.color.png' files found in {seq_dir}")

    # regex to extract zero-padded frame index
    idx_re = re.compile(r"frame-(\d+)\.color\.png")
    indices = []
    for f in color_files:
        m = idx_re.match(f.name)
        if m:
            indices.append(m.group(1))

    print(f"[INFO] Found {len(indices)} frames in {seq_dir}")

    # ── create output sub-directories ───────────────────────────────────────
    rgb_dir   = out_dir / "rgb"
    depth_dir = out_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    assoc_lines = []

    for idx in indices:
        src_rgb   = seq_dir / f"frame-{idx}.color.png"
        src_depth = seq_dir / f"frame-{idx}.depth.png"

        if not src_rgb.exists():
            print(f"[WARN] Missing color frame: {src_rgb}; skipping")
            continue
        if not src_depth.exists():
            print(f"[WARN] Missing depth frame: {src_depth}; skipping")
            continue

        dst_rgb   = rgb_dir   / f"frame-{idx}.png"
        dst_depth = depth_dir / f"frame-{idx}.png"

        def link_or_copy(src, dst):
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if args.copy:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src)

        link_or_copy(src_rgb,   dst_rgb)
        link_or_copy(src_depth, dst_depth)

        # Use frame index as a fake timestamp (integer seconds)
        ts = int(idx)
        assoc_lines.append(
            f"{ts} rgb/frame-{idx}.png {ts} depth/frame-{idx}.png"
        )

    assoc_path = out_dir / args.out_file
    assoc_path.write_text("\n".join(assoc_lines) + "\n")

    print(f"[INFO] Association file  : {assoc_path}")
    print(f"[INFO] RGB images        : {rgb_dir}")
    print(f"[INFO] Depth images      : {depth_dir}")
    print()
    print("── Run ORB-SLAM3 ──────────────────────────────────────────────────────")
    print(f"./Examples/RGB-D/rgbd_tum \\")
    print(f"    Vocabulary/ORBvoc.txt \\")
    print(f"    /dataset/7scenes_chess.yaml \\")
    print(f"    {out_dir} \\")
    print(f"    {assoc_path}")
    print("───────────────────────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()