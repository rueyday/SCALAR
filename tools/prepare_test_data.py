#!/usr/bin/env python3
"""
prepare_test_data.py
====================
Build the standardised test-dataset directory tree under test_data/:

  test_data/
    7scenes/
      chess/       seq01/ … seq06/   (1000 frames each)
      fire/        seq01/ … seq04/
      heads/       seq01/ seq02/
      office/      seq01/ … seq10/
      pumpkin/     seq01/ seq02/ seq03/ seq06/ seq07/ seq08/
      redkitchen/  seq01/ … seq08/ seq11/ … seq14/
      stairs/      seq01/ … seq06/   (500 frames each)

    replica/
      office0/  full/  seg01/ … seg03/
      office1/  …
      …
      room2/    full/  seg01/ … seg04/

7-Scenes sequence directories contain:
  color/       per-frame .color.png symlinks  (→ source)
  depth/       per-frame .depth.png symlinks  (GT Kinect depth)
  rgb.txt      timestamps → color/<frame>
  depth.txt    timestamps → depth/<frame>     (GT depth)
  gt_tum.txt   ground-truth poses (TUM format)

Replica full/ directories contain:
  rgb/         per-frame .jpg symlinks
  depth/       per-frame depth*.png symlinks  (GT synthetic depth)
  rgb.txt      timestamps → rgb/<frame>
  depth.txt    timestamps → depth/<frame>     (GT depth)
  gt_tum.txt

Replica seg??/ directories contain:
  rgb/         per-frame .jpg symlinks
  rgb.txt      timestamps → rgb/<frame>
  gt_tum.txt
  (no depth — mono SLAM only; build_test_data.sh adds a dummy depth.txt)
"""

import os
import sys
import numpy as np
from pathlib import Path

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DATA = os.path.join(ROOT, 'test_data')

# ── 7-Scenes ──────────────────────────────────────────────────────────────────

SSD_7SCENES = '/mnt/crucial/rueyday/data/7scenes'
FPS_7SCENES = 30.0

SCENES_7 = {
    'chess':      [1, 2, 3, 4, 5, 6],
    'fire':       [1, 2, 3, 4],
    'heads':      [1, 2],
    'office':     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'pumpkin':    [1, 2, 3, 6, 7, 8],
    'redkitchen': [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14],
    'stairs':     [1, 2, 3, 4, 5, 6],
}


def _symlink(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def _pose_to_tum(pose_path, timestamp):
    from scipy.spatial.transform import Rotation
    with open(pose_path) as f:
        rows = [list(map(float, line.split())) for line in f if line.strip()]
    T = np.array(rows)
    t = T[:3, 3]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return (f'{timestamp:.6f} '
            f'{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} '
            f'{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n')


def setup_7scenes_scene(scene_name, seq_nums):
    dst_scene = os.path.join(TEST_DATA, '7scenes', scene_name)
    for seq_n in seq_nums:
        src_seq = os.path.join(SSD_7SCENES, scene_name, f'seq-{seq_n:02d}')
        seq_dir = os.path.join(dst_scene, f'seq{seq_n:02d}')
        if not os.path.isdir(src_seq):
            print(f'  [skip] {src_seq} not found')
            continue
        os.makedirs(seq_dir, exist_ok=True)

        frames = sorted(f for f in os.listdir(src_seq) if f.endswith('.color.png'))
        n = len(frames)

        # color/ symlinks
        color_dir = os.path.join(seq_dir, 'color')
        os.makedirs(color_dir, exist_ok=True)
        for fname in frames:
            _symlink(os.path.join(src_seq, fname), os.path.join(color_dir, fname))

        # depth/ symlinks (GT Kinect depth, same frame numbering as color)
        depth_dir = os.path.join(seq_dir, 'depth')
        os.makedirs(depth_dir, exist_ok=True)
        for fname in frames:
            d_fname = fname.replace('.color.png', '.depth.png')
            d_src = os.path.join(src_seq, d_fname)
            if os.path.isfile(d_src):
                _symlink(d_src, os.path.join(depth_dir, d_fname))

        # rgb.txt
        with open(os.path.join(seq_dir, 'rgb.txt'), 'w') as f:
            f.write('# color images\n# timestamp filename\n#\n')
            for i, fname in enumerate(frames):
                f.write(f'{i / FPS_7SCENES:.6f} color/{fname}\n')

        # depth.txt (GT depth, same timestamps)
        with open(os.path.join(seq_dir, 'depth.txt'), 'w') as f:
            f.write('# depth images\n# timestamp filename\n#\n')
            for i, fname in enumerate(frames):
                d_fname = fname.replace('.color.png', '.depth.png')
                f.write(f'{i / FPS_7SCENES:.6f} depth/{d_fname}\n')

        # gt_tum.txt
        with open(os.path.join(seq_dir, 'gt_tum.txt'), 'w') as f:
            f.write('# timestamp tx ty tz qx qy qz qw\n')
            for i, fname in enumerate(frames):
                pose = os.path.join(src_seq, fname.replace('.color.png', '.pose.txt'))
                if os.path.isfile(pose):
                    f.write(_pose_to_tum(pose, i / FPS_7SCENES))

        print(f'  {scene_name}/seq{seq_n:02d}: {n} frames')


# ── Replica ───────────────────────────────────────────────────────────────────

SSD_REPLICA   = '/mnt/crucial/rueyday/data/Replica'
FPS_REPLICA   = 30.0
SEG_SIZE      = 666   # frames per mono segment
SEG_GAP       = 1     # frames dropped between segments (666+1+666+1+666 = 2000)
N_SEGS        = 3

REPLICA_SCENES = ['office0', 'office1', 'office2', 'office3', 'office4',
                  'room0',   'room1',   'room2']


def _traj_line_to_tum(line, timestamp):
    from scipy.spatial.transform import Rotation
    vals = list(map(float, line.split()))
    T = np.array(vals).reshape(4, 4)
    t = T[:3, 3]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return (f'{timestamp:.6f} '
            f'{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} '
            f'{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n')


def _write_replica_rgb(dst_dir, frames, traj_lines, results_dir, global_start):
    """Write rgb/, rgb.txt, gt_tum.txt — no depth (for mono segs)."""
    os.makedirs(dst_dir, exist_ok=True)
    rgb_dir = os.path.join(dst_dir, 'rgb')
    os.makedirs(rgb_dir, exist_ok=True)
    for fname in frames:
        _symlink(os.path.join(results_dir, fname), os.path.join(rgb_dir, fname))

    with open(os.path.join(dst_dir, 'rgb.txt'), 'w') as f:
        f.write('# color images\n# timestamp filename\n#\n')
        for j, fname in enumerate(frames):
            f.write(f'{(global_start + j) / FPS_REPLICA:.6f} rgb/{fname}\n')

    with open(os.path.join(dst_dir, 'gt_tum.txt'), 'w') as f:
        f.write('# timestamp tx ty tz qx qy qz qw\n')
        for j, line in enumerate(traj_lines):
            f.write(_traj_line_to_tum(line, (global_start + j) / FPS_REPLICA))


def _write_replica_full(dst_dir, frames, traj_lines, results_dir):
    """Write rgb/, depth/ (GT), rgb.txt, depth.txt, gt_tum.txt for full sequence."""
    _write_replica_rgb(dst_dir, frames, traj_lines, results_dir, 0)

    # depth/ GT symlinks: frame000000.jpg → depth000000.png
    depth_dir = os.path.join(dst_dir, 'depth')
    os.makedirs(depth_dir, exist_ok=True)
    for fname in frames:
        d_fname = fname.replace('frame', 'depth').replace('.jpg', '.png')
        d_src = os.path.join(results_dir, d_fname)
        if os.path.isfile(d_src):
            _symlink(d_src, os.path.join(depth_dir, d_fname))

    # depth.txt
    with open(os.path.join(dst_dir, 'depth.txt'), 'w') as f:
        f.write('# depth images\n# timestamp filename\n#\n')
        for j, fname in enumerate(frames):
            d_fname = fname.replace('frame', 'depth').replace('.jpg', '.png')
            f.write(f'{j / FPS_REPLICA:.6f} depth/{d_fname}\n')


def partition_replica_scene(scene_name):
    src = os.path.join(SSD_REPLICA, scene_name)
    if not os.path.isdir(src):
        print(f'  [skip] {src} not found')
        return

    results_dir = os.path.join(src, 'results')
    frames     = sorted(f for f in os.listdir(results_dir) if f.endswith('.jpg'))
    traj_lines = [l for l in open(os.path.join(src, 'traj.txt')) if l.strip()]
    n = len(frames)
    dst_scene = os.path.join(TEST_DATA, 'replica', scene_name)

    # full/ — all frames, GT depth, for RGB-D SLAM
    full_dir = os.path.join(dst_scene, 'full')
    _write_replica_full(full_dir, frames, traj_lines, results_dir)
    print(f'  {scene_name}/full: {n} frames + GT depth')

    # seg01–seg03 — 666-frame slices with 1-frame gap between each, RGB only, for mono SLAM
    # Layout: [0:666] drop [667:1333] drop [1334:2000]  (666+1+666+1+666 = 2000)
    for i in range(N_SEGS):
        start = i * (SEG_SIZE + SEG_GAP)
        end   = start + SEG_SIZE
        seg_dir = os.path.join(dst_scene, f'seg{i+1:02d}')
        _write_replica_rgb(
            seg_dir,
            frames[start:end],
            traj_lines[start:end],
            results_dir,
            start,
        )
    print(f'  {scene_name}/seg01–seg{N_SEGS:02d}: {SEG_SIZE} frames each (mono)')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print('── 7-Scenes ──')
    for scene, seqs in SCENES_7.items():
        setup_7scenes_scene(scene, seqs)

    print('\n── Replica ──')
    for scene in REPLICA_SCENES:
        partition_replica_scene(scene)

    print('\nDone.')
    n7 = sum(len(v) for v in SCENES_7.values())
    nr = len(REPLICA_SCENES) * (1 + N_SEGS)
    print(f'7-Scenes: {n7} sequences across {len(SCENES_7)} scenes')
    print(f'Replica : {nr} directories across {len(REPLICA_SCENES)} scenes')


if __name__ == '__main__':
    main()
