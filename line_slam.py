import os, pathlib

# ── Dataset: Replica room0 ────────────────────────────────────────────────────
# prepare the dataset in TUM format
seq_dir = pathlib.Path('/home/rueyday/data/Replica/room0/results')
out_dir = pathlib.Path('/tmp/replica_room0_plp')
rgb_dir = out_dir / 'rgb'
rgb_dir.mkdir(parents=True, exist_ok=True)

frames = sorted(seq_dir.glob('frame*.jpg'))
for i, f in enumerate(frames):
    link = rgb_dir / f'{i:06d}.jpg'
    if not link.exists():
        link.symlink_to(f.resolve())

with open(out_dir / 'rgb.txt', 'w') as fp:
    fp.write('# color images\n# timestamp filename\n#\n')
    for i in range(len(frames)):
        fp.write(f'{i / 30.0:.6f} rgb/{i:06d}.jpg\n')

depth_dir = out_dir / 'depth'
depth_dir.mkdir(exist_ok=True)
depth_frames = sorted(seq_dir.glob('depth*.png'))
with open(out_dir / 'depth.txt', 'w') as fp:
    fp.write('# depth images\n# timestamp filename\n#\n')
    for i, f in enumerate(depth_frames):
        link = depth_dir / f'{i:06d}.png'
        if not link.exists():
            link.symlink_to(f.resolve())
        fp.write(f'{i / 30.0:.6f} depth/{i:06d}.png\n')
# Camera config: replica_room0.yaml

import numpy as np, msgpack, shutil
from pathlib import Path
from scipy.spatial.transform import Rotation

OUT_DIR  = Path(os.environ.get("OUT_DIR", "pl_slam_results_replica"))
SEQ_DIR  = Path(os.environ.get("SEQ_DIR", "/home/rueyday/data/Replica/room0/results"))
TRAJ_DIR = Path(os.environ.get("TRAJ_DIR", "/home/rueyday/data/Replica/room0"))   # contains traj.txt
TRAJ_IN  = Path(os.environ.get("TRAJ_IN", "./Structure-PLP-SLAM/frame_trajectory.txt"))
MAP_DB   = Path(os.environ.get("MAP_DB", "./Structure-PLP-SLAM/replica_room0_map.db"))
FPS      = 30.0
OUT_DIR.mkdir(exist_ok=True)

# Structure-PLP-SLAM writes frame trajectory in TUM layout:
# timestamp tx ty tz qx qy qz qw
# For Replica runs here, these poses are already in world frame.
# Filter to unit-norm quaternions only: OpenVSLAM/PLP-SLAM writes intermediate
# tracking poses with |q|≈1/√2 (un-normalised), interleaved with fully-optimised
# poses that have |q|≈1.  The non-unit poses produce a zig-zag when plotted.

raw_poses = []
n_total = 0
n_dropped = 0
with open(TRAJ_IN) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        n_total += 1
        ts = float(parts[0])
        tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
        qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])

        qnorm = (qx**2 + qy**2 + qz**2 + qw**2) ** 0.5
        # Structure-PLP-SLAM mixes two tracking subsystems in frame_trajectory.txt.
        # The keyframe-BA poses (|q|≈0.71-0.79, non-unit) share the same world frame
        # as the 3D line/point landmarks (pos_w from the map DB).
        # The interleaved regular-tracking frames (|q|≈1.0) are in a different
        # coordinate frame with a Y-axis flip — they do NOT align with the landmarks.
        # Keeping only the non-unit-norm poses and normalising them gives the correct
        # camera path in the landmark coordinate frame.
        if abs(qnorm - 1.0) < 0.05:   # skip the non-keyframe-consistent poses
            n_dropped += 1
            continue
        qx, qy, qz, qw = qx/qnorm, qy/qnorm, qz/qnorm, qw/qnorm

        raw_poses.append((ts, tx, ty, tz, qx, qy, qz, qw))

raw_poses.sort(key=lambda x: x[0])

# ── Comparison print ──────────────────────────────────────────────────────────
print(f"\n{'─'*55}")
print(f"Trajectory conversion  ({TRAJ_IN.name})")
print(f"  Raw frames   : {n_total}")
print(f"  Dropped (|q|≠1): {n_dropped}")
print(f"  Kept         : {len(raw_poses)}")
if raw_poses:
    zs = [p[3] for p in raw_poses]
    print(f"  Z world range: {min(zs):.4f} → {max(zs):.4f} m")
    print(f"\n  First 5 world-frame poses (ts  tx  ty  tz):")
    for p in raw_poses[:5]:
        print(f"    {p[0]:.3f}  {p[1]:+.4f}  {p[2]:+.4f}  {p[3]:+.4f}")
print(f"{'─'*55}\n")

with open(OUT_DIR / "trajectory.txt", "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    for (fi, tx, ty, tz, qx, qy, qz, qw) in raw_poses:
        f.write(f"{fi:.6f} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")

with open(OUT_DIR / "est_tum.txt", "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    for (fi, tx, ty, tz, qx, qy, qz, qw) in raw_poses:
        # fi is the raw timestamp from frame_trajectory.txt, already in seconds
        # (frame_index / 30).  Do NOT divide by FPS again.
        f.write(f"{fi:.6f} {tx:.9f} {ty:.9f} {tz:.9f} "
                f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")

with open(OUT_DIR / "gt_tum.txt", "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    # Replica traj.txt: one 4×4 camera-to-world matrix per line (16 space-separated floats),
    # one entry per frame in sequence order (no timestamp column).
    with open(TRAJ_DIR / "traj.txt") as tf:
        for fi, line in enumerate(tf):
            vals = list(map(float, line.split()))
            if len(vals) < 16:
                continue
            T_wc = np.array(vals[:16]).reshape(4, 4)
            R_wc = T_wc[:3, :3]
            t_wc = T_wc[:3, 3]
            q_wc = Rotation.from_matrix(R_wc).as_quat()
            f.write(f"{fi/FPS:.6f} {t_wc[0]:.9f} {t_wc[1]:.9f} {t_wc[2]:.9f} "
                    f"{q_wc[0]:.9f} {q_wc[1]:.9f} {q_wc[2]:.9f} {q_wc[3]:.9f}\n")

with open(MAP_DB, "rb") as f:
    db = msgpack.unpack(f, raw=False)

pts = [lm["pos_w"] for lm in db["landmarks"].values()]
with open(OUT_DIR / "trajectory_points.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n")
    for p in pts: f.write(f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n")

lines_raw = [lm["pos_w"] for lm in db["landmarks_line"].values()]
verts, edges = [], []
for seg in lines_raw:
    i = len(verts); verts += [seg[:3], seg[3:6]]; edges.append((i, i+1))
with open(OUT_DIR / "trajectory_lines.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element edge {len(edges)}\nproperty int vertex1\nproperty int vertex2\nend_header\n")
    for v in verts: f.write(f"{v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
    for e in edges: f.write(f"{e[0]} {e[1]}\n")

with open(OUT_DIR / "est_tum.txt") as f:
    est_rows = [l.split() for l in f if not l.startswith("#") and l.strip()]
with open(OUT_DIR / "gt_tum.txt") as f:
    gt_rows  = [l.split() for l in f if not l.startswith("#") and l.strip()]

est_ts = [float(r[0]) for r in est_rows]
gt_ts  = [float(r[0]) for r in gt_rows]

print(f"EST  timestamps: {min(est_ts):.3f} → {max(est_ts):.3f}  ({len(est_ts)} poses)")
print(f"GT   timestamps: {min(gt_ts):.3f}  → {max(gt_ts):.3f}   ({len(gt_ts)} poses)")
overlap = sum(1 for t in est_ts if min(gt_ts) <= t <= max(gt_ts))
print(f"Overlapping:     {overlap}/{len(est_ts)} est poses within GT range")

# ── Side-by-side pose comparison ──────────────────────────────────────────────
import bisect
print(f"\n{'─'*70}")
print(f"{'Timestamp':>10}  {'EST tx':>8} {'EST ty':>8} {'EST tz':>8}  "
      f"{'GT tx':>8} {'GT ty':>8} {'GT tz':>8}")
print(f"{'─'*70}")
for r in est_rows[::max(1, len(est_rows)//10)][:10]:
    ts_e = float(r[0])
    # find nearest GT by timestamp
    j = bisect.bisect_left(gt_ts, ts_e)
    j = max(0, min(j, len(gt_ts)-1))
    g = gt_rows[j]
    print(f"  {ts_e:8.3f}  {float(r[1]):+8.4f} {float(r[2]):+8.4f} {float(r[3]):+8.4f}"
          f"  {float(g[1]):+8.4f} {float(g[2]):+8.4f} {float(g[3]):+8.4f}")
print(f"{'─'*70}")