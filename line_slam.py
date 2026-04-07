import os, pathlib

# prepare the dataset in TUM format
seq_dir = pathlib.Path('/home/rueyday/Downloads/chess/seq-01')
out_dir = pathlib.Path('/tmp/chess_plp')
rgb_dir = out_dir / 'rgb'
rgb_dir.mkdir(parents=True, exist_ok=True)

frames = sorted(seq_dir.glob('frame-*.color.png'))
for i, f in enumerate(frames):
    link = rgb_dir / f'{i:06d}.png'
    if not link.exists():
        link.symlink_to(f)

with open(out_dir / 'rgb.txt', 'w') as fp:
    fp.write('# color images\n# timestamp filename\n#\n')
    for i in range(len(frames)):
        fp.write(f'{i / 30.0:.6f} rgb/{i:06d}.png\n')

depth_dir = out_dir / 'depth'
depth_dir.mkdir(exist_ok=True)
depth_frames = sorted(seq_dir.glob('frame-*.depth.png'))
with open(out_dir / 'depth.txt', 'w') as fp:
    fp.write('# depth images\n# timestamp filename\n#\n')
    for i, f in enumerate(depth_frames):
        link = depth_dir / f'{i:06d}.png'
        if not link.exists():
            link.symlink_to(f)
        fp.write(f'{i / 30.0:.6f} depth/{i:06d}.png\n')
# The camera config for Kinect v1 is at `/tmp/chess_plp/kinect_v1_mono.yaml`:

import numpy as np, msgpack, shutil
from pathlib import Path
from scipy.spatial.transform import Rotation

OUT_DIR = Path("pl_slam_results_rgbonly")
SEQ_DIR = Path("/home/rueyday/Downloads/chess/seq-01")
# Use keyframe_trajectory.txt (64 optimised keyframe poses) instead of
# frame_trajectory.txt (967 frames, many glitch/tracking-loss frames).
# keyframe poses are the ones that actually constrain the map, so they
# match the line/point cloud coordinate frame.
TRAJ_IN = Path("./Structure-PLP-SLAM/keyframe_trajectory.txt")
MAP_DB  = Path("./Structure-PLP-SLAM/chess_plp_map.db")
FPS     = 30.0
OUT_DIR.mkdir(exist_ok=True)

# frame_trajectory.txt (TUM: timestamp tx ty tz qx qy qz qw)
# → trajectory.txt (frame-indexed: frame tx ty tz qx qy qz qw)
#
# Structure-PLP-SLAM mixes two pose types in frame_trajectory.txt:
#   Valid T_cw poses: |q| ≈ 0.707 (scipy normalises → correct rotation)
#   Glitch frames:    |q| ≈ 1.0   (unit quaternion, causes z-sign flip → zigzag)
# Filter out the glitch frames before inversion.

raw_poses = []
n_total = 0
n_skipped = 0
with open(TRAJ_IN) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 8: continue
        n_total += 1
        ts = float(parts[0])
        tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
        qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])

        # Drop frames whose stored quaternion is already a unit quaternion
        # (|q|≈1.0). These are localization glitches; valid T_cw poses have
        # |q|≈0.707 because the SLAM stores them un-normalised at a fixed scale.
        q_norm = (qx**2 + qy**2 + qz**2 + qw**2) ** 0.5
        if q_norm > 0.93:
            n_skipped += 1
            continue

        # Structure-PLP-SLAM stores T_cw (world→cam).
        # Invert to get camera position in world frame (T_wc).
        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_cw = np.array([tx, ty, tz])

        R_wc = R_cw.T
        t_wc = -R_cw.T @ t_cw
        q_wc = Rotation.from_matrix(R_wc).as_quat()

        raw_poses.append((ts, *t_wc, *q_wc))

raw_poses.sort(key=lambda x: x[0])

# ── Comparison print ──────────────────────────────────────────────────────────
print(f"\n{'─'*55}")
print(f"Trajectory conversion  ({TRAJ_IN.name})")
print(f"  Raw frames   : {n_total}")
print(f"  |q|>0.93 (glitch frames removed): {n_skipped}")
print(f"  Kept         : {len(raw_poses)}")
if raw_poses:
    zs = [p[3] for p in raw_poses]   # tz in world frame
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
    for pf in sorted(SEQ_DIR.glob("frame-??????.pose.txt")):
        fi = int(pf.stem.split("-")[1].split(".")[0])
        T_cw = np.loadtxt(pf)
        R_wc = T_cw[:3, :3].T
        t_wc = -T_cw[:3, :3].T @ T_cw[:3, 3]   # ← same inversion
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