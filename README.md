# Scale-Aware Cross-Modal SLAM — 7-Scenes Chess

A research pipeline comparing multiple SLAM systems on the [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) chess dataset. The core research goal is **scale-aware cross-modal registration**: recovering metric scale from a monocular (RGB-only) line map by registering it against an RGBD line map.

---

## Repository layout

```
.
├── run_plslam_chess.py           ← PL-SLAM pipeline (RGBD mode only — see note below)
├── run_orbslam_chess.py          ← ORB-SLAM3 RGBD pipeline
├── visualize_results.py          ← Combined map + trajectory viewer
├── mono_pl_slam.py               ← Monocular line SLAM via GlueStick (no depth)
├── rgbd_odom_ransac.py           ← Cross-modal scale recovery (Plücker RANSAC)
│
├── 7scenes_chess.yaml            ← PL-SLAM camera config (Kinect v1)
├── 7scenes_chess_rgbd.yaml       ← ORB-SLAM3 RGBD camera config
├── prepare.py                    ← Convert 7-Scenes → ORB-SLAM3 TUM format
├── eval_plslam_rgbd.py           ← Standalone evo evaluator for PL-SLAM
│
├── Thirdparty/
│   ├── pl-slam/                  ← PL-SLAM stereo (patched for OpenCV 4 + GCC 13)
│   │   └── build/plslam_dataset_no_mrpt
│   └── stvo-pl/                  ← Stereo VO frontend (PL-SLAM dependency)
│
├── create_stereo_from_rgbd       ← Synthesise right image from depth (metric)
├── create_stereo_from_rgb        ← Synthesise right image from RGB only (deprecated — see note)
│
├── pl_slam_results/              ← PL-SLAM RGBD output
├── pl_slam_results_rgbonly/      ← Structure-PLP-SLAM monocular output (RGB-only baseline)
└── orbslam3_results/chess/       ← ORB-SLAM3 output (created at runtime)
```

**External dependency (not in this repo):**

```
~/Structure-PLP-SLAM/             ← Monocular point+line SLAM (RGB-only baseline system)
~/ORB_SLAM3/                      ← ORB-SLAM3 RGBD
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python ≥ 3.10 | |
| `open3d` | `pip install open3d` |
| `scipy` | `pip install scipy` |
| `opencv-python` | `pip install opencv-python` |
| `evo` | `pip install evo` |
| `msgpack` | `pip install msgpack` — needed for Structure-PLP-SLAM map extraction |
| `matplotlib` | `pip install matplotlib` (for error colourmap) |
| ORB-SLAM3 built at `~/ORB_SLAM3` | See [Building ORB-SLAM3](#building-orb-slam3) |
| Structure-PLP-SLAM built at `~/Structure-PLP-SLAM` | See [Building Structure-PLP-SLAM](#building-structure-plp-slam) |
| `xvfb-run` | `sudo apt install xvfb` — needed for headless GUI SLAM systems |

---

## Dataset

Download the **chess** sequence from the [7-Scenes page](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) and extract so the layout is:

```
/home/rueyday/Downloads/chess/
├── seq-01/
│   ├── frame-000000.color.png   (640×480 RGB, Kinect v1)
│   ├── frame-000000.depth.png   (640×480 uint16, millimetres)
│   ├── frame-000000.pose.txt    (4×4 camera-to-world ground truth)
│   └── ...
├── seq-03/
└── ...
```

A different root can be passed to any script via `--chess-root /your/path`.

---

## RGB-only baseline: why fake stereo fails

PL-SLAM is a **stereo-only** system. An earlier approach attempted to feed it RGB-only input by synthesising a right image via a fixed horizontal pixel shift (`create_stereo_from_rgb`). **This approach is broken and has been superseded.**

The fundamental problem is not just scale ambiguity. A constant pixel shift assumes the entire scene is a flat plane at a single fixed depth. In reality:

- A near object (chess board at ~0.5 m) should produce a large disparity.
- A far object (monitor at ~1.5 m) should produce a small disparity.
- The fake right image gives every pixel the **same 20 px disparity**.

PL-SLAM's stereo front-end triangulates features from this right image and places everything at the same virtual depth — a degenerate flat world. As the camera moves, the system cannot consistently track features across frames because the implied depth is wrong everywhere. The result is a map where large-contrast features (e.g. the monitor) appear scattered throughout the scene.

The `rgb` mode of `run_plslam_chess.py` is kept in the codebase for reference but **should not be used as the monocular baseline** in the research pipeline.

---

## RGB-only baseline: Structure-PLP-SLAM (monocular)

The correct RGB-only baseline is **Structure-PLP-SLAM** running in monocular mode. It performs genuine monocular SLAM with both point and line features, using a proper Essential-matrix initialisation and keyframe-based triangulation. The resulting map has correct 3D structure up to an unknown scale factor — which is exactly what the cross-modal scale recovery pipeline is designed to resolve.

### Building Structure-PLP-SLAM

```bash
git clone https://github.com/PeterFWS/Structure-PLP-SLAM ~/Structure-PLP-SLAM
cd ~/Structure-PLP-SLAM
```

Structure-PLP-SLAM depends on the `shinsumicco/DBoW2` fork (not the standard `dorian3d/DBoW2`):

```bash
git clone https://github.com/shinsumicco/DBoW2.git /tmp/DBoW2
cd /tmp/DBoW2 && mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=~/.local && make -j$(nproc) && make install
```

Then build the main project:

```bash
cd ~/Structure-PLP-SLAM && mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=~/.local
make -j$(nproc)
```

**Known build issues on OpenCV 4 + GCC 13:**

| Error | Fix |
|-------|-----|
| `CV_INTER_LINEAR` undeclared | Add `-DCV_INTER_LINEAR=cv::INTER_LINEAR` to `src/PLPSLAM/CMakeFiles/PLPSLAM.dir/flags.make` |
| `number_t` not in scope | Create a compatibility header with `using number_t = double;` and inject via `-include` flag |
| `g2o::make_unique` not found | Add forwarding shim to the compatibility header |
| `std::setprecision` missing include | Add `#include <iomanip>` to the compatibility header |

### Running on chess seq-01

**Step 1 — prepare the dataset in TUM format:**

```bash
python3 - << 'EOF'
import os, pathlib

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
EOF
```

The camera config for Kinect v1 is at `/tmp/chess_plp/kinect_v1_mono.yaml`:

```yaml
Camera.name: "Kinect v1 monocular"
Camera.setup: "monocular"
Camera.model: "perspective"
Camera.fx: 525.0
Camera.fy: 525.0
Camera.cx: 319.5
Camera.cy: 239.5
Camera.k1: 0.0  Camera.k2: 0.0  Camera.p1: 0.0  Camera.p2: 0.0  Camera.k3: 0.0
Camera.fps: 30.0
Camera.cols: 640
Camera.rows: 480
```

**Step 2 — run SLAM:**

```bash
# Must be run from ~/Structure-PLP-SLAM (binary looks for planar_mapping_parameters.yaml here)
cd ~/Structure-PLP-SLAM
xvfb-run -a ./build/run_tum_rgbd_slam_with_line \
  -v ./orb_vocab/orb_vocab.dbow2 \
  -d /tmp/chess_plp \
  -c /tmp/chess_plp/kinect_v1_mono.yaml \
  --no-sleep --auto-term --eval-log \
  -p /tmp/chess_plp_map.db
```

This writes `frame_trajectory.txt`, `keyframe_trajectory.txt`, and `track_times.txt` into `~/Structure-PLP-SLAM/`, and the map database to `/tmp/chess_plp_map.db` (MessagePack format).

**Step 3 — convert to the shared result format:**

```bash
python3 << 'EOF'
import numpy as np, msgpack, shutil
from pathlib import Path
from scipy.spatial.transform import Rotation

OUT_DIR = Path("pl_slam_results_rgbonly")
SEQ_DIR = Path("/home/rueyday/Downloads/chess/seq-01")
TRAJ_IN = Path("/home/rueyday/Structure-PLP-SLAM/frame_trajectory.txt")
MAP_DB  = Path("/tmp/chess_plp_map.db")
FPS     = 30.0
OUT_DIR.mkdir(exist_ok=True)

# frame_trajectory.txt (TUM: timestamp tx ty tz qx qy qz qw)
# → trajectory.txt (frame-indexed: frame tx ty tz qx qy qz qw)
raw_poses = []
with open(TRAJ_IN) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 8: continue
        fi = int(round(float(parts[0]) * FPS))
        raw_poses.append((fi, *[float(x) for x in parts[1:]]))

with open(OUT_DIR / "trajectory.txt", "w") as f:
    f.write("# frame tx ty tz qx qy qz qw\n")
    for (fi, tx, ty, tz, qx, qy, qz, qw) in raw_poses:
        f.write(f"{fi} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")

with open(OUT_DIR / "est_tum.txt", "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    for (fi, tx, ty, tz, qx, qy, qz, qw) in raw_poses:
        f.write(f"{fi/FPS:.6f} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")

with open(OUT_DIR / "gt_tum.txt", "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    for pf in sorted(SEQ_DIR.glob("frame-??????.pose.txt")):
        fi = int(pf.stem.split("-")[1].split(".")[0])
        M = np.loadtxt(pf); t = M[:3,3]; q = Rotation.from_matrix(M[:3,:3]).as_quat()
        f.write(f"{fi/FPS:.6f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")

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
EOF
```

### Outputs (pl_slam_results_rgbonly/)

```
pl_slam_results_rgbonly/
├── trajectory.txt          per-frame poses (frame-indexed, same format as RGBD)
├── trajectory_points.ply   3308 map point landmarks
├── trajectory_lines.ply    108  3D line landmarks
├── est_tum.txt             estimated trajectory (TUM format, for evo)
├── gt_tum.txt              ground truth trajectory (TUM format)
├── ape_results_se3.zip     evo APE metrics — SE3 alignment
├── ape_results_sim3.zip    evo APE metrics — Sim3 alignment (scale-corrected)
├── stats.txt               run summary
└── run_log.txt             SLAM console output
```

### Results (chess seq-01, 1000 frames)

| Metric | Value |
|--------|-------|
| Frames tracked | 967 / 1000 |
| Keyframes | 63 |
| Map points | 3308 |
| Map line landmarks | 108 |
| APE RMSE (SE3) | 0.739 m |
| APE RMSE (Sim3, scale-corrected) | 0.733 m |

---

## PL-SLAM RGBD pipeline

`run_plslam_chess.py` drives the full PL-SLAM stereo workflow using depth-derived synthetic stereo.

### Usage

```bash
# RGBD (metric scale)
python run_plslam_chess.py --mode rgbd --seq seq-01

# Process only the first 300 frames
python run_plslam_chess.py --mode rgbd --seq seq-01 --frames 300

# Skip evo evaluation
python run_plslam_chess.py --mode rgbd --seq seq-01 --no-eval

# Skip Open3D visualisation (headless)
python run_plslam_chess.py --mode rgbd --seq seq-01 --no-viz
```

### What it does

1. **Prepare** — creates `image_l/` (symlinks to `frame-*.color.png`) and `image_r/` (depth-derived right images via `create_stereo_from_rgbd`). Writes `dataset_params.yaml` with `cam_bl = 0.1 m`.
2. **Run PL-SLAM** — calls `Thirdparty/pl-slam/build/plslam_dataset_no_mrpt`, streams output, saves log.
3. **TUM conversion** — parses `trajectory.txt` → `est_tum.txt`; loads `frame-*.pose.txt` → `gt_tum.txt`. Runs `evo_ape` (SE3).
4. **Visualise** — Open3D window: 3D line cloud (cyan), map points (yellow), camera trajectory (red).

### Outputs (pl_slam_results/)

```
pl_slam_results/
├── trajectory.txt         raw per-frame poses (PL-SLAM internal format)
├── trajectory_points.ply  map point cloud  (9838 points)
├── trajectory_lines.ply   3D line segments (1493 segments)
├── est_tum.txt            estimated trajectory (TUM format)
├── gt_tum.txt             ground truth trajectory (TUM format)
├── ape_plot_se3.pdf       evo APE plot — SE3 alignment
├── ape_results_se3.zip    evo APE metrics — SE3 alignment
└── run_log.txt            full console output
```

### Camera config (`7scenes_chess.yaml`)

```
fx = fy = 585.0   cx = 320.0   cy = 240.0   (Kinect v1 RGB)
1200 ORB features, 300 LSD line features, loop closure disabled
```

---

## ORB-SLAM3 pipeline

`run_orbslam_chess.py` runs ORB-SLAM3 in RGB-D mode and reconstructs a dense coloured point cloud.

### Usage

```bash
python run_orbslam_chess.py --seq seq-01
python run_orbslam_chess.py --seq seq-01 --frames 300 --no-eval
python run_orbslam_chess.py --seq seq-01 --compare-plslam  # overlay PL-SLAM trajectory
python run_orbslam_chess.py --seq seq-01 --no-viz          # headless
python run_orbslam_chess.py --seq seq-01 --regen-cloud     # force rebuild point cloud
```

### What it does

1. **Prepare** — runs `prepare.py` to create `seq-01/orbslam3/` with `rgb/`, `depth/`, and `associations.txt` (TUM RGB-D format).
2. **Run ORB-SLAM3** — calls `~/ORB_SLAM3/Examples/RGB-D/rgbd_tum`. Auto-wraps with `xvfb-run` when headless.
3. **TUM files** — `CameraTrajectory.txt` → `est_tum.txt`; `frame-*.pose.txt` → `gt_tum.txt`. Runs `evo_ape` (SE3).
4. **Point cloud** — back-projects every 5th depth frame into world space, voxel-downsamples at 2 cm. Cached as `map_pointcloud.ply`.
5. **Visualise** — coloured map cloud + red trajectory.

### Outputs (orbslam3_results/chess/)

```
orbslam3_results/chess/
├── CameraTrajectory.txt     per-frame poses (TUM format)
├── KeyFrameTrajectory.txt   keyframe-only poses
├── est_tum.txt              copy of CameraTrajectory.txt
├── gt_tum.txt               ground truth (TUM format)
├── map_pointcloud.ply       dense coloured point cloud (cached)
├── ape_plot_se3.pdf         evo APE plot
├── ape_results_se3.zip      evo APE metrics
├── traj_comparison.pdf      evo_traj overlay (--compare-plslam only)
└── run_log.txt              full console output
```

---

## Monocular GlueStick pipeline (mono_pl_slam.py)

An alternative RGB-only line SLAM that uses GlueStick (SuperPoint keypoints + LSD-style line detector) with Essential-matrix pose estimation and DLT line triangulation. Requires the `gluestick_env` conda environment.

See [MONO_PL_SLAM.md](MONO_PL_SLAM.md) for full documentation.

```bash
conda activate gluestick_env
python mono_pl_slam.py
```

Compared to Structure-PLP-SLAM, this system triangulates lines from consecutive frame pairs only (small baseline), which gives noisier 3D line positions. Structure-PLP-SLAM's keyframe-based BA produces more stable line landmarks and is preferred as the monocular baseline for cross-modal registration.

---

## Cross-modal scale recovery (rgbd_odom_ransac.py)

The core research component. Given per-frame line maps from two modalities (e.g. monocular RGB and RGBD), it estimates the relative rotation, translation, and **scale** between them using a Plücker line representation and RANSAC.

```bash
python rgbd_odom_ransac.py
```

Lines are represented as Plücker coordinates `(m, d)` where `m = p × d` is the moment vector and `d` is the unit direction. The rotation is estimated first (scale-invariant), then translation and scale are solved via convex optimisation on the inlier set.

---

## Scale ambiguity summary

| System | Mode | Scale | Line landmarks |
|--------|------|-------|----------------|
| PL-SLAM | RGBD (synthetic stereo from depth) | **Metric** (0.1 m baseline) | 1493 |
| Structure-PLP-SLAM | Monocular RGB | **Arbitrary** | 108 |
| mono_pl_slam.py | Monocular RGB (GlueStick) | **Arbitrary** | per-frame only |
| ORB-SLAM3 | RGBD | **Metric** | — (points only) |

The fake-stereo `rgb` mode of PL-SLAM (constant disparity shift) is **not a valid monocular baseline**. It produces a geometrically degenerate map (flat-world assumption), not merely a scale-ambiguous one. Structure-PLP-SLAM monocular is the correct RGB-only baseline.

For evo evaluation of scale-ambiguous trajectories always use `--correct_scale` (Sim3 alignment):

```bash
# Metric RGBD — SE3 alignment
evo_ape tum pl_slam_results/gt_tum.txt pl_slam_results/est_tum.txt --align

# Monocular RGB — Sim3 alignment (scale-corrected)
evo_ape tum pl_slam_results_rgbonly/gt_tum.txt \
            pl_slam_results_rgbonly/est_tum.txt \
            --align --correct_scale
```

---

## Building Structure-PLP-SLAM

See the [Running on chess seq-01](#running-on-chess-seq-01) section above for the full build procedure.

The binary must be run from its own directory (`~/Structure-PLP-SLAM`) because it looks for `./src/PLPSLAM/planar_mapping_parameters.yaml` relative to the working directory.

---

## Building ORB-SLAM3

If `~/ORB_SLAM3` does not exist yet, `build_and_run_orbslam3.sh` clones and builds it along with Pangolin v0.6 (into `~/.local`) without requiring root. It also patches sources for GCC 13 compatibility.

```bash
bash build_and_run_orbslam3.sh
```

Takes 15–30 minutes on first run.

---

## Quick-start cheatsheet

```bash
# 1. Run PL-SLAM RGBD (metric, line map)
python run_plslam_chess.py --mode rgbd --seq seq-01

# 2. Run Structure-PLP-SLAM monocular (scale-ambiguous, line map)
cd ~/Structure-PLP-SLAM
xvfb-run -a ./build/run_tum_rgbd_slam_with_line \
  -v ./orb_vocab/orb_vocab.dbow2 \
  -d /tmp/chess_plp \
  -c /tmp/chess_plp/kinect_v1_mono.yaml \
  --no-sleep --auto-term --eval-log \
  -p /tmp/chess_plp_map.db
# then run the conversion script (Step 3 above) to populate pl_slam_results_rgbonly/

# 3. Run ORB-SLAM3 RGBD
python run_orbslam_chess.py --seq seq-01

# 4. Open the combined viewer
python visualize_results.py

# 5. Compare RGB-only vs RGBD trajectory
python visualize_results.py --source plslam-rgb

# 6. Run cross-modal scale recovery
python rgbd_odom_ransac.py
```
