# Scale-Aware Cross-Modal SLAM — 7-Scenes Chess

A research pipeline comparing multiple SLAM systems on the [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) chess dataset. Runs PL-SLAM (points + lines, stereo) and ORB-SLAM3 (RGB-D), evaluates trajectories with `evo`, and visualises maps and trajectories with Open3D.

---

## Repository layout

```
.
├── run_plslam_chess.py        ← PL-SLAM pipeline (RGB or RGBD mode)
├── run_orbslam_chess.py       ← ORB-SLAM3 RGBD pipeline
├── visualize_results.py       ← Combined map + trajectory viewer
│
├── 7scenes_chess.yaml         ← PL-SLAM camera config (Kinect v1)
├── 7scenes_chess_rgbd.yaml    ← ORB-SLAM3 RGBD camera config
├── prepare.py                 ← Convert 7-Scenes → ORB-SLAM3 TUM format
├── eval_plslam_rgbd.py        ← Standalone evo evaluator for PL-SLAM
│
├── Thirdparty/
│   ├── pl-slam/               ← PL-SLAM (patched for OpenCV 4 + GCC 13)
│   │   └── build/plslam_dataset_no_mrpt   ← compiled binary
│   └── stvo-pl/               ← Stereo VO frontend (dependency of PL-SLAM)
│
├── create_stereo_from_rgbd    ← Synthesise right image from depth (metric)
├── create_stereo_from_rgb     ← Synthesise right image from RGB only
│
├── pl_slam_results/           ← PL-SLAM RGBD output
├── pl_slam_results_rgbonly/   ← PL-SLAM RGB-only output
└── orbslam3_results/chess/    ← ORB-SLAM3 output (created at runtime)
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python ≥ 3.10 | f-string `|` union types used |
| `open3d` | `pip install open3d` |
| `scipy` | `pip install scipy` |
| `opencv-python` | `pip install opencv-python` |
| `evo` | `pip install evo` |
| `matplotlib` | `pip install matplotlib` (for error colourmap) |
| ORB-SLAM3 built at `~/ORB_SLAM3` | See [Building ORB-SLAM3](#building-orb-slam3) |
| `xvfb-run` | `sudo apt install xvfb` — only needed for headless ORB-SLAM3 |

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

## PL-SLAM pipeline

`run_plslam_chess.py` drives the full PL-SLAM workflow in four automatic steps.

### Modes

| Mode | Stereo synthesis | Baseline | Scale |
|------|-----------------|----------|-------|
| `rgbd` | `create_stereo_from_rgbd` — uses depth map | 0.1 m (physical) | **metric** |
| `rgb` | `create_stereo_from_rgb` — fixed 20-pixel shift | 0.038 m (arbitrary) | relative |

RGBD mode back-projects depth pixels to obtain a geometrically consistent right image. RGB-only mode shifts every pixel by a constant disparity, demonstrating monocular scale ambiguity.

### Usage

```bash
# RGBD (metric scale, recommended)
python run_plslam_chess.py --mode rgbd --seq seq-01

# RGB-only (arbitrary scale)
python run_plslam_chess.py --mode rgb --seq seq-01

# Process only the first 300 frames
python run_plslam_chess.py --mode rgbd --seq seq-01 --frames 300

# Skip evo evaluation
python run_plslam_chess.py --mode rgbd --seq seq-01 --no-eval

# Skip Open3D visualisation (headless)
python run_plslam_chess.py --mode rgbd --seq seq-01 --no-viz
```

### What it does

1. **Prepare** — creates `image_l/` (symlinks to `frame-*.color.png`) and `image_r/` or `image_r_rgb/` (stereo synthesis). Writes `dataset_params.yaml` with the correct baseline. Skips if already done.
2. **Run PL-SLAM** — calls `Thirdparty/pl-slam/build/plslam_dataset_no_mrpt`, streams output live, saves log.
3. **TUM conversion** — parses `trajectory.txt` → `est_tum.txt`; loads `frame-*.pose.txt` → `gt_tum.txt`. Runs `evo_ape` with SE3 alignment. RGB-only also runs Sim3 alignment (scale correction).
4. **Visualise** — opens an Open3D window with the 3-D line cloud (cyan), map points (yellow), and camera trajectory (red).

### Outputs

```
pl_slam_results/          (RGBD)   or   pl_slam_results_rgbonly/   (RGB)
├── trajectory.txt         raw per-frame poses (PL-SLAM internal format)
├── trajectory_points.ply  map point cloud
├── trajectory_lines.ply   3-D line segments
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

`run_orbslam_chess.py` runs ORB-SLAM3 in RGB-D mode and reconstructs a dense coloured point cloud from the resulting poses and the original depth frames.

### Usage

```bash
# Full run — all 1000 frames
python run_orbslam_chess.py --seq seq-01

# Quick test
python run_orbslam_chess.py --seq seq-01 --frames 300

# Skip evo
python run_orbslam_chess.py --seq seq-01 --no-eval

# Also produce an evo_traj comparison plot against PL-SLAM
# (run run_plslam_chess.py --mode rgbd first)
python run_orbslam_chess.py --seq seq-01 --compare-plslam

# Headless (no Open3D)
python run_orbslam_chess.py --seq seq-01 --no-viz

# Force-rebuild the cached point cloud
python run_orbslam_chess.py --seq seq-01 --regen-cloud
```

### What it does

1. **Prepare** — runs `prepare.py` to create `seq-01/orbslam3/` with `rgb/`, `depth/`, and `associations.txt` (TUM RGB-D format). Skips if already present.
2. **Run ORB-SLAM3** — calls `~/ORB_SLAM3/Examples/RGB-D/rgbd_tum`. Automatically wraps with `xvfb-run` when `$DISPLAY` is not set (headless server). Working directory is set to the output folder so `CameraTrajectory.txt` lands there.
3. **TUM files** — copies `CameraTrajectory.txt` → `est_tum.txt`; loads `frame-*.pose.txt` → `gt_tum.txt`. Runs `evo_ape` (SE3). With `--compare-plslam`, also runs `evo_traj` to overlay both trajectories on one plot.
4. **Point cloud reconstruction** — back-projects every 5th frame's depth pixels into world coordinates using the estimated poses, colours them from the RGB frame, then voxel-downsamples at 2 cm. Cached as `map_pointcloud.ply`.
5. **Visualise** — coloured map cloud + red ORB-SLAM3 trajectory (+ optional blue PL-SLAM overlay).

### Outputs

```
orbslam3_results/chess/
├── CameraTrajectory.txt     per-frame poses (TUM format, from ORB-SLAM3)
├── KeyFrameTrajectory.txt   keyframe-only poses
├── est_tum.txt              copy of CameraTrajectory.txt
├── gt_tum.txt               ground truth (TUM format)
├── map_pointcloud.ply       dense coloured point cloud (cached)
├── ape_plot_se3.pdf         evo APE plot
├── ape_results_se3.zip      evo APE metrics
├── traj_comparison.pdf      evo_traj ORB-SLAM3 vs PL-SLAM (--compare-plslam)
└── run_log.txt              full console output
```

### Camera config (`7scenes_chess_rgbd.yaml`)

```
Camera1.fx/fy = 585.0   cx = 320.0   cy = 240.0   (Kinect v1 RGB)
RGBD.DepthMapFactor = 1000.0          (depth PNGs are uint16 millimetres)
Stereo.ThDepth = 40.0                 (close/far threshold ≈ 3 m)
```

---

## Visualisation

`visualize_results.py` loads results from any completed pipeline and shows everything in a single Open3D window.

### What is displayed

| Colour | Geometry |
|--------|----------|
| Green line + dots | Ground truth trajectory |
| Red line + dots | Estimated trajectory (SE3-aligned to GT) |
| White dots | Map point cloud |
| Cyan lines | 3-D line segments (PL-SLAM only) |
| Orange line | ORB-SLAM3 overlay (`--overlay-orbslam3`) |
| Axis frame | World origin |

### Usage

```bash
# Default — PL-SLAM RGBD (results already on disk)
python visualize_results.py

# PL-SLAM RGB-only
python visualize_results.py --source plslam-rgb

# ORB-SLAM3
python visualize_results.py --source orbslam3

# Colour each trajectory segment by APE error (plasma colourmap)
python visualize_results.py --color-by-error

# PL-SLAM map + both trajectories overlaid
python visualize_results.py --source plslam-rgbd --overlay-orbslam3

# Different sequence
python visualize_results.py --seq seq-03
```

### SE3 alignment

The script computes the rigid body transform (no scale) that maps the estimated trajectory onto the ground truth using the closed-form SVD / Procrustes method:

```
H = (P_est - μ_est)ᵀ (P_gt - μ_gt)
U, S, Vᵀ = SVD(H)
R = Vᵀᵀ diag(1,1,det(VᵀᵀUᵀ)) Uᵀ
t = μ_gt − R μ_est
```

The same transform is then applied to the map point cloud and line segments so all geometry is displayed in the ground-truth coordinate frame. APE RMSE, max, and median are printed to the terminal.

---

## Building ORB-SLAM3

If `~/ORB_SLAM3` does not exist yet, `build_and_run_orbslam3.sh` clones and builds it along with Pangolin v0.6 (into `~/.local`) without requiring root. It also patches sources for GCC 13 compatibility.

```bash
bash build_and_run_orbslam3.sh
```

The script takes 15–30 minutes on first run. Once built, only `run_orbslam_chess.py` is needed for subsequent runs.

---

## Trajectory evaluation with evo

All pipeline scripts call `evo_ape` automatically. You can also run it manually:

```bash
# APE with SE3 alignment (rigid body — correct for metric RGBD)
evo_ape tum pl_slam_results/gt_tum.txt pl_slam_results/est_tum.txt --align

# APE with Sim3 alignment (also corrects scale — use for RGB-only)
evo_ape tum pl_slam_results_rgbonly/gt_tum.txt \
            pl_slam_results_rgbonly/est_tum.txt \
            --align --correct_scale

# Overlay multiple trajectories on one plot
evo_traj tum pl_slam_results/est_tum.txt \
              orbslam3_results/chess/est_tum.txt \
         --ref pl_slam_results/gt_tum.txt --align --plot_mode xyz
```

---

## Scale ambiguity note

PL-SLAM is a stereo system — metric scale comes from the baseline.

| Mode | Baseline | Metric? |
|------|----------|---------|
| PL-SLAM RGBD | 0.1 m (depth-derived) | Yes |
| PL-SLAM RGB-only | 20 px / 525 px⁻¹ ≈ 0.038 m (arbitrary) | No |
| ORB-SLAM3 RGBD | depth map (DepthMapFactor = 1000) | Yes |

RGB-only mode illustrates the canonical monocular scale ambiguity problem: the trajectory shape may be correct but at an arbitrary absolute scale, which is why `evo_ape --correct_scale` (Sim3 alignment) is also run for that case.

---

## Quick-start cheatsheet

```bash
# 1. Run PL-SLAM RGBD and visualise
python run_plslam_chess.py --mode rgbd --seq seq-01

# 2. Run ORB-SLAM3 RGBD and visualise
python run_orbslam_chess.py --seq seq-01

# 3. Open the combined viewer (GT vs estimated, map cloud)
python visualize_results.py

# 4. Compare PL-SLAM and ORB-SLAM3 side by side
python visualize_results.py --source plslam-rgbd --overlay-orbslam3

# 5. Colour trajectory by drift error
python visualize_results.py --color-by-error
```
