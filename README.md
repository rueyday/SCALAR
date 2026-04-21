# Scale-Aware Cross-Modal SLAM Registration

Monocular line SLAM with metric scale recovery via Depth Anything v3.

Structure-PLP-SLAM tracks camera motion and builds a 3D line map at an
**arbitrary** metric scale — the inherent limitation of monocular SLAM.
This project recovers the true metric scale by periodically running
Depth Anything v3 (DA3) on a short window of RGB frames, lifting 2D lines
to metric 3D using the resulting depth maps, and registering the SLAM line
map to the DA3 line cloud with a **Plücker–Grassmannian RANSAC SIM(3)** solver.

---

## Architecture

```
RGB frames
    │
    ├──► Structure-PLP-SLAM ──────────────────────────────────────────────────►
    │    (fast, continuous)   keyframe poses + 3D line landmarks (arb. scale)
    │
    └──► DA3 thread (every N frames) ──────────────────────────────────────────►
         50-frame window → metric depth → GlueStick 2D lines → 3D line cloud
                                │
                                ▼
              Grassmannian SIM(3) RANSAC
              SLAM lines  ↔  DA3 lines
              recover scale s, rotation R, translation t
                                │
                                ▼
              Apply  p_metric = s · p_slam
              (scale-corrected trajectory)
```

### Why Plücker–Grassmannian?

A 3D line is represented as Plücker coordinates **L** = [**m**; **d**] ∈ ℝ⁶
where **d** ∈ S² is the unit direction and **m** = **p** × **d** is the moment
vector. Normalised to unit norm, these embed lines as points on the
Grassmannian G(1,5). The geodesic (principal-angle) distance:

```
θ(L₁, L₂) = arccos(|L₁ · L₂|)
```

is equivariant under SIM(3) and handles line-direction sign ambiguity
naturally, making it a principled inlier metric for RANSAC.

---

## Results — Replica room0 (monocular)

| | Sim(3) RMSE | SE(3) RMSE | SE(3)/Sim(3) |
|--|-------------|------------|--------------|
| Raw monocular SLAM | 0.018 m | 1.106 m | 62.9× |
| After scale fix (3 windows) | 0.018 m | **0.110 m** | **6.3×** |

Recovered scale per window (GT = 2.92):

| Window | Frames | Scale | Inliers |
|--------|--------|-------|---------|
| W1 | 50–99 (t=2.5s) | 2.527 | 11/26 (42%) |
| W2 | 1000–1049 (t=34.2s) | 3.706 | 12/24 (50%) |
| W3 | 1950–1999 (t=65.8s) | 3.068 | 14/24 (58%) |
| **Applied** | | **3.114** | |

SE(3) RMSE improves **10×** (1.1 m → 0.11 m) from just 3 × 50-frame windows
(~9 s each on an RTX 5090).

---

## Repository Layout

```
scale_aware_slam.py          TUM I/O, ATE computation, Umeyama Sim(3) alignment
line_slam.py                 Dataset prep (TUM format) + trajectory conversion
scale_fix_demo.py            Main pipeline: DA3 + GlueStick + RANSAC SIM(3)

src/
  grassmannian_sim3.py       Plücker utilities, SIM(3) solver, RANSAC, correspondences
  line_merger.py             DBSCAN-based 3D line segment merging

replica_mono.yaml            Camera config for Replica (monocular, 1200×680)
replica_room0.yaml           Camera config for Replica (RGBD, reference)
run_tum_plslam.sh            Helper: run Structure-PLP-SLAM on a TUM-format dataset

pl_slam_results_replica_mono_zflip_verify/   Canonical Replica room0 results
scale_fix_demo_results/                      Scale-recovery demo outputs
```

Third-party code (not modified):

```
Structure-PLP-SLAM/    OpenVSLAM-based monocular line+point SLAM
GlueStick/             Wireframe + line matching (Pautrat et al., 2023)
```

DA3 is loaded from HuggingFace at runtime (`depth-anything/DA3NESTED-GIANT-LARGE`).

---

## Setup

### Conda environment

All pipeline scripts require the `depth_anything` conda environment:

```bash
conda activate depth_anything
```

It must contain: `torch`, `cv2`, `open3d`, `scipy`, `msgpack`, `evo`,
`depth_anything_3` (DA3 API), and the GlueStick package.

### Build Structure-PLP-SLAM

```bash
cd Structure-PLP-SLAM
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

The binary used is `build/run_tum_rgbd_slam_with_line`.
Download the ORB vocabulary:

```bash
cd Structure-PLP-SLAM
# orb_vocab/orb_vocab.dbow2 must exist — download from the OpenVSLAM releases
```

---

## Running on a New Dataset

### Step 1 — Prepare dataset in TUM format

Structure-PLP-SLAM expects:

```
/path/to/dataset/
    rgb/          000000.jpg  000001.jpg  ...
    rgb.txt        # timestamp filename (one per line)
    depth/         000000.png  ...   (only needed for RGBD mode)
    depth.txt      # timestamp filename
```

`line_slam.py` creates this layout automatically for **Replica**-style datasets
(sequential `frame*.jpg` + `depth*.png`). For other sources adapt the
symlink-creation block at the top of that file.

### Step 2 — Write a camera YAML

Copy `replica_mono.yaml` and set your camera's intrinsics:

```yaml
Camera.name: "MyCamera"
Camera.model: "perspective"
Camera.setup: "monocular"          # or "RGBD"
Camera.color_order: "RGB"

Camera.cols: 1280
Camera.rows: 720
Camera.fps: 30.0

Camera.fx: 600.0
Camera.fy: 600.0
Camera.cx: 639.5
Camera.cy: 359.5

Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.k3: 0.0

Camera.focal_x_baseline: 0.0

Feature.max_num_keypoints: 3000
Feature.scale_factor: 1.2
Feature.num_levels: 8
Feature.ini_fast_threshold: 12
Feature.min_fast_threshold: 4
```

For RGBD mode also add:

```yaml
depthmap_factor: 6553.5     # pixel_value / depthmap_factor = metres
depth_threshold: 10.0
```

### Step 3 — Run Structure-PLP-SLAM (monocular)

```bash
cd Structure-PLP-SLAM
xvfb-run -a ./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -d /path/to/dataset \
  -c /path/to/my_camera.yaml \
  --frame-skip 10 --no-sleep --auto-term \
  -p my_dataset_map.db --eval-log \
  2>&1 | tee my_dataset_run.log
```

`--frame-skip 10` processes every 10th frame — slower but more stable tracking
for indoor sequences. Remove it (or use `--frame-skip 1`) for faster motion or
outdoor datasets.

The run writes `frame_trajectory.txt` and `keyframe_trajectory.txt` to the
current directory.

### Step 4 — Convert trajectory

```bash
cd /path/to/this/repo
OUT_DIR=pl_slam_results_my_dataset \
TRAJ_DIR=/path/to/groundtruth/dir \       # must contain traj.txt (Replica format)
TRAJ_IN=./Structure-PLP-SLAM/frame_trajectory.txt \
MAP_DB=./Structure-PLP-SLAM/my_dataset_map.db \
conda run -n depth_anything python line_slam.py
```

This produces `pl_slam_results_my_dataset/est_tum.txt` and `gt_tum.txt`.

> **Ground truth format**: `line_slam.py` expects Replica-style `traj.txt`
> (one 4×4 camera-to-world matrix per line, no timestamp column).
> For TUM-format GT, skip the `gt_tum.txt` generation and supply your own.

### Step 5 — Z-axis flip (if needed)

Monocular SLAM can initialise with an inverted z-axis. Check by plotting or
comparing sign of z-translation to GT. If flipped:

```bash
awk 'BEGIN{OFS=" "} /^#/{print;next} NF>=8{
  printf "%.6f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n",$1,$2,$3,-$4,$5,$6,$7,$8
}' pl_slam_results_my_dataset/est_tum.txt \
 > pl_slam_results_my_dataset/est_tum_zflip.txt
```

### Step 6 — Filter outlier poses (optional)

Loop-closure graph updates occasionally leave isolated pose spikes. Run
`evo_ape` with `--save_results` to identify per-pose errors above p95, then
remove those timestamps from the trajectory file.

Quick check — identify spike timestamps:

```bash
conda run -n depth_anything python - <<'EOF'
import zipfile, numpy as np, json

with zipfile.ZipFile("pl_slam_results_my_dataset/ape_results.zip") as z:
    errors = np.load(z.open("error_array.npy"))
    t_rel  = np.load(z.open("seconds_from_start.npy"))

thresh = np.percentile(errors, 95)
bad = np.where(errors > thresh)[0]
print(f"p95={thresh:.4f} m — {len(bad)} outlier poses:")
for i in bad: print(f"  pose {i}  t={t_rel[i]:.3f}s  err={errors[i]:.4f} m")
EOF
```

### Step 7 — Run scale recovery

Edit the path constants at the top of `scale_fix_demo.py`:

```python
RESULTS_DIR = Path("pl_slam_results_my_dataset")   # est_tum_zflip.txt, gt_tum.txt, trajectory_lines.ply
DATA_PATH   = Path("/path/to/raw/rgb/frames")       # frame*.jpg

CAMERA_K = np.array([
    [fx,  0, cx],
    [ 0, fy, cy],
    [ 0,  0,  1],
], np.float32)
```

Then run:

```bash
conda run -n depth_anything python scale_fix_demo.py
```

Output:
- `scale_fix_demo_results/est_tum_scale_corrected.txt` — metric-scale trajectory
- `scale_fix_demo_results/figures/scale_recovery.png` — scale per window
- `scale_fix_demo_results/figures/trajectory_topdown.png` — XZ trajectory comparison

### Step 8 — Evaluate with evo

```bash
# Sim(3) aligned (trajectory shape quality):
evo_ape tum \
  pl_slam_results_my_dataset/gt_tum.txt \
  scale_fix_demo_results/est_tum_scale_corrected.txt \
  -as --t_max_diff 0.05 -p --plot_mode xyz

# SE(3) aligned (scale quality — should improve after step 7):
evo_ape tum \
  pl_slam_results_my_dataset/gt_tum.txt \
  scale_fix_demo_results/est_tum_scale_corrected.txt \
  -a --t_max_diff 0.05
```

The key metric is **SE(3) RMSE**: it improves when scale is correctly recovered.
Sim(3) RMSE is stable before and after (it re-corrects scale during alignment).

---

## Tuning

| Parameter | Location | Effect |
|-----------|----------|--------|
| `N_WINDOWS` | `scale_fix_demo.py` | More windows = better scale curve, slower |
| `WINDOW_SIZE` | `scale_fix_demo.py` | Frames per DA3 batch (50 is a good default) |
| `INLIER_ANGLE_RAD` | `scale_fix_demo.py` | RANSAC threshold (radians); tighten for clean data |
| `CORR_ANGLE_RAD` | `scale_fix_demo.py` | NN correspondence acceptance angle |
| `RANSAC_ITER` | `scale_fix_demo.py` | More iterations = more robust, slower |
| `Feature.max_num_keypoints` | camera YAML | More features = better tracking in texture-poor scenes |
| `--frame-skip` | SLAM command | Higher = slower tracking, more stable in fast motion |

---

## Theoretical Background

### SIM(3) solver

Given `n ≥ 3` line correspondences (L₁ᵢ ↔ L₂ᵢ):

1. **Rotation** R: direction Procrustes (Wahba problem via SVD), with sign
   alignment per pair to handle undirected lines.
2. **Scale** s and **translation** t: linear least squares from the SIM(3)
   moment constraint `m₂ = s·R·m₁ + skew(t)·(R·d₁)`, stacked over all pairs.
   A soft scale prior (from moment-magnitude ratios) stabilises the solve in
   scenes dominated by parallel lines.

### RANSAC inlier test

Transform source line `L₁` by the candidate SIM(3), normalise to unit Plücker
norm, and compute the Grassmannian angle to `L₂`. A pair is an inlier when:

```
arccos(|L₁_transformed · L₂|) < θ_inlier
```

with `θ_inlier = 0.15 rad ≈ 8.6°` by default.

### Trajectory correction

Only scale is applied (`p_metric = s̄ · p_slam`) because R/t from ~12 inliers
carry ~10° rotation noise that degrades an already accurate trajectory shape.
For longer sequences with significant scale drift, enable the time-varying
scale interpolation in `apply_scale_correction`.
