# Monocular PL-SLAM (`mono_pl_slam.py`)

RGB-only monocular SLAM that produces a **3-D line cloud** and a **camera trajectory**
without any depth sensor or pre-computed depth.

---

## How it works

```
RGB frames
    │
    ▼
GlueStick (Wireframe extractor)
    ├── SuperPoint keypoints  ──► Essential-matrix RANSAC ──► relative R, t
    └── LSD-style line segs   ─┐
                               │   (matched across frames)
                               ▼
                        DLT triangulation ──► 3-D line segments
                               │
                               ▼
                        Cheirality filter
                               │
                     ┌─────────┴──────────┐
                     ▼                    ▼
              trajectory_TUM.txt     lines_3d.ply
```

1. **Feature extraction** — For every consecutive frame pair, GlueStick runs its
   Wireframe extractor (SuperPoint keypoints + LSD-style line detector) on both images.

2. **Pose estimation** — Matched keypoints feed OpenCV's `findEssentialMat` (5-point
   RANSAC) followed by `recoverPose` to get a rotation `R` and a unit-norm translation
   `t`.  Relative poses are chained into a global camera-to-world trajectory.

3. **Line triangulation** — Matched line endpoints from both views are triangulated with
   the Direct Linear Transform (DLT), one endpoint at a time.  Lines that fail a
   cheirality check (must be in front of both cameras) or fall outside the configured
   depth range are discarded.

4. **Output** — The trajectory is written in TUM RGB-D format; the 3-D lines are saved
   as a PLY edge-list readable by MeshLab, CloudCompare, or Open3D.

### Monocular scale ambiguity

Because no depth is available, `recoverPose` normalises `t` to unit length at every
step.  All distances in the trajectory and line cloud are in **relative / arbitrary
scale**, not metric metres.  To recover metric scale you can:

- align the trajectory against ground-truth poses with `evo_ape` (`--align`), or
- fuse a known baseline length from a small static object of known size.

---

## Outputs

Both files are written to `mono_pl_slam_results/` (created automatically).

| File | Format | Description |
|---|---|---|
| `trajectory_TUM.txt` | TUM RGB-D | `timestamp tx ty tz qx qy qz qw` per frame |
| `lines_3d.ply` | PLY edge-list | Vertex + edge sections; open as "Edge Mesh" in MeshLab |

---

## Running on the default dataset (7-Scenes chess seq-01)

```bash
conda activate gluestick_env
cd scale-aware-cross-modal-registration
python mono_pl_slam.py
```

Progress is printed every 50 frames.  On a GPU the full 1000-frame sequence takes
roughly 2 minutes.

---

## Running on a different dataset

### 1. Edit the configuration block at the top of `mono_pl_slam.py`

```python
# ── Configuration ──────────────────────────────────────────────────────────
DATA_PATH  = Path("/path/to/your/sequence")   # <── change this
OUT_DIR    = Path("./mono_pl_slam_results")   # output folder (created automatically)
MAX_FRAMES = None   # None = all frames; set e.g. 200 for a quick test
SKIP       = 1      # stride — 1 = every frame, 2 = every other frame, …

# Camera intrinsics — MUST match your sensor / calibration file
FX, FY, CX, CY = 585.0, 585.0, 320.0, 240.0   # <── change to your camera
```

### 2. Adjust the frame-loading glob

The script currently looks for files named `frame-*.color.png`.  Change the glob
pattern on this line to match your naming convention:

```python
image_paths = sorted(DATA_PATH.glob("frame-*.color.png"))
```

Common alternatives:

| Dataset | Pattern |
|---|---|
| TUM RGB-D | `"rgb/*.png"` |
| EuRoC MAV | `"cam0/data/*.png"` |
| KITTI (left) | `"image_0/*.png"` |
| Custom / generic | `"*.jpg"` or `"*.png"` |

### 3. Set your camera intrinsics

Find `fx`, `fy`, `cx`, `cy` in your sensor's calibration file (YAML, JSON, or
`camera_info.yaml` from ROS) and update:

```python
FX, FY, CX, CY = <fx>, <fy>, <cx>, <cy>
```

### 4. (Optional) Tune thresholds

```python
ESSENTIAL_THRESHOLD = 1.5   # RANSAC reprojection threshold in pixels
                            # lower = stricter inlier filter
MIN_INLIERS         = 30    # minimum point-match inliers to accept a pose;
                            # reduce for low-texture scenes
TRI_NEAR = 0.05             # discard triangulated points closer than this
TRI_FAR  = 50.0             # discard triangulated points farther than this
                            # (in the same relative scale units as your baseline)
```

### 5. Run

```bash
conda activate gluestick_env
cd scale-aware-cross-modal-registration
python mono_pl_slam.py
```

---

## Evaluating the trajectory

If you have ground-truth poses in TUM format:

```bash
pip install evo
evo_ape tum ground_truth.txt mono_pl_slam_results/trajectory_TUM.txt \
    --align --correct_scale --plot_mode xyz
```

The `--align` + `--correct_scale` flags account for the monocular scale ambiguity.

---

## Dependencies

All required packages are available in the `gluestick_env` conda environment:

| Package | Role |
|---|---|
| GlueStick (submodule) | Line + keypoint detection and matching |
| PyTorch + CUDA | GPU inference |
| OpenCV | Essential matrix, pose recovery |
| NumPy / SciPy | Linear algebra, quaternion conversion |

Install / activate:

```bash
conda activate gluestick_env
pip install -e .                              # install this project package
pip install -e GlueStick/                    # install GlueStick package
```
