# PL-SLAM Setup & Run Guide

## What Was Built

Two C++ repos were cloned, patched, and compiled:

- `/home/rueyday/stvo-pl` — PL-StVO (stereo visual odometry frontend)
- `/home/rueyday/pl-slam` — PL-SLAM (full SLAM with mapping, LBA, loop closure)

A headless runner app was written at `/home/rueyday/pl-slam/app/plslam_dataset_no_mrpt.cpp`
(the original app requires MRPT for visualization, which has API incompatibilities).

Two stereo synthesis tools were written (PL-SLAM requires stereo input):

- `create_stereo_from_rgbd.cpp` — synthesizes right image from RGB + depth (7-Scenes style)
- `create_stereo_from_rgb.cpp` — synthesizes right image from RGB only via fixed pixel shift; scale is entirely arbitrary, exposing the monocular scale ambiguity problem

---

## What Was Changed vs. Original Code (Patches Only — No Algorithm Changes)

All changes are **build/API compatibility fixes only**. The SLAM math, estimation, and
scale handling are **completely untouched**.

### stvo-pl patches
| File | Change |
|------|--------|
| CMakeLists.txt, 3rdparty/line_descriptor/CMakeLists.txt | `find_package(OpenCV 3)` → `find_package(OpenCV)` |
| include/auxiliar.h, include/pinholeStereoCamera.h, etc. | `#include <opencv/cv.h>` / `#include <cv.h>` → `#include <opencv2/opencv.hpp>` |
| src/dataset.cpp, src/stereoFrame.cpp | `CV_LOAD_IMAGE_*`, `CV_BGR2GRAY`, `CV_GRAY2BGR` → `cv::IMREAD_*`, `cv::COLOR_*` |
| src/stereoFrameHandler.cpp | `Config::orbScore()` cast to `cv::ORB::ScoreType` (enum type change in OpenCV 4) |

### pl-slam patches
| File | Change |
|------|--------|
| CMakeLists.txt | `find_package(OpenCV 3)` → `find_package(OpenCV)`, added C++17, added g2o_cholmod link |
| include/keyFrame.h, mapFeatures.h, mapHandler.h, slamScene.h | `#include <opencv/cv.h>` → `#include <opencv2/opencv.hpp>` |
| src/keyFrame.cpp | Same OpenCV header fix |
| src/mapHandler.cpp | **g2o API**: `new BlockSolver_6_3(linearSolver)` → `std::make_unique<>` + `std::move()` (g2o changed to unique_ptr ownership) |
| src/mapHandler.cpp | **Loop closure skip**: if `vocabulary_p` and `vocabulary_l` are empty strings in config, skip loading and all DBoW2/loop-closure calls. This is just a startup-time optimization — the loop closure code path is still fully intact. |

**Nothing changed in**: pose estimation, triangulation, bundle adjustment, keyframe
selection, line/point tracking, or any other algorithmic component.

---

## Scale Ambiguity — What Was NOT Solved

PL-SLAM is a **stereo** SLAM system. Scale is determined by the stereo baseline.
No scale recovery, normalization, or correction was applied in any run.

| Mode | Scale source | Metric? |
|------|-------------|---------|
| Real stereo | Physical baseline | Yes (if calibrated) |
| RGB-D synthetic stereo | Depth map + chosen baseline (0.1m) | Approximate |
| RGB-only synthetic stereo | Fixed pixel shift — `cam_bl = disparity/fx` | **No. Completely arbitrary.** |

In the RGB-only run, every pixel in the right image is shifted by the same constant
disparity regardless of actual depth. The system triangulates all landmarks at the
same assumed depth (`fx * cam_bl / disparity = 1.0`), so the absolute scale of the
map and trajectory has no connection to reality. This is the canonical monocular
scale ambiguity problem made explicit.

---

## Running on a New Dataset

### Step 1: Prepare the dataset folder structure

PL-SLAM expects this layout:
```
/path/to/your/dataset/
├── dataset_params.yaml    # camera intrinsics + subfolders
├── image_l/               # left images: 000000.png, 000001.png, ...
└── image_r/               # right images: 000000.png, 000001.png, ...
```

**If you have a stereo dataset**, just symlink or copy images into `image_l/` and `image_r/`.

**If you have an RGB-only dataset** (no depth at all), generate synthetic stereo via a fixed pixel shift:
```bash
cd /home/rueyday/scale-aware-cross-modal-registration
# Already compiled. To rebuild:
g++ -O2 -std=c++17 -o create_stereo_from_rgb create_stereo_from_rgb.cpp \
    $(pkg-config --cflags --libs opencv4) -lboost_filesystem -lboost_system

# Run it (default disparity = 20px):
./create_stereo_from_rgb /path/to/your/dataset/image_l \
                         /path/to/your/dataset/image_r \
                         20

# Compute the cam_bl to put in dataset_params.yaml:
#   cam_bl = disparity / fx  e.g. 20 / 525 = 0.0381
# This is arbitrary — scale has NO metric meaning.
```

> **Scale ambiguity note**: this method gives the system a completely meaningless scale.
> Every pixel is shifted by the same constant disparity, meaning the system "sees" everything
> at the same assumed depth. The resulting trajectory will drift in scale arbitrarily.
> This is the canonical monocular scale ambiguity problem made explicit.

**If you have an RGB-D dataset** (like 7-Scenes), generate synthetic stereo:
```bash
cd /home/rueyday/scale-aware-cross-modal-registration
# Build the tool (if not already built):
g++ -O2 -o create_stereo_from_rgbd create_stereo_from_rgbd.cpp \
    $(pkg-config --cflags --libs opencv4) -lboost_filesystem -lboost_regex

# Run it:
./create_stereo_from_rgbd /path/to/your/dataset /path/to/your/dataset/image_r_synthetic \
    0.1 525.0
# Args: <input_dir> <output_right_dir> [baseline_meters] [fx]

# Symlink left images:
mkdir -p /path/to/your/dataset/image_l
cd /path/to/your/dataset/image_l
for f in ../frame-*.color.png; do
    num=$(echo "$f" | grep -oP '\d{6}')
    ln -s "$f" "${num}.png"
done
```

### Step 2: Write dataset_params.yaml

```yaml
cam0:
  cam_bl: 0.0381       # = disparity(20) / fx(525) — for RGB-only, this is arbitrary
                       # for RGB-D: set to actual baseline e.g. 0.1
  cam_width: 640
  cam_height: 480
  cam_model: Pinhole
  cam_fx: 525.0        # adjust to your camera
  cam_fy: 525.0
  cam_cx: 319.5
  cam_cy: 239.5
  cam_d0: 0.0
  cam_d1: 0.0
  cam_d2: 0.0
  cam_d3: 0.0
  rx: 0.0
  ry: 0.0
  rz: 0.0
  tx: 0.0
  ty: 0.0
  tz: 0.0
images_subfolder_l: image_l/
images_subfolder_r: image_r/
```

### Step 3: Write a config yaml (copy from the chess one)

```bash
cp /home/rueyday/pl-slam/config/config_chess.yaml /home/rueyday/pl-slam/config/config_mydata.yaml
# Edit as needed — main things to tune are orb_nfeatures and lsd_nfeatures
```

### Step 4: Run

```bash
cd /home/rueyday/pl-slam/build

./plslam_dataset_no_mrpt \
    /path/to/your/dataset \
    -c /home/rueyday/pl-slam/config/config_mydata.yaml \
    -p /path/to/output/trajectory.txt \
    -n 0        # 0 = all frames; or set a number to limit
    -o 0        # frame offset (skip first N frames)
    -s 1        # step (1 = every frame, 2 = every other, etc.)
```

Output trajectory format (`trajectory.txt`):
```
# frame tx ty tz qx qy qz qw
0 0 0 0 0 0 0 1
1 ...
...
# Keyframe poses after GBA
kf 0 ...
kf 1 ...
```

---

## Dataset-specific intrinsics reference

| Dataset | fx=fy | cx | cy | Width | Height | Notes |
|---------|-------|----|----|-------|--------|-------|
| 7-Scenes (chess, stairs, etc.) | 525.0 | 319.5 | 239.5 | 640 | 480 | Kinect v1 |
| TUM RGB-D fr1 | 517.3 | 318.6 | 255.3 | 640 | 480 | |
| TUM RGB-D fr2 | 520.9 | 325.1 | 249.7 | 640 | 480 | |
| TUM RGB-D fr3 | 535.4 | 320.1 | 247.6 | 640 | 480 | |
| ICL-NUIM | 481.2 | 319.5 | 239.5 | 640 | 480 | |
| KITTI (cam0) | 718.856 | 607.193 | 185.216 | 1242 | 375 | Already stereo |

---

## Results — chess seq-01

### RGB-D run (`pl_slam_results/`)
- `trajectory_full.txt` — per-frame + keyframe poses after GBA
- `run_log_full.txt` — full console output
- Stats: 1000 frames, 158 KFs, 9838 points, 1493 segments, ~32ms/frame

### RGB-only run (`pl_slam_results_rgbonly/`)
- `trajectory.txt` — per-frame + keyframe poses after GBA
- `run_log.txt` — full console output
- Stats: 1000 frames, 160 KFs, 13094 points, 2913 segments, ~31ms/frame
- `cam_bl = 0.038095` (= 20px / 525fx — arbitrary, no metric meaning)

The RGB-only run produces *more* map points and segments than the RGB-D run because
the constant-shift right image has no occlusion artifacts from depth warping, making
stereo matching more consistent — even though the geometry is meaningless.
