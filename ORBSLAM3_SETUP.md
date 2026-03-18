# ORB-SLAM3 Setup & Usage (Ubuntu 24.04)

## One-time setup

### 1. Install system dependencies

```bash
sudo apt-get install -y \
    build-essential cmake git \
    libeigen3-dev \
    libgl1-mesa-dev libglew-dev libglfw3-dev \
    libboost-dev libboost-thread-dev libboost-filesystem-dev libboost-system-dev \
    libssl-dev \
    xvfb \
    python3 python3-pip
```

### 2. Build everything (Pangolin + ORB-SLAM3)

Run the provided build script from this repo. It handles all compilation and patching for GCC 13 / Ubuntu 24.04:

```bash
bash build_and_run_orbslam3.sh
```

This will:
- Build **Pangolin v0.6** into `~/.local` (no sudo required)
- Clone **ORB-SLAM3** into `~/ORB_SLAM3`
- Apply patches for GCC 13 compatibility (missing `<cstdint>`, `<unistd.h>` headers)
- Build DBoW2, g2o, Sophus, then ORB-SLAM3 itself
- Extract the ORB vocabulary (`ORBvoc.txt`, 139 MB)

Takes ~15 min on a modern machine. Only needed once — subsequent runs skip already-built steps.

---

## Running on the 7-Scenes chess dataset

```bash
cd ~/ORB_SLAM3
export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"

xvfb-run -a ./Examples/Monocular/mono_tum \
    Vocabulary/ORBvoc.txt \
    Examples/Monocular/7scenes_chess_mono.yaml \
    /path/to/chess/seq-01/orbslam3_mono
```

The dataset directory must be prepared first (done automatically by the build script, or manually — see below).

---

## Running on other datasets

### Dataset format required (TUM monocular)

`mono_tum` expects this layout:

```
sequence_dir/
├── rgb/
│   ├── 0.png
│   ├── 1.png
│   └── ...
└── rgb.txt        # one line per frame: <timestamp> rgb/<filename>
```

Example `rgb.txt`:
```
0 rgb/0.png
1 rgb/1.png
2 rgb/2.png
```

### Preparing a 7-Scenes sequence

```bash
python3 prepare.py \
    --seq_dir /path/to/seq-XX \
    --out_dir /path/to/seq-XX/orbslam3_mono
```

This creates the `rgb/` symlinks and `rgb.txt` from the `frame-XXXXXX.color.png` files.

### Preparing a TUM RGB-D sequence

TUM sequences already have `rgb/` and `rgb.txt` — use them directly:

```bash
xvfb-run -a ~/ORB_SLAM3/Examples/Monocular/mono_tum \
    ~/ORB_SLAM3/Vocabulary/ORBvoc.txt \
    YOUR_SETTINGS.yaml \
    /path/to/tum_sequence
```

### Preparing a custom sequence

Create `rgb/` with your images and a `rgb.txt`:

```python
from pathlib import Path
images = sorted(Path("my_frames/").glob("*.png"))
lines = [f"{i} rgb/{f.name}" for i, f in enumerate(images)]
# symlink images into rgb/
rgb = Path("my_sequence/rgb"); rgb.mkdir(parents=True, exist_ok=True)
for f in images:
    (rgb / f.name).symlink_to(f.resolve())
Path("my_sequence/rgb.txt").write_text("\n".join(lines) + "\n")
```

---

## Camera configuration YAML

Copy and edit `Examples/Monocular/7scenes_chess_mono.yaml` for your camera:

```yaml
%YAML:1.0

Camera.type: "PinHole"
Camera.fx: 585.0   # focal length x (pixels)
Camera.fy: 585.0   # focal length y (pixels)
Camera.cx: 320.0   # principal point x
Camera.cy: 240.0   # principal point y
Camera.k1: 0.0     # radial distortion
Camera.k2: 0.0
Camera.p1: 0.0     # tangential distortion
Camera.p2: 0.0
Camera.width:  640
Camera.height: 480
Camera.fps: 30.0
Camera.RGB: 1      # 1=RGB, 0=BGR

ORBextractor.nFeatures:   1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels:     8
ORBextractor.iniThFAST:   20
ORBextractor.minThFAST:   7
```

Common intrinsics:

| Camera | fx / fy | cx / cy |
|--------|---------|---------|
| Kinect v1 (7-Scenes) | 585 / 585 | 320 / 240 |
| TUM fr1 | 517.3 / 516.5 | 318.6 / 255.3 |
| TUM fr2 | 520.9 / 521.0 | 325.1 / 249.7 |
| TUM fr3 | 535.4 / 539.2 | 320.1 / 247.6 |

---

## Outputs

All files are written to `~/ORB_SLAM3/` (the working directory when you run the binary):

| File | Format | Description |
|------|--------|-------------|
| `KeyFrameTrajectory.txt` | TUM | Keyframe poses only |
| `MapPoints.ply` | PLY ASCII | Sparse 3D point cloud |

**TUM trajectory format:** `timestamp tx ty tz qx qy qz qw` (one line per keyframe).

> Note: `SaveTrajectoryTUM` is not supported for monocular mode — use `KeyFrameTrajectory.txt`.

### Load in Python

```python
import numpy as np
import open3d as o3d

# Trajectory
traj = np.loadtxt("/home/rueyday/ORB_SLAM3/KeyFrameTrajectory.txt")
# columns: timestamp, tx, ty, tz, qx, qy, qz, qw

# Point cloud
pcd = o3d.io.read_point_cloud("/home/rueyday/ORB_SLAM3/MapPoints.ply")
print(f"{len(pcd.points)} map points")
o3d.visualization.draw_geometries([pcd])
```

---

## Known issues

- **Segfault on exit** — ORB-SLAM3 has a known destructor bug on Ubuntu 22.04+. Output files are saved before the crash; safe to ignore.
- **`SaveTrajectoryTUM` error** — not supported in monocular mode; only `SaveKeyFrameTrajectoryTUM` works.
- **Tracking loss** — monocular SLAM can lose tracking on fast motion or textureless scenes. Increase `ORBextractor.nFeatures` or reduce `ORBextractor.iniThFAST` to help.
- **Scale ambiguity** — monocular SLAM recovers pose up to an unknown scale factor. Use RGB-D or stereo if metric scale is needed.
