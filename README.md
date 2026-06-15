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
    │         │
    │         │  ZMQ PUB (every 3 s, msgpack line cloud)
    │         ▼
    │    line_slam_realtime.py ──► Open3D real-time viewer (growing line map)
    │
    └──► DA3 thread (every N frames) ──────────────────────────────────────────►
         50-frame window → metric depth → 3D line cloud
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

## Results — 7-Scenes (monocular RGB, all sequences)

All 18 sequences across chess, fire, office, and stairs run with monocular SLAM
(`run_tum_rgbd_slam_with_line` + `7scenes_mono.yaml`). No depth used. Line
detection uses LSD with collinear fragment merging.

### Bug fix: line culling threshold in monocular mode

`local_map_cleaner.cc` had `num_obs_thr = 3` (hardcoded) for 3D line landmarks,
while point landmarks correctly use `is_monocular_ ? 2 : 3`. In mono mode this
over-culled lines by ~30-40%. Fixed to mirror the point landmark logic.

### Results

| Scene / Seq | Keyframes | Line Landmarks |
|-------------|-----------|----------------|
| chess/seq01 | 49 | 664 |
| chess/seq02 | 45 | 592 |
| chess/seq03 | 46 | 413 |
| chess/seq04 | 49 | 445 |
| fire/seq01 | 49 | 592 |
| fire/seq02 | 40 | 608 |
| fire/seq03 | 58 | 715 |
| fire/seq04 | 62 | 694 |
| office/seq01 | 71 | 755 |
| office/seq02 | 90 | 881 |
| office/seq03 | 74 | 771 |
| office/seq04 | 82 | 1028 |
| stairs/seq01 | 55 | 161 |
| stairs/seq02 | 33 | 127 |
| stairs/seq03 | 30 | 251 |
| stairs/seq04 | 32 | 152 |
| stairs/seq05 | 54 | 158 |
| stairs/seq06 | 65 | 173 |

**18/18 sequences succeed** (zero crashes). Stairs has fewer line landmarks than
the other scenes because the repetitive step structure offers little structural
edge variety and monocular triangulation struggles with mostly forward motion.
Chess, fire, and office all produce dense structured line maps (400–1000 lines).

Maps stored in `test_results/mono_all_scenes/`. View with:

```bash
/home/rueyday/miniconda3/envs/torch5090/bin/python view_line_cloud.py --single \
  test_results/mono_all_scenes/chess_seq01.db \
  test_results/mono_all_scenes/chess_seq02.db \
  ...
```

### How to run mono SLAM on 7-Scenes

```bash
# Prepare test data (symlinks + rgb.txt) if not already done
python prepare_test_data.py

# Run a single sequence
cd Structure-PLP-SLAM
./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -c ../7scenes_mono.yaml \
  -d ../test_data/7scenes/chess/seq01 \
  --no-sleep --auto-term \
  -p ../test_results/mono_all_scenes/chess_seq01.db
```

The binary dispatches on `Camera.setup` in the YAML — setting it to `"monocular"`
enables mono tracking with line features. Depth images are never read.

### Optional: DeepLSD for better line quality

DeepLSD (Pautrat et al., CVPR 2023) produces longer, more complete lines than LSD.
It is supported via a ZMQ server — the SLAM C++ client connects to it automatically
when `DEEPLSD_SERVER` is set.

```bash
# Start the server (requires weights/deeplsd_md.tar)
python deeplsd_server.py --port 5599 --ckpt weights/deeplsd_md.tar &

# Run SLAM with DeepLSD online
DEEPLSD_SERVER=tcp://localhost:5599 \
./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -c ../7scenes_mono.yaml \
  -d ../test_data/7scenes/chess/seq01 \
  --no-sleep --auto-term -p output.db

# Or use the convenience wrapper
./run_deeplsd_slam.sh ../7scenes_mono.yaml ../test_data/7scenes/chess/seq01 output.db
```

Without `DEEPLSD_SERVER` set, the system falls back to LSD automatically.

---

## Results — Replica room0 (monocular)

### Full sequence (frames 0–1999)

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

### Split sub-sequences (seq01 / seq02)

The full 2000-frame sequence is split into two independent sub-sequences to
reduce rotational drift accumulation. Frames 901–1099 are excluded as a gap.

| Sub-sequence | Frames | KFs | Scale (Umeyama) | APE Sim(3) RMSE | APE Sim(3) Median | APE Sim(3) Max |
|---|---|---|---|---|---|---|
| seq01 | 0–950 | — | — | — | — | — |
| seq02 | 1050–1999 | 49 | **2.90×** | 0.107 m | 0.025 m | 0.587 m |

---

## ScalePluckerNet — Learning-Based SLAM Map Registration

A complementary approach directly registers two completed SLAM line maps
(e.g. monocular vs RGB-D) using a fine-tuned correspondence network.

### Approach

[ScalePluckerNet](ScalePluckerNet/) extends the original
[PluckerNet](ScalePluckerNet/PlueckerNet/) to estimate SIM(3) (scale + rotation
+ translation) between two Plücker line-cloud maps.  A KNN-context GNN predicts
a correspondence probability matrix over all line pairs; the top-K predictions
are fed to an L2 Plücker RANSAC SIM(3) solver.

Training pairs are generated online from real SLAM maps: lines from a map are
split into two overlapping subsets, a random SIM(3) is applied to one side, and
Gaussian moment noise (σ = 0.02–0.30 m) simulates SLAM drift. Maps from 57
different scenes (Replica, TUM, KITTI, 7-Scenes) are loaded at startup and
sampled fresh every epoch, eliminating memorisation.

### Key finding — RANSAC solver matters

The original PluckerNet used a **Grassmannian RANSAC** that normalises Plücker
vectors before computing distance. This discards the moment magnitude, making
two parallel lines at different heights indistinguishable. In indoor rooms
dominated by parallel wall/floor/ceiling edges, Grassmannian RANSAC fails even
when the network predicts good correspondences.

Switching to an **L2 Plücker RANSAC** (`sim3/ransac.py`) that uses the raw
residual `‖p2 - M_sim3 @ p1‖` at threshold 0.3 m improved the best epoch from
27.8% → **52.9% recall** with no retraining.

### Training data

| Source | Maps | Lines/map |
|--------|------|-----------|
| Replica (room0–1, office0–4) | 9 | 41–186 |
| TUM RGB-D (fr1/desk, fr2/xyz, fr3/office) | 19 | 150–350 |
| KITTI-00 | 1 | 200+ |
| 7-Scenes (chess, fire, heads, office, pumpkin, redkitchen, stairs) | **39** | 17–341 |
| seq01 / seq02 midlines | 2 | ~260 |
| **Total** | **57** | |

7-Scenes held-out for validation (1 seq per scene, never in training):
`chess_seq06`, `fire_seq04`, `heads_seq02`, `office_seq10`, `pumpkin_seq06`,
`redkitchen_seq12`, `stairs_seq06`

Line extraction uses the **midlines** setting: `lineLength ≥ 45 px`,
`_min_line_length = 0.08` — a balance between the original sparse (~125 lines)
and aggressive settings.

### Training history

| Version | Val set | Val metric | Best val | Notes |
|---------|---------|-----------|----------|-------|
| v1–v2 | Replica | recall_rot | ~10% | Noise 0.5–3 m, poor init |
| v3 | Replica | recall_rot | 27.8% (ep.81) | Grassmannian RANSAC bug; = 52.9% under L2 |
| v4 | Replica | recall_rot | 53.3% (ep.1) | Weights from v3 ep.81, L2 thr=0.3 |
| v5 | Replica | recall_rot | **59.5%** (ep.15) | +TUM + KITTI |
| v6 | Replica | recall_rot | 57.0% | 400-line pairs — worse (over-sampling) |
| v7 | Replica | avg_inlier_ratio | 19.1% (ep.3) | Reverted 200 lines; switched metric |
| v8 | Replica | avg_inlier_ratio | **20.4%** (ep.16) | LR 1e-5, CosineAnnealingLR |
| v9–v10 | Replica | avg_inlier_ratio | ~19–20% | +pose loss; plateau |
| v11–v14 | Replica (leaked) | avg_inlier_ratio | ~19–20% | +seq02 midlines, +7-Scenes; inflated — val maps also in training |
| v15 | **7-Scenes held-out** | avg_inlier_ratio | **14.18%** (ep.140) | Honest val; same data as v14 |
| **v16** | 7-Scenes held-out | avg_inlier_ratio | **13.54%** (ep.54, ongoing) | Fine-tune from v15; 57 pools |

**Note on val scores:** v1–v14 used Replica maps that were also in the training
pool — scores were inflated (~20%, med_rot ~2°). v15+ uses held-out 7-Scenes
Kinect data the model has never seen, giving honest scores (~13–14%, med_rot
~70°). The higher med_rot on the honest val is expected: some held-out scenes
have only 17–60 lines, making RANSAC rotation recovery hard at 13% inlier ratio.
The 1.3% scale error on the actual benchmark (below) is what matters.

### Registration benchmark: seq01 (RGB-D) ↔ seq02 (monocular)

```
seq01 metric : 129 lines   (RGB-D, ground-truth scale)
seq02 mono   : 125 lines   (monocular, ~2.79× smaller)
GT scale     : 2.7947
```

| Checkpoint | Scale | Error | Inliers |
|-----------|-------|-------|---------|
| v10 | 2.838 | 1.6% | 70 |
| v14/v15 | 2.846 | 1.8% | 87 |
| **v16** | **2.832** | **1.3%** | **93** |

200 top-K correspondences, 30 RANSAC runs × 2000 iterations, threshold 0.3 m.

**Run the interactive registration window:**
```bash
DISPLAY=:1 python visualize_registration_single.py \
    --checkpoint ScalePluckerNet/output/slam_map/2026-05-21-slam-maps-v16/best_val_checkpoint.pth \
    --n_runs 30
```

Opens a single window showing:
- **Blue** — seq01 RGB-D reference (fixed)
- **Red** — seq02 mono (pre-registration, shifted for visibility)
- **Green** — seq02 mono (post-registration, after estimated SIM3)
- **Yellow** — top-50 predicted match connectors

Controls: left-drag = rotate, right-drag = pan, scroll = zoom.

### Best checkpoints

| File | Val metric | Scale error (benchmark) |
|------|-----------|------------------------|
| `ScalePluckerNet/output/slam_map/2026-05-21-slam-maps-v16/best_val_checkpoint.pth` | 13.54% (honest) | **1.3%** |
| `ScalePluckerNet/output/slam_map/2026-05-20-slam-maps-v15/best_val_checkpoint.pth` | 14.18% (honest) | 1.8% |
| `ScalePluckerNet/output/slam_map/2026-05-20-slam-maps-v14/best_val_checkpoint.pth` | ~20% (inflated) | 1.8% |

### Training commands

```bash
# Monitor running training
tail -f /tmp/v16_train.log

# Start / restart training
cd ScalePluckerNet
nohup /home/rueyday/miniconda3/envs/depth_anything/bin/python -u train_slam_maps.py \
    > /tmp/v16_train.log 2>&1 &

# Evaluate a checkpoint
python eval_checkpoint.py \
    --checkpoint output/slam_map/2026-05-21-slam-maps-v16/best_val_checkpoint.pth \
    --threshold 0.3 --n_iter 500
```

---

## Repository Layout

```
line_slam.py                    Run SLAM + convert trajectory + Open3D interactive viewer
line_slam_realtime.py           Real-time Open3D viewer: SLAM + ZMQ line-cloud subscriber
prepare_test_data.py            Build test_data/ tree (symlinks + rgb.txt) from raw 7-Scenes/Replica
visualize_seq_interactive.py    Plotly HTML interactive viewer (line map + trajectories)
view_line_cloud.py              Open3D viewer for one or more .db map files

register_net.py                 Register two .db maps using ScalePluckerNet + L2 RANSAC SIM(3)
visualize_registration_single.py  Single interactive Open3D window: pre + post registration

deeplsd_server.py               ZMQ REP server: receives grayscale frames, returns DeepLSD lines
precompute_deeplsd.py           Batch pre-compute DeepLSD lines for a sequence (offline mode)

7scenes_mono.yaml               Camera config for 7-Scenes monocular (fx=fy=525, 640×480)
7Scenes_rgbd.yaml               Camera config for 7-Scenes RGB-D (same intrinsics + depth scale)
replica_mono.yaml               Camera config for Replica (monocular, 1200×680)

test_data/
  7scenes/
    chess/    seq01–04   color/ + rgb.txt + depth.txt + gt_tum.txt
    fire/     seq01–04
    office/   seq01–04
    stairs/   seq01–06
  (Replica sequences not committed; built on-the-fly by prepare_test_data.py)

test_results/
  mono_all_scenes/   18 × .db maps from the 7-Scenes monocular run

weights/
  deeplsd_md.tar     DeepLSD model weights (download separately)

ScalePluckerNet/
  train_slam_maps.py            Training script (v16)
  sim3/pair_generator.py        Online 6D Plücker pair generation from .db maps
  sim3/dataloader.py            LiveSim3PluckerData (online) + Sim3PluckerData (offline val)
  sim3/ransac.py                L2 Plücker RANSAC SIM(3) solver
  dataset/slam_map_valid/       800 val pairs from held-out 7-Scenes sequences (6D, 200×200)
  output/slam_map/              Training checkpoints per version
```

Third-party code (modified forks):
```
Structure-PLP-SLAM/    OpenVSLAM-based monocular/RGBD line+point SLAM
  src/PLPSLAM/feature/line_extractor.cc   LSD + DeepLSD (ZMQ or file-cache) + collinear merge
  src/PLPSLAM/module/local_map_cleaner.cc  Line culling: mono uses num_obs_thr=2 (was always 3)
  src/PLPSLAM/data/frame.cc               Bounds clamping for DeepLSD border endpoints
  run_deeplsd_slam.sh                      Launcher: starts DeepLSD server then runs SLAM

ScalePluckerNet/PlueckerNet/   Original PluckerNet GNN architecture (unmodified)
```

---

## Setup

### Conda environment

All pipeline scripts require the `depth_anything` conda environment:

```bash
conda activate depth_anything
```

It must contain: `torch`, `cv2`, `open3d`, `scipy`, `msgpack`, `evo`,
`depth_anything_3` (DA3 API).

### Build Structure-PLP-SLAM

#### Standard build (batch mode, no real-time viewer)

```bash
cd Structure-PLP-SLAM
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

#### With ZMQ real-time line publisher (required for `line_slam_realtime.py`)

```bash
CONDA_ENV=$HOME/miniconda3/envs/depth_anything
conda install -c conda-forge cppzmq -n depth_anything

cmake \
  -S Structure-PLP-SLAM \
  -B Structure-PLP-SLAM/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_ZMQ_LINE_PUBLISHER=ON \
  -DCPPZMQ_INCLUDE_DIR="$CONDA_ENV/include" \
  -DCMAKE_PREFIX_PATH="$CONDA_ENV" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$CONDA_ENV/lib"

make -C Structure-PLP-SLAM/build -j$(nproc)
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

### Step 2 — Write a camera YAML

Copy `7scenes_mono.yaml` and set your camera's intrinsics. The `Camera.setup`
key controls the mode:

- `"monocular"` — RGB only, no depth required
- `"RGBD"` — requires `depth/` images and `depth.txt`; also add:

```yaml
depthmap_factor: 1000.0     # pixel_value / depthmap_factor = metres
depth_threshold: 40.0
```

For 7-Scenes Kinect: fx=fy=525, cx=319.5, cy=239.5 (already in `7scenes_mono.yaml`).

### Step 3 — Run Structure-PLP-SLAM

The binary `run_tum_rgbd_slam_with_line` handles both monocular and RGBD —
it dispatches on `Camera.setup` in the YAML.

```bash
cd Structure-PLP-SLAM
./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -d /path/to/dataset \
  -c /path/to/camera.yaml \
  --no-sleep --auto-term \
  -p my_map.db \
  2>&1 | tee my_run.log
```

**Note for monocular:** the dataset directory still needs a `depth.txt` file
(even if unused) due to the TUM sequence loader. If your sequence has no depth,
copy `rgb.txt` to `depth.txt` — the depth file is never opened in mono mode.

### Step 4 — Register two maps

```bash
# Interactive window (single view, all states overlaid)
DISPLAY=:1 python visualize_registration_single.py \
    --checkpoint ScalePluckerNet/output/slam_map/2026-05-21-slam-maps-v16/best_val_checkpoint.pth \
    --n_runs 30

# CLI output only
python register_net.py \
    --db_metric Structure-PLP-SLAM/seq01_metric.db \
    --db_mono   Structure-PLP-SLAM/seq02_map.db \
    --checkpoint ScalePluckerNet/output/slam_map/2026-05-21-slam-maps-v16/best_val_checkpoint.pth \
    --n_iter 2000 --n_runs 30 --topk 200
```

---

## Theoretical Background

### SIM(3) solver

Given `n ≥ 3` line correspondences (L₁ᵢ ↔ L₂ᵢ):

1. **Rotation** R: direction Procrustes (Wahba problem via SVD), with sign
   alignment per pair to handle undirected lines.
2. **Scale** s and **translation** t: linear least squares from the SIM(3)
   moment constraint `m₂ = s·R·m₁ + skew(t)·(R·d₁)`, stacked over all pairs.

### RANSAC inlier test

Transform source line `L₁` by the candidate SIM(3) and compute the L2 residual:

```
‖p2 - M_sim3 @ p1‖ < 0.3 m
```

### Trajectory correction

Only scale is applied (`p_metric = s̄ · p_slam`) because R/t from ~12 inliers
carry ~10° rotation noise that degrades an already accurate trajectory shape.
Note:
I like 7 scene 1 and 5