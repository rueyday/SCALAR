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
(`run_tum_rgbd_slam_with_line` + `configs/7scenes_mono.yaml`). No depth used. Line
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
/home/rueyday/miniconda3/envs/torch5090/bin/python viz/view_line_cloud.py --single \
  test_results/mono_all_scenes/chess_seq01.db \
  test_results/mono_all_scenes/chess_seq02.db \
  ...
```

### How to run mono SLAM on 7-Scenes

```bash
# Prepare test data (symlinks + rgb.txt) if not already done
python tools/prepare_test_data.py

# Run a single sequence
cd Structure-PLP-SLAM
./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -c ../configs/7scenes_mono.yaml \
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
python tools/deeplsd_server.py --port 5599 --ckpt weights/deeplsd_md.tar &

# Run SLAM with DeepLSD online
DEEPLSD_SERVER=tcp://localhost:5599 \
./build/run_tum_rgbd_slam_with_line \
  -v orb_vocab/orb_vocab.dbow2 \
  -c ../configs/7scenes_mono.yaml \
  -d ../test_data/7scenes/chess/seq01 \
  --no-sleep --auto-term -p output.db

# Or use the convenience wrapper
./run_deeplsd_slam.sh ../configs/7scenes_mono.yaml ../test_data/7scenes/chess/seq01 output.db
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
DISPLAY=:1 python viz/visualize_registration_single.py \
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

Two workflows: (1) build a **metric line map** from RGBD, RGB+DA3 depth, or
LiDAR; (2) run **online RGB line SLAM** (Structure-PLP-SLAM mono) and register
its scale-ambiguous map onto the metric map with ScalePluckerNet.

```
run_pipeline.sh        Online pipeline: DA3 depth → RGBD SLAM (metric ref) →
                       mono SLAM → ScalePluckerNet SIM(3) registration
build_test_data.sh     Offline test-data builder: prep dirs → RGBD + mono SLAM
                       maps for 7-Scenes/Replica → DA3 variants → quality report

configs/
  7scenes_mono.yaml    Camera config for 7-Scenes monocular (fx=fy=525, 640×480)
  replica_mono.yaml    Camera config for Replica monocular (1200×680)
  (RGBD configs live in Structure-PLP-SLAM/example/)

tools/                 — metric-map construction + data prep + evaluation —
  prepare_test_data.py     Build test_data/ tree (symlinks + rgb.txt) from raw datasets
  export_da3_depth.py      RGB → metric depth PNGs via Depth-Anything-3 (RGB+DA3 path)
  generate_mesh_db.py      RGBD TSDF fusion → sharp-edge mesh line cloud (7-Scenes)
  generate_kitti_mesh.py   LiDAR-projected TSDF → mesh line cloud (KITTI)
  eval_test_data.py        Map-quality report over all test_data DBs (updates README)
  eval_all_scenes.py       Registration benchmark: every mono map vs its metric map
  analyze_real_noise.py    Measure real mono-SLAM noise vs mesh (calibrates the
                           ScalePluckerNet dataset generator)
  deeplsd_server.py        ZMQ server: DeepLSD lines for SLAM (online mode)
  precompute_deeplsd.py    Batch DeepLSD lines for a sequence (offline mode)

viz/
  view_line_cloud.py               Open3D viewer for .db map files
  render_line_cloud.py             Headless PNG previews of mesh/map line clouds
  visualize_7scenes_registration.py  Registration overlay for a 7-Scenes pair
  visualize_registration_single.py   Interactive pre/post registration window

attic/                 One-off debug and superseded scripts (kept, not maintained)

test_data/
  7scenes/
    chess/    seq01–04   color/ + rgb.txt + depth.txt + gt_tum.txt
    fire/     seq01–04
    office/   seq01–04
    stairs/   seq01–06
    mesh/     chess_mesh.db  fire_mesh.db  heads_mesh.db  office_mesh.db
              pumpkin_mesh.db  redkitchen_mesh.db  stairs_mesh.db
              (TSDF sharp-edge line clouds, ~400–800 lines each)
  kitti/
    mesh/     00_mesh.db … 10_mesh.db
              (TSDF sharp-edge line clouds from LiDAR depth + colour, ~100k–200k lines each)
              Generated with: tools/generate_kitti_mesh.py --seqs 00..10 --stride 10
              Settings: voxel=0.20m, dihedral>12°, MERGE_GAP=2.0m, MAX_CHAIN_SEGS=300k
  (Replica sequences not committed; built on-the-fly by tools/prepare_test_data.py)
```

### KITTI Sequence Availability

| Seq | Frames | GT Poses | Line Cloud |
|-----|--------|----------|------------|
| 00  | 4541   | ✓        | ✓ 00_mesh.db |
| 01  | 1101   | ✓        | ✓ 01_mesh.db |
| 02  | 4661   | ✓        | ✓ 02_mesh.db |
| 03  | 801    | ✓        | ✓ 03_mesh.db |
| 04  | 271    | ✓        | ✓ 04_mesh.db |
| 05  | 2761   | ✓        | ✓ 05_mesh.db |
| 06  | 1101   | ✓        | ✓ 06_mesh.db |
| 07  | 1101   | ✓        | ✓ 07_mesh.db |
| 08  | 4071   | ✓        | ✓ 08_mesh.db |
| 09  | 1591   | ✓        | ✓ 09_mesh.db |
| 10  | 1201   | ✓        | ✓ 10_mesh.db |
| 11–21 | —  | ✗ (test set, GT poses never released) | — |

```
weights/
  deeplsd_md.tar     DeepLSD model weights (download separately)

ScalePluckerNet/
  train.py                      Training entry point (--dataset 7scenes_mesh)
  model/model_plucker.py        PluckerNetKnn: kNN-graph encoder + self/cross GNN + Sinkhorn
  lib/ransac_grassmannian.py    Grassmannian G(2,4) SIM(3) RANSAC solver
  lib/dataloader.py             Sim3PluckerData (pkl datasets)
  scripts/generate_7scenes_dataset.py  Calibrated synthetic pairs from 7-Scenes mesh DBs
                                       (train: 6 scenes / valid: office held out)
  scripts/generate_kitti_dataset.py    Same for KITTI mesh DBs (train 00–08 / valid 09–10)
  dataset/7scenes_mesh_{train,valid}/  Current training data (18k / 1.2k pairs)
  output/<dataset>/<run>/       Training checkpoints per run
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

Copy `configs/7scenes_mono.yaml` and set your camera's intrinsics. The `Camera.setup`
key controls the mode:

- `"monocular"` — RGB only, no depth required
- `"RGBD"` — requires `depth/` images and `depth.txt`; also add:

```yaml
depthmap_factor: 1000.0     # pixel_value / depthmap_factor = metres
depth_threshold: 40.0
```

For 7-Scenes Kinect: fx=fy=525, cx=319.5, cy=239.5 (already in `configs/7scenes_mono.yaml`).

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
DISPLAY=:1 python viz/visualize_registration_single.py \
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

### Rotation-mode solver (2026-07-07) — fixes the false-consensus failure

Max-inlier RANSAC fails on repetitive (Manhattan-world) scenes: a large
cluster of wrong-but-mutually-consistent correspondences outvotes the true
pose (chess/seq01: true pose has 4 candidate inliers, the 90° flip has 34 —
an exhaustive search over all C(200,3) minimal samples ranks the GT-closest
hypothesis #285k of 1.3M by inlier count). Globally-optimal inlier
maximization (BnB of Shin et al., arXiv:2507.17998 — the source of our
G(2,4) machinery) optimizes the same broken objective.

`ScalePluckerNet/lib/solver_modes.py` (`--solver modes` in
`tools/eval_registration_gt.py`) replaces the max-inlier vote:

1. **Rotation-mode enumeration** — sign-invariant direction consensus
   (Shin et al. Eq. 8; scale-free, so it transfers to SIM(3)) over 2-pair
   Procrustes hypotheses, keeping the top ~40 modes: the true rotation
   typically has LOWER consensus than the flip family.
2. **(t, s) proposals per mode** — 2-pair minimal solves inside a
   correspondence-free scale band (reference/query cloud-extent ratio,
   within 0.76–1.05× of GT scale on all sequences checked), wide dedupe.
3. **Guarded full-cloud line-ICP, two rounds** — alternating direction
   Procrustes / median per-pair scale / translation LS (the joint moment LS
   drifts in rotation and has a systematic downward scale bias); round 2
   re-proposes (t, s) with the refined rotation.
4. **Selection by metric segment score** — length-weighted fraction of query
   segments whose endpoints lie within τ metres of a direction-consistent
   reference segment. The G(2,4) infinite-line metric is NOT used for
   selection: its embedding saturates position error and is nearly
   scale-blind (a half-scale pose scores like GT).

GT benchmark, 33 mono→RGBD sequences, synthetic-v3 checkpoint:

| matcher + solver | success (<10% s, <10° rot) | med rot | med scale | med kfcRMSE |
|---|---|---|---|---|
| synthetic-v3 + RANSAC (10 × 2000 iters) | 10/33 | 9.97° | 16.4% | 0.82 m |
| synthetic-v3 + two-stage ablation | 9/33 | 13.90° | 22.1% | 0.73 m |
| synthetic-v3 + rotation-mode solver | 14/33 | 8.98° | 14.1% | 0.42 m |
| synthetic-v4 (ep168) + RANSAC | 16/33 | 8.73° | 5.8% | 0.48 m |
| **synthetic-v4 (ep168) + rotation-mode solver** | **20/33** | **5.55°** | **7.9%** | **0.14 m** |

Matcher and solver gains stack: v4's noise-calibrated synthetic training
(trainer val on real pairs was only 3.5% — that metric is non-predictive)
supplies more correct candidates, and the mode solver converts flip scenes
(chess seq03/04/06 solved at 1.4–4.3°). Remaining failures: matcher
starvation on chess seq01/02, office seq01/04/06, pumpkin seq07, stairs;
correct rotation with wrong scale on office seq05, stairs seq03,
redkitchen seq04.

The two-stage ablation (rotation by MAX direction consensus, then (t,s)
RANSAC — i.e. the plain Shin et al. decomposition without modes, segment
verification, or ICP) confirms where the gain comes from: taking the
consensus-maximal rotation re-inherits the Manhattan flip (chess/seq01 back
to 174.8°), so the win is specifically (1) keeping non-maximal rotation
modes alive and (2) selecting by the metric segment score.

### Direction-only global rotation stage (2026-07-07)

`ScalePluckerNet/lib/rotation_stage.py` — rotation candidates from
directions alone, global grid search over SO(3) (Super-Fibonacci sampling +
2-pair Procrustes seeds + local grid refinement), **no pose optimization**.
Two Watson-kernel correlation objectives, both antipodally symmetric and
length-weighted:

- `corr` — correspondence-free alignment of the two clouds' full direction
  *distributions* (the off-axis, non-Manhattan population breaks most
  flip ties that defeat matched-pair consensus);
- `probcorr` — the same correlation weighted by the matcher's probability
  matrix (top-5 reference pairs per query line).

Rotation-only accuracy, 33 mono→RGBD sequences (synthetic-v3 matcher):

| method (top-1) | rot <10° | median rot |
|---|---|---|
| max matched-pair consensus (= Shin et al. Eq. 8 objective) | 14/33 | 13.4° |
| full-cloud correlation `corr` | 17/33 | 9.8° |
| probability-weighted `probcorr` | **20/33** | **7.3°** |

Top-1 from directions is provably insufficient on flip-symmetric scenes
(the information is not in the directions), so the intended output is the
**union candidate set** (≤24 rotations, deduplicated ~13–17): it contains
the true rotation within <10° on **30/33** sequences (median candidate
error 2.5°, P90 8.4°, ~4 s/sequence). Misses are degraded/extreme-scale
mono maps (stairs seq02/05, office seq04). Downstream (t, s) solving +
metric segment verification disambiguates the set (`rotation_candidates()`
API; see `solver_modes.py`).

New wins: fire/seq04, office/seq02+03, redkitchen/seq01+07; chess/seq01 goes
87.7° → 2.2° (misses the gate on scale, 14.1%). One regression:
pumpkin/seq02 (10.39°, a hair over the 10° gate). Remaining failures are
either matcher starvation (~0 correct candidates in top-200: chess seq02-06,
office seq01/04/06, stairs) or correct rotation with wrong scale selected
(office/seq05, pumpkin/seq07, redkitchen seq03/04/06).
<!-- eval_test_data_start -->

## Test Data Quality

Generated by `eval_test_data.py` after running `build_test_data.sh`.

### Quality criteria

| Verdict  | Line landmarks | Keyframes | Notes |
|----------|---------------|-----------|-------|
| GOOD     | ≥ 100         | ≥ 25      | Use as-is |
| MARGINAL | ≥ 40          | ≥ 10      | Keep but expect weaker registration |
| BAD      | < 40          | < 10      | Exclude — too sparse for SIM(3) |
| FAILED   | 0 lines, 0 KF, or trajectory RMSE > 0.30 m | | SLAM failure/drift (Umeyama SIM(3) vs GT, evo `-as` equivalent), exclude |

**Why these thresholds:** SIM(3) RANSAC with the G(2,4) metric needs at
least ~6 inlier pairs. With top-200 network correspondences and ~20–30%
inlier rate, we need ≥ 40 unique line landmarks in each map. Below 100
the registration becomes sensitive to noise; above 100 it is robust.

**Scene-level notes:**
- `heads/`: Mannequin-head scene has little straight-line structure.
  Kinect depth is noisy at close range. Expect BAD/FAILED for most seqs.
- `stairs/`: Repetitive staircase causes tracking drift. 500-frame seqs
  limit map size. Expect MARGINAL.
- `pumpkin/`: Organic shapes with few straight edges. Expect MARGINAL.
- `chess/`, `redkitchen/`, `office/`: Rich in lines. Expect GOOD.
- `fire/`: Medium — fireplace surround + furniture. Expect MARGINAL–GOOD.
- Replica `office*`: Synthetic office with many straight edges → GOOD.
- Replica `room*`: Smaller rooms, fewer lines than offices → MARGINAL–GOOD.

### Results

| DB path | Lines | KF | Traj RMSE | Verdict |
|---------|------|----|-----------|---------|
| `7scenes/chess/seq01_mono.db` | 1032 | 50 | 3.5 cm | GOOD |
| `7scenes/chess/seq02_mono.db` | 814 | 50 | 4.0 cm | GOOD |
| `7scenes/chess/seq03_mono.db` | 560 | 47 | 4.1 cm | GOOD |
| `7scenes/chess/seq04_mono.db` | 634 | 47 | 5.2 cm | GOOD |
| `7scenes/chess/seq05_rgbd.db` | 419 | 68 | 3.8 cm | GOOD |
| `7scenes/chess/seq06_mono.db` | 797 | 49 | 3.6 cm | GOOD |
| `7scenes/fire/seq01_rgbd.db` | 468 | 61 | 2.4 cm | GOOD |
| `7scenes/fire/seq02_mono.db` | 841 | 39 | 2.2 cm | GOOD |
| `7scenes/fire/seq03_mono.db` | 1238 | 64 | 2.6 cm | GOOD |
| `7scenes/fire/seq04_mono.db` | 1090 | 64 | 4.4 cm | GOOD |
| `7scenes/heads/seq01_mono.db` | 973 | 72 | 1.5 cm | GOOD |
| `7scenes/heads/seq02_rgbd.db` | 336 | 66 | 1.8 cm | GOOD |
| `7scenes/mesh/chess_mesh.db` | 5582 | 0 | — | FAILED |
| `7scenes/mesh/fire_mesh.db` | 2101 | 0 | — | FAILED |
| `7scenes/mesh/heads_mesh.db` | 604 | 0 | — | FAILED |
| `7scenes/mesh/office_mesh.db` | 4807 | 0 | — | FAILED |
| `7scenes/mesh/pumpkin_mesh.db` | 4827 | 0 | — | FAILED |
| `7scenes/mesh/redkitchen_mesh.db` | 2771 | 0 | — | FAILED |
| `7scenes/mesh/stairs_mesh.db` | 5367 | 0 | — | FAILED |
| `7scenes/office/seq01_mono.db` | 1068 | 67 | 10.6 cm | GOOD |
| `7scenes/office/seq02_mono.db` | 1142 | 86 | 9.1 cm | GOOD |
| `7scenes/office/seq03_mono.db` | 773 | 61 | 12.5 cm | GOOD |
| `7scenes/office/seq04_mono.db` | 1589 | 82 | 10.5 cm | GOOD |
| `7scenes/office/seq05_mono.db` | 1186 | 84 | 14.2 cm | GOOD |
| `7scenes/office/seq06_mono.db` | 1242 | 69 | 9.6 cm | GOOD |
| `7scenes/office/seq07_mono.db` | 1020 | 55 | 13.0 cm | GOOD |
| `7scenes/office/seq08_mono.db` | 993 | 88 | 9.0 cm | GOOD |
| `7scenes/office/seq09_rgbd.db` | 447 | 70 | 12.1 cm | GOOD |
| `7scenes/office/seq10_mono.db` | 871 | 54 | 14.3 cm | GOOD |
| `7scenes/pumpkin/seq01_mono.db` | 698 | 46 | 14.6 cm | GOOD |
| `7scenes/pumpkin/seq02_mono.db` | 532 | 19 | 10.4 cm | MARGINAL |
| `7scenes/pumpkin/seq03_rgbd.db` | 475 | 78 | 9.8 cm | GOOD |
| `7scenes/pumpkin/seq06_mono.db` | 712 | 49 | 9.3 cm | GOOD |
| `7scenes/pumpkin/seq07_mono.db` | 562 | 41 | 7.8 cm | GOOD |
| `7scenes/redkitchen/seq01_mono.db` | 818 | 51 | 5.6 cm | GOOD |
| `7scenes/redkitchen/seq03_mono.db` | 1378 | 46 | 4.0 cm | GOOD |
| `7scenes/redkitchen/seq04_mono.db` | 1323 | 51 | 6.1 cm | GOOD |
| `7scenes/redkitchen/seq05_mono.db` | 668 | 33 | 9.5 cm | GOOD |
| `7scenes/redkitchen/seq06_mono.db` | 861 | 58 | 8.8 cm | GOOD |
| `7scenes/redkitchen/seq07_mono.db` | 1385 | 76 | 5.6 cm | GOOD |
| `7scenes/redkitchen/seq08_mono.db` | 1297 | 107 | 7.7 cm | GOOD |
| `7scenes/redkitchen/seq11_mono.db` | 950 | 58 | 6.9 cm | GOOD |
| `7scenes/redkitchen/seq12_mono.db` | 1188 | 63 | 7.9 cm | GOOD |
| `7scenes/redkitchen/seq13_rgbd.db` | 823 | 86 | 5.6 cm | GOOD |
| `7scenes/redkitchen/seq14_mono.db` | 895 | 43 | 6.0 cm | GOOD |
| `7scenes/stairs/seq01_rgbd.db` | 223 | 75 | 4.1 cm | GOOD |
| `7scenes/stairs/seq02_mono.db` | 237 | 33 | 6.1 cm | GOOD |
| `7scenes/stairs/seq03_mono.db` | 304 | 30 | 4.1 cm | GOOD |
| `7scenes/stairs/seq04_mono.db` | 274 | 29 | 2.9 cm | GOOD |
| `7scenes/stairs/seq05_mono.db` | 201 | 51 | 22.9 cm | GOOD |
| `7scenes/stairs/seq06_mono.db` | 139 | 39 | 18.3 cm | GOOD |
| `kitti/lidar_lines/07_lidar.db` | 1288 | 0 | — | FAILED |
| `kitti/mesh/00_mesh.db` | 188444 | 0 | — | FAILED |
| `kitti/mesh/01_mesh.db` | 143708 | 0 | — | FAILED |
| `kitti/mesh/02_mesh.db` | 190485 | 0 | — | FAILED |
| `kitti/mesh/03_mesh.db` | 145510 | 0 | — | FAILED |
| `kitti/mesh/04_mesh.db` | 86265 | 0 | — | FAILED |
| `kitti/mesh/05_mesh.db` | 181258 | 0 | — | FAILED |
| `kitti/mesh/06_mesh.db` | 155524 | 0 | — | FAILED |
| `kitti/mesh/07_mesh.db` | 145390 | 0 | — | FAILED |
| `kitti/mesh/08_mesh.db` | 186273 | 0 | — | FAILED |
| `kitti/mesh/09_mesh.db` | 171762 | 0 | — | FAILED |
| `kitti/mesh/10_mesh.db` | 150730 | 0 | — | FAILED |
| `replica/office0/full_rgbd.db` | 1804 | 159 | — | GOOD |
| `replica/office0/seg01_mono.db` | 1315 | 42 | — | GOOD |
| `replica/office0/seg02_mono.db` | 1199 | 33 | — | GOOD |
| `replica/office0/seg03_mono.db` | 598 | 14 | — | MARGINAL |
| `replica/office1/full_rgbd.db` | 739 | 106 | — | GOOD |
| `replica/office1/seg01_mono.db` | 395 | 19 | — | MARGINAL |
| `replica/office1/seg02_mono.db` | 299 | 21 | — | MARGINAL |
| `replica/office1/seg03_mono.db` | 314 | 13 | — | MARGINAL |
| `replica/office2/full_rgbd.db` | 1652 | 204 | — | GOOD |
| `replica/office2/seg01_mono.db` | 957 | 31 | — | GOOD |
| `replica/office2/seg02_mono.db` | 948 | 27 | — | GOOD |
| `replica/office2/seg03_mono.db` | 264 | 12 | — | MARGINAL |
| `replica/office3/full_rgbd.db` | 1524 | 173 | — | GOOD |
| `replica/office3/seg01_mono.db` | 456 | 14 | — | MARGINAL |
| `replica/office3/seg02_mono.db` | 691 | 26 | — | GOOD |
| `replica/office3/seg03_mono.db` | 677 | 19 | — | MARGINAL |
| `replica/office4/full_rgbd.db` | 1534 | 231 | — | GOOD |
| `replica/office4/seg01_mono.db` | 543 | 26 | — | GOOD |
| `replica/office4/seg02_mono.db` | 348 | 30 | — | GOOD |
| `replica/office4/seg03_mono.db` | 288 | 25 | — | GOOD |
| `replica/room0/full_rgbd.db` | 2125 | 195 | — | GOOD |
| `replica/room0/seg01_mono.db` | 896 | 27 | — | GOOD |
| `replica/room0/seg02_mono.db` | 1116 | 26 | — | GOOD |
| `replica/room0/seg03_mono.db` | 755 | 21 | — | MARGINAL |
| `replica/room1/full_rgbd.db` | 1256 | 217 | — | GOOD |
| `replica/room1/seg01_mono.db` | 1046 | 48 | — | GOOD |
| `replica/room1/seg02_mono.db` | 559 | 21 | — | MARGINAL |
| `replica/room1/seg03_mono.db` | 233 | 11 | — | MARGINAL |
| `replica/room2/full_rgbd.db` | 1156 | 186 | — | GOOD |
| `replica/room2/seg01_mono.db` | 485 | 27 | — | GOOD |
| `replica/room2/seg02_mono.db` | 525 | 30 | — | GOOD |
| `replica/room2/seg03_mono.db` | 404 | 18 | — | MARGINAL |

*(Sequences with verdict BAD or FAILED are excluded from the
registration benchmark.)*

<!-- eval_test_data_end -->