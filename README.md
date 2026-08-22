# SCALAR — Scale-Consistent Alignment of Lines Across Representations

Sim(3) registration of 3D line maps across sensor modalities: monocular SLAM
maps (arbitrary scale) onto RGB-D or LiDAR metric maps, from line geometry
alone. Two components: **ScalePluckerNet** (scale-invariant Plücker line
matcher, trained on fully synthetic SLAM-calibrated data) and a **line-based
Sim(3) estimator** (propose-and-verify; replaces consensus maximization,
which provably fails on repetitive structure).

- Paper: `paper/main.tex` (ICRA 2027 submission)
- Method / theory / results: <https://rueyday.github.io/scale-aware-cross-modal-registration/> (source in `docs/`)

## Two repositories

| | What it is | Use it to |
|---|---|---|
| **[ScalePluckerNet](https://github.com/rueyday/ScalePluckerNet)** (`third_party/ScalePluckerNet/`, submodule) | **The method** — the matcher network + the `Sim3Solver` in `lib/sim3_solver.py`, self-contained. | Clone it standalone and register your own line maps / drop the solver into your project. Its own README has install + a 3-line Python API. |
| **SCALAR** (this repo) | **The reproduction harness** — benchmark data, GT, and all runner/baseline scripts. | Reproduce the paper's 7-Scenes and KITTI numbers, and run the baselines. |

So: **want the algorithm → clone ScalePluckerNet. Want to reproduce the paper → use this repo** (it pulls ScalePluckerNet in as a submodule).

```bash
git clone --recurse-submodules https://github.com/rueyday/scale-aware-cross-modal-registration
```

*(The pre-2026-07 README — the Depth-Anything-v3 online scale-recovery era —
is archived at `attic/README_pre_reorg_2026-07-18.md`.)*

## Layout

```
third_party/
  ScalePluckerNet/     the method: matcher + Sim(3) solver (lib/sim3_solver.py) — own repo/README
  Structure-PLP-SLAM/  line SLAM (OpenVSLAM-based fork; builds the line maps)
tools/                 reproduction: eval/benchmark runners + data-building scripts (see below)
viz/                   visualization scripts (headless-safe)
configs/               SLAM configs (7scenes/replica/kitti mono + RGB-D)
test_data/             7-Scenes / KITTI / Replica maps, GT files, gt_corr sets
paper/                 ICRA 2027 LaTeX source
results/               kept experiment artifacts (never overwrite — version)
output/                run logs of long jobs
attic/                 superseded code, old maps, archived experiments,
                       and one-off diagnostics (attic/tools_diagnostics/)
weights/               downloaded third-party model weights (DeepLSD checkpoints)
build_test_data.sh     rebuild the test_data tree from raw datasets
run_pipeline.sh        legacy online-pipeline launcher (DA3 era)
```

## The benchmark (7-Scenes, 37 pairs)

seq01 of every scene = RGB-D reference map; all other 39 sequences = mono
queries; two gates (evo trajectory APE ≤ 0.15 m, ≥ 50 GT correspondences)
drop stairs/seq05+06. GT Sim(3) via Umeyama alignment of keyframes to GT
trajectories. GT correspondence sets in `test_data/7scenes/gt_corr/`.

## Reproducing the paper

All runners take a checkpoint; `EVAL_CPU=1` runs on CPU while the GPU is busy.
The shipped checkpoint is
`third_party/ScalePluckerNet/output/synthetic_v6/synthetic_v6/snap_ep8.pth`.

```bash
CKPT=third_party/ScalePluckerNet/output/synthetic_v6/synthetic_v6/snap_ep8.pth

# --- our method ---------------------------------------------------------
# 7-Scenes registration (shipped = 'unified'; also: corrfree | arb | m_* ablations)
python tools/bench_sim3_solver.py $CKPT unified
# matcher quality vs GT correspondences (P@200 + downstream success)
python tools/eval_matcher_gt.py   $CKPT ours
# KITTI LiDAR -> camera
python tools/eval_kitti_sim3solver.py $CKPT --seqs 06,07 --query camlines --ref lidarv3 --matcher v4
# KITTI submap localization stress test (25% scrambled quarters)
python tools/eval_kitti_submap.py $CKPT --seqs 07,06 [--pcm_band]

# --- baselines (scripted here) ------------------------------------------
python tools/eval_matcher_gt.py   nn                    # mutual-NN Plücker matcher
python tools/bench_sim3_solver.py $CKPT corrfree        # correspondence-free geometry (prob ignored)
python third_party/ScalePluckerNet/register.py --ransac \
       --db_src <mono.db> --db_tgt <metric.db> --checkpoint $CKPT   # classical max-inlier RANSAC

# trajectory QC figures (evo, z-flip aware)
python tools/qc_7scenes_traj_evo.py
```

The additional paper baselines that rely on **external** systems — TEASER++,
HLoc+Umeyama, ORB-SLAM3 multi-session, PlückerNet-SE3, GraffMatch — are
described in `paper/main.tex` but are not scripted in this repo (they require
those third-party tools; the scripts above are the ones reproducible from
SCALAR alone).

`tools/` also holds the data-building scripts (`build_*`, `generate_kitti_*`,
`rebuild_test_maps*`, `prepare_test_data.py`, `export_*`, `precompute_deeplsd.py`)
used to regenerate `test_data/` from raw datasets via `build_test_data.sh`.
One-off diagnostics live in `attic/tools_diagnostics/`.

**Measurement protocol**: benchmark outcomes are sensitive to sub-ULP GPU
numerics in the matcher forward pass and do NOT reproduce bit-exactly
across sessions (±few/37). Any A/B claim must compare runs from the same
session on the same device; paper tables are filled from single
measurement windows (see `output/*.log` provenance comments in
`paper/main.tex`).

## Current shipped configuration

- Checkpoint: `third_party/ScalePluckerNet/output/synthetic_v6/synthetic_v6/snap_ep8.pth`
- Solver: bare `register(prob)` defaults (matcher-only; arbitration and
  `pcm_scale_band` are opt-in variants)
- 7-Scenes: 20/37 @5°, 25/37 @10° · KITTI 07: 1.5°/5.4%/2.4 m (matcher win)

### Work in progress (not the shipped numbers)

- **v18 (KITTI-mono recalibration):** a from-scratch model trained on a
  generator recalibrated to the real KITTI mono→LiDAR regime (scale 8–40,
  2–8% overlap). Early results (mid-training) show improved **scale** recovery
  on KITTI mono→LiDAR pairs (e.g. seq10 s-err 7.3%→1.8%) versus the shipped
  model; 7-Scenes is being watched for regression. The v6 checkpoint above
  remains the certified/shipped model until v18 is proven on the paper protocol.

## Results policy

Everything under `results/` is kept for the paper — never overwrite; write
new runs to new subdirectories or with version suffixes.
