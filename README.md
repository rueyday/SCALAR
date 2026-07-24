# SCALAR — Scale-Consistent Alignment of Lines Across Representations

Sim(3) registration of 3D line maps across sensor modalities: monocular SLAM
maps (arbitrary scale) onto RGB-D or LiDAR metric maps, from line geometry
alone. Two components: **ScalePluckerNet** (scale-invariant Plücker line
matcher, trained on fully synthetic SLAM-calibrated data) and a **line-based
Sim(3) estimator** (propose-and-verify; replaces consensus maximization,
which provably fails on repetitive structure).

- Paper: `paper/main.tex` (ICRA 2027 submission)
- Method / theory / results: <https://rueyday.github.io/scale-aware-cross-modal-registration/> (source in `docs/`)
- Matcher + solver codebase: `third_party/ScalePluckerNet/` (own README)

*(The pre-2026-07 README — the Depth-Anything-v3 online scale-recovery era —
is archived at `attic/README_pre_reorg_2026-07-18.md`.)*

## Layout

```
third_party/
  ScalePluckerNet/     matcher + Sim(3) solver (lib/sim3_solver.py) + docs site
  Structure-PLP-SLAM/  line SLAM (OpenVSLAM-based fork; builds the line maps)
tools/                 benchmark + evaluation + dataset-building scripts
viz/                   visualization scripts (headless-safe)
configs/               SLAM configs (7scenes/replica/kitti mono + RGB-D)
test_data/             7-Scenes / KITTI / Replica maps, GT files, gt_corr sets
paper/                 ICRA 2027 LaTeX source
results/               kept experiment artifacts (never overwrite — version)
output/                run logs of long jobs
attic/                 superseded code, old maps, archived experiments
build_test_data.sh     rebuild the test_data tree from raw datasets
run_pipeline.sh        legacy online-pipeline launcher (DA3 era)
```

Note: `ScalePluckerNet` and `Structure-PLP-SLAM` at the repo root are
transitional symlinks into `third_party/` (kept while long-running jobs and
older notes reference the old paths; they are git-ignored).

## The benchmark (7-Scenes, 37 pairs)

seq01 of every scene = RGB-D reference map; all other 39 sequences = mono
queries; two gates (evo trajectory APE ≤ 0.15 m, ≥ 50 GT correspondences)
drop stairs/seq05+06. GT Sim(3) via Umeyama alignment of keyframes to GT
trajectories. GT correspondence sets in `test_data/7scenes/gt_corr/`.

```bash
# main benchmark (variants: unified=shipped | corrfree | arb | m_* ablations)
python tools/bench_sim3_solver.py <ckpt> unified

# matcher quality (P@200 vs GT correspondences + downstream success)
python tools/eval_matcher_gt.py <ckpt> <tag>

# KITTI LiDAR -> camera (full maps)
python tools/eval_kitti_sim3solver.py <ckpt> --seqs 06,07 \
    --query camlines --ref lidarv3 --matcher v4

# KITTI submap localization stress test (25% scrambled quarters)
python tools/eval_kitti_submap.py <ckpt> --seqs 07,06 [--pcm_band]

# trajectory QC figures (evo, z-flip aware)
python tools/qc_7scenes_traj_evo.py
```

Set `EVAL_CPU=1` to run bench/KITTI evals on CPU while the GPU is busy.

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

## Results policy

Everything under `results/` is kept for the paper — never overwrite; write
new runs to new subdirectories or with version suffixes.
