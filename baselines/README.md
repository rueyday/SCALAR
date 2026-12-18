# baselines/ — reproducing the paper's numbers

Our method (ScalePluckerNet + the line-based Sim(3) estimator, in `third_party/ScalePluckerNet`) and every baseline,
on the same pairs, GT poses and success gate. Third-party code stays in `third_party/` (PlueckerNet fork,
TEASER-plusplus); everything here is ours. Protocol details and the reasoning behind each fairness rule:
[PROTOCOL.md](PROTOCOL.md).

```
baselines/
├── eval_matchers_real.py         OUR method on every cell: matcher checkpoint(s) -> shipped solver, paired seeds
├── view_space_registration.py    interactive viewer: reference / query by our pose / query by GT, space pairs
├── solver/
│   ├── solvers.py                the baseline solvers (below)
│   ├── build_clouds.py           real point clouds for the point baselines (SLAM map points vs the reference sensor)
│   ├── run_baselines.py          driver: forward -> run -> report
│   ├── README.md                 the Sim(3) solver: design, ablation table, how to reproduce it
│   ├── solver_table.py           reproduces that table (run / time / table)
│   └── naive/                    naive line RANSAC (C++) for the table's baseline rows
└── matcher/                      the matcher-side comparisons (the "why not PlueckerNet" argument + GraffMatch)
    ├── pluckernet_sem3d.py       PlueckerNet / ScalePluckerNet inference on PlueckerNet's Semantic3D test pairs
    ├── sim3_invariance_test.py   does correspondence quality survive scale / rotation / translation of one cloud?
    ├── graffmatch_sim3.py        GraffMatch (RA-L 2022) lifted to Sim(3) by a scale vote
    └── eval_graffmatch_sim3.py   GraffMatch-Sim(3) on a cached matcher forward
```

## 0. Setup

```bash
git clone --recurse-submodules https://github.com/rueyday/scale-aware-cross-modal-registration
conda activate torch5090          # Python 3.11, PyTorch 2.6 + CUDA, open3d, teaserpp_python, scipy, msgpack
# optional, ~100x faster solver: build the C++ port (command in third_party/ScalePluckerNet/README.md)
```

The cells (pairs, point clouds' sources) come from [`data_prep/`](../data_prep/README.md). The matcher checkpoint is
`third_party/ScalePluckerNet/output/<dataset>/<run>/best_val_checkpoint.pth`.

## 1. Our method

```bash
python baselines/eval_matchers_real.py --ckpt ours=<checkpoint> --seeds 11       # all cells, ~1 h per checkpoint
CELLS=space python baselines/eval_matchers_real.py --ckpt ours=<checkpoint>       # one cell family
```

Every map is capped at a uniform, pair-seeded 4000 raw segments; the solver runs its shipped defaults; each pair's
result is the median over seeds. Compare checkpoints only within ONE run (paired seeds, same session).

## 2. Baselines

| row | function | input |
|---|---|---|
| RANSAC | `ransac_sim3` | OUR matcher's top-K (same correspondences as ours: isolates the solver). PlueckerNet's RANSAC (`third_party/PlueckerNet/lib/ransac_l2l.py`: hemisphere sign canon, 2-line samples, SVD rotation, 6D L2 inlier test, refit on inliers) with its SE(3) translation solve replaced by the Bartoli line-motion Sim(3) solve (Ruey 2026-11-17) |
| TEASER++ (FPFH) | `teaser_fpfh_points` | real point clouds, exactly the authors' FPFH example (one knob: voxel v; normals 2v, FPFH 5v, noise bound v); v a fraction of each cloud's extent (the mono map has no metric scale), scale estimation on |
| 6D line ICP + PCA init [F] | `line_icp_sim3_6d_pca` | both full line maps (PCA start only, 2026-11-17) |
| 3D point ICP + PCA init [F] | `point_icp_sim3_pca` | real point clouds (PCA start only, 2026-11-17) |

[F] = same-extent assumption (initial scale from the two clouds' extent ratio), flagged in every table.
Point clouds: the query is the SLAM map's own sparse points (from the same map as the pair's lines); the reference is
the reference sensor's geometry used directly — laser-mesh vertices (indoor), CAD-mesh vertices or the flash-LiDAR
cloud (space), the TLS cloud (outdoor) — cropped to the area the reference lines cover.

```bash
python baselines/solver/build_clouds.py --procs 3                  # -> evaluation/baseline_clouds/<cell>/<pid>.npz
python baselines/solver/run_baselines.py forward --ckpt <checkpoint> --tag <tag>   # matcher top-1000 (small GPU share)
python baselines/solver/run_baselines.py run --tag <tag> --procs 4 # all methods x all pairs x each grid; resumable
python baselines/solver/run_baselines.py report --tag <tag>        # -> evaluation/baselines/report.{md,json}
```

Each baseline is tuned per cell in its favour and reported at its best configuration on that cell:

| row | grid |
|---|---|
| Ours | shipped solver defaults, seeds 0–4 |
| RANSAC | top-K {200, 300, 1000} × iterations {200, 2000} × L2 threshold {0.05, 0.1, 0.2, 0.5} (maps centred and unit-scaled first; PlueckerNet's own = 200 / 200 / 0.5), seeds 0–2 |
| TEASER++ (FPFH) | voxel {0.02, 0.03, 0.04} × extent |
| 6D line / 3D point ICP + PCA init | 50 iterations, trim {0.6, 0.8}, single start |

Reported per (method, cell): rotation < 5 / 10 / 15 / 20°, strict (rotation < 5° and scale error < 10%), mean and
median rotation / scale error, mean and median centroid error (query centroid by the estimate vs by GT, reference
units and % of the reference diagonal), seconds per pair. Failures count (180°), never dropped. Means are dominated by
blow-ups; read medians and threshold counts. Memory: the run holds ~1.5 GB per worker; the 6D line ICP on 4000-line
outdoor maps is the slowest step (~25 s per pair and config).

Removed rows (and why): LiDAR-VGGT (needs a shared LiDAR-inertial trajectory), Bartoli + PlueckerNet (PlueckerNet is
argued separately, `matcher/`), point ICP from the GT pose (an oracle), TEASER++ on matched-segment midpoints
(midpoints are not corresponding points).

## 3. The PlueckerNet argument (Semantic3D)

```bash
python baselines/matcher/sim3_invariance_test.py --ckpt ours=spn:<checkpoint>   # -> evaluation/invariance/
python baselines/matcher/sim3_invariance_test.py --plot_only
```

- **Data:** PlueckerNet's Semantic3D test pairs: their `semantic3D_valid` split, which their `main_test.py`
  uses as the test set (they release only train/valid). 288 pairs after their 3000-line skip, stored signs.
- **Transform:** cloud 2 only, one axis at a time, the others at identity; on top of each pair's own GT pose.
  - scale `s = 10^L`, L in -2..3, about the origin;
  - rotation 0-180 deg about a random axis (fixed per pair);
  - translation 0-128 cloud radii in a random direction (radius = median foot-point distance from the median).
  Lines are `[m; d]`: `d' = R d`, `m' = s R m + t x d'`. GT matches are unchanged by the transform.
- **Metric:** their top-200 precision (inlier ratio): the 200 highest-scoring associations, `k = min(200, n1 n2)`,
  against the GT matches. Mean over pairs, IQR band. An invariant matcher is flat in all three panels.
- **Models** (`baselines/matcher/pluckernet_sem3d.py`):
  - **PlueckerNet**: their pretrained Semantic3D weights, lines as-is (their protocol): 31.5% at identity,
    matching their own `main_test.py` (30.5% averaged over all 298 pairs with the skipped ones as 0).
  - **Sim(3) PlueckerNet**: their architecture retrained by us on their data with scale 1-10x and 0-90 deg extra
    rotation, lines through the hemisphere sign canon as it was trained (30.1% at identity). The plot shades its
    trained range.
  - **ScalePluckerNet - Semantic3D**: our matcher trained on their Semantic3D train split (v1 encoder, plan loss
    only; `third_party/ScalePluckerNet/output/semantic3D/spn_sem3d_pnsched_mw0`, ep 36), raw lines: 24.1%.
  - **ScalePluckerNet (ours)**: our current matcher, trained on synthetic data ONLY (v116, fsp10 fine-tune of v114;
    best checkpoint at ep 44), zero-shot on Semantic3D: 24.8%.
  - **GraffMatch-Sim(3)** (`graffmatch_sim3.py`, our Sim(3) lift with a scale vote): from scratch, i.e. ALL-TO-ALL
    associations -> CLIPPER, ranked by CLIPPER's membership score. Its cost is quadratic in the n1*n2 associations
    (~2 TB matrix at the 90th-percentile pair, ~450 TB at the largest), so **for GraffMatch only each cloud is
    uniformly capped at 50 lines** (2,500 associations; one call 87 s single-threaded, 5.5 s at 30 lines); the
    top 200 are scored against the FULL GT, so GT matches lost to the cap count against it. The networks are not
    capped.
- **Findings (288 pairs):** both ScalePluckerNets are identical at every one of the 35 sweep points (exactly Sim(3)-invariant
  encoder); the PlueckerNets:

  | | identity | scale 0.1x / 1000x | rotation 90 / 180 deg | translation 2 / 8 radii |
  |---|---|---|---|---|
  | PlueckerNet | 31.5 | 8.4 / 18.3 | 8.8 / 1.5 | 24.6 / 10.2 |
  | Sim(3) PlueckerNet | 30.1 | 15.3 / 30.0 | 28.8 / 14.5 | 17.6 / 5.1 |
  | ScalePluckerNet - Semantic3D | 24.1 | 24.1 / 24.1 | 24.1 / 24.1 | 24.1 / 24.1 |
  | ScalePluckerNet (ours, synthetic only) | 24.8 | 24.8 / 24.8 | 24.8 / 24.8 | 24.8 / 24.8 |

  Both are flat for large upscaling only because PlueckerNet's GroupNorm divides a uniform scale of the moment
  features out once it dominates the layer biases; downscaling drowns the moments in the biases and collapses.
  Rotation breaks just past the trained range; translation breaks beyond ~1 radius for both (neither saw extra
  translation). GraffMatch (3-pair smoke test): flat under scale and rotation, falls with translation (its
  per-pair foot-point shift is origin-dependent).

  PlueckerNet's 31.5% relies on the dataset's stored line signs being consistent between the two clouds; through a
  sign canon (real maps have no consistent signs: 47% of real matches are sign-flipped) it drops to 18.8%.

**GraffMatch was STOPPED (2026-10-30)** and is opt-in (`--ckpt graffmatch=graffmatch`): at the 50-line cap it
ran ~2.9 jobs/min on 14 processes, i.e. ~2.4 days for 288 pairs x 35 points; a profile puts 94% of a call
(527 of 559 s) in CLIPPER's iterative solve on the 2,500 x 2,500 affinity matrix. 244 finished points are kept in
`evaluation/invariance/sim3_invariance_graffmatch_partial.jsonl` (a re-run resumes from them).

## Notes

- ICP basin argument (GT-free): pre-rotate the query by 10 / 20 / 45 / 90° about random axes from the GT pose and
  count ICP successes — ICP needs a start within ~20°; real pairs sit at a median ~135° relative rotation.
- `baselines/solver/solvers.py` labels the line-motion estimator Bartoli-Hartley-Kahl; the CVPR'03 paper is, as far
  as we know, Bartoli & Sturm — check the citation key.
