# Scale-Aware Cross-Modal Registration

Sim(3) registration of 3D line maps across sensor modalities from line geometry alone: a monocular SLAM line map
(unknown scale) onto a metric reference map (laser mesh / TLS / CAD / flash LiDAR). Two components:

- **ScalePluckerNet**: a Plücker line-cloud matcher, exactly invariant to Sim(3) and to each line's sign, trained
  only on synthetic pairs;
- **a line-based Sim(3) estimator**: 2-line propose-and-verify scored by whole-map G(2,4) inliers. On repetitive
  structure, consensus maximization returns a confidently wrong pose; whole-map scoring is what overcomes it.

Project page: <https://rueyday.github.io/scale-aware-cross-modal-registration/>. Paper: ICRA 2027 submission.

## What is in this repository

| | folder | for |
|---|---|---|
| 1 | [`docs/`](docs/) | the **project page** (GitHub Pages serves this folder) |
| 2 | [`baselines/`](baselines/README.md) | **reproducing the results**: our method and every baseline on the three cells, the Sim(3) invariance test against PlueckerNet — with step-by-step commands |
| 3 | [`data_prep/`](data_prep/README.md) | **the data pipeline** that builds the three evaluation cells: `indoor/` (ScanNet++), `outdoor/` (Oxford Spires), `space/` (SISIFOS spacecraft), `common/` |

The method itself — matcher, Sim(3) solver (numpy + C++), training code and synthetic generator — is the
[ScalePluckerNet](https://github.com/rueyday/ScalePluckerNet) submodule (`third_party/ScalePluckerNet/`, own README):
Plücker line clouds in, `(R, t, s)` out.

```
docs/          project page
baselines/     eval_matchers_real.py (ours), solver/ (baselines + driver), matcher/ (PlueckerNet argument), PROTOCOL.md
data_prep/     common/  indoor/  outdoor/  space/   + README (the pipeline, step by step)
research/      training runs, analyses, studies, figures (not needed to reproduce the tables)
notes/         paper content bank, paper plan, literature
third_party/   ScalePluckerNet (the method), Structure-PLP-SLAM (query maps), PlueckerNet (frozen fork), TEASER-plusplus
weights/       DeepLSD weights (indoor reference rendering)
test_data/  evaluation/   cells, caches, results (git-ignored, ~180 GB)
```

```bash
git clone --recurse-submodules https://github.com/rueyday/scale-aware-cross-modal-registration
conda activate torch5090        # Python 3.11, PyTorch 2.6, CUDA
python third_party/ScalePluckerNet/registration.py query.npy reference.npy --ckpt <ckpt>   # register one pair
```

## The three cells

| cell | reference → query | pairs |
|---|---|---|
| indoor (ScanNet++) | crease lines of the laser mesh → Structure-PLP-SLAM mono (phone video; maps over 3200 lines split in time) | 1129 |
| outdoor (Oxford Spires) | TLS crease lines in a corridor around the walk → mono submaps (≤ 3200 lines; query-map accuracy gate 0.05) | 79 |
| space (SISIFOS) | CAD model, or an ICP-stitched flash-LiDAR map of the same / another pass → mono on rendered video (target masked by motion segmentation; gate 0.3) | 54 / 53 / 159 |

**Protocol.** Every raw segment is a line (no merging of query maps); each map is a uniform, pair-seeded sample of
4000 lines (ScanNet++ 3200). The matcher runs once per pair, the solver with its per-cell preset over 11 seeds, and
each pair reports its median-rotation seed. Metrics: rotation error < 5 / 10 / 15 / 20°, **strict** = rotation < 5° and scale
error < 10%, median rotation / scale / translation error. Numbers move by a few pairs between sessions (GPU numerics),
so comparisons are made within one session with paired seeds.

Results are written under `evaluation/` (`evaluation/baselines/report.md`, `evaluation/invariance/`); never overwrite
a reported run — write new runs to new subdirectories.
