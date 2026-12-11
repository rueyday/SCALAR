# Solver study, 2026-12-10 / 11 (TENTATIVE)

All numbers on the 15% GT oracle (`research/studies/unified_ref/oracle15.py` correspondences: GT after the cap + random wrong
matches to 15% inliers), settled cells, 11 paired seeds, median-rotation seed per pair. Strict = rot < 5 deg and scale error < 10%.
Per-pair results live in `evaluation/` (git-ignored).

## 1. C2 family selection (shipped 2026-12-10)
Per 2-line sample both sign families are solved (Kabsch on (d1, d2) and on (d1, -d2), each + its 180-deg twin about the common
normal); only the family with the better 2-line G(2,4) fit is kept -> 2 hypotheses per sample instead of 4.
- Oracle, best config per cell: strict old 4-sign 1159 vs C2 1160 (+14/-13), rot<5 1281 vs 1284.
- Real cells (v124, cell presets): strict 526 vs 525, rot<5 647 vs 648 -- a tie at half the hypotheses (C++ 5.3 vs 11.1 ms / solve).

## 2. 2-line latent update (polish) removed (2026-12-11)
C2 vs C2 + 3 alternating steps per hypothesis, at nsamp 30 / 100 / 300 / 1000 / 3000: rotation identical at every budget; strict
76/77, 582/580, 917/929 (p .10), 1080/1088 (p .22), 1157/1156. The closed form is already the 2-line optimum. Removed from lib, C++
and the binding (numpy / C++ parity 600/600).

## 3. Inlier threshold
Threshold-only re-tune after C2: the current per-cell thresholds are already the best (no change).

## 4. Scale-degeneracy gate (rejected)
Rejecting samples by sigma_min of the (t, s) system, sigma_min / sigma_max, or the distance between the two lines trades scale
failures for rotation failures; none beats no gate.

## 5. Inlier scoring
G(2,4) overlap test with the POSITION normalised: feet measured from the reference map's least-squares centre c and divided by
L = median |q| over the reference lines (kappa 1, threshold per cell). Matcher input untouched; c and L come from the reference only.

| cell | shipped G(2,4) (feet from origin) | median-normalised | best threshold |
|---|---|---|---|
| ScanNet++ (448-pair random subset) | 362 | 386 (+35/-11, p .001) | 1.97 (1.965-1.984 all 379-383) |
| space (266) | 206 | 211 | 1.965 |
| Spires (79, gate 0.05) | 58 | 66 | 1.987 |

Other arms: L = rms |q| 389 / 211 / 67; L = max |q| loses on space (199); angle + foot (10 deg / 10% of max |q|) 396 on ScanNet++.
Rejected: per-solve percentile (adaptive) threshold -- cell-dependent optimum, space 166-188.
Cost: per test ours is the most expensive, but scoring is <= 15% of a solve end to end.
Shin et al., ICCV 2025 ("Registration beyond Points") use the same [b; 1] / sqrt(1 + |b|^2) embedding but count inliers on
direction only; offsets enter only a least-squares translation step; rigid only.
Status: preferred by Ruey (median, per-cell threshold); NOT yet in the solver.

## 6. Refit under the normalised scoring
`research/studies/refit_ablation.py` (results `evaluation/refit_ablation/summary.txt`): same winner and fixed inlier set
(median-normalised scoring, per-cell threshold), only the refit differs. Strict / rot<5, wins/losses vs the shipped refit;
median scale error on the pairs every arm solves.

| refit | ScanNet++ (432) | space (245) | Spires (75) | ALL strict / rot<5 | vs shipped | e_s ScanNet++ | ms |
|---|---|---|---|---|---|---|---|
| none | 355 | 181 | 63 | 599 / 670 | +16/-80 | 2.58% | 0.05 |
| shipped latent, raw frame | 386 | 211 | 66 | 663 / 710 | -- | 2.45% | 0.5 |
| latent, normalised frame | 391 | 213 | 68 | 672 / 713 | +19/-10 (p .14) | 1.83% | 0.3 |
| **closed-form L2** (Kabsch on directions, (t,s) LS on moments, normalised) | 403 | 223 | 68 | **694 / 706** | +44/-13 (p < 1e-3) | 0.86% | 0.2 |
| Gauss-Newton on L2 (dir + normalised foot) | 406 | 221 | 71 | **698 / 710** | +49/-14 (p < 1e-3) | 0.90% | 0.8 |
| Gauss-Newton on G(2,4), normalised | 402 | 216 | 71 | 689 / 706 | +40/-14 (p .001) | 0.82% | 1.3-1.8 |
| Gauss-Newton on G(2,4), raw frame | 348 | 215 | 35 | 598 / 678 | +25/-90 | 3.21% | 2 |

Rotation (rot<5) is the same for every refit; the gain is SCALE precision (strict fails were scale > 10%). The normalised frame
is what matters (raw-frame Gauss-Newton collapses on Spires). The closed-form L2 refit is the cheapest and within noise of the
best. Status: tentative, not in the solver.
