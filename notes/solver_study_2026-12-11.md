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

## 6. Refit under the normalised scoring (running)
`research/studies/refit_ablation.py`: none / shipped latent refit (raw, normalised frame) / closed-form L2 / Gauss-Newton on L2
residuals / Gauss-Newton directly on the G(2,4) projection distance (normalised, raw). Results pending
(`evaluation/refit_ablation/summary.txt`).
