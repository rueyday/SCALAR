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
Status: SHIPPED 2026-12-11 (Ruey: "let's ship this"), with the refit of section 7.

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
best.

## 7. Why L2 beat the latent refit, and the exact alternation (shipped)
`research/studies/refit_converge.py`, `refit_exact.py` (results `evaluation/refit_converge/`, `evaluation/refit_exact/summary.txt`;
150 ScanNet++ pairs + all of space and Spires, 467 pairs).
- The G(2,4) cost is not the problem: Gauss-Newton (LM) on it in the reference frame ties closed-form L2 (420 vs 424 strict,
  +8/-12) and lands at the lowest G(2,4) cost.
- The shipped latent alternation minimised an UPPER BOUND of the G(2,4) cost: its direction term 1 - (u.d_r)^2 drops the
  [z; 1] part of the query span.  The exact distance of a reference vector w to the query span is
  |w_perp|^2 - (w_perp.z_perp + omega)^2 / (1 + |z_perp|^2); with it the cost equals sum (4 - 2 overlap) exactly.
- Exact alternation: both reference basis vectors [d_r; 0] and [y; eta] get latent points a [u; 0] + g [z; 1] (closed form),
  then a g-weighted similarity Procrustes.  Monotone on the true cost, the GT pose is a fixed point (1e-16 on noise-free lines).
  From the RANSAC winner it converges slowly (20 steps 409 < GN 420): an alternation's linear rate.
- From the closed-form L2 pose it is already near the minimum:

| refit (reference frame) | strict | rot<5 | med e_R | med e_s | vs GN strict |
|---|---|---|---|---|---|
| shipped latent, raw frame, 3 steps | 405 | 436 | 1.45 | 2.60% | +11/-26 (p .02) |
| exact alternation from the winner, 20 steps | 409 | 431 | 1.41 | 1.24% | +4/-15 |
| Gauss-Newton on G(2,4) | 420 | 433 | 1.41 | 1.15% | -- |
| closed-form L2 | 424 | 433 | 1.51 | 1.05% | +12/-8 |
| L2 + Gauss-Newton | 422 | 433 | 1.41 | 1.15% | +2/-0 |
| **L2 + 1 exact step (shipped)** | **429** | **437** | 1.38 | 1.04% | +10/-1 (p .01) |
| L2 + 3 exact steps | 426 | 434 | 1.40 | 0.99% | +7/-1 |
| L2 + 10 exact steps | 424 | 432 | 1.41 | 1.06% | +6/-2 |

By cell (L2 + 1 vs GN): ScanNet++ 134 vs 133, space 224 vs 216 (+8/-0), Spires 71 vs 71.

## 8. Shipped solver (2026-12-11)
`solve_sim3(p_q, p_r, prob, topk=300, nsamp=3000, proj_thresh=1.97, skew_min=0.3, seed=0, refit_iters=1)`: C2 hypotheses in
the caller's frame; scoring and refit in the reference frame (c, L = median |q| from the whole reference map); refit = closed-form
L2 + `refit_iters` exact alternating steps; `sx_max` removed.  Presets: thresholds ScanNet++ 1.97, space (cad + flash) 1.965,
Spires 1.987; topk / nsamp kept from the v124 tuning under the old scoring.  numpy / C++ parity 600/600 (worst 4e-12) on real
v124 forwards incl. cell presets; C++ 5.3 vs 4.9 ms median per solve.  The C2 build is saved as
`evaluation/solver_g24norm/_sim3_solver_cpp_c2.so` (`eval_old_solver.py` runs the evaluator with it and its presets).

Real cells (v124, cell presets, 11 seeds, one session; `evaluation/solver_g24norm/compare.txt`), C2 -> shipped:
strict ALL 525 -> 590 (+105/-40, p 7e-8), rot<5 648 -> 696 (+91/-43, p 4e-5); ScanNet++ 449 -> 506 (p 4e-8), rot<5 540 -> 586,
median scale error 3.6 -> 2.5%; Spires 2 -> 6; space cad 18 -> 19, flash_same 25 -> 24, flash_cross 31 -> 35 (space n.s.).
Formulation kept as G(2,4) (Ruey); a normalised angle + foot test tied it on the oracle (old refit).

## 9. Scale-degeneracy pre-filter in the reference frame (rejected again)
`research/studies/scale_gate2.py` -> `evaluation/scale_gate2/summary.txt`: shipped solver, samples FILTERED before solving (no
refill, saves compute), unit-free gates in the reference frame: reference-pair distance h / L, or sigma_min of the reference
(t, s) system.  15% oracle, 1392 pairs, 11 seeds; base = shipped (parity 15312/15312).  Strict ALL base 1294 (scale failures
16 of 1310 rot<5 = 1.2%); h/L >= 0.02 1293 (97% kept), 0.05 1288, 0.1 1287 (88% kept, C++ 4.47 -> 4.09 ms), 0.2 1280 (p .007),
0.5 1267; sigma_min 0.01 1293, 0.05 1284 (p .03), 0.2 1267.  Every gate loses monotonically, mostly rotation successes: with
the reference-frame scoring and the L2 refit on all inliers, scale failures are already rare, and a weak-scale sample can
still carry the right rotation, whose scale the refit fixes.  Compute saved ~8% at h/L 0.1, for -7 strict (n.s.).

## 10. One rank check instead of the skew gate (`research/studies/rank_gate.py` -> `evaluation/rank_gate/summary.txt`)
Two lines = 8 constraints for 7 DOF; the constraint Jacobian loses rank iff the lines are coplanar (parallel or intersecting)
iff omega = d1.m2 + d2.m1 = 0 (checked numerically).  omega is linear in both degeneracies but the conditioning is not (at
omega 1e-3: near-intersecting sigma ratio 5e-4, near-parallel 2e-7).  Checks on both maps, each in its own frame (c, median L),
skew gate off, filtered not refilled; 15% oracle, 1392 pairs, 11 seeds, parity 15312/15312.
Strict ALL (kept share of distinct samples, C++ ms): skew 0.3 (shipped) 1294 (75%, 4.34); rank sigma_min/sigma_max of the 12x7
Jacobian > 1e-4 1293 (96%), **1e-3 1295 (+3/-2; 89%, 4.60)**, 1e-2 1291 (+5/-8; 65%, 3.92), 3e-2 1275, 0.1 1226; |omega|/L >
1e-3 1293 (98%), 1e-2 1292, 3e-2 1291 (83%, 4.45), 0.1 1285, 0.3 1277.  A single rank check TIES the skew gate over two decades
of threshold; the skew gate's 25% rejections are mostly solvable samples.

## 11. Rank check SHIPPED (Ruey: "ship the rank, we'll decide the parameter later")
Shipped definition sigma_min(J) > rank_min ||J||_F (Cholesky of J^T J - rank_min^2 tr I in C++; the sigma_max version needed a
7x7 eigen-solve per sample, 2.5x slower).  Oracle sweep (`evaluation/rank_gate_frob/`): strict skew gate 1294 (75% of samples
kept) vs rank_min 1e-4 1294 (95%), 3e-4 1296, 1e-3 1296 (85%), 3e-3 1292 (74%), 1e-2 1286 (53%), 3e-2 1268.  Real cells (v124,
cell presets, 11 seeds, one session): skew 590 / 696 vs rank 1e-3 589 / 695 (+1/-2) -- identical.  rank_min 3e-3 keeps the skew
gate's share of samples (= its compute); 1e-3 keeps more (~4-12% slower).  rank_min 1e-3 confirmed by Ruey.
