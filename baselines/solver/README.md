# Sim(3) line solver: design and ablation

The registration estimator of this repo (`third_party/ScalePluckerNet/lib/sim3_solver.py::solve_sim3`, C++ port
`third_party/ScalePluckerNet/cpp/sim3_solver.hpp`) and the table that justifies each of its parts. Everything needed to
rebuild and reproduce the table is in this folder.

## The solver

```
solve_sim3(p_q, p_r, prob, topk=600, nsamp=3000, proj_thresh=1.97, seed=0, refit_iters=2, certify=False)
```
Plücker lines `[m; d]` (moment first), `d' = R d`, `m' = s R m + t x d'`, `[m; d] ~ [-m; -d]`.

1. **Candidates**: the top-`topk` matcher scores, many-to-many.
2. **Skew 2-line samples**: `nsamp` random pairs of candidates that are skew in both maps (in each map's own frame:
   `|d1 x d2|^2 > 1e-18` and line distance `|d1.m2 + d2.m1| / |d1 x d2| > 1e-9`), drawn with numpy
   `default_rng(seed)` in rounds of `nsamp` (at most 4) and kept in draw order. Two lines give 8 constraints for 7 DOF;
   only coplanar pairs are degenerate (parallel: slide + spin free; intersecting: scaling about the meeting point free).
3. **2-line solve**: closed-form Kabsch on `(d1, d2)` and `(d1, -d2)`, each plus its 180-degree twin about the reference
   common normal (`F = 2 n n^T - I`), `(t, s)` from the 4x4 normal equations of `m_r = s R m_q + t x R d_q` (Schur
   complement, ridge 1e-9). Only hypotheses with **s > 0** are kept -- this alone picks the sign family (below).
4. **Selection**: the hypothesis with the most **G(2,4) inliers** wins (`||Yq^T Yr||_F^2 > proj_thresh`, first on ties).
5. **Refit**: closed-form L2 on the winner's inliers (Kabsch on sign-aligned directions, `(t, s)` least squares), then
   `refit_iters` rounds of (re-collect the inliers under the current pose, one **exact** alternating step on their
   G(2,4) cost: closed-form blocks, monotone, the true pose a fixed point).
6. **Certificate** (`certify=True`, numpy only): `sigma_min` of the 7-DOF Sim(3) line Jacobian over the final inliers;
   `ok = sigma_min >= CERT_MIN`. Post-hoc: the pose is unchanged.

Steps 3-6 are measured in the **reference frame**: positions from the reference map's least-squares centre c (the point
closest to all its lines), divided by L = the median distance of its lines from c. Both come from the reference map
alone; the matcher input is never normalised. One scale check everywhere: an estimate is accepted iff s > 0. No scale
prior, no clamp. Per-cell `proj_thresh` presets live in `registration.SOLVER_PRESETS` (ScanNet++ 1.97, space 1.965,
Spires 1.987).

## The table

Sim(3) from ground-truth correspondences at a **5% inlier rate**: per pair, 600 candidates (30 correct + 570 random
wrong ones), 3000 samples, 11 seeds. Settled cells: ScanNet++ 1072, Oxford Spires 75, space 245 pairs (pairs with < 3
GT correspondences dropped). **strict** = e_R < 5 deg, e_s < 10% and e_t < 5% of the reference bounding-box diagonal
(per pair, the median-rotation seed). Errors: median / mean over pairs (capped at 180 deg / 100%). Time: C++ per solve,
one core.

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="5">ScanNet++ (1072 pairs)</th><th colspan="5">Spires (75 pairs)</th><th colspan="5">Space (245 pairs)</th></tr>
<tr><th>strict (%)</th><th>e<sub>R</sub> (°)</th><th>e<sub>t</sub> (% diag)</th><th>e<sub>s</sub> (%)</th><th>ms</th><th>strict (%)</th><th>e<sub>R</sub> (°)</th><th>e<sub>t</sub> (% diag)</th><th>e<sub>s</sub> (%)</th><th>ms</th><th>strict (%)</th><th>e<sub>R</sub> (°)</th><th>e<sub>t</sub> (% diag)</th><th>e<sub>s</sub> (%)</th><th>ms</th></tr>
</thead>
<tbody>
<tr><td>Naive RANSAC</td><td>88.2</td><td>2.24 / 7.5</td><td>1.32 / 3.4</td><td>1.79 / 6.1</td><td>25.5</td><td>70.7</td><td>2.06 / 20.7</td><td>1.26 / 5.7</td><td>1.06 / 14.3</td><td>22.4</td><td>61.2</td><td>2.11 / 21.1</td><td>3.71 / 18.8</td><td>1.72 / 17.6</td><td>17.3</td></tr>
<tr><td>+ s > 0</td><td>88.6</td><td>2.23 / 6.9</td><td>1.32 / 3.1</td><td>1.77 / 5.4</td><td>13.1</td><td>80.0</td><td>2.04 / 14.2</td><td>1.19 / 4.6</td><td>0.97 / 10.1</td><td>11.6</td><td>61.2</td><td>2.07 / 18.0</td><td>3.71 / 17.3</td><td>1.71 / 13.2</td><td>9.0</td></tr>
<tr><td>+ G(2,4) inliers</td><td>89.8</td><td>2.40 / 6.4</td><td>1.25 / 3.2</td><td>1.66 / 4.9</td><td>4.6</td><td>85.3</td><td>1.79 / 5.8</td><td>1.06 / 3.0</td><td>0.87 / 5.5</td><td>4.5</td><td>63.3</td><td>2.19 / 17.4</td><td>3.88 / 15.8</td><td>1.66 / 10.4</td><td>3.4</td></tr>
<tr><td>+ G(2,4) GN</td><td>92.1</td><td>1.77 / 6.4</td><td>1.10 / 2.7</td><td>1.75 / 5.4</td><td>6.7</td><td>90.7</td><td>1.32 / 4.2</td><td>0.64 / 2.7</td><td>0.83 / 4.8</td><td>5.9</td><td>66.5</td><td>1.71 / 14.3</td><td>3.20 / 14.5</td><td>1.71 / 9.9</td><td>4.7</td></tr>
<tr><td>Ours</td><td>91.5</td><td>1.78 / 6.4</td><td>1.08 / 2.8</td><td>1.66 / 5.6</td><td>5.0</td><td>90.7</td><td>1.30 / 5.2</td><td>0.91 / 3.0</td><td>1.00 / 5.3</td><td>4.5</td><td>68.6</td><td>1.81 / 14.3</td><td>3.17 / 14.1</td><td>1.49 / 9.4</td><td>3.0</td></tr>
<tr><td>Ours + certify</td><td>95.7 (95% cert.)</td><td>1.73 / 2.4</td><td>1.04 / 1.5</td><td>1.56 / 2.6</td><td>5.1</td><td>94.4 (96% cert.)</td><td>1.28 / 3.3</td><td>0.88 / 2.0</td><td>0.93 / 3.0</td><td>4.5</td><td>78.4 (87% cert.)</td><td>1.59 / 3.7</td><td>2.83 / 5.6</td><td>1.33 / 2.5</td><td>3.4</td></tr>
</tbody>
</table>

Thresholds are tuned per cell with one rule for every row (best strict on these pairs, an upper bound for each row):
L2 0.27 / 0.17 / 0.27 (Naive RANSAC shares + s > 0's); G(2,4) inliers 1.965 / 1.975 / 1.965; GN 1.95 / 1.98 / 1.98;
Ours 1.95 / 1.975 / 1.98; CERT_MIN 0.65 / 0.45 / 0.5 (largest value rejecting at most 1% of the strict poses).

Paired strict (%; brackets vs the row above: pairs solved only by that row / only by the row above, sign test):

| cell | Naive RANSAC | + s > 0 | + G(2,4) inliers | + G(2,4) GN | Ours |
|---|---|---|---|---|---|
| ScanNet++ | 88.2 | 88.6 (+6 / -1, p 0.12) | 89.8 (+45 / -32, p 0.17) | 92.1 (+46 / -22, p 0.0049) | 91.5 (+7 / -13, p 0.26) |
| Spires | 70.7 | 80.0 (+7 / -0, p 0.016) | 85.3 (+7 / -3, p 0.34) | 90.7 (+5 / -1, p 0.22) | 90.7 (+1 / -1, p 1) |
| Space | 61.2 | 61.2 (+1 / -1, p 1) | 63.3 (+16 / -11, p 0.44) | 66.5 (+22 / -14, p 0.24) | 68.6 (+14 / -9, p 0.4) |
| All | 82.5 | 83.3 (+14 / -2, p 0.0042) | 84.9 (+68 / -46, p 0.049) | 87.5 (+73 / -37, p 0.00077) | 87.4 (+22 / -23, p 1) |

### Rows (cumulative)

| row | what changes |
|---|---|
| Naive RANSAC | `naive/` (C++): per sample all 4 sign hypotheses (our 2-line solve), **6D Plücker L2** inliers (sign-blind), L2 refit; each map in its own normalised frame (mean foot point, unit RMS radius); no s > 0 test |
| + s > 0 | hypotheses and refit with s <= 0 dropped |
| + G(2,4) inliers | the shipped solver with `refit_iters=0` (L2 refit only): G(2,4) scoring in the reference frame |
| + G(2,4) GN | the same + 2 rounds of (re-collect inliers, Levenberg-Marquardt on the G(2,4) cost, numerical Jacobian, <= 10 iterations; numpy step, time = our C++ + the numpy step) |
| Ours | the shipped solver: L2 refit + 2 rounds of (re-collect inliers, one exact G(2,4) step) |
| Ours + certify | Ours, strict among the certified poses (share certified in brackets) |

Every row gets the same 3000 skew samples per seed (`lib._samples`), so the rows differ only in what the table says.

### Reading it

- **s > 0** halves the time (half the hypotheses) and removes the wrong-family poses (Spires 70.7 -> 80.0%).
- **G(2,4) inliers** are 3x faster again than L2 (the C++ count shortcuts below) and more accurate (+68 / -46).
- **Refinement on G(2,4)** is where the remaining precision is: GN and Ours are a tie (87.5 vs 87.4%, +22 / -23), Ours
  1.3-1.7 ms faster with nothing to tune (no damping, no step size, no iteration cap).
- **Certify** keeps 87-96% of the poses and raises strict to 95.7 / 94.4 / 78.4%: it flags the failures, it does not
  re-solve them.

## Design findings (why the solver looks like this)

Numbers below are from the development studies (GT oracle = GT correspondences + random wrong ones; "real" = the
ScalePluckerNet matcher on the settled cells, 11 paired seeds, one session).

- **s > 0 picks the sign family.** For skew lines the reciprocal product `w = d1.m2 + d2.m1` (= +-|d1 x d2| h) scales by
  s under a similarity, and flipping one line's sign negates it, so the wrong family can only fit with s < 0. Measured:
  one family left on every one of 266k samples (oracle + real). An earlier family rule (pick the family with the better
  2-line G(2,4) fit) gave bit-identical poses and was removed. A `sign(d1.d2)` rule is wrong near 90 degrees, where
  Manhattan scenes put most samples.
- **The 2-line s > 0 test is essential**: removing it dropped the 10% oracle 1297 -> 1279 strict and real v156 / v150
  587 / 609 -> 519 / 545 (p <= .001) -- a negative-scale twin otherwise wins.
- **No sample-quality test.** A rank check (sigma_min of the 12 x 7 two-line Jacobian) changed nothing -- 5% oracle
  1184 vs 1185 strict, real v156 509 vs 509, v150 539 vs 540 -- and saved no time (a 7x7 eigen per sample costs what it
  saves): near-degenerate samples simply lose the vote. Only exactly coplanar samples are skipped (step 2), which also
  makes numpy and C++ agree (exactly parallel duplicates have an undefined rotation the two SVDs resolve differently).
- **G(2,4) instead of 6D L2 inliers.** The L2 test mixes moment and direction units and is sharply threshold-sensitive
  (10% oracle: best 0.2 gives 1266 strict, 0.1 1118, 0.5 983), while the G(2,4) overlap is flat over 1.96-1.975.
  A moment-space residual is arm-amplified and scale-blind; score on G(2,4).
- **Reference frame.** Scoring and refit in the reference map's own frame (centre c, median distance L) raised real
  v124 from 525 to 590 strict (+105 / -40, p 7e-8). Normalising the matcher input instead was rejected.
- **Refit.** Closed-form L2 then exact G(2,4) steps: the exact step is a true descent on G(2,4) (an older "latent" step
  minimised an upper bound). Re-collecting the inliers before each step is the important part: on the table one step
  on the winner's inliers gives 85.1%, two re-collected rounds 87.4%. More rounds without re-collecting drift down.
  A moment-space (L2) joint refine destroys rotation under scale coupling. Gauss-Newton / LM on the same cost ties
  (see the table) at more cost.
- **Removed, measured not to help**: 2-line polish (alternating steps on each sample: rotation identical at every
  budget), 4 sign candidates + polish, the family rule, the rank check, the skew-angle gate, scale clamps / `sx_max`,
  a flip-ambiguity selector, exhaustive sampling of every top-300 pair (+1% at 10-20x the time), per-map centring.
- **Certificate.** sigma_min of the Sim(3) Jacobian over the inliers is a degeneracy / observability measure (the
  ICP / LiDAR-odometry tradition: Gelfand et al. 3DIM'03, Zhang, Kaess & Singh ICRA'16, Nobili et al. ICRA'18), not an
  optimality certificate. It separates success from failure far better than the inlier count (AUC real v156 .927 vs
  .794; oracle .960 vs .936). Its scale depends on the inlier count: CERT_MIN 2.1 for real matcher outputs,
  0.45-0.65 on this 30-inlier table.
- **Parameters** (`topk` 600, `nsamp` 3000, `refit_iters` 2): topk 100-300 loses on the real matcher (p < .001), 600 =
  1000; nsamp 2000 = 3000, 1000 loses on Spires.

## C++ engineering

Same algorithm as the numpy reference, exact shortcuts only, so the selected hypothesis is the double-precision one
(numpy / C++ agree on 599 of 600 real solves; the last is a scale-collapsed failure in both, equal to 6.5e-6):
- **exact early exit**: stop counting a hypothesis once it can no longer beat the best;
- **direction-only upper bound**: the direction part of the overlap bounds it, so a hypothesis whose bound cannot reach
  the best count is skipped;
- **float32 counting with a guard**: scores in float, recounted in double whenever rounding could flip a comparison;
- **precomputed per-line constants** (reference-frame feet, norms) and the G(2,4) overlap in closed form (bilinear
  forms, no 4x2 basis matrices).
`registration.solve_sim3` passes the numpy sample pool (`4 x nsamp` draws) to the C++, which filters it identically.
The naive RANSAC in `naive/` uses early exit + a per-candidate direction skip; the shipped solver's other tricks were
slower for its L2 test (20 / 23 vs 14.6 ms), so it keeps that loop.

## Reproduce

Data: the settled evaluation pairs (git-ignored, `evaluation/unified_ref/{pairs_crease_full, spires_shipped, space_new}/*.npz`;
built by `data_prep/`, Spires gated at query quality 0.05 from `test_data/query_map_quality.json`).

```bash
conda activate torch5090
PY=$(which python)
# the shipped solver (C++ port, used by registration.solve_sim3)
cd third_party/ScalePluckerNet
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir) && cmake --build cpp/build
cd ../..
# the naive RANSAC rows
cmake -S baselines/solver/naive -B baselines/solver/naive/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
cmake --build baselines/solver/naive/build

python baselines/solver/solver_table.py run --procs 12   # correspondence cache + accuracy sweeps (resumable)
taskset -c 3 python baselines/solver/solver_table.py time # timing: one core, nothing else running
python baselines/solver/solver_table.py table            # -> evaluation/solver_table/table.md
```
Outputs go to `evaluation/solver_table/` (`cache/` correspondence sets, `pairs/` per-pair results, `time.json`,
`table.md`). Accuracy is deterministic for a given build; times depend on the machine.

## Other baselines in this folder

`solvers.py`, `run_baselines.py`, `results_table.py`: the end-to-end baselines on the real matcher (RANSAC with the
Bartoli Sim(3) solve, TEASER++ with FPFH, line ICP + PCA); see `baselines/README.md`.
