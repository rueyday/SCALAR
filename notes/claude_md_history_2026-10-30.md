# CLAUDE.md as of 2026-10-30, before the cleanup (verbatim)

Archived when CLAUDE.md was rewritten as a current-state guide. Everything below is HISTORY: numbers, tools and
APIs here are frequently superseded. Read it for the reasoning behind a past decision, never as current state.

---

# CLAUDE.md — SCALAR
Project guide for Claude Code. SCALAR = **Sim(3) registration of 3D line maps
across sensor modalities** (7-Scenes RGB-D→monocular, KITTI LiDAR→monocular) from
line geometry alone. The paper (ICRA) is authored in **Overleaf**; the local
`paper/` working copy was removed 2026-08-09 and its content consolidated here.

---

## 1. What SCALAR is

Two components, separable contributions:

1. **ScalePluckerNet** — the matcher. PlueckerNet's attention + Sinkhorn backbone
   (128 ch) with an exactly Sim(3)-invariant ordinal shape-context encoder, trained on
   **fully synthetic** Plücker line-map pairs. The finding: the catastrophic scale-collapse of SE(3)-trained line
   matchers is recoverable through **training data**, not architecture.
2. **Line-based Sim(3) estimator** (`lib/sim3_solver.py::solve_sim3`) —
   propose-and-verify. The thesis: on repetitive structure, **consensus
   maximization returns a confidently wrong pose** (false consensus outvotes
   truth); position-aware G(2,4) whole-map scoring is what overcomes it.

**Plücker convention** `[m; d]` (moment first, direction last):
`d' = R d`, `m' = s R m + t × d'`. Sign ambiguity `[m;d] ~ [-m;-d]` handled by a
sign-even input embedding (matcher) and sign-invariant G(2,4) criterion (solver).

### Estimator pipeline — CURRENT: FROZEN 2026-10-29 (Ruey: "we're done with the solver part")

**DO NOT CHANGE THE SOLVER ALGORITHM ANY MORE — only its default parameters may be
fine-tuned.** Everything below this block in §1 is HISTORY (older pipelines; their
switches no longer exist).

`lib/sim3_solver.py` (~160 lines, numpy reference, readable not fast):
    solve_sim3(p_q, p_r, prob, topk=300, nsamp=3000, proj_thresh=1.984,
               skew_min=0.3, seed=0, refit_iters=3, sx_max=1e3) -> (R, t, s)
`p_q`/`p_r` are Plücker (N,6) `[m; d]`, `prob` is (Nr, Nq). No `Sim3Solver` class, no
alpha, no canon, no cost filter, no per-hypothesis alternation, no GPU path.
1. top-`topk` correspondences; 2. `nsamp` 2-line samples, **direction-only skew gate**
`|d1 x d2| > skew_min` on both maps; 3. Kabsch + its 180° flip about reference line 1,
`(t,s)` by 4×4 normal equations on `m_r = s R m_q + t × R d_q` (per-line sign-aligned,
ridge 1e-9, s clipped to [1e-3, 1e3]); 4. most G(2,4) inliers (`overlap > proj_thresh`)
wins, **exact early exit**, first on ties; 5. `refit_iters` closed-form alternating steps
on the winner's inliers, a step returns None when `Sx/L > sx_max` (Sx ∝ 1/s², scale
collapse) and the refit stops there.
Measured (810 ScanNet++ pairs, v89 corr, 5 seeds): succ 301.2 / rot<5 399.8 at
refit_iters 3 (300.0 at 2); 10%-GT cell 605.0 / 744.0. Rejected this round and NOT to be
re-tried: ridge on t, an sx_max/s_min PRE-selection gate (Ruey: "felt hard coded"),
per-hypothesis alternation steps (254.8 without refit), normalized or foot-based skew gates.
Known: ~278/4050 matcher-cell runs still return a collapsed scale (s < 1% of truth), and the
in-step Sx check only stops the refit — it does not change the winner.

**C++ PORT = `third_party/ScalePluckerNet/cpp/`** (header-only `sim3_solver.hpp`, Eigen;
pybind11 module `lib/_sim3_solver_cpp*.so`, gitignored, build with CMake — command in the
submodule README). **`registration.py`** (submodule root) is the end-to-end entry: segments ->
Plücker -> `prepare_lines` merge -> uniform cap 4000 -> matcher -> `registration.solve_sim3`,
which runs the C++ solver when built (else numpy) and draws the samples with numpy so the
pose is identical: **810/810 same pose, 1.2 ms vs 110 ms/pair (~90×)**. The C++ is the SAME
algorithm (Ruey: "theoretically the same as the python", "don't sacrifice any accuracy"): the
only shortcuts are EXACT — early exit, a direction-only upper bound on the inlier count
(the [f;1] column contributes ≤ 1, so an inlier needs (v·dr)²+(v·fr)²ir² > thr−1), and float32
counting with a rounding guard (lanes within 2^-14·(s|fq|+|t|+1)² are undecided; recount in
double when [c, c+u] does not settle the comparison). Guard verified: 0 violations in ~2e8 lane
tests at scene scales 0.01–1e4. There is NO inexact float option (removed). Parity harness: session scratchpad `cpp_parity.py` (not durable).
Any change to `lib/sim3_solver.py` defaults must be mirrored in `cpp/sim3_solver.hpp`
(`Options`), `cpp/sim3_solver_py.cpp` and `registration.solve_sim3`.

### Estimator pipeline — HISTORY: GRASS 2-LINE (INSTALLED 2026-08-19, replaced 2026-10-09)

**⚠ THE FUNNEL AND TIMING BLOCK BELOW IS FROM THE RETIRED 7-SCENES CELL
(topk 200 / nsamp 2000). RE-MEASURED AT THE SHIPPED CONFIG 2026-10-08**
(topk 400 / nsamp 8000 / tau 9 / skew 0.3 / refit 1; 25 ScanNet++ pairs, mean
per pair): 400 top-K correspondences -> 7982 two-line samples -> **skew gate
keeps 2228 (28%)** -> x2 signs = 4456 hypotheses -> **cost filter keeps 1946
(44%)** -> G(2,4) argmax -> the winner explains **142/400 = 36%** of the pool,
and those 142 are what the refit re-solves on. **~0.3 s/pair CPU**
single-threaded. Scoring still dominates because it is the only stage that is
hypotheses x correspondences (1946 x 400) while every other stage is linear in
one of them -- which is why the GPU path offloads scoring first.

**PER-STAGE COMPUTE (2026-08-21, measured with a parity-checked replica).**
7-Scenes matcher-fed, indoor profile, **60 ms/pair**: G(2,4) scoring 39.1 ms
(65%), alternation 15.4 (26%), Procrustes+(t,s) 4.2 (7%), top-k+sample 0.9,
skew gate 0.3, gather 0.4, cost filter 0.05, argmax 0.01. `Sim3Solver` setup
(normalization) is 0.23 ms = 0.4% of wall clock. mono_best outdoor 125 ms
(scoring 57%, alternation 28%, top-k 6.6% — bigger prob matrices);
7S matcher-free 50 ms. Funnel per pair (indoor): K=200 -> 1994 samples -> skew
gate keeps 1347 (-32%) -> x2 signs = 2695 hypotheses -> cost filter keeps 1346
(-50%). Matcher-free culls far harder: 2445 -> 647 (-74%).
**The old "G(2,4) is ~95% of runtime" figure is DEAD** — it was true before the
matmul fix; it is now 57-65%, and the alternation is a real second at 26-29%.

**`alt_iters=3` IS 2 WASTED ITERATIONS (2026-08-21).** Multi-seed A/B: iters
1, 2, 3 and 5 give IDENTICAL results on all four benchmarks (7S fed
20.20+/-2.32 for 1/2/3/5; matcher-free 60.33/60.67/60.00/60.33; mono fed 0.80;
mono free 4.67) — only 0 costs anything (7S 19.80, free 59.67). Timing 7S fed:
0 -> 42.6, 1 -> 48.1, 2 -> 53.5, 3 -> 59.3, 5 -> 69.7 ms. So **alt_iters=1 is a
free 19%**; the default is still 3 pending an explicit ship decision. Log
`scratchpad_altiters_shipped.txt`.

**GPU OPTION (2026-08-21): `solve_sim3(..., device='cuda')`.** Offloads the
G(2,4) scoring — and, above `GPU_ALT_MIN`=8000 hypotheses, the alternation — to
torch; the cheap stages stay in numpy. The two stages do NOT want the same
device: scoring 48.4 -> 6.1 ms (**7.9x**) at the shipped size, but the
alternation is 0.97x there (batched 3x3 SVD + many small kernels) and only pays
at 16k+ hypotheses (2.1x/3.3x/3.9x at 16k/64k/256k). Hence the auto-split, so
the flag is never a pessimization. End to end on an RTX 5090 **contended by two
trainings**: 1.33x (7S fed), 1.86x (7S matcher-free), 1.90x (mono_best);
raising nsamp to 32000/128000 gives 2.56x/3.66x. Accuracy: fp32 is
statistically equivalent (7S @5 20.2+/-1.7 vs CPU 20.2+/-2.3; matcher-free and
mono identical), `gpu_dtype='float64'` reproduces CPU EXACTLY (rot diff 0,
s diff 0) and is nearly free at shipped size (1.11x vs 1.35x) but collapses to
1.2x once the alternation moves to the GPU. torch is imported lazily — the CPU
path still depends on numpy alone, and is bit-identical to before.

**SOLVER FROZEN AND CLEANED (2026-08-21) — one pipeline, no switches.**
`lib/sim3_solver.py` is now 340 lines and exposes exactly one configuration.
Every non-shipped switch was DELETED: `init` (hemi/res/res2/resa), `score`
(prop kernel), `res_gap`, `res_ang`, `smin`/`smax`, `prenorm` (off/matcher),
`prenorm_radius`, the `**_ignored` kwargs sink, and the `solve_sim3_unified`
compat alias (it silently swallowed legacy kwargs — a footgun, not an API).
The findings those switches produced are preserved as a "TESTED AND REJECTED"
list in the module docstring plus the bullets below; the harnesses moved to
`attic/tools_solver_ablations/` (31 files, README maps each to its verdict).
Signature is now:
    solve_sim3(solver, prob, topk=200, nsamp=2000, tau_deg=2.5,
               skew_min=0.05, cost_max=0.12, alt_iters=3, seed=0)
**VERIFIED BIT-IDENTICAL** on 62 cases (7S + mono_best + 20 matcher-free) and
`tools/full_results.py` reproduces all 10 rows to the decimal.

**ONE NORMALIZATION, SHARED WITH THE MATCHER (2026-08-21).** The
`alpha`-scaling + moment-whitening block was copy-pasted in 10 files; it is now
`Sim3Solver.matcher_input()`, which reuses the solver's own `p_q`/`p_r` (no
second Plücker conversion, no second scaling) and returns exactly what the
network expects. `tools/cache_matcher.py` and `tools/eval_matcher_gt.py` call
it; verified bit-identical to the old inline block on all 37 7-Scenes pairs, so
existing caches still reproduce. `Sim3Solver` now takes ONLY `(q_ends, r_ends)`
and exposes `alpha` (the single factor; `solve_sim3` divides t by it) —
`self.scale` is gone, since with the variants removed it always equalled alpha.

**SCORING IS ~35% FASTER, BIT-IDENTICAL (2026-08-21).** Profiling put 76% of
runtime in `_score_g24`, and inside it `np.einsum('hkai,kaj->hkij', ...)` —
`c_einsum` does NOT dispatch to BLAS. Replacing that Gram product with
`np.matmul(np.swapaxes(Yq,-2,-1), Yr)` is **10.6x faster on the kernel and
bit-identical**; the two `R @ lines` contractions moved to matmul too, and the
per-pair `arccos` became a `cos(theta) > cos(tau)` compare. Measured end to
end: 88 -> 62 ms/pair on the 62-case set; full_results timings 93->59 (7S fed),
192->124 (mono), 60->44 (7S free), 344->252 ms (oracle mono). NOT worth doing:
preallocating `_yz_np` (6%, costs readability — its cost is memory traffic).

**SIGN GATE — USER'S RESIDUAL IDEA TESTED AND VALIDATED, but a WASH
(2026-08-20).** Idea: with only 2 correspondences the Procrustes solve already
knows which sign is right (the flipped one should fit worse), so pick by
residual and halve downstream compute. Measured against the G(2,4) arbiter on
46k real samples, the residual pick agrees **100% at 30-60 deg** between the
two query directions, 98.8% at 0-30, 93.0% at 60-80, but only **66.3% at
80-90 deg** — flipping line 2 maps the inter-line angle theta -> 180-theta, so
the test is provably blind at 90 deg. Three variants now in lib (`init=`):
  `res`   always trust it — GOOD under scramble (7S @5 17.2 vs hemi 13.6) but
          LOSES when aligned (7S matcher-free 56.0 vs 60.7; mono 3.3 vs 4.7).
  `res2`  relative-gap gate (`res_gap`) — monotone res->2sign but a WEAK proxy:
          the blind 80-90 deg bin still has median gap 0.73.
  `resa`  ANGLE gate (`res_ang`, 75 deg) — the right statistic. **Ties 2sign
          across all 10 benchmark rows** (7S fed 20.2 vs 20.2, 7S free 60.3 vs
          60.0, submap-free 12.3 vs 13.0, oracle identical; only mono_best-free
          3.3 vs 4.7 is consistently low) at ~7% less compute.
**The compute win does not exist and cannot**: random line-pair angles have
density proportional to sin(theta) on the sphere, so ~50% of samples sit above
60 deg where the residual is uninformative and both signs must be forwarded.
The filter is confident exactly where samples are rarest — ceiling ~25%
hypothesis reduction, measured 10-26% wall-clock (7S free: hemi 32, resa85 50,
resa75 60, 2sign 68 ms). DEFAULT STAYS `init='2sign'` (one fewer parameter,
tied-best); `resa` is one word away and carries the better paper story.
Parity: `resa(90.1)==res`, `resa(0)==2sign`, bit-exact. Diagnostic + sweep:
`tools/cmp_res2.py`, `scratchpad_sign_cmp.txt`,
`scratchpad_full_results_resa.txt`.
**Why `hemi` was never shipped, now measured**: it TIES 2sign on every shipped
benchmark at HALF the cost (7S free 60.7 vs 60.0 @ 32 vs 68 ms) — its only
weakness is large relative rotation (7S scrambled @5 **13.6 vs 17.6**), because
the max-|component| canon is frame-dependent while the residual/2-sign tests
are frame-covariant. Shipped benchmarks are all roughly aligned (submap median
relative rotation 2.9 deg), so hemi is a legitimate 2x-speed option if the
misaligned regime is dropped from the claims.

**SIGN HANDLING = 2-SIGN PROPOSAL (user question, 2026-08-20): canon the
reference + query line 1, PROPOSE both signs of query line 2 (2 hyp/sample,
G(2,4) arbitrates). Beats the per-line hemisphere canon on the headline
benchmark on every metric — 7S 22→**23/37**, med 3.93→3.62°, <5° 27→28,
<10° 34→35, s 5.0→4.6%, t 0.180→0.177 m — at 56→78 ms; KITTI identical to
the decimal; submap rot tail worse (16.9→24.4°) but 0/14 either way.
`init='hemi'` restores the old behaviour. PRENORM RE-VERIFIED NECESSARY on
the current stack (`tools/test_norm_sign_v27.py`, log
`scratchpad_normsign_ab_v27.txt`): off costs 7S 22→21 even with τ retuned,
and outdoors s 9.7→13-15% with t 25→56 m — but the decisive argument is that
without it the optimal τ moves 4°→45-90° between indoor and outdoor scenes,
destroying the single-calibration property. It is solver-internal (the
matcher's own input normalization is separate).**

**PRENORM REMOVAL TRIED AND REVERTED (2026-08-20) — a benchmark-overfitting
trap worth remembering.** On the 5-pair matcher-fed KITTI cache, dropping the
solver-side α (raw metric units + per-dataset τ) looked like a clear win
(@5 0.6→1.6 over 8 seeds, rot med 5.18→3.55°), and 7-Scenes was a tie. But on
MATCHER-FREE correspondence sets over the SAME maps it collapses, even after
retuning BOTH τ (swept 2°–90°) and cost_max (on/off):
  mono_best 15% (n=30): prenorm ON 5/30 @5, rot med 6.3° │ OFF best 2/30, rot 90°
  submap 15% (n=70):    prenorm ON 10/70,   rot med 7.5° │ OFF best 3/70, rot 69°
7-Scenes is a wash either way (its raw radius is already ~1.5, so α barely
acts; matcher-free OFF 64/185 vs ON 58/185). **KEPT: `prenorm=True`** — free
where it does nothing, essential where scenes are large. LESSON: the n=5
matcher-fed KITTI benchmark is far too small/peculiar to carry a design
decision; validate solver changes on the matcher-free sets (n=30/70/185),
which is also the only way to see solver behaviour independent of one
matcher's top-200 distribution. `Sim3Solver` now exposes `prenorm=` and
`self.scale` (the factor actually applied; solve_sim3 divides t by it), and
the matcher-side α in cache_matcher.py is untouched and must stay.

**SCORING = PLAIN INLIER COUNT (user, 2026-08-20): prop kernel REPLACED by
`#(θ<τ)`, τ 2.5° indoor / 3° outdoor (`_score_g24(mode='count')`; `mode='prop'`
kept as a one-word switch, ladder in tools/g24_legacy.py).** User suspected the
proportional gate was micro-optimization — CONFIRMED over 8 RANSAC seeds on 7S:
prop 19.8±1.9 vs count 19.9±1.9 @5, statistically identical. The count also
needs a much smaller regime gap (2.5/3 vs prop's 4/10) and gives better outdoor
scale (KITTI s_e median ~11.6% vs ~17.7% across seeds). Lib-certified 5-seed:
**7S @5 20.2±2.3 (23 at seed 0), rot med 3.77°, s 6.3%, ~99 ms; KITTI 0.8±0.7,
s 11.1%; submap 0/14 (rot med 30.1° — worse than prop's 24.4, but 0/14 either
way).** Logs `scratchpad_{hardgate_tune,hardgate_cotune,propgate_tune}.txt`.

**⚠ SEED NOISE — READ BEFORE TRUSTING ANY ±1-3 PAIR CLAIM (2026-08-20).** The
RANSAC seed alone moves 7-Scenes @5 by **std ≈ 2 pairs, range 16-23** at a
FIXED config. Every headline "23/37" in this file is a seed-0 draw; the honest
expectation is ~20/37. Consequently several earlier single-run decisions
(prop vs ladder −1, 2-sign vs hemi +1, ts-refine +2, alt-iters, nsamp
2000-vs-4000) are WITHIN noise and should not be treated as established.
2-sign over 8 seeds: 19.8 vs hemi 19.4 — its real justification is the
large-relative-rotation regime (scrambled test) and the measured q(1−q)
mechanism, NOT the standard-benchmark delta. Compare configs over >=5 seeds
from now on; report mean±std.

**FROZEN SPEC SYNCED TO LIB 2026-08-19 PM** — `solve_sim3` defaults now = the
validated tuned config: 2L, rel-skew 0.2, alt_iters 3, cost 0.12, ladder
(1,2,3°), ns 2000, topk 200, NO refine/clamp/snorm; outdoor profile
`SOLVE_SIM3_OUTDOOR` = taus (3,6,9), skew 0.05, ns 4000. Lib-verified parity:
**7S 23/37 @5, med 3.56°, <5° 29/37, 42 ms; KITTI 2/5, med 2.81°, <5° 4/5.**
Skew gate pre-solve (rejected samples never solved). Module docstring = full
spec + ablation summary. `solve_sim3_unified` alias ignores legacy kwargs.

**`lib/sim3_solver.py` REPLACED 2026-08-19 (old file →
`attic/sim3_solver_pre_gralt_2026-08-19.py`; staged copy `tools/sim3_solver_new.py`).**
THE solver is now `solve_sim3(solver, prob)` — the Grass 2-LINE pipeline
(full docs in the module docstring; development history + all ablations in the
Grassmann bullet of §3): prenorm → top-200 → 2-line samples → skew
observability gate 0.2 → hemisphere-canon SVD init + joint (t,s) (optional
`_alternate` polish, iters=(0,0) shipped; `_alternate` is weighted = the E2E
head) → init-projection-cost consistency filter 0.12 → **prop G(2,4) scoring**
(single cutoff `tau_deg`, linear falloff; 3° indoor / ~9° outdoor) → strict
gate 4° → Cauchy G(2,4) refine. v27 caches: **7-Scenes 21/37 @5 (med 3.84° /
4.0% / 0.121 m) ~80-95 ms/pair; mono_best 3/5 (tau 9, SNORM); submaps
matcher-bound.** `solve_sim3_unified` remains as a compat ALIAS (legacy kwargs
ignored) so older tools run — their numbers now reflect the new solver.
Training was verified not to import sim3_solver (the `--ransac` arg is
vestigial), so the install was safe mid-run.

### E2E — TRIED AND REJECTED (v1 2026-08-19, v2 2026-08-20); files REMOVED
Two runs of matcher fine-tuning through a differentiable weighted-alternation
pose head (`lib/sim3_diff.py` + `train_e2e.py`, both deleted 2026-08-20 at the
user's request; recover from git history if ever needed).
- **v1** (30 ep, pose_w 0.3, lam_s 2): rotation best-ever everywhere but SCALE
  regressed → 7S 20→19 @5, mono 3→1. Diagnosed as |log s| underweighted.
- **v2** (lam_s 6, lam_t 1, lr 5e-6, snapshots/5 ep, warm start v27_dealias =
  the judged best of v27-v31): **strictly worse and monotonically so** —
  7S 23→20→20→18→18 @5 over ep 4/9/14/19; mono 2→0/0/0/1. Medians drift
  (7S t even improves 0.177→0.126 m) while strict success decays.
- **ROOT CAUSE (structural, not tuning).** (a) The pose gradient reaches ONLY
  the *values* of P at the top-K — verified numerically: nonzero on all 200
  selected entries, EXACTLY zero elsewhere, because `topk(...).indices` is
  non-differentiable. (b) The inference solver never reads those values:
  after the top-K cut it samples minimal sets UNIFORMLY
  (`T = rng.integers(0, K, ...)`). So the only thing E2E can change is the one
  thing inference discards, and the thing inference depends on (top-K
  membership) is what the gradient can barely move. Confirmed by the mechanism
  metric: **ALIAS counts never budged** (7S 11→12, mono 50→49) across all
  snapshots.
- **If ever revisited**, fix the mismatch first: make inference sample pairs
  ∝ P instead of uniformly (one line in `solve_sim3`), which both aligns
  train/test and is plausible as a standalone inference win. Judge tool kept as
  `tools/judge_ckpt.py` (real-benchmark @5 + alias audit) — it is matcher-side,
  not E2E-side.

### Refine-free ship candidate (2026-08-19 PM, v27 A/Bs — pending lib update)
Three controlled A/Bs on the v27 caches (logs `scratchpad_{filter_ab,
altiters_ab,altiters_norefine,norefine_all3}_v27.txt`):
1. **Note's §13 S_x as pair filter: REJECTED** — inert at 10% rejection,
   scale-BIASED beyond (s*=trDΣ/S_x leaks into selection; 7S 20→10→4 @5).
   §13 indicators are numerical guards only; the skew triple-product gate
   stays (its ‖d1×d2‖ factor IS their parallel indicator).
2. **Alternation polish: ship 25 iters, not 100** — indoors inert (flat
   0→100); outdoors real (raw rot med 4.30→2.81°), converged by 25.
3. **NO-REFINE ≥ refined on all three benchmarks** (7S 22 vs 21 @5, <5° 29
   vs 28, tails identical; mono rot med 2.81 vs 3.55°; submap unchanged) —
   drop the FD Cauchy refine stage: **pipeline = skew gate → SVD init + 25
   alt iters → cost filter → G(2,4) argmax**, 5 params, ~270–320 ms/pair
   (94 ms at alt 0 indoors). Nice ablation story: the two pre-filters make
   post-refinement redundant.
4. **SNORM (extent-ratio scale prenorm) DROPPED too** (`scratchpad_nosnorm_
   ab_v27.txt`): with the clamp widened (`--smax 100`) and the skew gate made
   SCALE-FREE (`--skew_rel`: threshold × per-cloud median foot radius — needed
   because without SNORM query feet shrink ~1/s_true), mono_best is IDENTICAL
   to-the-decimal and submaps IMPROVE (rot med 24.1→18.1°, <5° 2→3). Gate vs
   no-gate isolates the degeneracy effect (submap s 73.4 vs 77.3%; mono nil).
   7S rel-vs-absolute skew a wash (21-22/37). Pipeline now fully PRIOR-FREE:
   **SCALE CLAMP also dropped** (unclamped identical to-the-decimal all three,
   `scratchpad_noclamp_ab_v27.txt` — s→0 attractor was a moment-era failure;
   G(2,4) can't reward collapsed clouds). Zero magic rejection constants:
   only the assumption-free α units-normalization remains; no extra
   H_h/translation indicator needed for 2-line (parallel-rank loss ⊂ skew
   gate; H_h≈0 unreachable in α-prenormed units).
5. **(t,s)-REFINE ADDED BACK, R LOCKED (user insight) → 7S 23/37 PEAK.** One
   closed-form Cauchy-IRLS moment LS on the strict G(2,4) pool (gate 4°,
   ~1 ms) — cannot touch R by construction. BUG TRAP: the G(2,4) gate is
   sign-invariant but the moment LS is NOT — sign-align pool pairs via R
   (σ=sign((Rd1)·d2)) or scale explodes 36-358%. Results: 7S 21→**23/37 @5**
   (@10 26, t 0.168 m; all-time peak), mono s 19→14.6% (but 2→1/5, one n=5
   gate flip), submap s 84.9→82.2%. Rotation bit-identical everywhere.
   `scratchpad_tsrefine_{ab,fixed}_v27.txt`.
6. **FINAL TUNE (user chose refine-free over ts-refine); FROZEN CONFIGS:**
   7S (1,2,3°)/skew 0.2/**ns2000** → **23/37 @5** (= ts-refine peak with NO
   refine), med 3.73°, <5° 29, s 6.0%, ~150 ms; mono (1,2°)/skew 0.05/ns2000
   → 2/5, s 9.6%, @10 3/5; submap (1,1.5,2°)/skew 0.1/ns4000 → rot med 11.5°,
   <5° 5/14 (best-ever tail). Sensitivities: ladder+skew = the two real knobs;
   alternation 0≈25≫50 indoors; cost filter INERT on quality (speed only);
   budget LESS IS MORE (2000>4000>8000 — impostor exposure). Logs
   `scratchpad_leantune_s{1,2}_v27.txt`.

### Estimator pipeline — HISTORY: `solve_sim3_unified` 3-line (2026-08-14 → 08-19)

**`lib/sim3_solver.py` was REWRITTEN 2026-08-14 (1855 → 251 lines, uncommitted in
the submodule).** `Sim3Solver.register()`, the separate rotation stage
(`grass_ransac_rotation` as a solver method), `ransac_sim3`, all `rot_mode`/
`verify` variants and every `GRASS_*`/`SOLVER_*` env knob are **GONE from lib**.
The old code survives in `git -C third_party/ScalePluckerNet show
HEAD:lib/sim3_solver.py` and (earlier prototypes) `attic/solver_modes.py`,
`attic/rotation_stage.py`, `attic/ransac_grassmannian.py`.

Shipped entry: `solve_sim3_unified(solver, prob, topk=200, nsamp=3000,
taus=(1,2), refit_tau_deg=6, refine_rb_deg=2)` — ONE single-pass RANSAC:

1. prenorm `alpha` (median p0-radius of reference → 1; p0 = m×d);
2. **3-line RANSAC** over top-200 matcher pairs: per-line **max-|comp|
   HEMISPHERE sign canon** (beats geometric winding — 92.8% vs 50.3% triple
   sign-consistency, `scratchpad_hemi_vs_geom.txt`), batched SVD Procrustes
   rotation, batched joint 4×4 `(t,s)` moment solve, scale clamp (0.05, 20);
3. **G(2,4) ladder filter (1°, 2°)** — every full-Sim(3) hypothesis scored by
   whole-map affine-Grassmann inlier count; argmax wins;
4. strict G(2,4) inlier gate (6°) → **G(2,4)-manifold joint (R,t,s) refine**
   (finite-difference GN ascent, Cauchy 2°, backtracking).

No prior, no PCM, no separate rotation stage, no moment/perp verify. Real v19
cached prob: **7-Scenes 18/37 @5°, 23/37 @10°, med `3.58° / 6.9% / 0.132 m`,
~126 ms/pair CPU; KITTI 2/2, med `2.43° / 2.8%`, ~150 ms/pair** (shipped
`refine_tol=1e-4`; tightening to 1e-6 polishes medians — 7S e_t 0.117 m, KITTI
e_s 1.5% — at ~190 ms). Eval: `tools/eval_unified_shipped.py <cache.pkl>`
(env `TOPK NSAMP G24_TAUS REFIT_TAU G24_RB REFINE_TOL`); sweeps
`tools/tune_g24_unified.py`, `tools/tune_unified_refine.py`.

Key findings behind the shipped config (2026-08-14): on REAL data the unified
raw pass BEATS the decoupled two-stage raw (15 vs 13/37) and is faster —
flipping the 20%-synthetic study (`scratchpad_unified_solver_cmp.txt`, where the
2-LINE unified dropped 7S <5° 147→110): 3-line pins scale and nsamp 3000 removes
sample starvation. The G(2,4) selection ladder is tuned tight **(1,2°)** — 24/37
rotation <5°, but a single 1° rung breaks a KITTI pair. The strict refine gate
is FIXED 6° (4° starves the translation constraint: KITTI e_R 2.09→2.77).
Rotation SVD is only ~3% of runtime — G(2,4) scoring is ~95% — so eigh-polar
(1.5×) isn't worth it. L2/moment refine destroys rotation on KITTI (3.7→39°);
only the G(2,4)-manifold refine is stable.

**Superseded: the two-stage path** (grass rotation → G(1,3) gate 12° → 2-line
(t,s) → G(2,4) ladder (2,4,6°) → refine rb 3°), tuned 2026-08-13 to **20/37
@5°** — retired for the unified solver (simpler statement, one RANSAC, ~2×
faster) by explicit decision, accepting the 20→18 strict-pair trade. Its eval
tools (`eval_7scenes_shipped.py`, `eval_kitti_shipped.py`, `tune_7scenes.py`,
`bench_sim3_solver.py`, `baselines/run_grid.py`, …) call removed lib APIs and
now CRASH — accepted, fix-later, out of the shipped-pipeline boundary.

### Estimator pipeline — HISTORY: `register()` (pre-2026-08-14, now attic'd)
prenorm `alpha` (→**unit** ref radius, was 2.5 m — normalize-to-1 balances the
G(2,4) embedding's position/homogeneous channels); `s0` extent-ratio now COARSE (only scales
foot-points for the G(2,4) rotation consensus, NOT a metric-scale prior) →
rotation **modes** → PCM proposal filter → **three-line robust-IRLS `(t,s)`
moment solves** → **scale-normalized whole-map moment+perp verification** →
guarded polish + flip tiebreak.

**NEW `(t,s)` SOLVER SHIPPED 2026-08-13 (decoupled/20%-study, NOT yet in
`register`).** Reference impl `tools/eval_ts_minimal.py` (default = shipped config).
Pipeline: **G(1,3) direction gate (16°, ~80% pure) → sample 2-LINE minimal sets →
joint LS `solve_translation_scale` (both t AND s at once) → G(2,4)-INLIER consensus
filter (ladder 3/6/9°) → keep best.** NO PCM, NO moment residual, NO prior, NO
distance-ratio. Results (frozen robust-L2 rotation, 20%-inlier): **7-Scenes 0.21 m /
4.8%, KITTI 3.75 m / 2.8%** (rot 3.42°/155, 1.41°/10). KEY FINDINGS: (a) on the
G(1,3)-clean set **2-line BEATS 3-line** (3rd line adds noise, KITTI t 5.0→3.7 m) —
the clean set removes the degeneracy that motivated 3-line; (b) **G(2,4) filter >>
moment filter** — moment is arm-amplified/scale-blind (KITTI scale 19% vs 2%),
DISCARD moment entirely (global-LS moment scale 92%, moment-filter 19-23% — the bad
scale is real); (c) **G(1,3) inliers >> PCM inliers** (KITTI scale 11%→2%); (d) G(2,4)
ladder 3/6/9 tuned (tighter → better precision, plateaus). **FINAL JOINT REFINE
SHIPPED (rb=6°)**: after the 2-line (t,s), a damped GN joint refine of (R,t,s)
maximizing the robustified G(2,4) agreement over the **G(1,3) direction-inlier pool**,
Cauchy scale **6°** (`GRASS_REFINE_RB`/`G24_REFINE_RB`). Lowers t/s on both (7S
0.24→0.16m/6.2→3.9%, KITTI 3.4→2.9m/3.3→2.7%) + rot indoors (3.4→3.1°). **L2
(moment) joint refine DESTROYS rotation (1.4→97°)** — re-solving R from moments hits
the same scale-rot ill-conditioning; G(2,4) manifold stays stable. Rotation-ONLY
refine keeps t,s clean but joint recovers t,s (shipped). Robust trades by domain
(tight 4° KITTI, loose 9-12° 7S; 6° shared). Ref impl `tools/eval_joint_refine.py`.
**Full solver ~0.26 s/pair CPU** (rotation 0.17s, minimal (t,s) 0.03s, refine 0.06s).
Rotation hypothesis-gen VECTORISED 2026-08-13: `_rot_from_2_batch` (batched-SVD
Procrustes) replaced the per-sample `_rot_from_2_np` Python loop (was 53% of rotation
time via call overhead, not SVD math) — BIT-IDENTICAL hypotheses (register unchanged),
rotation 0.26→0.17s, total 0.34→0.26s (−25%). NOTE: a cross-product/Rodrigues variant
was 46× faster on the solve but its (+,−) sign combo differs ~5° from SVD → perturbed
register's fragile whole-map mode selection (06_s0 t 1.9→34m); reverted to batched SVD.
CAVEAT: decoupled study,
rotation frozen; **`register` still uses 3-line + whole-map verify — integrating the
2-line/G(2,4) selector end-to-end on the real matcher is the remaining step.**

**PRIOR-FREE `(t,s)` SHIPPED 2026-08-11**
(`bound_scale=False` default): the metric scale prior (`s0` band + log-normal
reward) is GONE, replaced by (a) **3-line minimal sets** — 2 lines fix Sim(3)
only if skew; near-coplanar pairs are scale-degenerate (scale↔translation gauge
about the meeting point), 3 non-concurrent lines pin scale (4-line too rare) —
(b) **robust IRLS** per triple (`GRASS_TS_OLS=1` ablates), (c) **scale-normalized
verification** `τ→τ·s` (`VERIFY_NONORM=1` ablates) killing the `s→0` collapse
attractor. Result: **med e_s 4.4% (beats old prior 5.4%), prior-free**, but strict
`<5°` = 15/37 (vs prior 21) — the R/t select slightly worse without the prior;
med e_R 4.5°, e_t 0.20m. **s_med damping now REDUNDANT** with 3-line (dropped,
`SOLVER_SDAMP` default 0). Env A/B: `GRASS_TS_NLINE` (default 3), `GRASS_TS_OLS`,
`VERIFY_NONORM`, `SMED_BAND`, and `bound_scale=True` restores the old prior.
CAVEATS: 3-line solve is a numpy loop (2 s/pair, needs batching); **KITTI not
re-checked** (prior removal may hurt — scale was already KITTI's gap). The old
prior (`bound_scale=True`) is a slightly better-BALANCED config (5.4%/3.59°/21)
— prior-free wins scale/defensibility, loses ~6 strict pairs. **ORACLE evidence
(GT corr, `scratchpad/oracle_eval.py`): prior-free is worse EVEN ON CLEAN
correspondences — prior 23/38 vs prior-free 19/38 @5° (30 vs 25 @10°); the lost
pairs are scale blow-ups (20-40%) with correct rotation, on weak-scale
(near-concurrent/coplanar) scenes (pumpkin, chess). So the `s0` band supplies
genuine robustness on scale-degenerate geometry, not just a coverage assumption
— documented as a limitation in `scalar_method.tex`. Prior-free kept as default
for cleaner assumptions; `bound_scale=True` is the more robust alternative.** **`rot_mode='grass'` (SHIPPED default 2026-08-09)** =
Grassmann RANSAC: random 2-corr SVD hypotheses (**2-sign default SHIPPED
2026-08-12**: canonicalize first line's sign → 2 combos not 4, ~2× faster
rotation; the dropped 2 are plane-normal flips, recovered by other samples +
G(2,4) flip-veto; G(2,4) within-noise unchanged, `GRASS_4SIGN=1` restores 4) →
combined direction+G(2,4) consensus (16°) → top angularly-distinct modes →
**inlier refit** (Horn/SVD chordal Procrustes on each mode's direction-inlier set
— critical, 8→19/37; `GRASS_NOREFIT=1` ablates). **SHIPPED 2026-08-13: the L2 Horn
refit is now Cauchy-ROBUST** — weight `1/(1+(θ/rb)²)` on the **G(1,3)** direction
residual θ ("L2 solve, soft-filtered by G(1,3)"), `rb=0.15` rad default
(`GRASS_L2_ROBUST`, =0 reverts to plain). Cross-domain optimum on the 20%-inlier
study: KITTI G(2,4) med **1.85→1.41°**, 7-Scenes **153→155 @5° / 182→183 @10°**
(both ≥ plain). This BEATS the intrinsic Grassmann geodesic refit (KITTI 1.49) and
is closed-form per IRLS step — the geodesic's edge was the robust kernel, NOT the
manifold (proven: L2+same-Cauchy 1.09 < geodesic 1.49 at rb=0.10). Env experiments
kept (default OFF): `GRASS_GEO_REFIT` (G(1,3) geodesic GN, needs ~100 iters +
`GRASS_GEO_ROBUST`≈0.05), `GRASS_G24_REFIT` (position+dir refit — DOMINATED, coarse
s0 injects noise). NOTE: rb=0.15 tuned on 20%-synthetic; re-check real v19 pipeline.
Refit also has a **per-mode dynamic gate** (`τ_k =
med + k_r·σ_rob` of the mode's direction residuals, `σ_rob=1.4826·MAD`, clamped
`[floor, 16°]`. **SHIPPED DEFAULT k_r=2.0, floor 6° (2026-08-12,
`GRASS_ADAPT_K`/`GRASS_ADAPT_FLOOR`)** — chosen as the cross-domain optimum on
the 20%-inlier study: 7-Scenes G(2,4) 153/185 @5° (> flat-loose 152, > old k=1
139), KITTI 10/10, ONE k both domains. Customized gate beats fixed at equal
strictness (7S dyn k=0.5 124 vs fixed 6° 102; KITTI holds 10/10 vs fixed 9), but
STRICTER hurts 7-Scenes (153→139→124 as k 2→1→0.5) so shipped gate is
deliberately LOOSE — customization not strictness gives robustness. Old k_r=1
gave real-pipeline med e_R 4.28→3.59; **k_r=2 NOT yet re-checked on real matcher
pipeline** (GPU busy). `GRASS_FIXEDREFIT=1` reverts to fixed-gate refit. Separate
**dynamic SELECTION gate** `GRASS_DYN_SEL` (default OFF, k=2 via `GRASS_DYN_K`):
transfers too (7S G(2,4) 139→142, KITTI 10/10) but NOT shipped — selection stays
fixed 16°.) `rot_mode='candidates'` = L2 mode-diversity baseline (≈6000 two-corr
L2-Procrustes hyps → hinge-kernel peaks; 18/37). `verify='both'` (moment+perp)
| `'grass'` (G(2,4), ablation only). Env A/B hooks: `SOLVER_ROT_MODE`,
`SOLVER_VERIFY`, `GRASS_NOREFIT`.

---

## 2. Shipped checkpoint

### MODEL FINAL 2026-10-29 (Ruey: "the model idea is pretty much finalized") — READ FIRST

**COMMITTED: submodule `d478608` "model finalized" (2026-10-29 late, Ruey).** Changes vs the v102 code:
* Input MLP: widened to 48->256->256->128 in `d478608`, then REVERTED to 48->128->128->128 (encoder tag `ordinal_q`)
  2026-10-30 (Ruey: "just ship it for the size concern"). Evidence for wide was small and one-seed: Semantic3D peak
  33.7 vs 33.3; fsp7m val v107 wide vs v108 narrow (cap 5000) ahead by 0.16-0.53 over epochs 0-6. Wide = 2.31M
  params, narrow 2.24M. v107_wide_mergeframe no longer loads; width 256 everywhere 32.8 (rejected).
* Matchability loss REMOVED: `lib/loss.py` = `plan_bce` only; `--match_w` gone; `forward` returns only P.
* Class renamed `PluckerNetKnn` -> `ScalePluckerNet`.
* **Live generation REMOVED** (`--live`, `LiveData` gone): train from a split written once by
  `fullrange_sp5_gen.py --name <d> --n_train 300000 --n_valid 3000`.
* Training cap is now UNIFORM at load time (`dataloader.cap_cloud`, as `registration.cap`; GT matches of dropped
  lines removed) -- no longer "keep every matched line".
* The centre/sigma jitter is NOT in the model: the frame mismatch lives in the generator only (FSP_FRAME).
* `_Writer.log` (was `add_scalar`); scheduler steps BEFORE the checkpoint save (resume no longer one LR step behind).
* Storage stays ragged (`_Ragged` mmap) + same-shape buckets: padding to 6000 would be 13.8% full, ~7x the disk and
  ~13x the attention compute.
**v102 LOADS AGAIN** with the narrow MLP (same weights layout; it was trained with the matchability loss, which
only changes training). Launchers that pass `--live` (launch_v102, launch_v106, `tools/fullrange_sp/launch_v107.sh`) fail.

**Shipped matcher = v102_fsp5q8k_live** (`output/synthetic_fsp5q8k/v102_fsp5q8k_live/best_val_checkpoint.pth`,
ep197, best_val 52.85). Code = submodule `main` @ `d2de11b` (merge of cleanup-2026-10-23 + the solver, then
simplified; worktree `~/spn-final`, branch `final-cleanup`). The architecture is FINAL: `lib/model.py` has NO config
(constants WIDTH 128, 12 layers, 4 heads, mu 0.1, 30 Sinkhorn iters) and only the `ordinal_q` encoder;
`lib.model.load_matcher(ckpt, device)` is the ONE loader (strict; refuses any other architecture -- v74/v84/v89-era
graff/ordinal checkpoints no longer load; recover their code from git history if ever needed).
* **No input normalization anywhere** (dataloader, registration.match, eval forward_all): the network is exactly
  Sim(3)-invariant (rank ordering + squared cosines). Verified: new vs old outputs differ LESS than the old model's own
  CPU-vs-GPU noise (max|dP| 0.1-0.5% vs 0.5-1.3% of the peak, top-1000 overlap >= 0.998); real eval path on 100
  ScanNet++ pairs: top-1000 overlap 0.985, strict 49 -> 48, rot<5 58 -> 59 (noise).
* **ScalePluckerNet works in PLÜCKER COORDINATES ONLY** (Ruey 2026-10-29). `lib/line_utils.py` and `lib/utils.py` are
  GONE; all map preparation is in the PARENT repo, **`tools/line_prep.py`**: `segments_to_plucker`, `merge_lines(P,
  ang_deg=5, dist_frac=0.02)` (direction-tree path only, mean reducer only -- bit-identical to the old dense default on
  835 real maps, 4-8x faster), `prepare_lines(P)`. `registration.py` takes Plücker maps `(N,6) [m; d]` and only
  applies the 6000 cap (`register(p_q, p_r, model, device)`, CLI reads .npy Plücker). The generator imports the merge
  from `<submodule>/../../tools` (works in the third_party/ScalePluckerNet checkout, not in a worktree elsewhere).
* **NO MERGE (Ruey 2026-10-30, "ditch the merge idea since we're uniform sampling"): uniform sample of 5000 RAW segments
  per map, for eval too (`eval_matchers_real` PROTOCOL=raw, PAIRS_TAG=all, LINE_CAP=5000 are the defaults;
  PROTOCOL=merge4000 restores merging).** GT oracle (`tools/oracle_cap.py --merge both`, 15% inliers, cap 4000):
  ScanNet++ strict 673 merged / 660 raw, space 51-57 / 56-59 -- merging gives the solver nothing; the matcher-side
  effect (v95: +11 strict for merging) is not re-checked. Cap 5000 (was 6000 on 10-29) -- `registration.MAX_LINES`,
  `train.py --max_lines` default. Inference (v102, RTX 5090 shared, fp32 eager): 4000 lines 45 ms, 6000 100 ms,
  8000 159 ms, 10000 255 ms; every stage is O(N^2) and the encoder dominates at 10000.
* `train.py` defaults = the v102 recipe minus live generation (`python train.py --dataset <d> --name <run>`); cosine
  (or `--schedule exp`, PN's), bucket batching only, `--init_from` warm start, no R/t/s in the data pipeline, packed
  mmap splits only.
* Parent tools updated: `eval_matchers_real` (`forward_all` uses `registration.load_matcher/match`),
  `eval_registration_gt.load_network` = `load_matcher`, `fullrange_sp/context_auc`.
* torch.compile TRAP: advanced indexing `dT[b, idx]` inside the encoder's shell loop trips an inductor assertion
  under `dynamic=True` (torch 2.6) -- keep the flat-index gather.
* `tools/oracle_cap.py`: GT-correspondence oracle under merge-first + uniform cap (GT on raw segments with the
  benchmark rule, carried through the merge labels, 10% inliers, C++ solver).

### ⚠ STATE AS OF 2026-10-07 — READ THIS FIRST; IT SUPERSEDES §2 AND §10 BELOW

**ONE ENCODER, ONE GENERATOR.** The matcher was reduced to a single
architecture and a single data source:
* `--encoder ordinal_q` is the ONLY trainable encoder (quantile-rank ordinal
  shape context, `conv_in_ordinal(frac=True)`). `graff` and `ordinal` survive in
  `lib/model.py` as LOAD-ONLY paths — `graff` for v74 (whose correspondences
  feed EVERY baseline row) and v19, `ordinal` for v84. Deleting either would
  reproduce the v41 failure. `order/order_mean/order_star/order_g24` (v77–v80)
  were deleted; their checkpoints are gone.
* `generate_synthetic.py` is **226 lines, FULLRANGE-only** (was 1848). Every
  pair comes from `fullrange_gen.generate_pair_fullrange()`. ALL flags are gone
  — FOUND/INDOOR/MONO/DEALIAS/SOUND/SIMPLE/LOCAL/XMODAL/BROAD/KITTI_MONO/FULL/
  NOPOSE/ROT_CAL and every `*_P` mixture knob. Old file:
  `attic/generate_synthetic_pre_fullrange_2026-10-07.py`.

**CHECKPOINTS THAT MATTER** (all other arms deleted; launchers in
`attic/launchers_2026-10-07/` with their verdicts):

| ckpt | encoder | data | ScanNet++ 500 | KITTI submap |
|---|---|---|---|---|
| **v84_cos** ep194 | ordinal | FULLRANGE | 223 rot<5 / 160 strict / 5.96° | **10 rot<10 / 6.87°** (best ever) |
| **v89_qbin81** ep176 | ordinal_q | simple1 (recipe now DELETED) | **315 rot<5 / 253 strict / 3.58°** | 4 rot<10 |
| v74_simple | graff | simple1 | 356 rot<5 / 280 strict @810 | feeds all baselines |

Ruey intends to publish **v84 or something extended from it**. Note v89 is
better indoors by 92 rot<5 pairs but its training recipe no longer exists.

**THE CELL CHANGED: ScanNet++ is now the TOP 500 scenes by GT correspondence
count** (`TEST500=1` in `tools/eval_ckpt_cells.py`, list in
`evaluation/real_train/test_scenes_top500.txt`). The released 308 scenes have a
median of 36 GT correspondences against the kept set's 182 — a well-posedness
floor, method-agnostic, **but it MUST be declared in the paper and EVERY
BASELINE ROW IS STILL ON 810 PAIRS**, so no head-to-head is quotable until they
are re-run. Focus cells are now **ScanNet++ + KITTI submap** (KITTI full is n=8
and cannot carry a claim).

**NEW SOLVER FINDINGS (2026-10-07, `tools/solver_lab.py` — a parity-checked
replica; it caught a tie-break bug of its own, `_score_g24` returns INTEGER
counts so `argsort[::-1][0]` != `argmax`):**
* **THE 2-SIGN PROPOSAL IS A 180° FLIP GENERATOR.** 48,000 real minimal sets:
  relative rotation between the two sign hypotheses is **median 179.99°, 98.1%
  within 10° of 180°, 0.1% below 90°**, at every inter-line angle. So the solver
  manufactures, by construction, exactly the alias behind false consensus, and
  G(2,4) is the only arbiter — winning by a margin of only ~1.3–1.5 inliers
  indoors and **0.7 on submaps**.
* **THE SKEW GATE IS ESSENTIAL — THE §3 CLAIM THAT IT "HURTS WEAK-MATCHER
  REGIMES" IS WRONG ON THE CURRENT CELLS.** At topk 200/nsamp 8000/3 seeds:
  indoors skew 0/0.05/0.1/0.3 gives 284/287/287/286 rot<5 (a wash, inside seed
  noise) but 0.3 is **2.6× faster**; on submaps it gives rot<10 **2/5/5/10** and
  a median of **102° → 7.7°**. Keep it at 0.3.
* **A REFIT IS NOW SHIPPED — the earlier "refinement stays rejected" bullet was
  right about the wrong thing.** Refining the MINIMAL solve on its own two
  correspondences still loses to none (four forms tried; the residual is
  correspondence-bound, `t_gr/t_e ≈ 0.96`). Re-solving on the SELECTED
  hypothesis's whole G(2,4) INLIER SET does not: `_refit_inliers` re-runs the
  same closed-form alternation on all inliers and keeps the result only if the
  inlier count does not drop. Worth **+26 succ** on the 810-pair cell
  (259 → 285 at tau 6; 283 at the shipped tau 9). `refit_iters=1` is enough —
  2 and 3 are identical, so if one step cannot improve the pose, more cannot.
  **Both `altw` (matcher-score-weighted inliers) and `alt` tie**, so the
  uniform-weight form ships.
* **SHIPPED SOLVER DEFAULTS (2026-10-07):** `topk=400, nsamp=8000, tau_deg=9.0,
  skew_min=0.3, cost_max=0.12, alt_iters=3, refit_iters=1`. On the 810-pair
  ScanNet++ cell with v89 correspondences: **succ 283 / succ10 379, e_R med
  6.19°, e_t med 1.059 m, e_s med 10.2%** — beats v74 (280/383/6.62°/0.87 m/
  11.0%) on rotation and scale, and every baseline on succ. **`tau` is the one
  sensitive default:** 4/6/9 give succ 268/285/283 but e_R med
  **82.11/7.35/6.19** — tau 4 collapses the rotation median while barely moving
  succ, and tau 6 buys 2 success cases by giving up rotation accuracy, so 9
  ships. "LESS IS MORE" on nsamp (2000>4000>8000) was a 7-Scenes-era finding
  and is FALSE here: 8000 is the optimum. topk 600/1000 cost compute for
  nothing.
* **SCALE IS THE BINDING CONSTRAINT, NOT ROTATION:** ~87 pairs have e_R<5° yet
  fail the 10% scale gate (rot<5 372 vs succ 285). Anything aimed at the succ
  column should target scale.
* **THE GPU PATH NOW MIRRORS THE REFIT** (`device='cuda'`): it computes the
  pre-refit score with the numpy scorer, calls the same `_refit_inliers`, and
  accepts under the same non-decreasing guard. Without this the backend flag
  silently selected a DIFFERENT METHOD (~26 fewer succ). Verified against CPU
  on 25 pairs: rotation diff median **1.2e-06°** (max 3.8e-06), scale relative
  diff **1.6e-16**, 12/25 bit-identical — the residual is SVD re-projection
  ordering, not behaviour.

**P@K IS NOT A RANKING METRIC — THE UNDERSTATEMENT IS NOW QUANTIFIED**
(`tools/alias_audit.py`, now in attic/2026-10-29_solver/): P@200 understates geometric precision **3.1×**
indoors and **29.5× on KITTI full** (0.12% vs 13.38%). v89 indoor at top-200:
**25.5% precision, 49 correct matches/pair, 389/500 pairs above 10%, 10.8% false
consensus**. The solver converts almost every pair that clears 10% indoors
(329 passing → 339 rot<10) but on submaps registers off 2–3 correct matches
because at topk 200 sampling is near-exhaustive — so that bar does NOT transfer
between cells.

**BOTH REAL-DATA ARMS FAILED.** Real ScanNet++ mesh creases (149 held-out
scenes): strict 228 vs the control's 246. Real held-out KITTI submaps: on the 8
genuinely held-out pairs 0 rot<5 / 1 rot<10 vs v84's 3/3 — it memorised the
training sequences. Generators deleted. Cause in both cases: too few distinct
real scenes. **A generator-side holdout does NOT protect the evaluation** — I
enforced sequence holdout in the generator and then scored all 19 submap pairs,
11 of which were training sequences.

**Sim(3) INVARIANCE IS NOW MEASURED ON THE SOLVER, NOT JUST THE DESCRIPTOR
(2026-10-08).** `tools/sim3_stress.py` + `tools/sim3_stress_baselines.py` (now in attic/2026-10-29_solver/)
perturb the QUERY map by a known `(s_p, R_p)`, rebuild `Sim3Solver`, replay the
SAME cached correspondence INDICES (a transform cannot move them, so the
matcher is held fixed by construction) and score against the COMPOSED GT
`s'=s_g/s_p, R'=R_g R_p^T, t'=t_g - s' R' t_p`. The task is identically hard at
every datapoint, so FLAT = equivariant. Data: `evaluation/sim3_stress_*.{csv,
jsonl}` + `sim3_stress_summary.txt`.
* **OURS IS FLAT.** 810 pairs: identical to every printed decimal across scale
  0.1-100x; rotation 45-180 deg 279-291 succ vs 283 unperturbed. On the
  required-ratio axis (`r = s_gt/s_p`, the honest x-axis) 34.7-35.8% over r
  from 0.03 to 30 = **1.1pp over a ~1000x range**.
* **BUT SCALE-ROBUSTNESS IS NOT A DIFFERENTIATOR.** 3D point ICP + PCA init
  (2.5pp) and LiDAR-VGGT [F] (0.7pp) are equally flat, and point-ICP+PCA is
  marginally ABOVE us in every bin. Both are equivariant BY CONSTRUCTION.
* **ONLY BARTOLI DEGRADES** -- a PEAK at r in [0.3,3] falling to ~0 both sides
  (31.2pp; succ 67 -> 0-4; e_s -> 4365%). MECHANISM, read from the code: its
  inlier gate is `||m_t-m_r|| < tau*max(s,1e-6)`, a threshold PROPORTIONAL TO
  THE ESTIMATED SCALE, so it closes on nothing when the required scale is small,
  admits everything when large, and because it GROWS with s it actively rewards
  oversized scale. Mirror image of the `tau -> tau*s` normalization this project
  once adopted to kill the `s->0` attractor.
* **LiDAR-VGGT KEEPS A SCALE PRIOR AND STAYS INVARIANT**, because it anchors to
  `s0 = D_r/D_q`, the extent RATIO, which is data-derived and covariant, with a
  relative penalty `(s/s0-1)^2`. So **"has a scale prior" does NOT imply "not
  scale-invariant"** -- only an ABSOLUTE-scale prior would break. The argument
  against it must therefore be PARTIAL OVERLAP (where `D_r/D_q` stops
  estimating anything), NOT scale magnitude. OWED: the submap stress cell.
* **ROTATION IS A NULL RESULT and could not have been otherwise on this cell.**
  Everything not at the floor is flat (ours 62-70 = seed noise, p=0.39,
  non-monotone; point-ICP+PCA 72 constant; LiDAR-VGGT 61-62; Bartoli 54
  constant; oracle 133 constant) because all of them get rotation from SVD
  Procrustes or principal axes, both equivariant. And native |R_gt| here is
  **median 138.6 deg with 100% of pairs already beyond 45 deg**, so every
  basin-limited method is at 0 BEFORE the first datapoint. **The rotation story
  lives on KITTI** (submaps start near-aligned, median ~2.9 deg, shared vehicle
  frame): sweeping rotation there would cross the ICP basin boundary and
  quantify how much of ICP's KITTI advantage is the shared capture frame. OWED.
* THREE MEASUREMENT TRAPS, all hit: (a) `baseline_corr_v74final.pkl` holds BOTH
  `PN|` and `SPN74|` keys and a suffix match read **0 succ for every method
  including ours**, which looks exactly like a real collapse -- match the tag
  EXACTLY; (b) a method already at the floor gives a FLAT row, report it as
  "uninformative", never as a pass; (c) **Spearman cannot see a peak** -- it
  reads p=0.39 for Bartoli, indistinguishable from ours, and would exonerate the
  one method that collapses.
* Translation is NOT an axis (Ruey: trivial, a good translation is always
  available by centering). Do not re-test or report it.

**ALPHA IS TO BE CUT (Ruey 2026-10-08: "I don't want it, can you cut it").**
44-cell `tau x cost_max` grid, `evaluation/alpha_grid.log`, 200 ScanNet++ pairs,
3 seeds: alpha ON tau 9 = succ 66 / rot<5 84 / Rmed 10.31 / es 9.7; **alpha OFF
tau 6 = succ 61 / rot<5 86 / rot<10 103 / Rmed 8.25 / es 9.2**. So removal costs
~5 strict pairs of 200 and IMPROVES rotation and scale, costing only translation
median (1.167 -> 1.300). **`cost_max` is completely INERT without alpha**
(identical succ over {0, 0.12, 0.5, 2.0} at every tau) and tau's optimum moves
only **9 -> 6**, NOT the 45-90 the old record claims. This REVERSES
`project_solver_normalization_audit`'s "+23 rot<5 for alpha"; leading
hypothesis, UNTESTED, is that the new inlier refit supplies what alpha used to
(test with `--refit none`). OWED before shipping: 810 pairs at >=11 seeds, the
refit-interaction test, and the SUBMAP cell -- this project's record has the
exact trap of an alpha decision taken indoors reversing on the matcher-free and
partial-overlap sets. `tools/solver_lab.py` now has `--cost` and is still
bit-identical to `solve_sim3` on 12 pairs.

**Moved out of this repo (2026-10-07):** `~/online-line-mapping/` holds iSDF and
Structure-SLAM-PointLine. `PL-SLAM`, `scalelsd` and `plvs` were DELETED (worse /
unused); their cached maps remain under `evaluation/mono_maps/`.
`third_party/Structure-PLP-SLAM` STAYS — it builds the mono query maps and 14
eval tools depend on it.

---

**⚠ v41_graffenc IS UNLOADABLE AND IS NO LONGER THE SHIPPED CHECKPOINT
(2026-09-09). USE v54_noang.** The 2026-09-04 model cleanup ("there are no
architecture flags any more") deleted v41's encoder from `lib/model.py`, so its
weights now load into v54's rawgeo+fuse architecture with **12
`FeatureExtractor.conv_in.conv_fuse.*` tensors left RANDOMLY INITIALIZED**.
`load_network` inspected only `unexpected` keys and never `missing`, so this was
silent -- the same failure class as the sign_inv bug in §9. Measured: v41 reads
**4.8% mean P@200 / 1-of-37 @5°** on 7-Scenes against its recorded 15.0/37, and
0.00-0.02% on every ScanNet++/NCLT/KITTI cell, while v54 reproduces its recorded
numbers exactly (30.6% P@200, 14/37) and v54/v67/v69/v70/v71/v72 all load with
**0 missing keys**. `load_network` now RAISES on missing weights
(`ALLOW_MISSING_WEIGHTS=1` overrides). To evaluate v41 again, restore its encoder
from git history first. **Everything in the block below is historical** and its
numbers are not reproducible on the current code.

**v41_graffenc (was SHIPPED 2026-08-28; see the warning above)** —
`third_party/ScalePluckerNet/output/synthetic_found8/v41_graffenc/best_val_checkpoint.pth`
- `graff_enc=True` (single affine-Grassmannian branch), 12 layers, 128 ch,
  4 heads, trained on `synthetic_found8`. `geo_attn=False`, `wavelet=False`,
  `sign_inv=False`, `dual_knn=False`. `canon=True` is recorded but is a
  **literal no-op** under graff_enc (measured 0.000e+00).
- ep233+, best_val 34.6% and **STILL CLIMBING** — training was resumed and is
  ongoing. This is NOT a frozen checkpoint; re-evaluate before quoting numbers.
- Tuned solver config (each benchmark separately, 3 seeds):
  **7-Scenes topk 300 / tau 1.5 -> 16.7+/-1.7**;
  **KITTI mono topk 150 / tau 6.0 -> 3.7+/-0.5**.
  NOTE the shipped default topk=200 is WRONG for both — both want a larger or
  differently-sized pool, and the optimum MOVES as the matcher improves, so
  re-sweep tau x topk at whatever epoch you judge.

**Why v41 ships over v19 (recorded because the raw benchmark disagrees).**
v19 scores higher indoors (19.7 vs 16.7 tuned) and that comparison is NOT fair:
- v19 trained on `synthetic_full` with rotation **capped at 90 deg** and a
  narrower scale range; the benchmarks sit at median 1-29 deg rotation, i.e.
  INSIDE v19's training distribution. It is a specialist tested in-distribution.
- **MEASURED: only 8.1% of found8's 300k pairs fall in the 7-Scenes operating
  regime** (scale in [1.19, 3.06] AND rotation <= 58 deg; 25.5% match on scale,
  39.3% on rotation). found8's median training rotation is **80 deg** against
  the benchmarks' 1-29 deg. So v41 saw ~24k indoor-relevant pairs where v19
  likely saw 3x more. The indoor gap is a DATA-DISTRIBUTION artefact.
- v19 pays for its specialisation: inlier retention at 180 deg rotation is
  **4.9%** (61 -> 3) vs v41's **91.2%** (68 -> 62). That fragility is invisible
  to benchmarks whose median relative rotation is ~2.9 deg, and very likely
  explains the KITTI submap failure (0/14).
- The CONTROLLED architecture comparison (identical data, v40 two-graph vs v41
  Grassmannian) is a tie indoors (14.7 vs 14.7) and a slight v41 win outdoors
  (3.0 vs 3.3). So the encoder is neutral-to-better; the rest is data.
- v41 also wins outdoors outright: **3.7 vs 2.7** tuned.

**v19_full is DEMOTED to historical baseline** — keep the checkpoint (all older
paper numbers come from it) but it is no longer the shipped model and a new
fair baseline will be trained later.

### ARCHITECTURE SELECTED 2026-09-01 -- v54 (user decision: "more theoretically sound")

`output/synthetic_found8/v54_noang/` (ep241, best_val 34.21). Flags:
    --graff_enc --rawgeo --fuse --fuse_rel --no_fuse_ang
    --fuse_pool mean --fuse_width 32 --knn_k 10 --match_w 0.2
ONE branch over a 20-D per-EDGE vector `cat(f_j - f_i, f_i)`, ONE pooling,
`MLP([32,128,128,128])`. No sigma normalization, no explicit edge/angle
channels, no dustbin. 128 ch, 12 GNN layers, 4 heads.

**7-Scenes @5 (5 seeds, out of 37): v41 15.0 | v49 14.0 | v53 13.8 | v54 15.0**
(v54 at its own operating point topk=600/tau=1.5; med_es 7.6% = best of all).
KITTI mono_best: v41 3.7 | v49 3.0 | v53 3.3 | v54 3.0.
All four are inside the +/-2 seed-noise band -- v54 was chosen for the
CLEANER ASSUMPTIONS, not a measured win.

**v54 NEEDS A LARGE CORRESPONDENCE POOL -- do not use the old topk=300.**
12-seed paired: topk 300 -> 1200 is worth **+3.50 pairs** (11.25 -> 14.75),
where v49 showed no such need. The operating point is ARCHITECTURE-DEPENDENT.
Ship topk 600-1200 for v54.

**DUSTBIN (SuperGlue OT) -- TESTED AND REJECTED 2026-08-30.** It WORKS as
designed: calibrated scores, P.max 0.92 vs balanced OT's 0.01 ceiling, and
#(P>0.3) correlates +0.537 with the true correspondence count. Balanced OT
structurally cannot do this (no entry ever exceeds 0.1, so NO threshold
selects anything). But calibration never converted into accuracy, and all
three exploitation routes are closed:
  - threshold selection      +0.33 +/- 3.27 over 12 paired seeds
  - dustbin-defined pool     purity 4.78% vs top-300's 5.10% (NOT purer)
  - prop-to-P sampling       the gain was POOL SIZE, not the score
Cost: 6x matching-layer GPU memory in training, +3.3% inference.
LESSON: Sinkhorn optimizes a PER-PAIR objective; the remaining errors are
INTER-PAIR (aliasing). No reweighting of a per-pair score fixes that.
TRAP: `bin_score` init is load-bearing -- SuperGlue's +1.0 assumes dot-product
scores; ours are -||a-b||^2/mu in [-16,-11], so +1.0 makes every row ~100%
dustbin and starves the descriptor gradient for ~45 epochs (v50). Init at
-1.5/mu.

**SINKHORN ITERATIONS: 30 IS ALREADY PAST CONVERGENCE.** Inference sweep on
v54: 10 -> 2181 true inliers, 30 -> 2159, 100 -> 2155, 200 -> 2156. SuperGlue's
100 buys NOTHING; dropping to 10 is a free ~3x on the matching layer.
**BUT THAT 3x IS WORTH ~NOTHING END TO END (measured 2026-09-04).** Full
forward at n=256/512/1024, sink 30 vs 10: 0.88x / 1.11x / 0.99x -- i.e. no
measurable difference, because the matching layer is a tiny slice of a
12-layer attention stack. Top-200 correspondence overlap 97.5-100%, max|dP|
1e-4, so the accuracy claim stands. Component split of the forward: attention
+ sinkhorn 73%, graff encoder 27% (graph build 9.4%, lift 2.3%). CAVEAT: timed
on a GPU concurrently running training, so absolute ms are contended. DO NOT
spend effort on the sinkhorn count as a speed optimization.

**PROP-TO-P RANSAC SAMPLING: mean effect NOT established, but HALVES the seed
variance** (v53 2.91 -> 1.66, v54 2.86 -> 1.34, both caches, same direction).
Paired mean vs uniform at the same pool: +0.92 / -0.58 (opposite signs). Worth
having for reproducibility alone -- one line, inference-only, no retraining.

**PAIRWISE Sim(3) CONSISTENCY -- MEASURED, NOT YET BUILT.** For two candidate
correspondences the inter-line ANGLE is Sim(3)-invariant and the DISTANCE
RATIO equals s (a scale vote SE(3) methods cannot use -- there it is vacuous).
On real GT pairs: angle agreement median 1.79 deg (true) vs 24.76 (false);
gate |dang|<5deg AND scale-vote within 20% keeps 59.4% of TRUE and 5.2% of
FALSE = ~11x enrichment. CAVEAT: "false" here is true-x-RANDOM; real aliases
are individually plausible AND self-consistent, so this is optimistic. The
honest next measurement is true-x-ALIAS using the matcher's own high-scoring
wrong matches.

### CENTRE + SCALE ASSUMPTIONS -- MEASURED 2026-08-29 (user-raised concern)

**The learned encoder does NOT extrapolate outside its training scale range.**
Retention of true GT inliers in the top-200, scaling the 7-Scenes query by k
(effective scale = s_gt/k; found8 trains on [0.25, 32]):
```
                    k=0.01  k=0.1  k=0.5  k=1  k=2  k=10  k=100
v49 ep133 (rawgeo)     57%    85%    95% 100%  95%   69%    12%
v41 (per-cloud sigma) 100%   100%   100% 100% 100%  100%   100%
```
So "a transformer trained at x10 will identify x20" is FALSE: v49 holds inside
the trained range (95% at k=0.5-2) and COLLAPSES to 12% at ~50x outside it.
v41 is flat because per-cloud sigma divides scale out by construction and the
network never sees it. THE TRADE-OFF, both sides now measured:
  - sigma norm: assumption-laden proxy (21.5% biased at FULL overlap, 35.8%
    at 1/8 crop -- see below) but EXACT invariance over unlimited scale range.
  - rawgeo: no coverage assumption, but a hard dependence on training-range
    COVERAGE and no extrapolation.
CONSEQUENCE FOR SUBMAPS: composed submap scales reach ~80, at the edge of
found8's street range [3,100] -- exactly where rawgeo starts to degrade. A
concrete reason v49 may underperform on submaps despite matching v41 on 7S.

**The equivariant centre c does NOT correspond across the two clouds, but the
effect is SMALL.** ||s R c_q + t - c_r|| in scene-radius units, cropping the
query: 0.318 (full) / 0.326 / 0.353 / 0.356 (1/8). Unlike sigma this is NOT
mainly a partial-overlap effect -- the centres already disagree by ~1/3 of a
scene radius at FULL overlap, because the two MODALITIES detect different line
sets. ORACLE TEST (give the query the reference's centre pulled through the GT
transform): GT-corresponding descriptors get only **4.5% closer**, and an
oracle sigma on top adds NOTHING. So the misalignment is real but the
representation tolerates it -- do not spend effort "fixing" the centre.
NOTE a shared centre is not directly implementable anyway: transferring c
across an UNKNOWN transform is the very problem being solved; the equivariant
construction is already that attempt.

**Per-cloud sigma vs LOCAL sigma under partial overlap** (measured same day):
global 21.5%/14.2%/20.8%/35.8% median error at crop 1/0.5/0.25/0.125 vs local
(k=10) 12.5%/11.5%/16.6%/25.7%. Local is better everywhere and they drift in
OPPOSITE directions (global sags to 0.642, local climbs to 1.246). Neither is
unbiased: scale is a RELATION BETWEEN clouds, so no single-cloud statistic can
be correct in general.

### Architecture variants TESTED AND REJECTED on found8
| arm | change from v41 | tuned 7S | tuned KITTI | cost | verdict |
|---|---|---|---|---|---|
| v40 | two graphs + geo_edge (upstream-style) | 14.7 | 3.0 | 1.00x | tie; less principled |
| v42 | 12 -> 6 GNN layers | 13.0 | 2.7 | 0.68x | REJECT: -30% matcher recall |
| v44 | + geometric attention bias | 14.7 | 3.3 | **1.65x** | REJECT: parity at 65% more compute |
| v45 | + band-pass graph wavelets | 13.0 | 3.0 | 1.03x | REJECT: worse on both |

**So: three separate attempts to add further geometric structure to the
Grassmannian encoder all failed to improve it.** That is the headline negative
result — the unified representation is sufficient on its own.

### LOCALITY (`LOCAL=1`) -> v70_local: PROMISING SUBMAP LEAD (2026-09-06)

Submap locality was MEASURABLY ABSENT from training: correspondence
concentration (radius of matched ref lines / radius of the whole ref cloud;
1.0 = scattered) was **0.98 for the generic `submap` scenario** and ~1.00 for
15 of 17 scenarios -- only `street_submap` (0.28) was a real submap, so the
network saw localized correspondence ONLY with street geometry (7.8% of
pairs). `LOCAL=1` makes locality a REGIME AXIS any pool can be drawn in
(29.1% of pairs, reference forced 2.5-8x the query, ~95% outlier).

`v70_local` = same architecture + every hyperparameter as v54/v69, trained on
`synthetic_local1` (SOUND+LOCAL). v69 is the control (LOCAL=0).
**KITTI submaps, v70 ep150 (MID-TRAINING) vs v69 ep248 (converged), per-pair
medians over 10 seeds, n=14 INDEPENDENT pairs:**
    rot median  16.75 -> **6.38** deg      mean 66.67 -> 17.77
    pairs <10 deg  4/14 -> **9/14**        pairs <5 deg 3/14 -> 4/14
    v70 better on 8/14   wilcoxon p=0.135   paired t p=0.038
    McNemar on the <10 deg outcome: **5 gained, 0 lost, p~0.06**
**MECHANISM: it rescues four complete 180-deg FLIPS** (pairs 2/3/8/12:
178.8->6.5, 168.3->6.0, 177.5->2.4, 171.3->3.7) while costing +1 to +16 deg on
five already-working pairs. So the effect is CATASTROPHIC-FAILURE ELIMINATION,
not uniform improvement -- which is why the rank test (0.135) and the magnitude
test (0.038) disagree. Strict @5 barely moves (0.00 -> 0.53/14) because it
needs e_s<10% AND e_R<5 simultaneously.
**NOT A RESULT YET: p~0.06-0.14 at n=14, and v70 is only ~60% trained.**
STATS TRAP: an earlier run reported p=5.2e-10 by treating 14 pairs x 10 seeds
as 140 independent observations. Seeds are REPEATED MEASURES of the same
scene; aggregate within pair first, then test on n=14.
OWED: re-test at convergence, and a 7-Scenes check that locality has not cost
indoor accuracy (29% of training pairs changed regime).

### GENERATOR REBALANCED + SIMPLIFIED (2026-09-04) — `SOUND=1`, opt-in
The deferred rebalance is now BUILT and MEASURED (not yet trained on).
Full detail: `docs/scalepluckernet_dataset_flags.md`.

**Simplification.** The 193-line if/elif chain of 16 hand-written scenarios in
`_generate_pair` is now a declarative `_SPEC` table + `_sample_scenario()`.
`building`/`atrium`/`cluttered` were byte-identical apart from `pool_type`, so
"why these sixteen?" had no answer; the table makes the two real axes explicit
(STRUCTURE = which line pool, REGIME = sizes/overlap/noise). The calibrated
street constants are transcribed verbatim — do NOT "tidy" them, they are what
the zero-shot claim rests on. **VERIFIED by 85 per-scenario KS tests (17
scenarios x 5 fields, Bonferroni): no significant difference, and
building/atrium/cluttered now return identical p-values.**

**Rebalance (`SOUND=1`, OFF by default; `SOUND=0` reproduces found8 exactly).**
Probing the real code path reproduces the 8.1% figure (8.0%) and localizes it:
- **Rotation is the dominant loss, uniform across the mix** — every scenario
  except `street_mono` sits at median ~90 deg, only ~32% below 58. Uniform-in-
  angle only *sounds* assumption-free; uniformity is parameterization-dependent
  and starves the 1-30 deg band both benchmarks occupy.
- **`building`/`atrium`/`cluttered` were WORST on scale (18.1%)**, below the
  generic `room`/`manhattan` (~36%): their flat log-uniform over [0.25,100]
  spreads mass over 6 octaves, so the scenarios NAMED for indoor covered the
  indoor regime worst. They differ from `room` only in pool, so SOUND gives
  them `room`'s scale law (keeping the 30% metric<->metric bump).
The rotation fix is a MIXTURE (half uniform-angle, half log-uniform), **not a
cap** — v19 capped at 90 deg and got 4.9% retention at 180 vs v41's 91.2%.
Support is untouched: still full SO(3), still 8.8% above 150 deg.

    regime                              found8   SOUND
    7-Scenes (s 1.19-3.06, rot<=58)       8.0%   15.4%
    KITTI mono_best (s 8-42, rot<=12)    10.4%   14.1%
    indoor-pool scenarios, scale in band 18.0%   31.9%
    median rotation                       80.0    32.3 deg

GT verified vs found8 (400-pair smoke): dir residual 10.04 vs 10.51 deg,
moment 0.135 vs 0.143 — same noise floor, better coverage.
**SUBMAP WAS NEVER REALLY IN THE DATA (measured 2026-09-05) -> `LOCAL=1`.**
Correspondence concentration (radius of MATCHED ref lines / radius of the whole
ref cloud; 1.0 = scattered over everything): `street_submap` **0.28**, generic
`submap` **0.98**, all 15 other scenarios **~1.00**. So the `submap` scenario
modelled a submap as SIZE ASYMMETRY, not spatial locality, and the network saw
localized correspondence ONLY with street geometry (7.8% of pairs). A plausible
contributor to KITTI submap 0/14 while the GT-corr oracle passes. `LOCAL=1`
(opt-in, `LOCAL=0` bit-identical) makes locality a REGIME AXIS any pool can be
drawn in (`LOCAL_P`=0.25): correspondences confined to a ball in the reference,
rest outliers, AND the reference forced 2.5-8x the query -- windowing alone
leaves a same-size map, which is not the hard regime. Full mix: submap-regime
pairs 7.8% -> 28.8%, ref/query 8.0x, 95% of the reference outlier. GT noise
floor unchanged (dir 10.63 vs 10.51 deg). Detail:
`docs/scalepluckernet_dataset_flags.md`.

**SOUND TRAINED AND TESTED (2026-09-05): COVERAGE DID NOT CONVERT.** `v69_sound`
= v54's architecture and EVERY hyperparameter (copied from v54's checkpoint
config), trained from scratch on `synthetic_sound1`, so training data is the
only variable. Real 7-Scenes @5, **15 PAIRED seeds**, topk600/tau1.5 (both
checkpoints cached through the SAME pipeline the same day):
    v54 15.67+/-1.85 | v69 15.93+/-2.14 | paired diff **+0.27**, t=0.34,
    p=0.74 (t-test) / 0.80 (wilcoxon), 7/15 seeds favour v69.
**Statistically indistinguishable.** Lifting 7-Scenes regime coverage
8.0%->15.5% bought NOTHING on the benchmark. Trainer val is not just useless
here but ACTIVELY misleading: v69 reached val 36.7 vs v54's 34.2 -- but on a
DIFFERENT val set, and the 2x2 cross-eval shows each model wins on its OWN
distribution (found8 val: v54 41.89 > v69 40.92; sound1 val: v69 43.57 > v54
43.14), i.e. SOUND changes WHICH distribution you are good at, not how good.
TWO PROCESS FAILURES worth remembering: (a) a 5-seed unpaired run read +1.8 and
an earlier one +4.2; both evaporated to +0.27 under 15 paired seeds -- 5 seeds
CANNOT resolve a 2-pair effect, use PAIRED seeds; (b) the +4.2 was inflated by
a STALE CACHE (`scratchpad_7s_v54.pkl` dated 08-31, predating the
`matcher_input` change) -- ALWAYS check cache mtimes before an A/B; fresh v54
reproduces the recorded 15.0 exactly.
**MATURE RE-TEST DONE (v69 ep232 vs v54 ep239, 15 paired seeds) -- REPLICATES
EXACTLY.** topk600 (tuned): 15.67 vs 15.67, diff **+0.00**, p=1.00. topk200
(shipped): 11.87 vs 14.60, diff **+2.73**, t=6.19, **p<0.0001**, 14/15 seeds.
topk1200: +0.87, p=0.36. So the epoch handicap was NOT the explanation: 87 more
epochs moved the tuned-point difference from +0.27 to +0.00. CONCLUSION IS
STABLE: coverage bought ROBUSTNESS (topk spread v54 3.80 vs v69 1.07), NOT
peak accuracy.
**BUT SOUND DID BUY OPERATING-POINT ROBUSTNESS (15 paired seeds, 7-Scenes @5):**
    topk 200 (shipped default) v54 11.87 | v69 14.53  diff +2.67 **p=0.0004**
    topk 600 (v54 optimum)     v54 15.67 | v69 15.93  diff +0.27   p=0.74
    topk 1200                  v54 13.60 | v69 14.20  diff +0.60   p=0.53
Peak is a TIE; the spread across topk is v54 **3.80** vs v69 **1.73**. So the
coverage rebalance flattened the topk curve rather than raising the peak --
v69 performs near its best AT THE SHIPPED DEFAULT, where v54 loses 3.8 pairs.
That matters because the optimum is checkpoint-dependent and must currently be
re-swept per checkpoint; an insensitive checkpoint needs no such tuning and is
less likely to be judged at the wrong operating point. Only 1 of 3 cells is
significant (survives Bonferroni), so state it narrowly: ROBUSTNESS, not
accuracy.

**COVERAGE IS NOT ACCURACY: nothing has been trained on it yet.** The dataset
was NOT generated — `generate_split` accumulates in RAM (~15 GB at 300k, the
same peak that OOM-killed the found8 valid split); command in DATASET_FLAGS.md.

---

## 3. Key results (v19)

### 7-Scenes (37 pairs; success = `e_s<10%` **and** `e_R<5°`)
- **UNIFIED solver (SHIPPED 2026-08-14, `solve_sim3_unified`, real v19 cached
  prob): 18/37 @5°, 23/37 @10°, med `3.58° / 6.9% / 0.132 m`, ~126 ms/pair CPU.**
  Reproduce: `tools/cache_matcher.py --dataset 7scenes` → `tools/eval_unified_shipped.py
  scratchpad_7s.pkl`. Remaining fails: 5 matcher-recall rotation flips +
  redkitchen/office scale blow-ups (correct R, prior-free scale degeneracy on
  repetitive/near-coplanar geometry) — not refinable, matcher-bound.
- (SUPERSEDED, retired 2026-08-14) Two-stage 2-line+G(2,4), TUNED 2026-08-13:
  **20/37 @5**, 26/37 @10, med `6.8% / 4.28° / 0.160 m` (per-pair log
  `scratchpad_7s_shipped_tuned.txt`; tools now crash against the rewritten lib).
- (OLD, superseded) register() grass+refit: 19/37, med `5.4% / 4.28° / 0.12 m`.
- corr-free variant (no matcher, checkpoint-independent): 8/37.
- Oracle (GT correspondences, checkpoint-independent): 36/37.

### Baseline grid — matcher × solver, success out of 37 (paper `tab:grid`)
All solvers consume the **same** top-200 correspondences from each matcher.

| matcher ↓ \ solver → | **ours** (verif) | Bartoli | Point+Umeyama | Grassmann |
|---|---|---|---|---|
| **ScalePluckerNet (ours)** | **18** | 3 | 9 | 2 |
| PlueckerNet-SE3 +prenorm | 17 | 5 | 15 | 2 |
| PlueckerNet-SE3 | 14 | 2 | 14 | 0 |
| mutual-NN | 10 | 0 | 0 | 0 |
| line-ICP (standalone, no corr) | — | — | — | **0** |

Time/pair: ours **0.2 s GPU / 27 s CPU**; all baseline solvers **~0.08–0.14 s**.
Takeaways: our solver wins every matcher column; consensus-max solvers (Bartoli,
Grassmann) and point reduction never exceed 5/37 (false-consensus); point-Umeyama
and PlueckerNet-SE3+prenorm are competitive **only** indoors + strong matcher.

### KITTI (seqs 06, 07; round2, lidarv3) — prior-free
- **UNIFIED solver (SHIPPED 2026-08-14, cached prob): 2/2 PASS, med `2.43° /
  2.8%`, ~150 ms/pair** (`tools/eval_unified_shipped.py scratchpad_kitti_v19.pkl`).
  No metric scale prior, no PCM — the 3-line minimal set + G(2,4) consensus
  recovers scale under 10% on both.
- (SUPERSEDED, retired) Two-stage tuned config (2026-08-13): 2/2 —
  06 = `7.1% / 1.52° / 13.96m`, 07 = `2.3% / 1.91° / 4.49m`.
- (OLD, superseded) register()/PCM path only got 1/2 (06 scale ~30% fail); the metric
  prior was a crutch, not a fix — the prior-free minimal-set solver beats it.

### KITTI v2 benchmark (2026-08-14, harder protocol — drives v21)
- New benchmark = 7-Scenes + KITTI **mono_best full-map** + **14 submap
  quarters**; drift-corrected GT corr via `tools/build_kitti_gt_corr_v2.py`
  (measured mono-map warp median 2–13 m → 1.0 m gate), seq 04 excluded.
  Caches: `scratchpad_kitti_monobest_v19.pkl`, `scratchpad_kitti_camlines_v19.pkl`;
  submap tools `tools/build_kitti_submap_gt_corr.py`, `tools/eval_kitti_submap*.py`.
- mono_best true scales reach ~39 (submap-composed ~80). This used to require
  `SMAX=100`; the scale clamp no longer exists (§9), so nothing to set.
- **KITTI submap scramble = 0/14 with v19** while the GT-corr oracle passes —
  the matcher had never seen full-SO(3) / large-scale / drifted regimes. This
  measured failure motivated the FOUND (v21) generator (§10).

### RANSAC stress test — fixed X%-inlier real-GT-corr sets (2026-08-16, ACTIVE)
- **REFRESHED for the shipped Grass-2L solver (2026-08-19,
  `eval_ransac_noisy.py` now calls `solve_sim3`; --taus first value = prop
  cutoff).** Best tau 9–12° (GT-corr noise floor wants 2–3× the matcher-cache
  4–5° — tau tracks the noise floor): **7S @5 = 62/89/98 per 185 (10/15/20%),
  rot<5° 95/111/117; KITTI 6/5/6 per 10 (10% beats the old solver's
  30k-sample 5/10); submap 13/15/21 per 70 — records**, all at nsamp 3000,
  30–74 ms/case (old 3L needed 30k samples ≈ 30× compute to approach this;
  its only remaining lead: 7S-15% @5 117 at 30k). Log
  `scratchpad_ransac_gralt_stress.txt`. Older bullets below = the RETIRED
  3-line solver, kept for history.
Matcher-free solver benchmark while v21 trains. Builder
`tools/build_noisy_corr_dataset.py --dataset {7scenes,kitti,kitti_submap}
--inlier 0.10|0.15|0.20` (generalized from the old fixed-20% script, same
seeding — old 20% 7-Scenes sets reproduce); sets live in
`test_data/7scenes/noisy_corr_XX/`, `test_data/kitti/{noisy,submap_noisy}_corr_XX/`
(pairs×5 seeds; n_true≤40 real GT matches + random outliers, shuffled, GT pose
+ inlier mask). Eval `tools/eval_ransac_noisy.py <dir>` — builds a {0,1} prob
from the corr list so `solve_sim3` samples exactly that set; flags
`--nsamp --taus --refit_tau --rb --prenorm_s0 --per_case`.
- **`--prenorm_s0` REQUIRED on submaps**: true scales 8.6–42×, the lib's hard
  (0.05, 20) clamp rejects truth; the flag pre-scales query by the extent ratio
  (lib frozen during v21 training).
- **KEY FINDING 1 — the shipped (1,2°) G(2,4) ladder COLLAPSES on GT-corr sets**
  (7S 20%: 59/185 <5°, med 8.2°; 10%: 25/185, med 106°). GT matches carry the
  full ~8° cross-modal noise floor (15°/1m gate), unlike the matcher's
  confidence-filtered top-200 the (1,2°) was tuned on. Ladder width DOMINATES
  sample budget: (3,6,9°)+rb 3° at nsamp 3000 beats (1,2°) at 30000 everywhere
  (7S 10%: 77 vs 44/185 rot<5°). **(3,6,9°)+rb 3°: 7S 20% → 118/185 <5° med
  4.08°; 15% → 96/185 med 4.83°; 10% → 77/185 med 6.03°.**
- **KEY FINDING 2 — KITTI additionally needs the sample budget**: at (3,6,9°),
  nsamp 3000→30000 lifts 10% from 1/10 → **5/10 @5 (rot med 3.82°, e_s 4.3%,
  e_t 7.3 m on 240–520 m maps)**; 15% = 5/10 @5, 7/10 @10.
- **NEGATIVE (2026-08-17) — one-SVD joint (R,t,s) hypothesis generator loses.**
  `tools/eval_ransac_hypogen.py`: the 3 pairwise closest-point midpoints of a
  line triple are Sim(3)-covariant virtual points → batched Umeyama gives
  (R,t,s) in ONE SVD, sign-free, position-aware. Same triples/ladder/refine:
  7S 15% @5 = 49 vs 90 (rot<5° 74 vs 122), 7S 10% 35 vs 42, submap 15% 1 vs 11.
  Cause: closest-point construction is lever-arm noise amplification (error ∝
  noise/sin(pair angle)) — the ~8° direction noise becomes large virtual-point
  error, while the shipped factorization keeps R on bounded-noise unit
  directions and (t,s) on a conditioned linear solve. Pair-angle gating
  (par_max 0.9/0.8) makes it worse (44/36 @5) — starves the pool faster than
  it cleans it. Speed note: per-sample solves are ~5% of runtime (G(2,4)
  scoring ~95%), so solver fusion was never a direct speedup anyway — cut
  nsamp (better sampling) to go faster.
- **Grassmann ALTERNATING closed-form Sim(3) solver (2026-08-17, promising).**
  From the derivation note `~/Downloads/sim3_grassmann_closed_form_solver.pdf`
  (projection cost on affine subspaces; exact latent lifting; Block1 latents +
  Block2 similarity-Procrustes, both closed-form, monotone descent). Implemented
  batched as `tools/eval_sim3_table.py --solver gralt` — SIGN-INVARIANT by
  construction (projectors + foot offsets d×m; verified under random flips).
  Facts: GT is an exact fixed point (impl verified to 1e-15); convergence is
  LINEAR/slow (3L needs ~400 iters for exact minimal-set recovery, 40 iters
  suffice as RANSAC hypotheses under the ~8° real noise floor; 2L slower, 100);
  the 180° flip family are LOCAL MINIMA of the cost — it cannot rescue a
  wrong-sign init (synthetic: proc-init recovery 30-41% under random flips).
  On real v25 caches as hypothesis generator (proc-init polish of the shipped
  minimal solve): **7S 17/37 @5 for BOTH 2L (ns4000, (1,2)/g6/rb3) and 3L
  ((1,2)/g4/rb1) — one above the SVD rows' 16**; mono_best 2/5 (neutral init
  wins there); submaps unchanged (matcher-bound). ~0.5-0.9 s/pair.
  **Converged-cost self-consistency prefilter** (redundant DoF: 12 vs 7 for 3L):
  cost<0.19 keeps 89% pure triples, rejects 96% contaminated (2L: 0.12 →
  90%/65%) — identical results, scoring-cost reduction only. **gralt as FINAL
  refiner LOSES to the robust G(2,4) FD refine** (plain L2 vs Cauchy on the
  strict pool: 7S 14-15 vs 17) — use it as generator only. **SKEW
  OBSERVABILITY GATE (2L, `--skew_min`): |(d1×d2)·(f2−f1)| > 0.05 (prenormed)
  drops scale-degenerate near-coplanar pairs (which have ~ZERO consistency
  cost — cost_max can't catch them): 7S 17/37 with med 3.91°, <5° 23, <10° 33,
  s 8.0% — best rotation cells in the table, free. 0.2 → s 6.4% but −1 pair.
  ⚠ SUPERSEDED 2026-10-07 — the next clause is WRONG on the current cells:
  measured at topk 200/nsamp 8000/3 seeds the gate is ESSENTIAL on submaps
  (rot<10 2 without it vs 10 with it, median 102° vs 7.7°) and a wash indoors
  but 2.6x faster. See §2's 2026-10-07 block. Original (v27-era) claim: it
  HURTS weak-matcher regimes (mono_best 2→1/5, submap 1→0/14) — starves the
  thin pure pool. SHIP-LEAN (user, 2026-08-17): Grass 2L + cmax 0.12 +
  skew 0.05, pending re-confirm on final v25; lib port blocked by training.**
  **v27 DEEP-TUNE + SHIP DECISION (2026-08-18, user: SHIP GRASS 2L).** On v27
  (dealias, ep147) caches: shipped-3L best = 19/37; Grass 2L deep-tuned →
  **20/37 @5 (peak cell 21), @10 26, rot med 3.84°, <5° 25, s 4.1%, t 0.121 m**
  at ladder **(1,2,3°)/gate 4°/rb 1°, skew 0.1** (stable across skew 0.1–0.2;
  finer ladder (1,1.5,2°)+sk0.1 = the 21 peak). mono_best **3/5** (rot med
  4.18°, s 9.4%) at (3,6,9)/g6 — vs shipped-3L 1/5; submap 0/14 (rot med
  25.9°, matcher-bound). Knobs: cost filter = speed-only everywhere; alt 150 /
  ns 8000 / exhaustive all flat-or-worse (selection-limited); skew gate no
  longer hurts outdoors with v27. Exhaustive certs: 18/18/2/0. Logs
  `scratchpad_gralt_{deeptune,final}_v27.txt`, `scratchpad_v27_cmp.txt`.
  TODO when training frees the submodule: port Grass-2L generator + cmax +
  skew gate into lib (G(2,4) selection + Cauchy refine unchanged); E2E version
  = weighted-alternation head (weights = P in both closed-form blocks,
  warm-start + short unroll), pose loss + BCE, inference identical.**
  **ONLINE profile + clean impl (2026-08-18): `tools/gralt_solver.py`**
  (`solve_sim3_gralt`, importable, = the lib-port source; CLI runs the shipped
  eval). Skew gate moved PRE-solve; two-phase alternation with safe phase-1
  cost prune (monotone descent). Accuracy BIT-IDENTICAL from 100 iters down to
  (3,6) and even 0 — **7S 20/37 @ ~140 ms/pair, monobest 3/5 @ 173 ms** (5.5×
  faster than the 770 ms reference; at speed parity with shipped-3L). 0-iter
  ABLATION: with procrustes init the accuracy comes from skew gate +
  init-cost filter + (1,2,3) ladder + refine — the alternation's value is the
  sign-free neutral mode, the principled cost, and E2E differentiability, not
  benchmark points. nsamp 2000 → −2 pairs (keep 4000).
  **MIXED 50/50
  2L+3L pool (`--nline 23`) LOSES indoors** (7S 14 vs 17 @5; the 2L half's
  scale-degenerate hypotheses win selections at the tight ladder, s med →12%);
  small mono_best gain only (s 9.1→8.2%). Logs:
  `scratchpad_gralt_{sweep,ab,exh,mix}_v25.txt`, `scratchpad_table_sweep_v25.txt`.
- **Submaps stay solver-hard** even at 30k+wide+s0-prenorm: 10% → 10/70 @5
  (rot<5° 20/70, med 7.5°); 15% → 12/70 @5. Truth itself is noisy there
  (drift-corrected corr, spans with RMSE up to 7 m) — part of the gap is the
  benchmark, not the solver. Logs: `scratchpad_ransac10_shipped.txt`,
  `scratchpad_ransac10_tauswide.txt`, `scratchpad_ransac10_ns30k.txt`,
  `scratchpad_ransac15_tauswide.txt`, `scratchpad_ransac_ns30k_tauswide.txt`.

### Rotation estimator study (37-pair, `tab:rotation_real`) — LOCKED v19 (ep196), fixed loader
End-to-end strict success (`e_s<10% ∧ e_R<5°`), same-session (2026-08-09):
- **Grassmann RANSAC + inlier refit (ours, SHIPPED default) 19/37, med e_R 4.28°, 0 flips**
- L2 candidates + verification 18/37, med e_R 4.16°, 0 flips
- Grassmann RANSAC, NO refit 8/37, med e_R 5.53° (the un-refit minimal-set cliff)
- Shin et al. their code (BnB) degenerate (0.4° inlier gate; loosening → intractable)

**The refit finding (2026-08-09) — grass is now the shipped default.** Path:
(1) tuned `grass_ransac_rotation` consensus = **thresh=16° + `sum` (direction +
G(2,4))** — clear peak, fixes the old direction-only collapse (5/9/12 @20.8° →
better). (2) BUT tuned grass still gave only **8/37 end-to-end** — its rotations
come from **minimal 2-corr SVD** (2 noisy lines), errors clustering 5–8°, dying at
the <5° gate. NOT a model-load bug (both grass & L2 consume the identical `prob`
from the same `sign_inv=True` model; L2 was 18/37 same run), NOT a local minimum
(RANSAC is a global minimal-set search, no descent to trap). (3) **Fix = global
inlier refit:** each returned mode is re-solved on its full direction-inlier set
via warm-started sign-aware Procrustes (== Horn's quaternion method, in-basin so
no flip). This lifts grass **8/37 → 19/37**, med e_R 5.53°→4.28° — parity with /
slightly above L2 (18/37), 0 flips. SHIPPED in `grass_ransac_rotation`;
`GRASS_NOREFIT=1` ablates back to 8/37. So grass is the headline method AND
competitive — no headline sacrifice. Decoupled GT-corr+50%-outlier study still
shows tuned grass 34/37 @2.35° (== L2); the gap was always the minimal-set solve,
not the threshold. `tab:grid` ours×grass row (direction-only baseline, 2/37)
is separate/unaffected — the shipped grass ≠ that baseline.
Re-run tools: `tools/bench_sim3_solver.py <ckpt> base` (default = grass+refit;
`GRASS_NOREFIT=1`/`SOLVER_ROT_MODE=candidates` for A/B),
`scratchpad/bench_l2_vs_grass2.py`, `scratchpad/tune_rot2.py`.

---

## 3b. Evaluation cells and the mono line maps (2026-09-09)

**THE THREE PAPER CELLS (user decision 2026-09-09; 7-Scenes, depth-only and
NCLT all dropped): ScanNet++ mono->LiDAR (indoor), KITTI mono->LiDAR full map
(outdoor), KITTI submap quarters (partial overlap).** References: ScanNet++
dihedral **crease** edges from the Faro mesh, KITTI `lidarv3`. The three cells
span indoor/outdoor and full/partial overlap, which is the coverage the claim
needs.

**NCLT WAS DROPPED, and the reason is a finding worth keeping (2026-09-09).**
Its maps are fine and the cell is not broken -- 4/5 spans validate, and fed GT
correspondences the solver recovers 3/4 at 20% inliers. But EVERY checkpoint
scores **0.00% P@200 against a 0.0078% chance baseline**, i.e. exactly random,
while the SAME checkpoint on the SAME NCLT geometry scores **100% self-match on
the mono map and 99.4% on the LiDAR map**. So the geometry and the descriptors
are sound and the failure is purely CROSS-POPULATION -- and total, where
ScanNet++ retains a real signal at 227x chance (8.38% vs 0.037%). Leading
suspect, unconfirmed: the two maps' median line lengths differ **7.3x**
(0.46 m mono vs 3.15 m LOAM) where ScanNet++ -- which works -- differs only
2.3x; splitting the reference to query length did NOT recover it, but that test
was confounded by the line cap (corr 108 -> 21), so it is inconclusive either
way. Note also that v72's XMODAL data targeted exactly the overlap axis NCLT
occupies and moved it not at all. Keep the maps; NCLT is a candidate LIMITATION
paragraph (the self=100%/cross=0% contrast is strong evidence FOR the
cross-modal framing), not a benchmark cell.

**THE MONO MAPS ARE STRUCTURE-PLP-SLAM NATIVE LINE MAPS, NOT TRIANGULATED.**
Same scene, same reference, same matcher, only the front-end differs:
Structure-PLP-SLAM **60.5% P@200** vs PL-SLAM + triangulation-from-keyframe-poses
**0.0%** (0-3 true correspondences against hundreds). PL-SLAM won the earlier
bake-off on TRAJECTORY quality, and that is exactly the trap: **selecting a SLAM
front-end by ATE/APE is not sufficient when the deliverable is a MAP.** KITTI
never used the triangulation (`mono_best.db`), which is the only reason that cell
ever worked. Two independent instances of this lesson -- worth the paper.

**Five bugs had to be fixed in Structure-PLP-SLAM before 8/30 ScanNet++ scenes
would run at all** (full detail: `docs/structure_plp_slam_build.md`). The root
cause was `map_database::clear()` never freeing `_landmarks_line`, so every
tracking reset left Line objects pointing at freed keyframes and the next
monocular init crashed in the global BA. Also: `-march=native` vs the external
g2o's Eigen alignment; an unlocked ZMQ line publisher corrupting the heap; null
`Line*` in the BAs; and `match_frame_and_landmarks_line` indexing the ORB
KEYPOINT vector with a KEYLINE index -- which fires on exactly the low-texture
line-rich frames this project targets and corrupted the Lowe ratio test for
every line match that did not crash. **Build in `build2/`, never `build/`.**

**FEATURE TUNING: MORE FEATURES IS WORSE.** 4 configs x 35 sequences, all 140
runs clean. Usable maps / median GT correspondences / median ATE:
    base (1000 kp, FAST 20-7)   **32/35**  118  0.030   <- SHIPPED
    dense (3000 kp)               25/35  112  0.032
    easyinit (relaxed mono init)  25/35   79  0.035
    lowtex (3000 kp, FAST 10-4)   27/35   73  0.050
The stock ORB budget wins on every column. Raising it only helped before the
keyline/keypoint index bug was fixed -- that bug is what used to punish small
keypoint counts. One sequence needs a fallback (`036bce3393` -> lowtex); the
global variant is chosen by USABLE COUNT and fallbacks by ATE, never by
correspondence count (that would select maps on the number the benchmark scores).

**FINAL SET: ScanNet++ 29 usable (of 30), KITTI 5 full + 14 submaps.** (NCLT
4/5 built and validated, kept on disk but OUT of the benchmark -- see above.)
ScanNet++ median ATE 0.029 m, alignment-vs-null ratio 5.2, 116 correspondences,
10.7% query overlap. Dropped: `nclt span2` (1 line), `scannetpp 0452249a1e`.

**EVERY MONO MAP IS SCREENED BEFORE USE** -- `tools/validate_splp_maps.py`.
Umeyama ATE against GT, then the non-circular part: median perpendicular
distance from GT-transformed query lines to the nearest reference line, versus
the SAME statistic under a random rotation. Usable = ratio > 2 and >= 12
correspondences. A front-end can have a fine ATE and a useless map; only the
ratio sees that.

**CHECKPOINT COMPARISON -- THE FIRST ONE THAT RANKS ANYTHING (2026-09-09).**
Every earlier run of this comparison used the triangulated maps and scored 0%
for every checkpoint. ScanNet++ mono->LiDAR, n=29, PAIRED per-scene P@200
(deterministic -- the matcher forward has no seed noise and the pair set is built
once, so the only variance is between scenes):
    v67_livewarm 8.55 | v69_sound 8.38 | v54_noang 7.93 | v72_xmodal2 4.95 | v70_local 4.40
    v67-v69 +0.17 p=0.50   v54-v69 -0.45 p=0.75            -> THREE-WAY TIE
    v54-v67 -0.62 p=0.031  (5/29 wins; dies under Bonferroni over 10 tests)
    v54-v70 +3.53 p<0.001  v54-v72 +2.98 p=0.001           -> LOCAL/XMODAL LOSE
**No training-data change since v54 has beaten v54 on the real cross-modal
cell.** SOUND ties here exactly as it did on 7-Scenes. LOCAL and XMODAL cost 3-4
points of P@200 indoors -- but both LEAD on KITTI submaps (rot med v72 7.89 /
v70 9.21 vs v54 35.13), the regime they were built for, so it is a real trade.
Other cells: KITTI full n=5 (v67 1.00% / 3.4 <5° / 2.69°), submap n=14.

**THE RANKING IS TRUSTWORTHY BECAUSE THE ORACLE PASSES.** Fed GT
correspondences, the solver recovers **28/29 ScanNet++ pairs at <8°** (one 180°
flip, `04d0dc245b`), so that cell is matcher-bound by construction and P@200 is
the right statistic. **NCLT is matcher-bound too but at 0.00% for EVERY
checkpoint** while the oracle solves 3/4 pairs at 20% inliers (2.21/7.97/2.61°;
span0 is a genuine 180° corridor flip). Nothing has ever matched on NCLT.

**TWO MEASUREMENT TRAPS, both hit and both now encoded in the tools:**
 1. The GT-correspondence gate is an ABSOLUTE perpendicular distance and must
    track scene size: 0.15 m ScanNet++, 0.5 m NCLT, **5 m KITTI**. At 0.5 m the
    KITTI cell yields n=1 full / n=0 submap and VANISHES from the table silently.
 2. Subsample maps to the line cap **BY LENGTH, NEVER RANDOMLY.** Every NCLT
    LOAM reference is 1958-6865 lines against a 1500 cap, so a random draw
    discarded up to 78% of the reference and most of its GT correspondences
    (span0 146 -> 33) -- which is most of why NCLT first read as a broken cell
    rather than a matcher failure. Fixing it moved ScanNet++ P@200 up ~0.6-1.3
    points across the board too.

Tools: `tools/run_splp_maps.sh` (parallel + retries), `tools/make_splp_variants.py`,
`tools/splp_sweep.sh`, `tools/splp_pick_best.py`, `tools/splp_cells.py` (the one
cell definition, shared), `tools/checkpoint_compare.py`.

---

## 4. Repository map

```
scale-aware-cross-modal-registration/           # = SCALAR (repo root)
├── baselines/                 # SCALAR baseline code (NOT in ScalePluckerNet)
│   ├── solvers.py             # B2 Bartoli-Hartley-Kahl'03 Sim3 RANSAC, B3 Sim3
│   │                          #   line-ICP, B4 midpoint-Umeyama point reduction
│   │                          #   (+ TEASER hook), umeyama_sim3
│   └── run_grid.py            # matcher × solver grid, 7-Scenes + KITTI, w/ time
│                              #   (hybrid: GPU PlueckerNet / CPU solver)
├── tools/                     # eval harnesses (2026-10-29: most of the old list is in attic/)
│   ├── eval_matchers_real.py     # THE current matcher x solver eval on the real cells
│   ├── eval_registration_gt.py   # load_network (library)
│   ├── baseline_tables.py, all_cells_benchmark.py, cache_baseline_corr.py
│   │                             # libraries imported by live tools; their own
│   │                             #   solver calls use the REMOVED API (stale)
│   ├── fullrange_sp/             # the other session's generator/eval work
│   └── build_kitti_gt_corr_v2.py, build_kitti_submap_gt_corr.py  # GT corr
│   [attic/2026-09-10_cleanup/: cache_matcher, full_results, eval_ransac_noisy,
│    judge_ckpt, eval_matcher_gt, baseline_grid, ...;
│    attic/2026-10-29_solver/: sim3_stress*, alias_audit, eval_oracle_gt,
│    runtime_table, ts_refine, kitti_* studies, viz/fig1_panel — stale against
│    the rewritten solver, README there]
├── third_party/
│   ├── ScalePluckerNet/       # OUR method. registration.py = end-to-end entry;
│   │                          #   cpp/ = C++ solver port. ONE encoder (ordinal_q), ONE
│   │                          #   generator (fullrange_gen.py);
│   │                          #   generate_synthetic.py is 226 lines, no flags
│   ├── Structure-PLP-SLAM/    # builds the mono QUERY maps — 14 eval tools need it
│   ├── TEASER-plusplus/       # baseline
│   └── PlueckerNet/           # PlueckerNet-SE3 baseline (Liu 2021, CVPR)
│                              # REMOVED 2026-10-07: scalelsd, plvs, PL-SLAM
│                              # (unused/worse); iSDF + Structure-SLAM-PointLine
│                              # moved to ~/online-line-mapping/
│                              #   weights: output/semantic3D/preTrained/*.pth
├── test_data/
│   ├── 7scenes/               # *_rgbd.db (ref), *_mono.db (query), gt_corr/*.npz
│   └── kitti/                 # {06,07}_camlines.db, lidar_lines/{seq}_lidarv3.db
└── attic/                     # retired experiments/prototypes
    ├── tools_solver_ablations/  # 31 solver A/B harnesses + verdict README
    └── tools_stale_registerapi/ # register()-era one-offs
```

---

## 5. Solver building blocks (`lib/sim3_solver.py`, FROZEN 2026-10-29)

Public API: `solve_sim3(p_q, p_r, prob, ...)` only (§1). Callers convert segments and prepare maps with the parent's `tools/line_prep.py`
(`segments_to_plucker`, `prepare_lines`). There is no matcher input
normalization any more (the matcher is Sim(3)-invariant; removed 2026-10-29).
Internals: `_dir_foot`, `_transform`, `_basis`, `_overlap`, `_procrustes`, `_solve_ts`,
`_observable`, `_alternation_step`, `_best_hypothesis`, `_refit`.
The C++ mirror (`cpp/sim3_solver.hpp`) has the same stages; `registration.solve_sim3` is the
backend switch. Tools that still call `Sim3Solver`, `matcher_input()` on the solver, `alpha`,
`device='cuda'` or `SOLVE_SIM3_OUTDOOR` are STALE and will crash.

Durable numerics lessons: never raw-dot sign-align directions before Procrustes
(-> ~179 deg flips); moment-space (L2) joint refine destroys rotation under
scale coupling (1.4 -> 97 deg) — refine on the G(2,4) manifold or not at all;
the moment residual is arm-amplified and scale-blind — score with G(2,4), not
moments; foot points `f = d x m` are ALREADY sign-invariant (multiplying them
by a sign canon is a bug that cost a 22 -> 17/37 misread).

## 6. Baselines status

| # | Baseline | Status |
|---|---|---|
| A1 | Mutual-NN (Plücker) | done (`run_grid.py` matcher `nn`) |
| A2/A3 | PlueckerNet-SE3 (±moment prenorm) | done; weights downloaded; **needs CUDA** |
| A4 | GraffMatch-Sim(3) | `baselines/graffmatch_sim3.py` (2026-10-29): GraffMatch + a data-driven SCALE VOTE (Ruey chose this over per-map rho / a scale sweep: "assuming too much"); numpy CLIPPER; eval `tools/eval_graffmatch_sim3.py` on a solver_sweep cache |
| B2 | Bartoli-Hartley-Kahl 2003 Sim3 RANSAC | done (`bartoli2003motion` cite) |
| B3 | Sim3 line-ICP (iterative closest-line) | done (standalone, fails 0/37) |
| B4a | Point reduction: midpoint + Umeyama | done (midpoints, covariant under Sim3) |
| B4b | TEASER++ (foot/midpoint, scale) | deferred (no pip; needs source build) |
| — | SE(3) line solver (B1) | dropped (not structurally fair at unknown scale) |
| D1/D2 | ORB-SLAM3 / HLoc+Umeyama | deferred (system-level, need image overlap) |

---

## 7. Eval commands (CPU by default; `EVAL_CPU=1`)

```bash
# CURRENT (2026-10-30): shipped checkpoint = v102 (§2 top).
python tools/eval_matchers_real.py ...          # matcher x solver on the real cells (PROTOCOL=raw, LINE_CAP=5000 defaults)
python tools/oracle_cap.py ...                  # GT-correspondence oracle, merge-first + uniform cap
python third_party/ScalePluckerNet/registration.py query.npy reference.npy --ckpt <ckpt>   # one pair, Plücker .npy

# RETIRED (attic/2026-09-10_cleanup/, written for v41/7-Scenes and the removed
# Sim3Solver API): cache_matcher, full_results, eval_ransac_noisy, judge_ckpt,
# eval_matcher_gt, baseline_grid.

# Sim(3) invariance stress test and solver_lab ablations: RETIRED with the
#    old solver API -- attic/2026-10-29_solver/ (sim3_stress*) and
#    attic/tools_solver_ablations/. The solver is FROZEN (§1): only defaults
#    may be tuned, through lib/sim3_solver.py's keyword arguments.
```

STALE but KEPT as libraries (their CLI paths call the removed `register()`
API, but `cache_matcher.py` / `build_kitti_submap_gt_corr.py` import their
GT-alignment helpers): `eval_registration_gt.py`, `eval_kitti_sim3solver.py`,
`eval_kitti_submap.py`, `eval_kitti_registration.py`. Retired solver harnesses
live in `attic/tools_solver_ablations/` (README maps each to its verdict).

Notes: PlueckerNet's graph op is **CUDA-only** — hybrid runs keep the matcher on
GPU and the solver on CPU. Matcher forward passes do **not** reproduce across
sessions (GPU-numerics-sensitive) -> cache the prob matrices once and A/B solvers
on the SAME cache; matcher A/Bs must be same-session.

## 8. Paper (Overleaf)

Tables: `tab:grid` (matcher×solver, §Estimator Variants), `tab:pipeline`
(end-to-end 7-Scenes + KITTI), `tab:rotation_real` (rotation study),
`tab:rotation` (clean GT-matched rotation), `tab:ablation` (**v6 same-session**
controlled study — its Full-method row is 20/37, differs slightly from the locked
v19 18/37; noted in its caption; re-run on v19 is the one remaining large job for
full uniformity), `tab:matching`, `tab:trainingdata`, `tab:calibration`,
`tab:sim3drop`. Figure placeholders present: `fig:qual_indoor` (7-Scenes
RGB-D←mono) and `fig:qual_kitti` (KITTI full map + submaps) — drop in
`figs/qual_7scenes.pdf`, `figs/qual_kitti_full.pdf`, `figs/qual_kitti_submaps.pdf`.
Key citations added: `bartoli2003motion` (Sim3 RANSAC), `umeyama1991least` (point
reduction). B4 point-reduction description written into §Estimator Variants.

---

## 9. Gotchas / durable decisions

- **CRITICAL — `sign_inv` loading bug (found 2026-08-09, FIXED).** `load_network`
  built the model with `sign_inv` from the `SIGN_INV` env var (**default 0**) and
  loaded with `strict=False`, so **every `sign_inv=True` checkpoint (v17/v18/v19)
  was silently loaded into a sign-VARIANT architecture** — the sign-even embedding
  weights were dropped → the matcher ran broken. Symptom: v19 P@200 read **6.9%**;
  correct value is **23.8%** (on par with v6). This crippled EVERY external v19
  eval this session (registration, baseline grid, KITTI, rotation study). FIX:
  `load_network` now reads `sign_inv`/`dual_knn` from the **checkpoint's own
  config** and warns on unexpected keys. v6 has no `sign_inv` key (sign-variant,
  correctly loaded → its 24.7% was always right). **Corrected v19 (bench): SCALAR
  candidates 17/37 @5° (was 15 crippled); grass 12/37 @5° / 21/37 @10° (was 4);
  grass has 0 flips vs candidates' 1.** All paper v19 numbers are crippled
  underestimates being re-run on the fixed loader. There was NO v19 matcher
  regression — the fully-synthetic v19 is a good ~24% matcher.
- **SIGN HANDLING = HEMISPHERE CANON (SHIPPED 2026-08-21); `sign_inv`
  REJECTED.** Decided on ROTATION ROBUSTNESS, which the standard benchmarks
  (median relative rotation ~2.9 deg) cannot see. Rotation sweep on the 37
  7-Scenes pairs (extra rotation theta applied to the query map, metric = true
  inliers in top-200): canon **93-95% retention at 180 deg** (v33 62->58) vs
  sign_inv **53%** (v32, ep-matched-ish) and **4.9%** for shipped v19 (61->3).
  Mechanism note: the canon IS frame-dependent (sign agreement 90%@20deg ->
  37%@180deg) but that is harmless — the net is trained WITH it on full-SO(3)
  data and absorbs it, while the sign-even embedding removes the sign DOF yet
  confers NO rotation robustness. **v19's collapse is a separate finding: a
  hard 90-deg TRAINING CEILING** (pre-FOUND generator capped rotation at 90
  deg) — it holds 44 inliers at 90 deg then cliffs to 12/3 at 120/180. That
  very likely explains the KITTI submap scramble 0/14.
- **`CANON=1` IN THE ENV DOES NOTHING AT EVAL TIME — fixed, but know why.**
  `_CANON` is read only by `lib/dataloader.py` (the TRAINING path); the
  benchmark eval goes cache_matcher -> `Sim3Solver.matcher_input()` and never
  touches the dataloader. Canon is now applied inside `matcher_input(canon=)`
  and routed from the checkpoint via `load_network` -> `model.canon`
  (= `cfg['canon']`, else `not sign_inv`). ORDER IS LOAD-BEARING: training
  canonicalizes BEFORE computing the whitening std and the flips change that
  std (measured 0.690376 vs 0.694277), so canon must precede whitening.
- **`lib/sim3_solver.py` is the ONLY solver and has ONE configuration**
  (rewritten 2026-08-14, frozen + stripped of all non-shipped switches
  2026-08-21; uncommitted in the submodule). Tools calling
  `Sim3Solver.register`, `grass_ransac_rotation`, `ransac_sim3`,
  `solve_rotation_l2/l1`, `refine_sim3`, or `solve_sim3_unified` crash — see
  §5/§7 and `attic/tools_solver_ablations/README.md`. Recovery:
  `git -C third_party/ScalePluckerNet show HEAD:lib/sim3_solver.py`.
- **Do NOT re-add a solver flag to run an experiment.** Copy the solver into a
  scratch harness instead, and PARITY-CHECK it against `solve_sim3` before
  trusting any A/B — an unverified replica once read 17/37 where the lib read
  22/37 (a sign canon wrongly applied to the already-sign-invariant feet).
- **No scale clamp exists any more** (removed 2026-08-19; `smin`/`smax` deleted
  2026-08-21). It mattered because KITTI mono_best true scales reach ~39 and
  submaps ~80, so the old (0.05, 20) clamp rejected the truth. Unclamped is
  identical to the decimal on all three benchmarks — the position-aware G(2,4)
  criterion cannot reward a collapsed scale, so the s→0 attractor that
  motivated the clamp is a moment-era failure mode. Do not reintroduce it.
- **Cleanup 2026-08-21:** 31 solver-ablation harnesses →
  `attic/tools_solver_ablations/` (README maps each to its verdict); every
  non-shipped solver switch deleted; the `alpha`+whitening block deduplicated
  into `Sim3Solver.matcher_input()`; `_score_g24` Gram product moved off
  `c_einsum` onto BLAS matmul (~35% faster end to end). All bit-identical.
- **Cleanup 2026-08-14:** 19 dead register()-API tools → `attic/tools_stale_registerapi/`;
  3 cache scripts consolidated into `tools/cache_matcher.py`; `eval_matcher_gt.py`
  ported to unified. **DONE 2026-08-21** (the deferred submodule cleanup): the orphaned
  rotation-stage comment blocks went with the rewrite, and
  `eval_kitti_submap_shipped.py` was retired rather than ported.
  `third_party/ScalePluckerNet/register.py` is still stale (imports the removed
  `ransac_sim3`) — a demo entry, not on the shipped path.
- **corr-free and oracle rows are checkpoint-independent** (they ignore the
  matcher) — no re-run on new checkpoints.
- Line filtering: `len_percentile=40` (drop bottom 40% by length).
- Rotation: never raw-dot sign-align directions (→ ~179° errors); L2 Procrustes
  with no sign align is the shipped rotation solve.
- KITTI reference = `lidarv3`; query = `camlines`; only seqs 06, 07 have camlines.
- User edits paper prose in Overleaf; keep this file (facts/numbers) as the
  durable project reference.

---

## 10. ScalePluckerNet — matcher & training (merged from the submodule CLAUDE.md, 2026-08-14)

The submodule's own CLAUDE.md is now a stub pointing here. Pre-SCALAR history
(Replica/joint-model era, `sim3/` layout, train_sim3*.py — none of which exist
anymore) lives only in the submodule's git history.

### Layout (`third_party/ScalePluckerNet/`)
```
├── registration.py          # END-TO-END entry: Plücker maps -> cap 6000 -> matcher -> solver
├── train.py                 # training entry; defaults = the v102 recipe
├── fullrange_sp5_gen.py     # the training-pair generator (WORK IN PROGRESS)
├── cpp/                     # C++ solver port (§1)
├── lib/
│   ├── model.py             # ScalePluckerNet (final, no config) + load_matcher (§2 top)
│   ├── loss.py              # plan_bce only
│   ├── dataloader.py        # PairData (packed ragged mmap, uniform cap) + BucketBatchSampler
│   ├── trainer.py
│   └── sim3_solver.py       # the frozen solver (§1, §5)
├── dataset/                 # pkl splits (matches/plucker1=REF/plucker2=QUERY), packed_v1 mmap copy
└── output/synthetic_fsp5q8k/v102_fsp5q8k_live/   # SHIPPED (§2 top)
```

### Architecture facts
- Input lines are `[m; d]` (moment first) — **so is upstream PlueckerNet's data and input** (verified
  2026-10-29: their pkl last-3 channels are unit, their RANSAC reads d from `[3:]`, and their pretrained
  weights score 83% val precision as-is vs 6% channel-swapped); only its variable NAMES say `[d; m]`.
- Encoder = ordinal shape context: LS centre + median-|q| sigma, Graff(1,3) ranking, 8 quantile shells, mean/std
  of 3 squared cosines (48-D) -> MLP 48->128->128->128. Exactly Sim(3)- and sign-invariant; no canon, no
  normalization. (The old `dir_feat`/`dual_knn`/`sign_inv` notes describe deleted encoders.)
- 128 ch, 6 self/cross GNN pairs, 4 heads, balanced Sinkhorn (μ=0.1, 30 iters) with learned per-line
  marginals r, c (trained through the plan BCE only).

### Dataset format (pkl per split dir)
`matches.pkl` (2, n_inliers) int32 | `plucker1/2.pkl` (n_lines, 6) f32 | `R_gt/t_gt/s_gt.pkl` (always identity
from fsp5; the trainer never reads them). The trainer packs a split once into a ragged memory-mapped copy (`packed_v1`).

### Training
```bash
cd third_party/ScalePluckerNet && conda activate torch5090
python fullrange_sp5_gen.py --name <d> --n_train 300000 --n_valid 3000 --workers 8   # write the split once
# the defaults ARE the recipe (cosine 5e-4, 200 x 32000, iter 32, buckets, uniform cap 6000, 2 workers).
python train.py --dataset <d> --name <run> [--gpu_mem_frac 0.7]
# FILE-BACKED runs OOM'd this box at ~epoch 54-70 with 4 workers (2026-10-06); the default is 2.
```
**EVERYTHING BELOW ABOUT FOUND/SOUND/LOCAL/XMODAL/SIMPLE IS HISTORICAL** — the
flags were deleted 2026-10-07 and the generator no longer reads any env var.
- `FOUND=1` (v21 generator, implies FULL+BROAD) — motivated by the measured
  KITTI submap-scramble 0/14 (§3): **full SO(3)** rotations (angle U[0,180°],
  was capped 90°), scale clip base **[0.25, 32]** / street **[3, 100]** (was 48,
  submap-composed truth ~80), **smooth trajectory Sim(3) drift**
  (`_apply_traj_drift`: piecewise-linear rot/scale/translation knot fields along
  a random axis, calibrated to measured mono-map warp 2–13 m, local scale
  p10/p90 ≈ 0.95/1.09; preserves m·d=0), and sizes snapped to a **×1.5 grid
  (64…4096)** so same-shape pairs batch.
- `--match_w 0.2` — v21 matchability loss: cross-entropy pushing the Sinkhorn
  marginal heads r/c onto the GT-matchable-line indicator (kills balanced-OT
  mass on matchless lines). 0 = pre-v21 behaviour.
- `--bucket_batch` — same-shape bucketed batching (needs FOUND size grid),
  ~2.3× faster; per-bucket batch = budget//max(n1,n2) (the model is
  latency-bound below ~1.5k lines). `--iter_size` counts SAMPLES, not batches.
### Monitoring (TensorBoard + Weights & Biases)
- TensorBoard is always on (`output/<dataset>/<run>/events.*`).
- **wandb is OPT-IN**: prefix a run with `WANDB=1` (optional `WANDB_PROJECT`,
  default `scalepluckernet`). `lib/trainer.py::_Writer.log` wraps SummaryWriter
  and mirrors every scalar; with WANDB unset behaviour is unchanged.
- **TWO TRAPS THAT BOTH LOOK LIKE "wandb is broken" (2026-09-09).** (a) WANDB=1
  is opt-in and the launchers do NOT all set it -- `launch_v71_xmodal.sh` and
  the v73 launcher copied from it both omitted it, so those runs logged nothing
  while training perfectly normally. (b) `tools/wandb_backfill.py` needs the
  `tensorboard` package, which was NOT installed in `torch5090` (only
  tensorboardX / torch.utils.tensorboard were), so the recovery path failed too
  with a bare ModuleNotFoundError. Both fixed; `pip install tensorboard` in
  torch5090 if it recurs.
- **A RUN CAN BE ATTACHED TO WANDB AFTER THE FACT -- never restart training for
  this.** The trainer opens its wandb run only at startup, but TensorBoard is
  always on and backfill derives the run id from the run NAME, so re-running it
  updates the SAME chart. `tools/wandb_live_backfill.sh <run> [interval]` loops
  that until training exits, which is equivalent to live logging at zero risk.
- **Backfill / refresh past runs**: `python tools/wandb_backfill.py [run ...]`.
  Run ids are deterministic (md5 of the name) so re-running UPDATES in place --
  that is how a live run's chart gets new epochs without restarting it.
- **Both writers put train AND val on a shared `epoch` axis.** train/* is
  logged per ITERATION (`start_iter = (epoch-1)*1000`, so epoch 0 starts at
  **-1000**) while val/* is logged per EPOCH. TensorBoard keeps a step series
  per tag so it tolerates this; wandb has ONE global counter and REJECTS
  negative steps, so raw `global_step` must never be forwarded.
- **Trainer val does NOT rank arms the way the real benchmarks do** -- measured
  here: v40 37.3 > v41 34.7 on val, but v41 is the shipped arm. Judge by §3.

- **`train_epoch_size` IS NOT RECORDED IN THE CHECKPOINT CONFIG — infer it from
  TensorBoard (2026-09-04, near-miss).** The trainer saves neither
  `train_epoch_size` nor `live`, so their ABSENCE from a checkpoint's config
  proves nothing. Recover the real epoch size from the tfevents step range:
  `train/*` starts at `-(iters_per_epoch)` (start_iter = (epoch-1)*iters). v54
  starts at **-980 (~1000 iters/epoch = 32000 pairs)**; a full-300k epoch starts
  at -9375. v69 was first launched WITHOUT `--train_epoch_size` and so ran 9.4x
  larger epochs — which breaks epoch-for-epoch comparison AND stretches the
  per-epoch `gamma=0.99` LR decay by 9.4x per sample. Caught by PACE (v54 8
  min/epoch vs v69 73), not by config inspection. Always cross-check min/epoch
  against the run you are comparing to.

- Judge checkpoints by the REAL benchmarks (§3 caches + evals), never trainer
  val (v20 had higher val and was rejected; v6-era: trainer val never runs RANSAC).

### Environment / pitfalls
- `conda activate torch5090` (py3.11, torch 2.6, CUDA). cv2 must be imported
  inside this env (base env has a numpy 1.x/2.x mismatch).
- `torch.load(..., weights_only=False)` — checkpoints store an EasyDict config.
- PluckerNet's graph op is CUDA-only (matcher needs GPU; solver runs CPU).
- Gradient clipping goes OUTSIDE the iter_size loop, before `optimizer.step()`.
